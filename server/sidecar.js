import { EventEmitter } from 'node:events';

import { EngineError } from './engines.js';
import { PeerError, PeerUnavailable } from './peers.js';

export const CHAT_MODES = ['auto', 'local', 'p2p'];

// A chat that could not be answered, with the HTTP status that says why.
export class ChatError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

// Settings the swarm is joined with; it is joined afresh when one changes.
const NETWORK_SETTINGS = ['nostr_relays', 'iroh_relays'];

const sameList = (a, b) => a.length === b.length && a.every((value, i) => value === b[i]);

// The whole node behind one interface: engines on this device, the peer
// network, settings and credits. Emits `changed` when its state does.
export class Sidecar extends EventEmitter {
  #identity;
  #settings;
  #ledger;
  #registry;
  #network;
  #sharing;
  #shell;

  constructor({ identity, settings, ledger, registry, network, sharing, shell }) {
    super();
    this.#identity = identity;
    this.#settings = settings;
    this.#ledger = ledger;
    this.#registry = registry;
    this.#network = network;
    this.#sharing = sharing;
    this.#shell = shell;
    network.on('changed', () => this.emit('changed'));
    sharing.on('changed', () => this.emit('changed'));
  }

  get peerId() {
    return this.#identity.peerId;
  }

  state() {
    const local = new Set(this.#registry.models().map(model => model.model_id));
    const settings = this.#settings.all();
    return {
      peer_id: this.#identity.peerId,
      settings,
      engines: this.#registry.status().map(engine => ({
        ...engine,
        models: engine.models.map(model => ({
          ...model, shared: !settings.private_models.includes(model.name), price: this.#network.price(model),
        })),
      })),
      // A model an engine here serves is never listed as a network model.
      network_models: this.#network.models().filter(model => !local.has(model.model_id)),
      peers: this.#network.peers(),
      totals: this.#ledger.totals(),
      leaderboard: this.#network.leaderboard(),
      sharing: this.#sharing.state(),
      // What the desktop app around this node offers; null for a node on its own.
      shell: this.#shell && {
        version: this.#shell.version,
        can_start_at_login: Boolean(this.#shell.setLoginItem),
        updates: this.#shell.updates(),
      },
    };
  }

  // The owner's switch between sharing and not, which outranks the sharing rules.
  toggleSharing() {
    this.#sharing.toggle();
  }

  // The desktop app calls this when what it reports about the machine or its updater has changed.
  shellChanged() {
    this.#sharing.refresh();
    this.emit('changed');
  }

  detectEngines(ownPort) {
    return this.#registry.detect(ownPort);
  }

  // Asks the engines again what they serve, and tells peers.
  async refreshEngines() {
    await this.#registry.refresh(this.#settings.get('engines'));
    this.#network.republish();
    this.emit('changed');
  }

  async updateSettings(patch) {
    const before = this.#settings.all();
    await this.#settings.update(patch);
    const after = this.#settings.all();
    if (NETWORK_SETTINGS.some(key => !sameList(before[key], after[key]))) {
      await this.#network.stop();
      await this.#network.start();
    }
    if (!sameList(before.engines, after.engines)) await this.refreshEngines();
    else this.#network.republish();
    if (before.start_at_login !== after.start_at_login) this.#shell?.setLoginItem?.(after.start_at_login);
    this.#sharing.refresh();
    this.emit('changed');
  }

  // Answers from an engine on this device when one serves the model, else from a peer.
  // `model` is a model id or name; without one, the first local model answers.
  // `onText(text, modelName)` is called with each piece of the reply as it is generated, and
  // aborting `signal` stops the generation. A reply that failed after some of it had been
  // handed over resolves with `truncated` set and no `usage`; one that failed before rejects.
  async chat({ model, messages, maxTokens, mode, onText, signal }) {
    const local = model === undefined
      ? this.#registry.models().map(m => this.#registry.find(m.model_id))[0]
      : this.#registry.find(model);
    if (model === undefined && !local) throw new ChatError(400, 'Name a model: no engine on this device serves one');
    const streamAs = name => ({ signal, onText: onText && (text => onText(text, name)) });
    try {
      if (local && mode !== 'p2p') {
        const result = await this.#chatLocally(local, messages, maxTokens, streamAs(local.model.name));
        return { ...result, model: local.model.name, source: 'local', peer: null, nickname: null, price: 0, credits: 0 };
      }
      if (mode === 'local') throw new ChatError(404, `No engine on this device serves "${model}"`);
      const remote = local?.model ?? this.#network.models().find(m => m.model_id === model || m.name === model);
      if (!remote) throw new ChatError(404, `No engine or peer serves "${model}"`);
      const result = await this.#network.chat(remote.model_id, messages, maxTokens, streamAs(remote.name));
      return { ...result, model: remote.name, source: 'p2p' };
    } catch (e) {
      if (e instanceof PeerUnavailable) throw new ChatError(503, e.message);
      if (e instanceof EngineError || e instanceof PeerError) throw new ChatError(502, e.message);
      throw e;
    }
  }

  // An engine that fails midway leaves a reply that is cut short, not one to throw away.
  async #chatLocally({ engine, model }, messages, maxTokens, { onText, signal }) {
    let text = '';
    try {
      const result = await engine.chat(model.name, messages, maxTokens, {
        signal,
        onText: piece => {
          text += piece;
          onText?.(piece);
        },
      });
      return { ...result, truncated: false };
    } catch (e) {
      if (!(e instanceof EngineError) || !text) throw e;
      console.warn('[engine] reply cut short:', e.message);
      return { text, usage: null, truncated: true };
    }
  }

  stop() {
    this.#sharing.stop();
    return this.#network.stop();
  }
}
