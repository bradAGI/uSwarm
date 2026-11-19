import { EventEmitter } from 'node:events';

import { farAboveTypical } from '../lib/pricing.js';
import { MAX_UNSIGNED_IN_A_ROW } from './accounting.js';
import { EngineError } from './engines.js';
import { maySell, mayShare } from './licenses.js';
import { PeerDeclinedContent, PeerError, PeerUnavailable } from './peers.js';
import { InvalidSettings } from './settings.js';

export const CHAT_MODES = ['auto', 'local', 'p2p'];

// A chat that could not be answered, with the HTTP status that says why.
export class ChatError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

// Answers a chat that every peer serving the model declined after its content check: the
// request was well formed, and these peers will not process what it says.
const CONTENT_REFUSED_STATUS = 422;

// Settings the swarm is joined with; it is joined afresh when one changes.
const NETWORK_SETTINGS = ['nostr_relays', 'dht_bootstrap', 'iroh_relays'];

const sameList = (a, b) => a.length === b.length && a.every((value, i) => value === b[i]);

// An RPC URL as the page may see it: enough to recognize, never the path, the query or the
// front of the host name, any of which can be an API key.
function maskedUrl(url) {
  if (!url) return '';
  const { protocol, hostname } = new URL(url);
  return `${protocol}//…${hostname.split('.').slice(-2).join('.')}`;
}

// The whole node behind one interface: engines on this device, the peer
// network, settings and credits. Emits `changed` when its state does.
export class Sidecar extends EventEmitter {
  #identity;
  #settings;
  #accounting;
  #registry;
  #network;
  #moderator;
  #licenses;
  #starter;
  #sharing;
  #cashier;
  #shell;

  constructor({ identity, settings, accounting, registry, network, moderator, licenses, starter, sharing, cashier, shell }) {
    super();
    this.#identity = identity;
    this.#settings = settings;
    this.#accounting = accounting;
    this.#registry = registry;
    this.#network = network;
    this.#moderator = moderator;
    this.#licenses = licenses;
    this.#starter = starter;
    this.#sharing = sharing;
    this.#cashier = cashier;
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
    const onNetwork = this.#network.models();
    const typical = new Map(onNetwork.map(model => [model.model_id, model.typical_price]));
    return {
      peer_id: this.#identity.peerId,
      // The page never gets the RPC URL back whole: it can carry a key.
      settings: { ...settings, payment_rpc_url: maskedUrl(settings.payment_rpc_url) },
      payments: this.#cashier.state(),
      engines: this.#registry.status().map(engine => ({
        ...engine,
        models: engine.models.map(model => this.#localModel(model, typical.get(model.model_id) ?? null)),
      })),
      // A model an engine here serves is never listed as a network model.
      network_models: onNetwork.filter(model => !local.has(model.model_id)),
      peers: this.#network.peers(),
      totals: this.#accounting.totals(),
      receipts_held: this.#accounting.receiptsHeld,
      // The rule the page explains: this many receipts in a row left unsigned and a peer is no longer served.
      unsigned_receipt_limit: MAX_UNSIGNED_IN_A_ROW,
      leaderboard: this.#network.leaderboard(),
      moderation: { error: this.#moderationError(settings.moderation_model), refusals: this.#moderator.refusals() },
      sharing: this.#sharing.state(),
      // What the desktop app around this node offers; null for a node on its own.
      shell: this.#shell && {
        version: this.#shell.version,
        can_start_at_login: Boolean(this.#shell.setLoginItem),
        updates: this.#shell.updates(),
      },
    };
  }

  // A model of this device as the page shows it: its price beside what peers typically ask for
  // the same model (`typicalPrice`, null when none serves it), what its license says, and what
  // follows from it. `shareable` is false when the license forbids sharing, whatever the owner
  // chose; `sellable` says whether the model may be served for payment.
  #localModel(model, typicalPrice) {
    const license = this.#licenses(model.name);
    const price = this.#network.price(model);
    return {
      ...model,
      shared: this.#network.offers(model),
      price,
      typical_price: typicalPrice,
      far_above_typical: farAboveTypical(price, typicalPrice),
      license,
      shareable: mayShare(license),
      sellable: maySell(license),
    };
  }

  // Why every peer request is being refused, when the moderation model cannot be asked at all.
  #moderationError(model) {
    return model && !this.#registry.find(model)
      ? `No engine serves the moderation model "${model}", so every peer request is refused until one does`
      : null;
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
    const objections = await this.#cashier.objections(this.#settings.preview(patch));
    if (Object.keys(objections).length) throw new InvalidSettings(objections);
    await this.#settings.update(patch);
    await this.#cashier.sync();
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
      if (e instanceof PeerDeclinedContent) throw new ChatError(CONTENT_REFUSED_STATUS, e.message);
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

  // The wallet and what the payment journal adds up to. Asks the RPC server for the balance.
  walletStatus() {
    return this.#cashier.status();
  }

  payments() {
    return this.#cashier.entries();
  }

  // Every payment as CSV, for the owner's tax records.
  paymentsCsv() {
    return this.#cashier.csv();
  }

  // Records that the owner accepted the payments disclosure of `version`.
  async acceptPaymentDisclosure(version) {
    await this.#cashier.acceptDisclosure(version);
    this.emit('changed');
  }

  // What a wallet at `address` signs to be the one this node is paid at.
  walletBindingStatement(address) {
    return this.#cashier.bindingStatement(address);
  }

  // The wallet's key. Whoever is shown it can spend the wallet.
  walletRecoveryKey() {
    return this.#cashier.recoveryKey();
  }

  starterStatus() {
    return this.#starter.status();
  }

  async startStarterEngine() {
    await this.#starter.start();
    return this.#starter.status();
  }

  // Downloads a starter model and, once it is there, serves it: its engine joins the
  // node's engines unless it is one of them already. Resolves to 'ready' or 'canceled'.
  async pullStarterModel(name, { onProgress, signal }) {
    const outcome = await this.#starter.pull(name, { onProgress, signal });
    if (outcome !== 'ready') return outcome;
    const engines = this.#settings.get('engines');
    if (engines.includes(this.#starter.engineUrl)) await this.refreshEngines();
    else await this.updateSettings({ engines: [...engines, this.#starter.engineUrl] });
    return outcome;
  }

  cancelStarterPull() {
    this.#starter.cancel();
  }

  async stop() {
    this.#sharing.stop();
    await this.#starter.stop();
    await this.#network.stop();
  }
}
