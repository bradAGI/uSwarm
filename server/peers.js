import { randomUUID } from 'node:crypto';
import { EventEmitter } from 'node:events';

import WebTorrent from 'webtorrent';

import { joinBeacon } from '../lib/beacon.js';
import { billedTokens, weightTokens } from '../lib/credits.js';
import { BEACON_CONTENT, BEACON_NAME, ICE_SERVERS } from '../lib/network.js';
import { PeerWire } from '../lib/peer-wire.js';
import { BUSY_REFUSAL, CREDIT_REFUSAL, EXTENSION_NAME } from '../lib/protocol.js';
import { Leaderboard } from './leaderboard.js';

// A peer gets this long to answer, and longer for long replies.
const REQUEST_TIMEOUT_FLOOR_MS = 120_000;
const REQUEST_TIMEOUT_PER_TOKEN_MS = 5_000;

export class PeerError extends Error {}

// The peer had no free slot; asking again later may succeed.
export class PeerBusy extends PeerError {}

// This node's place in the swarm: it answers peers from the local engines and
// asks peers for models the local engines do not serve. Emits `changed`
// whenever what it knows about peers or credits changes.
export class PeerNetwork extends EventEmitter {
  #identity;
  #settings;
  #registry;
  #ledger;
  #client = null;
  #wires = new Set(); // authenticated connections
  #pending = new Map(); // job id -> { resolve, reject, timeout, wire }
  #serving = 0; // peer requests an engine is working on
  #leaderboard = new Leaderboard();

  constructor({ identity, settings, registry, ledger }) {
    super();
    this.#identity = identity;
    this.#settings = settings;
    this.#registry = registry;
    this.#ledger = ledger;
  }

  async start() {
    this.#client = new WebTorrent({ dht: false, lsd: false, utp: false, tracker: { rtcConfig: { iceServers: ICE_SERVERS } } });
    this.#client.on('error', e => console.error('[p2p]', e.message));
    const beacon = Buffer.from(BEACON_CONTENT);
    beacon.name = BEACON_NAME;
    await joinBeacon(this.#client, {
      input: beacon,
      trackers: this.#settings.get('trackers'),
      Wire: this.#wireClass(),
      onWireClosed: wire => this.#disconnected(wire[EXTENSION_NAME]),
    });
  }

  async stop() {
    const client = this.#client;
    this.#client = null;
    for (const session of [...this.#wires]) this.#disconnected(session);
    await new Promise(resolve => client.destroy(resolve));
  }

  // Tells every peer who we are and what we serve; call after either changes.
  republish() {
    for (const session of this.#wires) this.#introduce(session);
  }

  peers() {
    return [...this.#byPeer().values()].map(session => ({
      peer_id: session.remotePeerId,
      nickname: session.nickname,
      models: session.models.map(model => model.name),
      ...this.#ledger.account(session.remotePeerId),
    }));
  }

  // Models peers serve, each with how many peers serve it.
  models() {
    const byId = new Map();
    for (const session of this.#byPeer().values()) {
      for (const model of session.models) {
        if (!byId.has(model.model_id)) byId.set(model.model_id, { ...model, peers: 0 });
        byId.get(model.model_id).peers++;
      }
    }
    return [...byId.values()];
  }

  leaderboard() {
    const selfId = this.#identity.peerId;
    this.#leaderboard.record(selfId, this.#report());
    const nicknames = new Map([...this.#wires].map(session => [session.remotePeerId, session.nickname]));
    nicknames.set(selfId, this.#settings.get('nickname'));
    return this.#leaderboard.rows().map(row => ({ ...row, nickname: nicknames.get(row.peer_id) ?? '', is_self: row.peer_id === selfId }));
  }

  // Asks the peers that serve the model, one after another, until one answers.
  async chat(modelId, messages, maxTokens) {
    // A peer we have served more than we have used is the likeliest to say yes.
    const providers = [...this.#byPeer().values()]
      .filter(session => session.models.some(model => model.model_id === modelId))
      .sort((a, b) => this.#ledger.balanceOf(a.remotePeerId) - this.#ledger.balanceOf(b.remotePeerId));
    if (!providers.length) throw new PeerError('No peer serves this model right now');

    const failures = [];
    for (const session of providers) {
      let response;
      try {
        response = await this.#request(session, modelId, messages, maxTokens);
      } catch (e) {
        if (!(e instanceof PeerError)) throw e;
        failures.push(e);
        continue;
      }
      const { size_bytes } = session.models.find(model => model.model_id === modelId);
      const credits = weightTokens(billedTokens(response.output_text, response.usage.completion_tokens, maxTokens), size_bytes);
      if (credits > 0) {
        await this.#ledger.record(session.remotePeerId, { used: credits });
        this.#accountsChanged();
      }
      return { text: response.output_text, usage: response.usage, peer: session.remotePeerId };
    }
    // Busy providers free up by themselves, so the caller is told when nothing else stood in the way.
    const Failure = failures.every(e => e instanceof PeerBusy) ? PeerBusy : PeerError;
    throw new Failure(`No peer answered: ${failures.map(e => e.message).join('; ')}`);
  }

  // One connection per peer, however many wires it has open to us.
  #byPeer() {
    return new Map([...this.#wires].map(session => [session.remotePeerId, session]));
  }

  // What this node offers to peers, and the engine behind one of those models.
  #offeredModels() {
    const kept = this.#settings.get('private_models');
    return this.#registry.models().filter(model => !kept.includes(model.name));
  }

  // Answers from the catalog, so a peer is never served a model it was not offered.
  #findOffered(modelId) {
    const local = this.#registry.find(modelId);
    return local && this.#offeredModels().some(model => model.model_id === local.model.model_id) ? local : null;
  }

  #report() {
    return {
      entries: this.#ledger.accounts().filter(account => account.used > 0)
        .map(account => ({ peer_id: account.peer_id, served_to_me: account.used })),
      my_total_served: this.#ledger.totals().served,
    };
  }

  #introduce(session) {
    session.send({ type: 'announce', nickname: this.#settings.get('nickname') });
    session.send({ type: 'catalog', models: this.#offeredModels() });
    session.send({ type: 'leaderboard', ...this.#report() });
  }

  #accountsChanged() {
    for (const session of this.#wires) session.send({ type: 'leaderboard', ...this.#report() });
    this.emit('changed');
  }

  #request(session, modelId, messages, maxTokens) {
    const timeoutMs = Math.max(REQUEST_TIMEOUT_FLOOR_MS, maxTokens * REQUEST_TIMEOUT_PER_TOKEN_MS);
    return new Promise((resolve, reject) => {
      const jobId = randomUUID();
      const timeout = setTimeout(() => {
        this.#pending.delete(jobId);
        reject(new PeerError(`No answer within ${timeoutMs / 1000}s`));
      }, timeoutMs);
      this.#pending.set(jobId, { resolve, reject, timeout, session });
      session.send({ type: 'request', job_id: jobId, model_id: modelId, messages, max_tokens: maxTokens });
    });
  }

  #settle(session, message) {
    const job = this.#pending.get(message.job_id);
    if (!job || job.session !== session) return;
    clearTimeout(job.timeout);
    this.#pending.delete(message.job_id);
    if (message.error) job.reject(new (message.error === BUSY_REFUSAL ? PeerBusy : PeerError)(message.error));
    else job.resolve(message);
  }

  // A closed connection can never answer, so its jobs fail now instead of waiting out the timeout.
  #disconnected(session) {
    if (!session || !this.#wires.delete(session)) return;
    for (const [jobId, job] of this.#pending) {
      if (job.session === session) this.#settle(session, { job_id: jobId, error: 'Peer disconnected' });
    }
    this.emit('changed');
  }

  // Answers a peer from a local engine, within what this node allows.
  async #serve(session, { job_id, model_id, messages, max_tokens }) {
    const peerId = session.remotePeerId;
    const refuse = reason => {
      console.warn('[p2p] request not served:', reason);
      session.send({ type: 'response', job_id, error: reason });
    };
    const local = this.#findOffered(model_id);
    if (!local) return refuse('Model not served here');
    if (this.#serving >= this.#settings.get('max_concurrent')) return refuse(BUSY_REFUSAL);
    const maxTokens = Math.min(max_tokens, this.#settings.get('max_tokens'));
    const credits = tokens => weightTokens(tokens, local.model.size_bytes);
    const release = this.#ledger.reserve(peerId, credits(maxTokens), this.#settings.get('refuse_threshold'));
    if (!release) return refuse(CREDIT_REFUSAL);

    this.#serving++;
    let result;
    try {
      result = await local.engine.chat(local.model.name, messages, maxTokens);
    } catch (e) {
      return refuse(e.message);
    } finally {
      this.#serving--;
      release();
    }
    session.send({ type: 'response', job_id, output_text: result.text, usage: result.usage });
    // Booked in the same turn the reservation is released, so the peer's standing never looks better than it is.
    await this.#ledger.record(peerId, { served: credits(billedTokens(result.text, result.usage.completion_tokens, maxTokens)) });
    this.#accountsChanged();
  }

  #wireClass() {
    const network = this;
    return class extends PeerWire {
      nickname = '';
      models = [];

      get identity() {
        return network.#identity;
      }

      onReady() {
        network.#wires.add(this);
        network.#introduce(this);
        network.emit('changed');
      }

      onAnnounce({ nickname }) {
        this.nickname = nickname;
        network.emit('changed');
      }

      onCatalog({ models }) {
        this.models = models;
        network.emit('changed');
      }

      onLeaderboard({ entries, my_total_served }) {
        network.#leaderboard.record(this.remotePeerId, { entries, my_total_served });
        network.emit('changed');
      }

      onRequest(request) {
        return network.#serve(this, request);
      }

      onResponse(response) {
        network.#settle(this, response);
      }
    };
  }
}
