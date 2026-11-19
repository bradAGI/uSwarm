import { randomUUID } from 'node:crypto';
import { EventEmitter } from 'node:events';

import { billedTokens, weightTokens } from '../lib/credits.js';
import { BUSY_REFUSAL, CREDIT_REFUSAL } from '../lib/protocol.js';
import { Leaderboard } from './leaderboard.js';
import { joinSwarm } from './swarm.js';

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
  #swarm = null;
  #sessions = new Map(); // link -> what we know of the peer on it: { remotePeerId, send, nickname, models }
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
    this.#swarm = await joinSwarm({
      identity: this.#identity,
      nostrRelays: this.#settings.get('nostr_relays'),
      irohRelays: this.#settings.get('iroh_relays'),
      onPeer: link => this.#connected(link),
      onMessage: (link, message) => this.#handlers[message.type](this.#sessions.get(link), message),
      onPeerGone: link => this.#disconnected(this.#sessions.get(link)),
    });
  }

  async stop() {
    const swarm = this.#swarm;
    this.#swarm = null;
    for (const session of [...this.#sessions.values()]) this.#disconnected(session);
    await swarm.leave();
  }

  // Tells every peer who we are and what we serve; call after either changes.
  republish() {
    for (const session of this.#sessions.values()) this.#introduce(session);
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
    const nicknames = new Map([...this.#sessions.values()].map(session => [session.remotePeerId, session.nickname]));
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

  // One entry per peer, however many connections it has open to us.
  #byPeer() {
    return new Map([...this.#sessions.values()].map(session => [session.remotePeerId, session]));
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
    for (const session of this.#sessions.values()) session.send({ type: 'leaderboard', ...this.#report() });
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

  #connected(link) {
    const session = { link, remotePeerId: link.remotePeerId, send: message => link.send(message), nickname: '', models: [] };
    this.#sessions.set(link, session);
    this.#introduce(session);
    this.emit('changed');
  }

  // A closed connection can never answer, so its jobs fail now instead of waiting out the timeout.
  #disconnected(session) {
    if (!session || !this.#sessions.delete(session.link)) return;
    for (const [jobId, job] of this.#pending) {
      if (job.session === session) this.#settle(session, { job_id: jobId, error: 'Peer disconnected' });
    }
    this.emit('changed');
  }

  // What to do with each kind of message a peer sends.
  #handlers = {
    announce: (session, { nickname }) => {
      session.nickname = nickname;
      this.emit('changed');
    },
    catalog: (session, { models }) => {
      session.models = models;
      this.emit('changed');
    },
    leaderboard: (session, { entries, my_total_served }) => {
      this.#leaderboard.record(session.remotePeerId, { entries, my_total_served });
      this.emit('changed');
    },
    request: (session, request) => this.#serve(session, request),
    response: (session, response) => this.#settle(session, response),
  };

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
}
