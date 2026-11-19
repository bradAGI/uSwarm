import { randomUUID } from 'node:crypto';
import { EventEmitter } from 'node:events';

import { billedTokens } from '../lib/credits.js';
import { boundedMultiplier, defaultPrice, postedPrice, steppedMultiplier } from '../lib/pricing.js';
import { BUSY_REFUSAL, CREDIT_REFUSAL, PRICE_REFUSAL } from '../lib/protocol.js';
import { NO_OBSERVATIONS, afterFailure, afterSuccess, rankProviders, successRate, tokensPerSecond } from '../lib/provider-score.js';
import { Leaderboard } from './leaderboard.js';
import { joinSwarm } from './swarm.js';

// A peer gets this long to answer, and longer for long replies.
const REQUEST_TIMEOUT_FLOOR_MS = 120_000;
const REQUEST_TIMEOUT_PER_TOKEN_MS = 5_000;

export class PeerError extends Error {}

// The peer could not take the request as it stood; asking again later may succeed.
export class PeerUnavailable extends PeerError {}

// The peer's price moved after the request's price was read from its catalog.
class PeerRepriced extends PeerUnavailable {}

const REFUSALS = new Map([[BUSY_REFUSAL, PeerUnavailable], [PRICE_REFUSAL, PeerRepriced]]);

// This node's place in the swarm: it answers peers from the local engines and
// asks peers for models the local engines do not serve. Emits `changed`
// whenever what it knows about peers or credits changes.
export class PeerNetwork extends EventEmitter {
  #identity;
  #settings;
  #registry;
  #ledger;
  #remembered;
  #swarm = null;
  #sessions = new Map(); // link -> what we know of the peer on it: { remotePeerId, send, nickname, models }
  #pending = new Map(); // job id -> { resolve, reject, timeout, wire }
  #serving = 0; // peer requests an engine is working on
  #demand = new Map(); // model id -> the multiple of its default price that demand has pushed a model to
  #observed = new Map(); // peer id -> how its answers to our requests went; kept across reconnects, not restarts
  #leaderboard = new Leaderboard();

  constructor({ identity, settings, registry, ledger, remembered }) {
    super();
    this.#identity = identity;
    this.#settings = settings;
    this.#registry = registry;
    this.#ledger = ledger;
    this.#remembered = remembered;
  }

  async start() {
    this.#swarm = await joinSwarm({
      identity: this.#identity,
      nostrRelays: this.#settings.get('nostr_relays'),
      dhtBootstrap: this.#settings.get('dht_bootstrap'),
      irohRelays: this.#settings.get('iroh_relays'),
      remembered: this.#remembered,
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
      found_by: session.link.foundBy,
      ...this.#ledger.account(session.remotePeerId),
      success_rate: successRate(this.#observations(session.remotePeerId)),
      tokens_per_second: tokensPerSecond(this.#observations(session.remotePeerId)),
    }));
  }

  // Models peers serve, each with how many peers serve it and the lowest price among them.
  models() {
    const byId = new Map();
    for (const session of this.#byPeer().values()) {
      for (const model of session.models) {
        const known = byId.get(model.model_id);
        byId.set(model.model_id, known
          ? { ...known, peers: known.peers + 1, price: Math.min(known.price, model.price) }
          : { ...model, peers: 1 });
      }
    }
    return [...byId.values()];
  }

  // What this node asks per token for one of its models right now.
  price(model) {
    return postedPrice(model, this.#multiplier(model.model_id));
  }

  leaderboard() {
    const selfId = this.#identity.peerId;
    this.#leaderboard.record(selfId, this.#report());
    const nicknames = new Map([...this.#sessions.values()].map(session => [session.remotePeerId, session.nickname]));
    nicknames.set(selfId, this.#settings.get('nickname'));
    return this.#leaderboard.rows().map(row => ({ ...row, nickname: nicknames.get(row.peer_id) ?? '', is_self: row.peer_id === selfId }));
  }

  // Asks the peers that serve the model, best first, until one answers.
  async chat(modelId, messages, maxTokens) {
    const serving = [...this.#byPeer().values()].filter(session => session.models.some(model => model.model_id === modelId));
    if (!serving.length) throw new PeerError('No peer serves this model right now');
    const queue = rankProviders(serving.flatMap(session => {
      const offer = this.#affordable(session, modelId);
      const peerId = session.remotePeerId;
      return offer ? [{ session, price: offer.price, balance: this.#ledger.balanceOf(peerId), observations: this.#observations(peerId) }] : [];
    }), performance.now()).map(candidate => candidate.session);
    if (!queue.length) throw new PeerError('Every peer that serves this model asks more than your price limit');

    const failures = [];
    const repriced = new Set();
    // The queue can grow while it is walked: a peer whose price moved is asked once more, after the others.
    for (const session of queue) {
      const peerId = session.remotePeerId;
      const offer = this.#affordable(session, modelId);
      if (!offer) {
        failures.push(new PeerError('A peer no longer offers this model within your price limit'));
        continue;
      }
      const sentAt = performance.now();
      let response;
      try {
        response = await this.#request(session, modelId, messages, maxTokens, offer.price);
      } catch (e) {
        if (!(e instanceof PeerError)) throw e;
        failures.push(e);
        // A stale price is this node's outdated view, so it does not count against the peer.
        if (!(e instanceof PeerRepriced)) {
          this.#observe(peerId, seen => afterFailure(seen, performance.now()));
        } else if (!repriced.has(session)) {
          repriced.add(session);
          queue.push(session);
        }
        continue;
      }
      // Speed is measured in the tokens the reply is billed for, not in the count the peer reports.
      const tokens = billedTokens(response.output_text, response.usage.completion_tokens, maxTokens);
      const credits = tokens * offer.price;
      this.#observe(peerId, seen => afterSuccess(seen, tokens, performance.now() - sentAt));
      if (credits > 0) {
        await this.#ledger.record(peerId, { used: credits });
        this.#accountsChanged();
      }
      return { text: response.output_text, usage: response.usage, peer: peerId, nickname: session.nickname, price: offer.price, credits };
    }
    // Peers that were only busy or repricing free up by themselves, so the caller is told when nothing else stood in the way.
    const Failure = failures.every(e => e instanceof PeerUnavailable) ? PeerUnavailable : PeerError;
    throw new Failure(`No peer answered: ${failures.map(e => e.message).join('; ')}`);
  }

  // The peer's current offer for a model, unless it asks more than this node's owner will pay.
  #affordable(session, modelId) {
    const offer = session.models.find(model => model.model_id === modelId);
    return offer && offer.price <= this.#settings.get('max_price') * defaultPrice(offer) ? offer : null;
  }

  #observations(peerId) {
    return this.#observed.get(peerId) ?? NO_OBSERVATIONS;
  }

  #observe(peerId, update) {
    this.#observed.set(peerId, update(this.#observations(peerId)));
    this.emit('changed');
  }

  #multiplier(modelId) {
    const floor = this.#settings.get('price_floor');
    return boundedMultiplier(this.#demand.get(modelId) ?? floor, floor, this.#settings.get('price_ceiling'));
  }

  // Moves a model's price with demand: `busy` when a request met full slots, otherwise it was served.
  #noteDemand(model, busy) {
    const before = this.price(model);
    this.#demand.set(model.model_id,
      steppedMultiplier(this.#multiplier(model.model_id), busy, this.#settings.get('price_floor'), this.#settings.get('price_ceiling')));
    if (this.price(model) === before) return;
    for (const session of this.#sessions.values()) this.#sendCatalog(session);
    this.emit('changed');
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

  #sendCatalog(session) {
    session.send({ type: 'catalog', models: this.#offeredModels().map(model => ({ ...model, price: this.price(model) })) });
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
    this.#sendCatalog(session);
    session.send({ type: 'leaderboard', ...this.#report() });
  }

  #accountsChanged() {
    for (const session of this.#sessions.values()) session.send({ type: 'leaderboard', ...this.#report() });
    this.emit('changed');
  }

  #request(session, modelId, messages, maxTokens, price) {
    const timeoutMs = Math.max(REQUEST_TIMEOUT_FLOOR_MS, maxTokens * REQUEST_TIMEOUT_PER_TOKEN_MS);
    return new Promise((resolve, reject) => {
      const jobId = randomUUID();
      const timeout = setTimeout(() => {
        this.#pending.delete(jobId);
        reject(new PeerError(`No answer within ${timeoutMs / 1000}s`));
      }, timeoutMs);
      this.#pending.set(jobId, { resolve, reject, timeout, session });
      session.send({ type: 'request', job_id: jobId, model_id: modelId, messages, max_tokens: maxTokens, price });
    });
  }

  #settle(session, message) {
    const job = this.#pending.get(message.job_id);
    if (!job || job.session !== session) return;
    clearTimeout(job.timeout);
    this.#pending.delete(message.job_id);
    if (message.error) job.reject(new (REFUSALS.get(message.error) ?? PeerError)(message.error));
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
  async #serve(session, { job_id, model_id, messages, max_tokens, price }) {
    const peerId = session.remotePeerId;
    const refuse = reason => {
      console.warn('[p2p] request not served:', reason);
      session.send({ type: 'response', job_id, error: reason });
    };
    const local = this.#findOffered(model_id);
    if (!local) return refuse('Model not served here');
    if (this.#serving >= this.#settings.get('max_concurrent')) {
      // The raised price goes out before the refusal, so the peer holds it by the time it asks again.
      this.#noteDemand(local.model, true);
      return refuse(BUSY_REFUSAL);
    }
    // Both sides bill at the price in the request, so it is served only while that is the posted price.
    if (price !== this.price(local.model)) return refuse(PRICE_REFUSAL);
    const maxTokens = Math.min(max_tokens, this.#settings.get('max_tokens'));
    const release = this.#ledger.reserve(peerId, maxTokens * price, this.#settings.get('refuse_threshold'));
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
    await this.#ledger.record(peerId, { served: price * billedTokens(result.text, result.usage.completion_tokens, maxTokens) });
    this.#noteDemand(local.model, false);
    this.#accountsChanged();
  }
}
