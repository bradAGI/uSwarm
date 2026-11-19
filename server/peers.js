import { randomUUID } from 'node:crypto';
import { EventEmitter } from 'node:events';

import { billedRequest, worstCaseTokens } from '../lib/credits.js';
import { newNonce } from '../lib/identity.js';
import { boundedMultiplier, farAboveTypical, postedPrice, steppedMultiplier, typicalPrice, withinPriceLimit } from '../lib/pricing.js';
import { BUSY_REFUSAL, CONTENT_REFUSAL, COUNTERSIGN_REFUSAL, CREDIT_REFUSAL, MAX_FRAGMENT_LENGTH, PRICE_REFUSAL } from '../lib/protocol.js';
import { NO_OBSERVATIONS, afterFailure, afterSuccess, rankProviders, successRate, tokensPerSecond } from '../lib/provider-score.js';
import { receiptId } from '../lib/receipts.js';
import { PUBLIC_CHANNEL } from './discovery.js';
import { modelIdOf, publicName } from './engines.js';
import { licenseKey } from './license-terms.js';
import { maySell, mayShare } from './licenses.js';
import { PaymentError } from './payments.js';
import { ReceiptGossip } from './receipt-gossip.js';
import { joinSwarm } from './swarm.js';
import { WantedList } from './wanted.js';

// A peer may stay silent this long: before its first fragment, which a long prompt delays, and between fragments.
export const REPLY_INACTIVITY_TIMEOUT_MS = 120_000;
// No tokenizer averages this many characters per token, so a reply past it is not what was asked for.
// Every fragment renews the timeout, and without this a peer could keep a reply going forever.
const MAX_REPLY_CHARS_PER_TOKEN = 64;
// Sent as a response's `error` when the asking side canceled.
const CANCELED = 'The request was canceled';

export class PeerError extends Error {}

// The peer could not take the request as it stood; asking again later may succeed.
export class PeerUnavailable extends PeerError {}

// The peer's price moved after the request's price was read from its catalog.
class PeerRepriced extends PeerUnavailable {}

// The peer's content check declined the conversation; another peer's may not.
export class PeerDeclinedContent extends PeerError {}

// The peer refused for lack of credit and sells some: `quote` is the `payment_required` it sent first.
class PeerWantsPayment extends PeerError {
  constructor(message, quote) {
    super(message);
    this.quote = quote;
  }
}

// The party a session's peer is in a receipt.
const partyOf = session => ({ peerId: session.remotePeerId, publicKey: session.publicKey });

// The facts of a model that travel in a catalog entry.
const ADVERTISED_FACTS = ['parameters', 'bits_per_weight', 'file_bytes', 'declared_name'];
// Ollama pulls a model by the name it lists it under, so for a model read through Ollama that name is how others get it.
const OLLAMA_SOURCE = 'ollama';

// What most of the peers serving a model say of it, for a model this node does not hold:
// the middle figure, or the commonest wording. Null when none of them says.
function commonClaim(claims) {
  const made = claims.filter(claim => claim !== null);
  if (!made.length) return null;
  if (typeof made[0] === 'number') return typicalPrice(made);
  const uses = new Map();
  for (const claim of made) uses.set(claim, (uses.get(claim) ?? 0) + 1);
  return [...uses].sort(([a, usesA], [b, usesB]) => usesB - usesA || (a < b ? -1 : 1))[0][0];
}

const REFUSALS = new Map([[BUSY_REFUSAL, PeerUnavailable], [PRICE_REFUSAL, PeerRepriced], [CONTENT_REFUSAL, PeerDeclinedContent]]);

// How long a peer that is no longer admitted keeps its connection, for the news to reach it before the connection closes.
const REMOVAL_NOTICE_MS = 5_000;
// The circle of a peer that is in none of this node's groups. Group ids are hexadecimal, so none is this.
const PUBLIC_CIRCLE = 'public';

// This node's place in the swarm: it answers peers from the local engines and
// asks peers for models the local engines do not serve. Emits `changed`
// whenever what it knows about peers or credits changes.
//
// A node is in the public network unless its owner turns `public_network` off, and in each
// of its private groups (server/groups.js). Each peer is seen in its circle: the groups this
// node shares with it, or the public network for a peer in none of them. A peer is offered
// the models shared publicly, while this node is public, and the models shared with each group
// in its circle, and nothing else. Two peers hear of each other from this node, and receipts
// of one peer's dealings reach another, only when their circles meet, so nothing of a group
// reaches the public network through a member that is in both.
export class PeerNetwork extends EventEmitter {
  #identity;
  #settings;
  #registry;
  #accounting;
  #gossip;
  #replyInactivityMs;
  #remembered;
  #moderator;
  #licenses;
  #cashier;
  #groups;
  #spotChecks;
  #swarm = null;
  // Connections closed because their peer is not admitted, since this node started.
  refused = 0;
  #sessions = new Map(); // link -> what we know of the peer on it: { link, remotePeerId, publicKey, send, nickname, models, groups }
  #pending = new Map(); // job id -> a request of ours a peer is answering, see #request
  #serving = new Set(); // { session, jobId, modelId, controller } per peer request an engine is working on
  #paying = new Map(); // nonce of a payment of ours -> { session, answered, failed } while its provider has yet to answer
  #demand = new Map(); // model id -> the multiple of its default price that demand has pushed a model to
  #observed = new Map(); // peer id -> how its answers to our requests went; kept across reconnects, not restarts
  #loaded;
  #wanted;

  // `moderator` judges a peer's conversation before an engine reads it (server/moderation.js);
  // `licenses` gives the license record of one of this node's models (server/licenses.js); `receipts` is
  // the store `accounting` writes to, read here to pass receipts on; `cashier` sells credit to
  // peers and buys it from them where the owner allows (server/cashier.js). A peer that sends
  // nothing for `replyInactivityMs` while it owes a reply is given up on. `loaded` says which local
  // models an engine holds in memory (server/loaded-models.js). `groups` are the private groups
  // this node is in, and `spotChecks` what it found out about the peers it asks (server/spot-checks.js).
  constructor({ identity, settings, registry, accounting, receipts, remembered, moderator, licenses, cashier, loaded, groups, spotChecks, replyInactivityMs = REPLY_INACTIVITY_TIMEOUT_MS }) {
    super();
    this.#identity = identity;
    this.#settings = settings;
    this.#registry = registry;
    this.#accounting = accounting;
    this.#gossip = new ReceiptGossip({ receipts, learn: receipt => accounting.learn(receipt), shows: (session, receipt) => this.#shows(session, receipt) });
    this.#replyInactivityMs = replyInactivityMs;
    accounting.on('changed', () => this.emit('changed'));
    this.#remembered = remembered;
    this.#moderator = moderator;
    this.#licenses = licenses;
    this.#cashier = cashier;
    this.#loaded = loaded;
    this.#wanted = new WantedList(identity.peerId);
    this.#wanted.on('changed', () => this.emit('changed'));
    this.#groups = groups;
    this.#spotChecks = spotChecks;
    groups.on('changed', () => this.reconsider());
    spotChecks.on('changed', () => this.emit('changed'));
  }

  async start() {
    this.#swarm = await joinSwarm({
      identity: this.#identity,
      nostrRelays: this.#settings.get('nostr_relays'),
      dhtBootstrap: this.#settings.get('dht_bootstrap'),
      irohRelays: this.#settings.get('iroh_relays'),
      remembered: this.#remembered,
      channels: () => [...(this.#settings.get('public_network') ? [PUBLIC_CHANNEL] : []), ...this.#groups.channels()],
      admits: peerId => {
        if (this.#admits(peerId)) return true;
        this.refused++;
        this.emit('changed');
        return false;
      },
      mayIntroduce: (peerId, otherPeerId) => this.#acquainted(peerId, otherPeerId),
      onPeer: link => this.#connected(link),
      onMessage: (link, message) => {
        // A message can still be on its way in when this node has let go of the peer that sent it.
        const session = this.#sessions.get(link);
        return session && this.#handlers[message.type](session, message);
      },
      onPeerGone: link => this.#disconnected(this.#sessions.get(link)),
    });
  }

  async stop() {
    const swarm = this.#swarm;
    this.#swarm = null;
    for (const session of [...this.#sessions.values()]) this.#disconnected(session);
    await swarm.leave();
  }

  // Lets another part of the node take the messages of a kind this class does not handle
  // itself, as `handler(peerId, message)`.
  handle(type, handler) {
    this.#handlers[type] = (session, message) => handler(session.remotePeerId, message);
  }

  // Sends `message` to a connected peer, and says whether that peer was connected.
  sendTo(peerId, message) {
    const session = this.#byPeer().get(peerId);
    session?.send(message);
    return Boolean(session);
  }

  // Tells every peer who we are and what we serve; call after either changes.
  republish() {
    for (const session of this.#sessions.values()) this.#introduce(session);
  }

  // Applies what this node's groups and `public_network` now say: where it announces itself,
  // who each peer is to it, and what each is offered. A member that was removed is served
  // nothing more from this moment, is sent the roster that removed it, and, unless it is
  // still a peer of this node's in the public network, is let go.
  reconsider() {
    this.#swarm?.rediscover();
    const held = this.#groups.groupsOf(this.#identity.peerId);
    for (const session of [...this.#sessions.values()]) {
      const before = session.groups;
      session.groups = this.#groups.groupsOf(session.remotePeerId);
      for (const job of this.#serving) {
        if (job.session === session && !this.#findOffered(job.modelId, session)) job.controller.abort();
      }
      const removedFrom = before.filter(groupId => !session.groups.includes(groupId) && held.includes(groupId));
      for (const groupId of [...session.groups, ...removedFrom]) session.send({ type: 'group_roster', roster: this.#groups.rosterOf(groupId) });
      if (this.#admits(session.remotePeerId)) {
        this.#sendCatalog(session);
        continue;
      }
      // Forgotten at once, so it is neither served nor asked; the connection stays open a little
      // longer, for the roster that removed it to arrive. A member that reads it leaves first.
      this.#disconnected(session);
      setTimeout(() => session.link.close('not admitted'), REMOVAL_NOTICE_MS).unref();
    }
    this.emit('changed');
  }

  // Whether a peer is let in: anyone while this node is in the public network, else only a member of one of its groups.
  #admits(peerId) {
    return this.#settings.get('public_network') || this.#groups.groupsOf(peerId).length > 0;
  }

  #circle(peerId) {
    const groups = this.#groups.groupsOf(peerId);
    return groups.length ? groups : [PUBLIC_CIRCLE];
  }

  // Whether two peers may hear of each other from this node: they are in a group together, or neither is in any of its groups.
  #acquainted(peerId, otherPeerId) {
    const theirs = this.#circle(otherPeerId);
    return this.#circle(peerId).some(circle => theirs.includes(circle));
  }

  // Whether a receipt may be passed to a peer: everyone it names is someone that peer may hear of from this node.
  #shows(session, { provider, consumer }) {
    const self = this.#identity.peerId;
    return [provider, consumer].every(party => party === self || party === session.remotePeerId || this.#acquainted(session.remotePeerId, party));
  }

  peers() {
    return [...this.#byPeer().values()].map(session => ({
      peer_id: session.remotePeerId,
      nickname: session.nickname,
      models: session.models.map(model => model.name),
      found_by: session.link.foundBy,
      groups: this.#groups.groupsOf(session.remotePeerId),
      ...this.#accounting.account(session.remotePeerId),
      success_rate: successRate(this.#observations(session.remotePeerId)),
      tokens_per_second: tokensPerSecond(this.#observations(session.remotePeerId)),
      spot_checks: this.#spotChecks.ofPeer(session.remotePeerId),
    }));
  }

  // Models peers serve, one per exact model, most widely served first: how many peers
  // serve it, the lowest and the typical price among them, and every peer's own offer
  // with that peer's standing here. What is said of the model itself (its names, size,
  // license and fingerprint) is what those peers claim, never something this node checked.
  models() {
    const byId = new Map();
    for (const session of this.#byPeer().values()) {
      for (const model of session.models) {
        if (!byId.has(model.model_id)) byId.set(model.model_id, []);
        byId.get(model.model_id).push({ session, model });
      }
    }
    return [...byId.values()].map(served => {
      const [{ model: { model_id, fingerprint, verified } }] = served;
      const claimed = field => commonClaim(served.map(({ model }) => model[field]));
      const prices = served.map(({ model }) => model.price);
      const typical = typicalPrice(prices);
      return {
        model_id,
        fingerprint,
        verified,
        name: claimed('name'),
        ...Object.fromEntries([...ADVERTISED_FACTS, 'license', 'ollama_tag'].map(field => [field, claimed(field)])),
        peers: served.length,
        price: Math.min(...prices),
        typical_price: typical,
        offers: served.map(({ session, model }) => ({
          peer_id: session.remotePeerId,
          nickname: session.nickname,
          price: model.price,
          loaded: model.loaded,
          far_above_typical: farAboveTypical(model.price, typical),
          standing: this.#accounting.account(session.remotePeerId).standing,
          checks: this.#spotChecks.of(session.remotePeerId, model_id),
        })).sort((a, b) => a.price - b.price),
      };
    }).sort((a, b) => b.peers - a.peers || (a.model_id < b.model_id ? -1 : 1));
  }

  // Models asked for that nobody served, here or by peers' account, from `WantedList.list`.
  wanted() {
    return this.#wanted.list();
  }

  // Notes that this node's owner asked for a model and nobody served it: by its id, and by the
  // name asked for when that is all there was. Peers' catalogs fill in what they know of it.
  wantedHere(modelId, name = null) {
    this.#wanted.asked({ name, ...this.#knownAs(modelId) }, this.#identity.peerId);
  }

  // A model by its id, with what peers' catalogs say of how to find it.
  #knownAs(modelId) {
    const listed = this.models().find(model => model.model_id === modelId);
    return listed ? { model_id: modelId, name: listed.name, fingerprint: listed.fingerprint, ollama_tag: listed.ollama_tag } : { model_id: modelId };
  }

  // Whether the owner offers a local model to anyone, publicly or in a group, and its license does not forbid it. Models start private.
  wouldOffer(model) {
    return mayShare(this.#licenses(model)) && (this.#sharedPublicly(model) || this.#groups.list().some(group => group.shared_models.includes(model.name)));
  }

  // Whether some peers may use a local model: its owner shares it, its license lets them, and it has answered a chat.
  offers(model) {
    return this.wouldOffer(model) && model.can_chat === true;
  }

  // A model shared publicly reaches nobody while this node is out of the public network.
  #sharedPublicly(model) {
    return this.#settings.get('public_network') && this.#settings.get('shared_models').includes(model.name);
  }

  // What this node asks per token for one of its models right now.
  price(model) {
    return postedPrice(model.facts.file_bytes, this.#multiplier(model.model_id));
  }

  // The ranking as this node sees it, from its own dealings and the receipts it holds.
  leaderboard() {
    const selfId = this.#identity.peerId;
    const nicknames = new Map([...this.#sessions.values()].map(session => [session.remotePeerId, session.nickname]));
    nicknames.set(selfId, this.#settings.get('nickname'));
    return this.#accounting.leaderboard().map(row => ({ ...row, nickname: nicknames.get(row.peer_id) ?? '', is_self: row.peer_id === selfId }));
  }

  // Asks the peers that serve the model, best first, until one answers. `onText` gets each
  // piece of the reply as it arrives, and aborting `signal` cancels the request at the peer.
  // Once a peer has sent text the reply is that peer's alone: if it then stops, what arrived
  // is returned as `truncated` instead of being continued with another peer's text. Every
  // request may be followed by a spot check of a provider of the model (server/spot-checks.js).
  async chat(modelId, messages, maxTokens, { onText, signal } = {}) {
    try {
      return await this.#chat(modelId, messages, maxTokens, { onText, signal });
    } finally {
      this.#spotCheck(modelId);
    }
  }

  async #chat(modelId, messages, maxTokens, { onText, signal }) {
    const serving = this.#providersOf(modelId);
    if (!serving.length) throw new PeerError('No peer serves this model right now');
    const affordable = serving.flatMap(session => {
      const offer = this.#affordable(session, modelId);
      const peerId = session.remotePeerId;
      return offer ? [{ session, price: offer.price, warm: offer.loaded, standing: this.#accounting.standingWith(peerId), observations: this.#observations(peerId), failedChecks: this.#spotChecks.failed(peerId, modelId) }] : [];
    });
    if (!affordable.length) throw new PeerError('Every peer that serves this model asks more than your price limit');
    const queue = rankProviders(affordable, performance.now()).map(candidate => candidate.session);
    if (!queue.length) throw new PeerError('Every peer that serves this model within your price limit failed spot checks: its answers are not those of this model');

    const failures = [];
    const repriced = new Set();
    // What peers that refused for lack of credit offered to sell, and the peers a payment was
    // tried with. Credit is bought only once every peer has been asked without it, and once per peer.
    const quotes = new Map();
    const paid = new Set();
    // The queue can grow while it is walked: a peer whose price moved, or that sells credit, is asked once more, after the others.
    for (const session of queue) {
      if (signal?.aborted) throw new PeerError(CANCELED);
      const peerId = session.remotePeerId;
      const offer = this.#affordable(session, modelId);
      if (!offer) {
        failures.push(new PeerError('A peer no longer offers this model within your price limit'));
        continue;
      }
      let reply;
      try {
        if (quotes.has(session) && !paid.has(session)) {
          paid.add(session);
          await this.#buyCredit(session, quotes.get(session));
        }
        reply = await this.#request(session, modelId, messages, maxTokens, offer.price, { onText, signal });
      } catch (e) {
        if (e instanceof PaymentError) {
          failures.push(new PeerError(`No credit was bought from a peer (${e.reason}): ${e.message}`));
          continue;
        }
        // A caller that has left is not waiting for another peer, and its leaving says nothing about this one.
        if (!(e instanceof PeerError) || signal?.aborted) throw e;
        failures.push(e);
        // A peer that sells credit is not held to have failed: it is paid, after the others, and asked again.
        if (e instanceof PeerWantsPayment && this.#cashier.paying && !quotes.has(session)) {
          quotes.set(session, e.quote);
          queue.push(session);
          continue;
        }
        if (e instanceof PeerWantsPayment && paid.has(session)) {
          console.warn(`[p2p] ${peerId} was paid and refused again for lack of credit; it is not paid again until this node restarts`);
          this.#cashier.notServedBy(peerId);
        }
        // A peer that declined the content did what it is there to do, and the next one may judge otherwise.
        if (e instanceof PeerDeclinedContent) continue;
        // A stale price is this node's outdated view, so it does not count against the peer.
        if (!(e instanceof PeerRepriced)) {
          this.#observe(peerId, seen => afterFailure(seen, performance.now()));
        } else if (!repriced.has(session)) {
          repriced.add(session);
          queue.push(session);
        }
        continue;
      }
      const credits = await this.#book(session, modelId, messages, maxTokens, offer.price, reply, signal);
      return { text: reply.text, usage: reply.usage, truncated: Boolean(reply.failure), peer: peerId, nickname: session.nickname, price: offer.price, credits };
    }
    if (failures.every(e => e instanceof PeerDeclinedContent)) {
      throw new PeerDeclinedContent('Every peer that serves this model declined the request after checking its content');
    }
    // Peers that were only busy or repricing free up by themselves, so the caller is told when nothing else stood in the way.
    const Failure = failures.every(e => e instanceof PeerUnavailable) ? PeerUnavailable : PeerError;
    throw new Failure(`No peer answered: ${failures.map(e => e.message).join('; ')}`);
  }

  // The sessions of the peers that offer a model, one per peer.
  #providersOf(modelId) {
    return [...this.#byPeer().values()].filter(session => session.models.some(model => model.model_id === modelId));
  }

  // Books a reply a peer gave this node at `price`, and notes how the peer did. Resolves to what it cost.
  async #book(session, modelId, messages, maxTokens, price, reply, signal) {
    const { text, usage, failure, jobId, nonce } = reply;
    const peerId = session.remotePeerId;
    const billed = billedRequest(messages, text, maxTokens, failure ? { error: failure.message } : { usage });
    const credits = billed.total * price;
    if (!failure) {
      // Speed is measured in the tokens the reply is billed for, not in the count the peer reports,
      // and from the first fragment on: the wait before it grows with the prompt this node sent,
      // so it would make a peer look slow for the questions it was asked.
      this.#observe(peerId, seen => afterSuccess(seen, billed.reply, reply.generationMs));
    } else if (!signal?.aborted) {
      // A reply that stopped midway is a failure however much of it arrived.
      this.#observe(peerId, seen => afterFailure(seen, performance.now()));
      console.warn('[p2p] reply cut short:', failure.message);
    }
    // A reply that cost nothing leaves no trace: nothing is booked and no receipt is expected.
    if (credits > 0) await this.#accounting.used({ peer: partyOf(session), jobId, modelId, price, nonce }, billed);
    return credits;
  }

  // Lets the spot checks probe a provider of a model now and then, against this node's own copy when it holds one.
  #spotCheck(modelId) {
    const providers = this.#providersOf(modelId).map(session => ({ peerId: session.remotePeerId, ask: (messages, maxTokens) => this.#probe(session, modelId, messages, maxTokens) }));
    const own = this.#registry.entries().find(({ model }) => model.model_id === modelId && model.can_chat !== false);
    this.#spotChecks.consider(modelId, providers, own && (async (messages, maxTokens) => (await own.engine.chat(own.model.name, messages, maxTokens)).text));
  }

  // Asks one provider a probe as it would ask any request, and bills it the same way. Resolves to
  // { text, credits }, or to null when the provider did not answer it whole. A probe that fails
  // is not held against the provider: the requests it serves for the owner are what count.
  async #probe(session, modelId, messages, maxTokens) {
    const offer = this.#affordable(session, modelId);
    if (!offer || !this.#sessions.has(session.link)) return null;
    let reply;
    try {
      reply = await this.#request(session, modelId, messages, maxTokens, offer.price, {});
    } catch (e) {
      if (!(e instanceof PeerError)) throw e;
      return null;
    }
    const credits = await this.#book(session, modelId, messages, maxTokens, offer.price, reply);
    return reply.failure ? null : { text: reply.text, credits };
  }

  // The peer's current offer for a model, unless it asks more than this node's owner will pay.
  // The size of this node's own copy, when it holds one, is believed over the size the peer claims.
  #affordable(session, modelId) {
    const offer = session.models.find(model => model.model_id === modelId);
    if (!offer) return null;
    const others = [...this.#byPeer().values()]
      .filter(other => other.remotePeerId !== session.remotePeerId)
      .flatMap(other => other.models.filter(model => model.model_id === modelId).map(model => model.price));
    const own = this.#registry.models().find(model => model.model_id === modelId);
    const within = withinPriceLimit(offer.price, {
      others,
      fileBytes: own ? own.facts.file_bytes : offer.file_bytes,
      multiple: this.#settings.get('max_price'),
      ceiling: this.#settings.get('max_price_credits'),
    });
    return within ? offer : null;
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

  // What this node offers to the peer of a session, each with the engine behind it, one per
  // exact model: the models shared publicly, while this node is public, and those shared with
  // each group the two have in common. The groups are read from the rosters this node holds now,
  // not from the session: a roster changes in memory before it is saved and the sessions are
  // brought up to date, and a member removed in that moment must already be refused.
  #offered(session) {
    const inGroups = new Set(this.#groups.groupsOf(session.remotePeerId).flatMap(groupId => this.#groups.sharedWith(groupId)));
    const byId = new Map();
    for (const entry of this.#registry.entries()) {
      const { model } = entry;
      const toThisPeer = this.#sharedPublicly(model) || inGroups.has(model.name);
      if (toThisPeer && mayShare(this.#licenses(model)) && model.can_chat === true && !byId.has(model.model_id)) byId.set(model.model_id, entry);
    }
    return [...byId.values()];
  }

  #sendCatalog(session) {
    session.send({
      type: 'catalog',
      models: this.#offered(session).map(({ model }) => ({
        model_id: model.model_id,
        name: publicName(model.name),
        price: this.price(model),
        fingerprint: model.fingerprint,
        ...Object.fromEntries(ADVERTISED_FACTS.map(field => [field, model.facts[field]])),
        license: licenseKey(model.facts.license),
        loaded: this.#loaded.of(model),
        ollama_tag: model.facts.source === OLLAMA_SOURCE ? model.name : null,
      })),
    });
  }

  // Answers from the catalog, so a peer is never served a model it was not offered.
  #findOffered(modelId, session) {
    return this.#offered(session).find(({ model }) => model.model_id === modelId || model.former_id === modelId) ?? null;
  }

  #introduce(session) {
    session.send({ type: 'announce', nickname: this.#settings.get('nickname') });
    this.#sendCatalog(session);
  }

  // Asks one peer. Rejects when it failed before sending any text; otherwise resolves to
  // { text, usage, failure, generationMs, jobId, nonce }, where a reply that stopped midway has
  // a `failure` and no `usage`. The job id and the nonce are what its receipt will be known by.
  #request(session, modelId, messages, maxTokens, price, { onText, signal }) {
    return new Promise((resolve, reject) => {
      const jobId = randomUUID();
      const nonce = newNonce();
      const cancel = () => session.send({ type: 'cancel', job_id: jobId });
      this.#pending.set(jobId, {
        session, resolve, reject, cancel, onText, signal, nonce,
        text: '', firstTextAt: null, timeout: null, maxLength: maxTokens * MAX_REPLY_CHARS_PER_TOKEN,
        // The credit the peer offers to sell, if it says so before it refuses.
        quote: null,
      });
      this.#awaitMore(jobId);
      // The job stays open after a cancel: the peer's closing message is what tells this node
      // that it has every fragment the peer sent, so both book the same text.
      signal?.addEventListener('abort', cancel, { once: true });
      session.send({ type: 'request', job_id: jobId, model_id: modelId, messages, max_tokens: maxTokens, price, nonce });
    });
  }

  // Starts the wait for the peer's next message over again.
  #awaitMore(jobId) {
    const job = this.#pending.get(jobId);
    clearTimeout(job.timeout);
    job.timeout = setTimeout(() => this.#abandon(jobId, `Nothing arrived for ${this.#replyInactivityMs / 1000}s`), this.#replyInactivityMs);
  }

  // Gives up on a peer that is still connected, and tells it so that it stops generating.
  #abandon(jobId, reason) {
    this.#pending.get(jobId).cancel();
    this.#finish(jobId, null, new PeerError(reason));
  }

  // Ends a request of ours: with the peer's `usage` when the reply is whole, else with the `failure`.
  #finish(jobId, usage, failure) {
    const job = this.#pending.get(jobId);
    this.#pending.delete(jobId);
    clearTimeout(job.timeout);
    job.signal?.removeEventListener('abort', job.cancel);
    if (failure && !job.text) return job.reject(failure);
    const now = performance.now();
    job.resolve({ text: job.text, usage, failure, generationMs: now - (job.firstTextAt ?? now), jobId, nonce: job.nonce });
  }

  #receive(session, { job_id, text }) {
    const job = this.#pending.get(job_id);
    if (job?.session !== session) return;
    job.firstTextAt ??= performance.now();
    job.text += text;
    if (!job.signal?.aborted) job.onText?.(text);
    if (job.text.length > job.maxLength) this.#abandon(job_id, 'The reply ran longer than the tokens asked for can hold');
    else this.#awaitMore(job_id);
  }

  #settle(session, { job_id, usage = null, error }) {
    const job = this.#pending.get(job_id);
    if (job?.session !== session) return;
    const failure = error === undefined ? null
      : error === CREDIT_REFUSAL && job.quote ? new PeerWantsPayment(error, job.quote)
        : new (REFUSALS.get(error) ?? PeerError)(error);
    this.#finish(job_id, usage, failure);
  }

  // Pays a peer for the credit it offered and resolves once the payment has settled and this
  // node believes it. Throws PaymentError when no payment was made, or none this node can confirm.
  async #buyCredit(session, quote) {
    const payload = await this.#cashier.pay(partyOf(session), quote);
    const { nonce } = payload.payload.authorization;
    const settlement = await new Promise((answered, failed) => {
      const timeout = setTimeout(() => failed(new PaymentError('no_answer', 'The peer did not say what became of the payment')), this.#replyInactivityMs);
      this.#paying.set(nonce, { session, answered, failed, timeout });
      session.send({ type: 'payment', payload });
    }).finally(() => {
      clearTimeout(this.#paying.get(nonce).timeout);
      this.#paying.delete(nonce);
    });
    await this.#cashier.resolve(session.remotePeerId, nonce, settlement);
    this.emit('changed');
  }

  // A provider's word on a payment of ours: the answer a payment in hand is waiting for, or
  // the answer to what this node asked on connecting about one whose first answer was lost.
  async #paymentAnswered(session, nonce, settlement) {
    const waiting = this.#paying.get(nonce);
    if (waiting?.session === session) return waiting.answered(settlement);
    try {
      await this.#cashier.resolve(session.remotePeerId, nonce, settlement);
    } catch (e) {
      if (!(e instanceof PaymentError)) throw e;
      console.warn(`[p2p] a payment to ${session.remotePeerId} stays unconfirmed: ${e.reason}`);
    }
    this.emit('changed');
  }

  // Settles a peer's payment for credit, and tells it how that went.
  async #sellCredit(session, payload) {
    const settlement = await this.#cashier.settle(session.remotePeerId, payload);
    session.send({ type: 'payment_response', nonce: payload.payload.authorization.nonce, settlement });
  }

  // Tells a peer about to be refused for lack of credit what credit it can buy, if any is sold:
  // enough for a request of `credits` a few times over (`Accounting.topUp`).
  async #offerCredit(session, jobId, credits) {
    if (!this.#cashier.accepting) return;
    const offer = await this.#cashier.quote(this.#accounting.topUp(session.remotePeerId, credits));
    if (offer) session.send({ type: 'payment_required', job_id: jobId, ...offer });
  }

  #connected(link) {
    const session = {
      link, remotePeerId: link.remotePeerId, publicKey: link.remotePublicKey, send: message => link.send(message), nickname: '', models: [],
      groups: this.#groups.groupsOf(link.remotePeerId),
    };
    this.#sessions.set(link, session);
    // A member may have missed a change of the roster while it was away.
    for (const groupId of session.groups) session.send({ type: 'group_roster', roster: this.#groups.rosterOf(groupId) });
    this.#introduce(session);
    this.#gossip.connected(session);
    this.#wanted.connected(session);
    // A payment whose answer was lost, to a crash or a dropped connection, is asked about again.
    for (const query of this.#cashier.unsettled(session.remotePeerId)) session.send({ type: 'payment_query', ...query });
    this.emit('changed');
  }

  // A closed connection can never answer, so its jobs end now instead of waiting out the timeout,
  // and nobody is left to read what an engine is generating for it.
  #disconnected(session) {
    if (!session || !this.#sessions.delete(session.link)) return;
    this.#gossip.disconnected(session);
    this.#wanted.disconnected(session);
    for (const [jobId, job] of this.#pending) {
      if (job.session === session) this.#finish(jobId, null, new PeerError('Peer disconnected'));
    }
    for (const job of this.#serving) if (job.session === session) job.controller.abort();
    for (const payment of this.#paying.values()) {
      if (payment.session === session) payment.failed(new PaymentError('no_answer', 'The peer disconnected before it said what became of the payment'));
    }
    if (!this.#byPeer().has(session.remotePeerId)) this.emit('gone', session.remotePeerId);
    this.emit('changed');
  }

  // What to do with each kind of message a peer sends.
  #handlers = {
    announce: (session, { nickname }) => {
      session.nickname = nickname;
      this.emit('changed');
    },
    catalog: (session, { models }) => {
      // A model's id follows from the fingerprint the peer gives for it, or from its name when
      // it gives none, so no entry can pass for another model than the one it describes.
      session.models = models.filter(model => model.model_id === modelIdOf(model.fingerprint, model.name));
      this.emit('changed');
    },
    request: (session, request) => this.#serve(session, request),
    fragment: (session, fragment) => this.#receive(session, fragment),
    response: (session, response) => this.#settle(session, response),
    cancel: (session, { job_id }) => {
      for (const job of this.#serving) if (job.session === session && job.jobId === job_id) job.controller.abort();
    },
    wanted: (session, { models }) => this.#wanted.claimed(session.remotePeerId, models),
    receipt_offer: (session, { job_id, offer }) => this.#countersign(session, job_id, offer),
    receipt_signed: async (session, { job_id, receipt }) => {
      if (await this.#accounting.countersigned(session.remotePeerId, job_id, receipt)) this.#gossip.advertise([await receiptId(receipt)], session);
    },
    receipt_summary: (session, { ids }) => this.#gossip.summarized(session, ids),
    receipt_request: (session, { ids }) => this.#gossip.requested(session, ids),
    receipt_batch: (session, { receipts }) => this.#gossip.delivered(session, receipts),
    payment_required: (session, { job_id, required, binding }) => {
      const job = this.#pending.get(job_id);
      if (job?.session === session) job.quote = { required, binding };
    },
    payment: (session, { payload }) => this.#sellCredit(session, payload),
    payment_response: (session, { nonce, settlement }) => this.#paymentAnswered(session, nonce, settlement),
    payment_query: async (session, { payer, nonce }) => {
      session.send({ type: 'payment_response', nonce, settlement: await this.#cashier.lookup(session.remotePeerId, payer, nonce) });
    },
    // A newer roster changes the groups (`changed`), which passes it on to the other members connected here.
    group_roster: (session, { roster }) => {
      if (session.groups.includes(roster.group_id)) return this.#groups.adopt(roster);
    },
  };

  // Whether peers are served right now. The node's sharing rules take this over.
  admits = () => true;

  // Signs a provider's receipt for a reply it gave this node, if it says what this node booked.
  async #countersign(session, jobId, offer) {
    const peerId = session.remotePeerId;
    const answer = await this.#accounting.offered(peerId, jobId, offer);
    if (!answer) return;
    if (answer.refused) {
      // What this node booked stands. A provider that claims something else is one to ask less often.
      console.warn(`[p2p] receipt from ${peerId} not signed: its ${answer.refused} is not what this node worked out`);
      this.#observe(peerId, seen => afterFailure(seen, performance.now()));
      return;
    }
    session.send({ type: 'receipt_signed', job_id: jobId, receipt: answer.receipt });
    this.#gossip.advertise([await receiptId(answer.receipt)], session);
  }

  // Answers a peer from a local engine, within what this node allows.
  async #serve(session, { job_id, model_id, messages, max_tokens, price, nonce }) {
    const peerId = session.remotePeerId;
    const refuse = reason => {
      console.warn('[p2p] request not served:', reason);
      session.send({ type: 'response', job_id, error: reason });
    };
    if (this.#accounting.withholdsReceipts(peerId)) return refuse(COUNTERSIGN_REFUSAL);
    const local = this.#findOffered(model_id, session);
    if (!local) {
      this.#wanted.asked(this.#knownAs(model_id), peerId);
      return refuse('Model not served here');
    }
    // Refused as busy, so the asker moves on to another peer; demand is not counted against a node that is not serving.
    if (!this.admits()) return refuse(BUSY_REFUSAL);
    if (this.#serving.size >= this.#settings.get('max_concurrent')) {
      // The raised price goes out before the refusal, so the peer holds it by the time it asks again.
      this.#noteDemand(local.model, true);
      return refuse(BUSY_REFUSAL);
    }
    // Both sides bill at the price in the request, so it is served only while that is the posted price.
    if (price !== this.price(local.model)) return refuse(PRICE_REFUSAL);
    const maxTokens = Math.min(max_tokens, this.#settings.get('max_tokens'));
    // Credit bought with money pays only for a model whose license allows paid serving. Any other is served for credit alone.
    const forSale = maySell(this.#licenses(local.model));
    // The prompt's cost is known before anything is generated, so it is set aside with the reply's worst case.
    const worstCase = worstCaseTokens(messages, maxTokens) * price;
    const release = this.#accounting.reserve(peerId, worstCase, forSale);
    if (!release) {
      // The offer goes out before the refusal, so the peer holds it by the time it is refused.
      if (forSale) await this.#offerCredit(session, job_id, worstCase);
      return refuse(CREDIT_REFUSAL);
    }

    const job = { session, jobId: job_id, modelId: local.model.model_id, controller: new AbortController() };
    this.#serving.add(job);
    let sent = '';
    let usage;
    let failure = null;
    let declined = false;
    try {
      // The slot and the credit are held while the conversation is judged, so a safety model is
      // asked no more often than the engines are. No engine sees a conversation that is declined.
      declined = !(await this.#moderator.check(messages)).allowed;
      if (!declined) {
        ({ usage } = await local.engine.chat(local.model.name, messages, maxTokens, {
          signal: job.controller.signal,
          // Forwarded at once and never batched: text this node holds back is text the peer
          // would not have if the connection dropped, though this node generated it.
          onText: text => {
            for (let at = 0; at < text.length; at += MAX_FRAGMENT_LENGTH) {
              session.send({ type: 'fragment', job_id, text: text.slice(at, at + MAX_FRAGMENT_LENGTH) });
            }
            sent += text;
          },
        }));
      }
    } catch (e) {
      failure = job.controller.signal.aborted ? CANCELED : e.message;
    } finally {
      this.#serving.delete(job);
      release();
    }
    if (declined) {
      // The moderator has counted the refusal by category for the owner; nothing of the conversation is logged or kept.
      this.emit('changed');
      return refuse(CONTENT_REFUSAL);
    }
    // Billed against the request's own `max_tokens`, the one number both sides hold. When this
    // node's limit is lower, a reply that stopped early can cost a little more than was set
    // aside for it, because its text is billed at its bound and not at the engine's count.
    const billed = billedRequest(messages, sent, max_tokens, failure ? { error: failure } : { usage });
    if (failure) console.warn('[p2p] reply not finished:', failure);
    // A peer that has gone cannot be told how its reply ended; it books the text it received.
    if (this.#sessions.has(session.link)) session.send(failure ? { type: 'response', job_id, error: failure } : { type: 'response', job_id, usage });
    if (!billed.total) {
      // A whole reply that came to nothing was still served; one that failed first was not. Neither has a receipt.
      if (!failure) this.#noteDemand(local.model, false);
      return;
    }
    // The receipt names the model as the request did, the one id both sides hold.
    const offer = await this.#accounting.served({ peer: partyOf(session), jobId: job_id, modelId: model_id, price, nonce }, billed, forSale);
    // Sent after the closing message, so the peer has everything it bills from before it is asked to sign.
    if (offer && this.#sessions.has(session.link)) session.send({ type: 'receipt_offer', job_id, offer });
    this.#noteDemand(local.model, false);
  }
}
