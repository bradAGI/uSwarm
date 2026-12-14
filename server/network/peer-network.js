import { randomUUID } from 'node:crypto';
import { EventEmitter } from 'node:events';

import { billedRequest, longestReplyWithin, worstCaseTokens } from '../../lib/economy/credits.js';
import { newNonce } from '../../lib/protocol/identity.js';
import { meetsPrecision } from '../../lib/models/listings.js';
import {
  basePrice, boundedMultiplier, cheaperFirst, cost, farAboveTypical, median, postedPrice, samePrice, steppedMultiplier, suggestedPrice, typicalPrice, withinPriceLimit,
} from '../../lib/economy/pricing.js';
import {
  BUSY_REFUSAL, CAPABILITIES, CAPABILITY_REFUSAL, CONTENT_REFUSAL, COUNTERSIGN_REFUSAL, CREDIT_REFUSAL, DEFAULT_ROUTE, IMAGES_REFUSAL, PRICE_REFUSAL, Reply,
  UNMETERED_REFUSAL, capabilitiesNeeded, deltaFits, wireDeltas,
} from '../../lib/protocol/protocol.js';
import { afterFailure, afterSuccess, firstTokenMs, replySpeed, routeProviders, successRate, tokensPerSecond } from '../../lib/economy/provider-score.js';
import { SERVICES } from '../../lib/models/model-status.js';
import { receiptId } from '../../lib/economy/receipts.js';
import { PUBLIC_CHANNEL } from './discovery.js';
import { modelIdOf, publicName } from '../engines/engine-registry.js';
import { licenseKey, termsOf } from '../models/license-terms.js';
import { maySell, mayShare, maySharePublicly } from '../models/licenses.js';
import { PaymentError } from '../payments/payments.js';
import { ReceiptGossip } from '../economy/receipt-gossip.js';
import { joinSwarm } from './swarm.js';
import { WantedList } from './wanted-list.js';

// A peer may stay silent this long: before its first fragment, which a long prompt delays, and between fragments.
export const REPLY_INACTIVITY_TIMEOUT_MS = 120_000;
// No tokenizer averages this many characters per token, so a reply past it is not what was asked for.
// Every fragment renews the timeout, and without this a peer could keep a reply going forever.
const MAX_REPLY_CHARS_PER_TOKEN = 64;
// Sent as a response's `error` when the asking side canceled.
const CANCELED = 'The request was canceled';

export class PeerError extends Error {}

// The peer could not take the request as it stood; asking again later may succeed.
export class PeerUnavailableError extends PeerError {}

// The peer's price moved after the request's price was read from its catalog.
class PeerRepricedError extends PeerUnavailableError {}

// The peer's content check declined the conversation; another peer's may not.
export class PeerDeclinedContentError extends PeerError {}

// The request's own routing (its peers, price limit or least bits per weight) leaves no peer to ask.
export class PeerExcludedError extends PeerError {}

// The peer cannot do what the request needs with this model (tools, images, embeddings...), or will not take it from peers.
export class PeerIncapableError extends PeerError {}

// The peer refused for lack of credit. Where every peer did, `retryMaxTokens` is the longest
// reply the credit they told this node of would hold, or null when it holds none.
export class PeerShortOfCreditError extends PeerError {
  constructor(message, retryMaxTokens = null) {
    super(message);
    this.retryMaxTokens = retryMaxTokens;
  }
}

// The peer refused for lack of credit and sells some: `quote` is the `payment_required` it sent first.
class PeerWantsPaymentError extends PeerShortOfCreditError {
  constructor(message, quote) {
    super(message);
    this.quote = quote;
  }
}

// The party a session's peer is in a receipt.
const partyOf = session => ({ peerId: session.remotePeerId, publicKey: session.publicKey });

// A spot check compares the first words two copies write (lib/spot-check.js), which holds only
// at temperature 0, and only for an answer: a thinking model's first words would be reasoning.
const probeRequest = (messages, maxTokens) => ({ kind: 'chat', messages, max_tokens: maxTokens, temperature: 0, thinking: false });

// The facts of a model that travel in a catalog entry.
const ADVERTISED_FACTS = ['parameters', 'bits_per_weight', 'quantization', 'format', 'converted_from', 'source_stated', 'repository', 'file_bytes', 'active_bytes', 'context_length', 'declared_name'];
// Ollama pulls a model by the name it lists it under, so for a model read through Ollama that name is how others get it.
const OLLAMA_SOURCE = 'ollama';

// What a license id a catalog names allows: its name, sharing and paid serving, all unknown for an id nobody has read.
function licenseTermsOf(key) {
  const { license, sharing, paid_serving } = termsOf({ id: key });
  return { license, sharing, paid_serving };
}

// What most of the peers serving a model say of it, for a model this node does not hold:
// the middle figure, or the commonest wording, a claim of several parts counted by all of them.
// Null when none of them says.
function commonClaim(claims) {
  const made = claims.filter(claim => claim !== null);
  if (!made.length) return null;
  if (typeof made[0] === 'number') return median(made);
  const uses = new Map();
  for (const claim of made) {
    const key = typeof claim === 'object' ? JSON.stringify(claim) : claim;
    uses.set(key, { claim, count: (uses.get(key)?.count ?? 0) + 1 });
  }
  return [...uses].sort(([a, usesA], [b, usesB]) => usesB.count - usesA.count || (a < b ? -1 : 1))[0][1].claim;
}

const REFUSALS = new Map([
  [BUSY_REFUSAL, PeerUnavailableError], [PRICE_REFUSAL, PeerRepricedError], [CONTENT_REFUSAL, PeerDeclinedContentError],
  [CAPABILITY_REFUSAL, PeerIncapableError], [IMAGES_REFUSAL, PeerIncapableError], [CREDIT_REFUSAL, PeerShortOfCreditError],
]);
// Whether an offer is one a request's route allows: within its price limit, part by part, and of
// a copy as precise as it asks for (lib/listings.js), by what the offer claims of its weights.
const withinRoute = (offer, route) =>
  ['input', 'output'].every(part => !route.max_price?.[part] || offer.price[part] <= route.max_price[part]) && meetsPrecision(offer, route);
const able = (offer, needed) => needed.every(capability => offer.capabilities.includes(capability));

// How long a peer that is no longer admitted keeps its connection, for the news to reach it before the connection closes.
const REMOVAL_NOTICE_MS = 5_000;
// The circle of a peer that is in none of this node's groups. Group ids are hexadecimal, so none is this.
const PUBLIC_CIRCLE = 'public';
// Per-peer payment/query rate limit so one peer cannot flood facilitator/RPC calls.
const PAYMENT_RATE_WINDOW_MS = 60_000;
const MAX_PAYMENTS_PER_WINDOW = 20;
const MAX_TRACKED_PAYMENT_PEERS = 512;
const HEX_MODEL_ID = /^[0-9a-f]{64}$/;
const GENERIC_ENGINE_FAILURE = 'The inference server could not complete the request';
const MAX_FRAGMENTS_SLACK = 64;
const TRANSFER_TICK_MS = 1000;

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
  #transfers;
  #library;
  #facts;
  #swarm = null;
  // Swarm-wide seed listings received from Nostr relays, keyed by publisher pubkey.
  #swarmSeeds = new Map(); // pubkey -> { addr, models, expires_at }
  // Connections closed because their peer is not admitted, since this node started.
  refused = 0;
  // Optional Public Swarm GPU Pool capability advertised in catalog messages.
  gpuPoolAdvertisement = () => null;
  #sessions = new Map(); // link -> what we know of the peer on it: { link, remotePeerId, publicKey, send, nickname, models, groups, creditToSpend }
  #pending = new Map(); // job id -> a request of ours a peer is answering, see #request
  #serving = new Set(); // { session, jobId, modelId, controller } per peer request an engine is working on
  #paying = new Map(); // nonce of a payment of ours -> { session, answered, failed } while its provider has yet to answer
  #buying = new Map(); // peerId -> in-flight #buyCredit promise so concurrent requests don't double-pay
  #paymentHits = new Map(); // peerId -> timestamps of recent inbound payment/payment_query messages
  #transferTimer = null;
  #memory; // how peers answered our requests for each model, and how far demand moved each model's price; kept across restarts
  #loaded;
  #wanted;
  #streamHandlers = new Map(); // 4-byte hex magic -> (peerId, stream, link) => Promise<void>

  // `moderator` judges a peer's conversation before an engine reads it (server/moderation.js);
  // `licenses` gives the license record of one of this node's models (server/licenses.js); `receipts` is
  // the store `accounting` writes to, read here to pass receipts on; `cashier` sells credit to
  // peers and buys it from them where the owner allows (server/cashier.js). A peer that sends
  // nothing for `replyInactivityMs` while it owes a reply is given up on. `loaded` says which local
  // models an engine holds in memory (server/loaded-models.js). `groups` are the private groups
  // this node is in, `spotChecks` what it found out about the peers it asks (server/spot-checks.js),
  // and `memory` the rest of what it learned on the network (server/network-memory.js).
  constructor({ identity, settings, registry, accounting, receipts, remembered, moderator, licenses, cashier, loaded, groups, spotChecks, memory, transfers = null, library = null, facts = null, replyInactivityMs = REPLY_INACTIVITY_TIMEOUT_MS }) {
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
    this.#memory = memory;
    this.#transfers = transfers;
    this.#library = library;
    this.#facts = facts;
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
      relayOnly: this.#settings.get('privacy_relay_only'),
      channels: () => [...(this.#settings.get('public_network') ? [PUBLIC_CHANNEL] : []), ...this.#groups.channels()],
      admits: peerId => {
        if (this.#admits(peerId)) return true;
        this.refused++;
        this.emit('changed');
        return false;
      },
      mayIntroduce: (peerId, otherPeerId) => this.#acquainted(peerId, otherPeerId),
      seedModels: () => this.#publicSeedSummary(),
      onSeedListing: listing => this.#recordSeedListing(listing),
      onPeer: link => this.#connected(link),
      onMessage: (link, message) => {
        // A message can still be on its way in when this node has let go of the peer that sent it.
        const session = this.#sessions.get(link);
        return session && this.#handlers[message.type](session, message);
      },
      onStream: (link, stream) => this.#serveStream(link, stream),
      onPathChanged: link => {
        if (this.#sessions.has(link)) this.emit('changed');
      },
      onPeerGone: link => this.#disconnected(this.#sessions.get(link)),
    });
  }

  async stop() {
    clearInterval(this.#transferTimer);
    this.#transferTimer = null;
    this.#wanted.close();
    const swarm = this.#swarm;
    this.#swarm = null;
    for (const session of [...this.#sessions.values()]) this.#disconnected(session);
    await swarm?.leave();
  }

  #syncTransferTimer() {
    const active = this.#serving.size > 0 || this.#pending.size > 0;
    if (active && !this.#transferTimer) {
      this.#transferTimer = setInterval(() => this.emit('changed'), TRANSFER_TICK_MS);
      this.#transferTimer.unref();
    } else if (!active && this.#transferTimer) {
      clearInterval(this.#transferTimer);
      this.#transferTimer = null;
    }
  }

  #allowPaymentMessage(peerId) {
    const now = performance.now();
    const recent = (this.#paymentHits.get(peerId) ?? []).filter(at => now - at < PAYMENT_RATE_WINDOW_MS);
    if (recent.length >= MAX_PAYMENTS_PER_WINDOW) {
      this.#paymentHits.set(peerId, recent);
      return false;
    }
    recent.push(now);
    this.#paymentHits.delete(peerId);
    this.#paymentHits.set(peerId, recent);
    if (this.#paymentHits.size > MAX_TRACKED_PAYMENT_PEERS) {
      this.#paymentHits.delete(this.#paymentHits.keys().next().value);
    }
    return true;
  }

  get peerId() {
    return this.#identity.peerId;
  }

  isConnected(peerId) {
    return this.#byPeer().has(peerId);
  }

  // Lets another part of the node take the messages of a kind this class does not handle
  // itself, as `handler(peerId, message)`.
  handle(type, handler) {
    this.#handlers[type] = (session, message) => handler(session.remotePeerId, message);
  }

  // Registers a handler for inbound secondary QUIC streams starting with a 4-byte binary `magic`.
  handleStream(magic, handler) {
    const buf = Buffer.isBuffer(magic) ? magic : Buffer.from(magic);
    if (buf.length !== 4) throw new Error('Stream magic must be exactly 4 bytes');
    this.#streamHandlers.set(buf.toString('hex'), handler);
  }

  // Opens a secondary bidirectional QUIC stream on the authenticated link to `peerId`.
  openStreamTo(peerId) {
    const session = this.#byPeer().get(peerId);
    if (!session) return Promise.reject(new Error(`Peer ${peerId.slice(0, 8)} is not connected`));
    return session.link.openStream();
  }

  // How `peerId` is reached right now (`{ kind: 'direct' | 'relayed', ... }`), or null.
  connectionOf(peerId) {
    return this.#byPeer().get(peerId)?.link.connection() ?? null;
  }

  // All live direct IP endpoints (`ip:port`) open to `peerId` (for direct TLS tensor lanes).
  directAddressesOf(peerId) {
    return this.#byPeer().get(peerId)?.link.directAddresses?.() ?? [];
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
    this.#swarm?.announceSeeds();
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
      connection: session.link.connection(),
      groups: this.#groups.groupsOf(session.remotePeerId),
      gpu_pool: session.gpuPool ?? null,
      ...this.#accounting.account(session.remotePeerId),
      // Over every model this node asked the peer for, pooled: an overview of the peer, which no
      // ranking reads. What a peer does with one model is on that model's offer in `models()`.
      ...this.#record({ recent: this.#memory.answersOf(session.remotePeerId).flatMap(seen => seen.recent) }),
      spot_checks: this.#spotChecks.ofPeer(session.remotePeerId),
      // What the peer last said this node may spend with it; null until it says.
      credit_to_spend: session.creditToSpend,
    }));
  }

  // Requests in flight right now: inbound peer requests being served and outbound requests to peers.
  activeTransfers() {
    const now = performance.now();
    const rateOf = (chars, since) => {
      if (!chars || since === null) return null;
      const seconds = (now - since) / 1000;
      return seconds > 0.15 ? Math.round((chars / 4) / seconds) : null;
    };
    return [
      ...[...this.#serving].map(job => ({
        id: job.jobId,
        direction: 'serving',
        peer_id: job.session.remotePeerId,
        nickname: job.session.nickname,
        model_id: job.modelId,
        started_at: job.startedAt,
        tokens_per_second: rateOf(job.sent.writtenChars, job.firstTextAt),
      })),
      ...[...this.#pending.entries()].map(([jobId, job]) => ({
        id: jobId,
        direction: 'asking',
        peer_id: job.session.remotePeerId,
        nickname: job.session.nickname,
        model_id: job.modelId,
        started_at: job.sentWallAt,
        tokens_per_second: rateOf(job.reply.writtenChars, job.firstTextAt),
      })),
    ];
  }

  // What observations (lib/provider-score.js) say of how a peer answered: the share it answered,
  // how fast it wrote and how long it took to start, each null before it was asked.
  #record(seen) {
    return { success_rate: successRate(seen), tokens_per_second: tokensPerSecond(seen), first_token_ms: firstTokenMs(seen) };
  }

  // Models peers serve, one per exact model, most widely served first: how many peers
  // serve it, the lowest and the typical price among them (`cheaperFirst` and `typicalPrice`
  // in lib/pricing.js), and every peer's own offer, cheapest first, with that peer's standing
  // here and how it answered this node for that model (`#record`). What is said of the model itself (its names, size, license and fingerprint) is what
  // those peers claim, never something this node checked.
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
        // What the license its peers name allows, read from the terms this node knows by that license's id.
        license_terms: licenseTermsOf(claimed('license')),
        // Answers to requests for it on the receipts this node holds: how much it is used, as far as this node can tell.
        answered: this.#accounting.answered(model_id),
        // What at least one of them says it does with the model.
        capabilities: CAPABILITIES.filter(capability => served.some(({ model }) => model.capabilities.includes(capability))),
        downloadable: served.some(({ model }) => model.downloadable && Boolean(model.fingerprint?.kind)),
        peers: served.length,
        price: [...prices].sort(cheaperFirst)[0],
        typical_price: typical,
        offers: served.map(({ session, model }) => ({
          peer_id: session.remotePeerId,
          nickname: session.nickname,
          price: model.price,
          loaded: model.loaded,
          downloadable: Boolean(model.downloadable && model.fingerprint?.kind),
          far_above_typical: farAboveTypical(model.price, typical),
          standing: this.#accounting.account(session.remotePeerId).standing,
          ...this.#record(this.#memory.observations(session.remotePeerId, model_id)),
          checks: this.#spotChecks.of(session.remotePeerId, model_id),
        })).sort((a, b) => cheaperFirst(a.price, b.price)),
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

  // Whether the owner offers a local model to anyone, publicly or in a group, and its license lets it go there. Models start private.
  wouldOffer(model) {
    return mayShare(this.#licenses(model)) && (this.#sharedPublicly(model) || this.#groups.list().some(group => group.shared_models.includes(model.name)));
  }

  // Whether peers may use a local model: its owner shares it, its license lets them, and it has
  // shown it can do something a peer could ask of it.
  offers(model) {
    return this.wouldOffer(model) && this.#servesSomething(model);
  }

  // What peers are offered a local model for: what it showed it can do, but images only when
  // the owner takes them from peers, since the content check cannot see them.
  capabilitiesOffered(model) {
    const takesImages = this.#settings.get('peer_images');
    return CAPABILITIES.filter(capability => model.capabilities?.[capability] === true && (capability !== 'images' || takesImages));
  }

  // Whether strangers on the public network are offered a local model, as `offers` says for anyone.
  offersPublicly(model) {
    return this.#sharedPublicly(model) && this.#servesSomething(model);
  }

  // Whether a model showed it can do something a peer could ask of it.
  #servesSomething(model) {
    return this.capabilitiesOffered(model).some(capability => SERVICES.includes(capability));
  }

  // A model shared publicly reaches nobody while this node is out of the public network, and
  // strangers only when its license allows that or its owner overrides it (`maySharePublicly`).
  #sharedPublicly(model) {
    return this.#settings.get('public_network') && this.#settings.get('shared_models').includes(model.name)
      && maySharePublicly(this.#licenses(model), this.#settings.get('public_override').includes(model.name));
  }

  // What this node asks for one of its models right now, as `{ input, output }` in credits per million tokens.
  price(model) {
    return postedPrice(basePrice(model.facts.active_bytes, this.#settings.get('model_base_prices')[model.name]), this.#multiplier(model.model_id));
  }

  // The ranking as this node sees it, from its own dealings and the receipts it holds.
  leaderboard() {
    const selfId = this.#identity.peerId;
    const nicknames = new Map([...this.#sessions.values()].map(session => [session.remotePeerId, session.nickname]));
    nicknames.set(selfId, this.#settings.get('nickname'));
    return this.#accounting.leaderboard().map(row => ({ ...row, nickname: nicknames.get(row.peer_id) ?? '', is_self: row.peer_id === selfId }));
  }

  // Asks the peers that serve any of `modelIds` (one exact model, or the copies of one listing),
  // and can do what `request` (lib/protocol.js) needs, until one answers: in the order `route`
  // (lib/protocol.js `routePreferences`) asks for, balanced when it asks for none, and only those
  // it allows. `onDelta` gets each piece of the reply as it arrives, and aborting `signal` cancels
  // the request at the peer. Once a peer has sent part of a reply the reply is that peer's alone:
  // if it then stops, what arrived is returned as `truncated` instead of being continued with
  // another peer's. A chat may be followed by a spot check of a provider of the model that
  // answered, or of the first asked for (server/spot-checks.js), which probes by chatting.
  // `mayPay` false keeps the request from buying credit, whatever the owner allows: only the
  // owner's own requests may spend the wallet.
  async infer(modelIds, request, { route = DEFAULT_ROUTE, mayPay = true, onDelta, signal } = {}) {
    let answered = null;
    try {
      const result = await this.#infer(modelIds, request, route, { mayPay, onDelta, signal });
      answered = result.model_id;
      return result;
    } finally {
      if (request.kind === 'chat') this.#spotCheck(answered ?? modelIds[0]);
    }
  }

  async #infer(modelIds, request, route, { mayPay, onDelta, signal }) {
    const needed = capabilitiesNeeded(request);
    const serving = this.#offersOf(modelIds);
    if (!serving.length) throw new PeerError('No peer serves this model right now');
    const capable = serving.filter(({ offer }) => able(offer, needed));
    if (!capable.length) throw new PeerIncapableError(`No peer that serves this model says it can do what the request needs (${needed.join(', ')})`);
    // A price counts in the ranking by what it could make this request cost.
    const worstCase = worstCaseTokens(request);
    const affordable = capable.flatMap(({ session, modelId }) => {
      const offer = this.#affordable(session, modelId);
      const peerId = session.remotePeerId;
      return offer ? [{
        session, peerId, modelId, offer, cost: cost(worstCase, offer.price), warm: offer.loaded,
        standing: this.#accounting.standingWith(peerId), observations: this.#memory.observations(peerId, modelId), failedChecks: this.#spotChecks.failed(peerId, modelId),
      }] : [];
    });
    if (!affordable.length) throw new PeerError('Every peer that serves this model asks more than your price limit');
    const checked = affordable.filter(candidate => !candidate.failedChecks);
    if (!checked.length) throw new PeerError('Every peer that serves this model within your price limit failed spot checks: its answers are not those of this model');
    const queue = routeProviders(checked.filter(({ offer }) => withinRoute(offer, route)), performance.now(), route);
    if (!queue.length) throw new PeerExcludedError('No peer that serves this model is one the request allows: its peers, price limit, quantizations or least bits per weight rule out every one');

    const failures = [];
    // What each peer that refused for lack of credit asked, and the credit it says this node has there.
    const shortOf = [];
    const repriced = new Set();
    // What peers that refused for lack of credit offered to sell, the candidates to pay before
    // asking again, and the peers a payment was tried with. Credit is bought only once every peer
    // has been asked without it, and once per peer.
    const quotes = new Map();
    const payFirst = new Set();
    const paid = new Set();
    // The queue can grow while it is walked: a peer whose price moved, or that sells credit, is asked once more, after the others.
    for (const candidate of queue) {
      if (signal?.aborted) throw new PeerError(CANCELED);
      const { session, peerId, modelId } = candidate;
      const offer = this.#affordable(session, modelId);
      if (!offer || !withinRoute(offer, route)) {
        failures.push(new PeerError('A peer no longer offers this model within your price limit'));
        continue;
      }
      let reply;
      let boughtAmount = 0n;
      try {
        if (payFirst.has(candidate) && !paid.has(session)) {
          paid.add(session);
          boughtAmount = await this.#buyCredit(session, quotes.get(session));
          if (signal?.aborted) throw new PeerError('Request canceled');
        }
        reply = await this.#request(session, modelId, request, offer.price, { onDelta, signal });
      } catch (e) {
        if (e instanceof PaymentError) {
          if (['settlement_failed', 'not_on_chain', 'no_answer'].includes(e.reason)) {
            this.#cashier.notServedBy(peerId);
          }
          failures.push(new PeerError(`No credit was bought from a peer (${e.reason}): ${e.message}`));
          continue;
        }
        // A caller that has left is not waiting for another peer, and its leaving says nothing about this one.
        if (!(e instanceof PeerError) || signal?.aborted) throw e;
        failures.push(e);
        if (e instanceof PeerShortOfCreditError) shortOf.push({ credit: session.creditToSpend ?? 0, price: offer.price });
        // A peer that sells credit is not held to have failed: it is paid, after the others, and asked again.
        if (e instanceof PeerWantsPaymentError && mayPay && this.#cashier.paying && !quotes.has(session)) {
          quotes.set(session, e.quote);
          payFirst.add(candidate);
          queue.push(candidate);
          continue;
        }
        const expectedAmount = BigInt(quotes.get(session)?.required?.accepts?.[0]?.amount ?? '0');
        const paidEnough = paid.has(session) && boughtAmount >= expectedAmount;
        if (paidEnough && (e instanceof PeerShortOfCreditError || e instanceof PeerDeclinedContentError || e instanceof PeerRepricedError)) {
          console.warn(`[p2p] ${peerId} was paid and did not serve the request; it is not paid again until this node restarts`);
          this.#cashier.notServedBy(peerId);
        }
        // A peer that declined the content did what it is there to do, and the next one may judge
        // otherwise; one that cannot do what was asked had said so before its catalog was read.
        if (e instanceof PeerDeclinedContentError || e instanceof PeerIncapableError) continue;
        // A stale price is this node's outdated view, so it does not count against the peer.
        if (!(e instanceof PeerRepricedError)) {
          this.#observe(peerId, modelId, seen => afterFailure(seen, performance.now()));
        } else if (!repriced.has(candidate)) {
          repriced.add(candidate);
          queue.push(candidate);
        }
        continue;
      }
      const { credits, tokens } = await this.#book(session, modelId, request, offer.price, reply, signal);
      return {
        reply: reply.reply, usage: reply.usage, finish_reason: reply.finishReason, truncated: Boolean(reply.failure),
        model_id: modelId, peer: peerId, nickname: session.nickname, price: offer.price, credits,
        tokens_per_second: replySpeed(tokens, reply.generationMs), first_token_ms: reply.waitMs,
      };
    }
    if (failures.every(e => e instanceof PeerDeclinedContentError)) {
      throw new PeerDeclinedContentError('Every peer that serves this model declined the request after checking its content');
    }
    if (failures.every(e => e instanceof PeerIncapableError)) {
      throw new PeerIncapableError(`No peer that serves this model would do what the request needs (${needed.join(', ')}): ${failures.map(e => e.message).join('; ')}`);
    }
    const reasons = failures.map(e => e.message).join('; ');
    if (failures.every(e => e instanceof PeerShortOfCreditError)) {
      const longest = Math.max(0, ...shortOf.map(({ credit, price }) => longestReplyWithin(request, credit, price) ?? 0));
      throw new PeerShortOfCreditError(`No peer answered: ${reasons}`, longest || null);
    }
    // Peers that were only busy or repricing free up by themselves, so the caller is told when nothing else stood in the way.
    const Failure = failures.every(e => e instanceof PeerUnavailableError) ? PeerUnavailableError : PeerError;
    throw new Failure(`No peer answered: ${reasons}`);
  }

  // The sessions of the peers that offer a model, one per peer.
  #providersOf(modelId) {
    return [...this.#byPeer().values()].filter(session => session.models.some(model => model.model_id === modelId));
  }

  // Every offer of any of `modelIds`, as { session, modelId, offer }: one per peer and model.
  #offersOf(modelIds) {
    return [...this.#byPeer().values()].flatMap(session =>
      session.models.filter(model => modelIds.includes(model.model_id)).map(offer => ({ session, modelId: offer.model_id, offer })));
  }

  // Books a reply a peer gave this node at `price`, and notes how the peer did. Resolves to
  // what it cost, and to the tokens written that it was billed for.
  async #book(session, modelId, request, price, reply, signal) {
    const { usage, failure, jobId, nonce } = reply;
    const peerId = session.remotePeerId;
    const billed = billedRequest(request, reply.reply, failure ? { error: failure.message } : { usage });
    const credits = cost(billed, price);
    if (!failure) {
      // Speed is measured in the tokens the reply is billed for, not in the count the peer reports,
      // and from the first fragment on: the wait before it grows with the prompt this node sent,
      // so it would make a peer look slow for the questions it was asked. Embeddings are all
      // reading, and say nothing of how fast a peer writes.
      this.#observe(peerId, modelId, seen => afterSuccess(seen, billed.reply, billed.reply ? reply.generationMs : 0, reply.waitMs));
    } else if (!signal?.aborted) {
      // A reply that stopped midway is a failure however much of it arrived.
      this.#observe(peerId, modelId, seen => afterFailure(seen, performance.now()));
      console.warn('[p2p] reply cut short:', failure.message);
    }
    // A reply that cost nothing leaves no trace: nothing is booked and no receipt is expected.
    if (credits > 0) await this.#accounting.used({ peer: partyOf(session), jobId, modelId, price, nonce }, billed);
    return { credits, tokens: billed.reply };
  }

  // Lets the spot checks probe a provider of a model now and then, against this node's own copy when it holds one.
  #spotCheck(modelId) {
    const providers = this.#providersOf(modelId).map(session => ({ peerId: session.remotePeerId, ask: (messages, maxTokens) => this.#probe(session, modelId, messages, maxTokens) }));
    const own = this.#registry.entries().find(({ model }) => model.model_id === modelId && model.capabilities?.chat !== false);
    this.#spotChecks.consider(modelId, providers, own && (async (messages, maxTokens) => {
      const reply = new Reply();
      await own.engine.infer(own.model.name, probeRequest(messages, maxTokens), {
        onDelta: delta => reply.add(delta),
        signal: AbortSignal.timeout(this.#replyInactivityMs),
      });
      return reply.text;
    }));
  }

  // Asks one provider a probe as it would ask any request, and bills it the same way. Resolves to
  // { text, credits }, or to null when the provider did not answer it whole. A probe that fails
  // is not held against the provider: the requests it serves for the owner are what count.
  async #probe(session, modelId, messages, maxTokens) {
    const offer = this.#affordable(session, modelId);
    if (!offer || !this.#sessions.has(session.link)) return null;
    let reply;
    try {
      reply = await this.#request(session, modelId, probeRequest(messages, maxTokens), offer.price, {});
    } catch (e) {
      if (!(e instanceof PeerError)) throw e;
      return null;
    }
    const { credits } = await this.#book(session, modelId, probeRequest(messages, maxTokens), offer.price, reply);
    return reply.failure ? null : { text: reply.reply.text, credits };
  }

  // The peer's current offer for a model, unless it asks more than this node's owner will pay.
  // The active size of this node's own copy, when it holds one, is believed over the size the peer claims.
  #affordable(session, modelId) {
    const offer = session.models.find(model => model.model_id === modelId);
    if (!offer) return null;
    const others = [...this.#byPeer().values()]
      .filter(other => other.remotePeerId !== session.remotePeerId)
      .flatMap(other => other.models.filter(model => model.model_id === modelId).map(model => model.price));
    const own = this.#registry.models().find(model => model.model_id === modelId);
    const within = withinPriceLimit(offer.price, {
      others,
      activeBytes: own ? own.facts.active_bytes : offer.active_bytes,
      multiple: this.#settings.get('max_price'),
      ceiling: this.#settings.get('price_cap_per_million'),
    });
    return within ? offer : null;
  }

  #observe(peerId, modelId, update) {
    this.#memory.observe(peerId, modelId, update(this.#memory.observations(peerId, modelId)));
    this.emit('changed');
  }

  #multiplier(modelId) {
    const floor = this.#settings.get('price_floor');
    return boundedMultiplier(this.#memory.multiplier(modelId) ?? floor, floor, this.#settings.get('price_ceiling'));
  }

  // Moves a model's price with demand: `busy` when a request met full slots, otherwise it was served.
  #noteDemand(model, busy) {
    const before = this.price(model);
    this.#memory.priced(model.model_id,
      steppedMultiplier(this.#multiplier(model.model_id), busy, this.#settings.get('price_floor'), this.#settings.get('price_ceiling')));
    if (samePrice(this.price(model), before)) return;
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
      const serves = this.#servesSomething(model);
      if (toThisPeer && mayShare(this.#licenses(model)) && serves && !byId.has(model.model_id)) byId.set(model.model_id, entry);
    }
    return [...byId.values()];
  }

  #isUnseeded(model) {
    const list = this.#settings.get('unseeded_models') ?? [];
    if (!list.length || !model) return false;
    const keys = [model.name, model.facts?.repository, model.facts?.converted_from].filter(Boolean);
    const lower = new Set(list.map(v => String(v).toLowerCase()));
    return keys.some(k => list.includes(k) || lower.has(String(k).toLowerCase()));
  }

  // Whether a disk-only model in `models_dir` is seeded publicly (license allows, or owner override).
  seedsPublicly(model) {
    if (!this.#settings.get('share_model_files') || !this.#settings.get('seed_models_dir')) return false;
    if (this.#isUnseeded(model)) return false;
    if (!this.#settings.get('public_network')) return false;
    const license = this.#licenses(model);
    if (!mayShare(license)) return false;
    return maySharePublicly(license, this.#settings.get('public_override').includes(model.name));
  }

  // Whether a disk-only model in `models_dir` is seeded to at least one peer (publicly or via groups).
  seeds(model) {
    if (!this.#settings.get('share_model_files') || !this.#settings.get('seed_models_dir')) return false;
    if (this.#isUnseeded(model)) return false;
    const license = this.#licenses(model);
    if (!mayShare(license)) return false;
    return this.seedsPublicly(model) || this.#groups.list().some(group => group.shared_models.includes(model.name));
  }

  // Disk-only `models_dir` models offered for P2P download to `session` (not already served by an engine).
  #seededModels(session) {
    if (!this.#library || !this.#settings.get('share_model_files') || !this.#settings.get('seed_models_dir')) return [];
    const servedIds = new Set(this.#offered(session).map(({ model }) => model.model_id));
    const inGroups = new Set(this.#groups.groupsOf(session.remotePeerId).flatMap(groupId => this.#groups.sharedWith(groupId)));
    const out = [];
    for (const model of this.#library.models()) {
      if (servedIds.has(model.model_id) || !model.verified || this.#isUnseeded(model)) continue;
      if (!this.#transferSourceOf(model)) continue;
      const toThisPeer = this.seedsPublicly(model) || inGroups.has(model.name);
      if (toThisPeer && mayShare(this.#licenses(model))) out.push(model);
    }
    return out;
  }

  #transferSourceOf(model) {
    return this.#facts?.transferSourceOf(model?.fingerprint) ?? this.#registry.transferSourceOf(model);
  }

  // Compact list of all publicly downloadable models (engines + `models_dir` library) advertised on Nostr & DHT.
  #publicSeedSummary() {
    if (!this.#settings.get('public_network') || !this.#settings.get('share_model_files')) return [];
    const byId = new Map();
    const add = model => {
      if (!model.verified || byId.has(model.model_id) || !this.#transferSourceOf(model)) return;
      byId.set(model.model_id, {
        model_id: model.model_id,
        name: publicName(model.name),
        fingerprint: model.fingerprint,
        format: model.facts.format,
        file_bytes: model.facts.file_bytes,
        quantization: model.facts.quantization,
        converted_from: model.facts.converted_from,
        repository: model.facts.repository,
        declared_name: model.facts.declared_name,
        license: licenseKey(model.facts.license),
      });
    };
    for (const { model } of this.#registry.entries()) {
      if (this.offersPublicly(model) && !this.#isUnseeded(model)) add(model);
    }
    if (this.#library && this.#settings.get('seed_models_dir')) {
      for (const model of this.#library.models()) {
        if (this.seedsPublicly(model)) add(model);
      }
    }
    return [...byId.values()];
  }

  #recordSeedListing(listing) {
    const now = Date.now();
    for (const [k, v] of this.#swarmSeeds) if (v.expires_at <= now) this.#swarmSeeds.delete(k);
    this.#swarmSeeds.delete(listing.pubkey);
    if (listing.models.length) {
      this.#swarmSeeds.set(listing.pubkey, listing);
      if (this.#swarmSeeds.size > 128) this.#swarmSeeds.delete(this.#swarmSeeds.keys().next().value);
    }
    this.emit('changed');
  }

  // Models discovered across the public Sidecar swarm via Nostr seed announcements (including unconnected peers).
  swarmModels() {
    const now = Date.now();
    const byId = new Map();
    for (const [pubkey, entry] of this.#swarmSeeds) {
      if (entry.expires_at <= now) {
        this.#swarmSeeds.delete(pubkey);
        continue;
      }
      for (const model of entry.models) {
        let agg = byId.get(model.model_id);
        if (!agg) {
          agg = { ...model, verified: true, downloadable: true, seeders: 0, tickets: [], license_terms: licenseTermsOf(model.license) };
          byId.set(model.model_id, agg);
        }
        agg.seeders++;
        if (agg.tickets.length < 8 && !agg.tickets.includes(entry.addr)) agg.tickets.push(entry.addr);
      }
    }
    return [...byId.values()].sort((a, b) => b.seeders - a.seeders || (a.model_id < b.model_id ? -1 : 1));
  }

  // Dials any known Nostr seeders for `modelId` and triggers an on-demand Mainline DHT lookup.
  dialSeedersFor(modelId) {
    let dialed = 0;
    const entry = this.swarmModels().find(m => m.model_id === modelId);
    for (const ticket of entry?.tickets ?? []) {
      if (this.#swarm?.dialAddress(ticket, 'swarm')) dialed++;
    }
    const dhtQueried = Boolean(this.#swarm?.lookupModel(modelId));
    if (entry?.repository) this.#swarm?.lookupModel(entry.repository);
    return { dialed, dht_queried: dhtQueried };
  }

  // Searches the Mainline DHT for `query` (exact model_id or repo/name) and dials any matching Nostr swarm seeders.
  findModel(query) {
    const cleaned = typeof query === 'string' ? query.trim() : '';
    if (!cleaned) return { dialed: 0, dht_queried: false };
    const lower = cleaned.toLowerCase();
    let dialed = 0;
    for (const model of this.swarmModels()) {
      const hay = [model.model_id, model.name, model.repository, model.converted_from, model.declared_name].filter(Boolean).join(' ').toLowerCase();
      if (!hay.includes(lower)) continue;
      for (const ticket of model.tickets) {
        if (this.#swarm?.dialAddress(ticket, 'swarm')) dialed++;
      }
    }
    const dhtQueried = Boolean(this.#swarm?.lookupModel(cleaned));
    return { dialed, dht_queried: dhtQueried };
  }

  // Connected peers currently advertising a downloadable verified copy (single-file, split parts, or MLX/HF snapshot) of `modelId`.
  downloadPeers(modelId) {
    return [...this.#byPeer().values()].filter(session =>
      session.models.some(model => model.model_id === modelId && model.downloadable && Boolean(model.fingerprint?.kind)));
  }

  // Answers an inbound secondary QUIC data stream: either a registered binary protocol stream
  // (identified by its 4-byte magic, such as pipeline tensor streams) or a model file transfer.
  async #serveStream(link, stream) {
    const session = this.#sessions.get(link);
    if (!session) {
      stream.recv.stop(0n).catch(() => {});
      stream.send.reset(0n).catch(() => {});
      return;
    }
    let firstHeader;
    try {
      firstHeader = Buffer.from(await stream.recv.readExact(4));
    } catch {
      stream.recv.stop(0n).catch(() => {});
      stream.send.reset(0n).catch(() => {});
      return;
    }
    const handler = this.#streamHandlers.get(firstHeader.toString('hex'));
    if (handler) {
      try {
        await handler(session.remotePeerId, stream, link);
      } catch (e) {
        console.error('[p2p] binary stream handler failed:', e);
        stream.recv.stop(0n).catch(() => {});
        stream.send.reset(0n).catch(() => {});
      }
      return;
    }
    if (!this.#transfers) {
      stream.recv.stop(0n).catch(() => {});
      stream.send.reset(0n).catch(() => {});
      return;
    }
    await this.#transfers.serveStream(stream, modelId => {
      if (!this.#settings.get('share_model_files') || !this.admits()) return null;
      const local = this.#findOffered(modelId, session)?.model ?? this.#seededModels(session).find(m => m.model_id === modelId) ?? null;
      if (!local || this.#isUnseeded(local)) return null;
      return this.#transferSourceOf(local);
    }, firstHeader);
  }

  // Connected peers currently advertising an opt-in Public Swarm GPU Pool helper.
  publicGpuPoolPeers() {
    return [...this.#byPeer().values()]
      .filter(session => session.gpuPool?.public === true)
      .map(session => ({ peer_id: session.remotePeerId, nickname: session.nickname, gpu_pool: session.gpuPool }))
      .sort((a, b) => Number(a.gpu_pool.busy) - Number(b.gpu_pool.busy));
  }

  isPublicGpuPoolPeer(peerId) {
    const session = this.#byPeer().get(peerId);
    return Boolean(session?.gpuPool?.public === true);
  }

  gpuPoolInfoOf(peerId) {
    return this.#byPeer().get(peerId)?.gpuPool ?? null;
  }

  // Connected members of a specific private group currently lending a GPU (privately or publicly).
  gpuPoolPeersForGroup(groupId) {
    return [...this.#byPeer().values()]
      .filter(session => (session.gpuPool?.public === true || session.gpuPool?.private === true) && this.#groups.groupsOf(session.remotePeerId).includes(groupId))
      .map(session => ({ peer_id: session.remotePeerId, nickname: session.nickname, gpu_pool: session.gpuPool }))
      .sort((a, b) => Number(a.gpu_pool.busy) - Number(b.gpu_pool.busy));
  }

  sharesGroupWith(peerId, groupId = null) {
    const shared = this.#groups.groupsOf(peerId);
    return groupId ? shared.includes(groupId) : shared.length > 0;
  }

  #sendCatalog(session) {
    const sharingFiles = this.#settings.get('share_model_files');
    const engineModels = this.#offered(session).map(({ model }) => ({
      model_id: model.model_id,
      name: publicName(model.name),
      price: this.price(model),
      fingerprint: model.fingerprint,
      ...Object.fromEntries(ADVERTISED_FACTS.map(field => [field, model.facts[field]])),
      license: licenseKey(model.facts.license),
      loaded: this.#loaded.of(model),
      ollama_tag: model.facts.source === OLLAMA_SOURCE ? model.name : null,
      capabilities: this.capabilitiesOffered(model),
      downloadable: Boolean(sharingFiles && !this.#isUnseeded(model) && this.#transferSourceOf(model)),
    }));
    const seededOnly = this.#seededModels(session).map(model => ({
      model_id: model.model_id,
      name: publicName(model.name),
      price: suggestedPrice(model.facts.active_bytes),
      fingerprint: model.fingerprint,
      ...Object.fromEntries(ADVERTISED_FACTS.map(field => [field, model.facts[field]])),
      license: licenseKey(model.facts.license),
      loaded: null,
      ollama_tag: null,
      capabilities: [],
      downloadable: true,
    }));
    const gpuPool = this.gpuPoolAdvertisement?.(session.remotePeerId) ?? null;
    session.send({
      type: 'catalog',
      models: [...engineModels, ...seededOnly],
      ...(gpuPool ? { gpu_pool: gpuPool } : {}),
    });
  }

  // Answers from the catalog, so a peer is never served a model it was not offered.
  #findOffered(modelId, session) {
    return this.#offered(session).find(({ model }) => model.model_id === modelId || model.former_id === modelId) ?? null;
  }

  #introduce(session) {
    const nickname = this.#settings.get('privacy_relay_only') ? '' : this.#settings.get('nickname');
    session.send({ type: 'announce', nickname });
    this.#sendCatalog(session);
    this.#tellCredit(session);
  }

  // Tells a peer what it may spend here now, so that it can say so to its owner and size what it asks.
  #tellCredit(session) {
    session.send({ type: 'credit', credit: this.#accounting.creditLeft(session.remotePeerId) });
  }

  // Asks one peer. Rejects when it failed before sending any of its reply; otherwise resolves
  // to { reply, usage, finishReason, failure, generationMs, waitMs, jobId, nonce }, where `reply` is the
  // Reply as received and a reply that stopped midway has a `failure` and no `usage`. `waitMs`
  // runs from the request to its first fragment, null when none came. The job
  // id and the nonce are what its receipt will be known by.
  #request(session, modelId, request, price, { onDelta, signal }) {
    if (signal?.aborted) return Promise.reject(new PeerError('Request canceled'));
    return new Promise((resolve, reject) => {
      const jobId = randomUUID();
      const nonce = newNonce();
      const cancel = () => session.send({ type: 'cancel', job_id: jobId });
      const maxFragments = request.kind === 'embedding'
        ? request.input.length
        : (request.max_tokens ?? 0) * MAX_REPLY_CHARS_PER_TOKEN + MAX_FRAGMENTS_SLACK;
      this.#pending.set(jobId, {
        session, modelId, resolve, reject, cancel, onDelta, signal, nonce, request,
        reply: new Reply(), fragments: 0, maxFragments,
        sentAt: performance.now(), sentWallAt: Date.now(), firstTextAt: null, timeout: null, maxLength: (request.max_tokens ?? 0) * MAX_REPLY_CHARS_PER_TOKEN,
        // The credit the peer offers to sell, if it says so before it refuses.
        quote: null,
      });
      this.emit('changed');
      this.#syncTransferTimer();
      this.#awaitMore(jobId);
      // The job stays open after a cancel: the peer's closing message is what tells this node
      // that it has every fragment the peer sent, so both book the same text.
      signal?.addEventListener('abort', cancel, { once: true });
      session.send({ type: 'request', job_id: jobId, model_id: modelId, price, nonce, request });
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
  #finish(jobId, usage, failure, finishReason = null) {
    const job = this.#pending.get(jobId);
    this.#pending.delete(jobId);
    clearTimeout(job.timeout);
    job.signal?.removeEventListener('abort', job.cancel);
    this.#syncTransferTimer();
    this.emit('changed');
    if (failure && job.reply.empty) return job.reject(failure);
    const now = performance.now();
    job.resolve({
      reply: job.reply, usage, finishReason, failure, generationMs: now - (job.firstTextAt ?? now),
      waitMs: job.firstTextAt === null ? null : Math.round(job.firstTextAt - job.sentAt), jobId, nonce: job.nonce,
    });
  }

  #receive(session, { type, job_id, ...delta }) {
    const job = this.#pending.get(job_id);
    if (job?.session !== session) return;
    if (!deltaFits(job.request, delta)) return this.#abandon(job_id, 'The peer sent a reply that does not fit the request');
    if (delta.embedding && job.reply.embeddings[delta.embedding.index] !== undefined) {
      return this.#abandon(job_id, 'The peer sent a duplicate embedding');
    }
    if (delta.tool_call) {
      const { index, name, arguments: args } = delta.tool_call;
      if (!name && !args && job.reply.toolCalls[index]?.id) {
        return this.#abandon(job_id, 'The peer sent an empty tool call fragment');
      }
    }
    if (++job.fragments > job.maxFragments) {
      return this.#abandon(job_id, 'The peer sent too many fragments');
    }
    job.firstTextAt ??= performance.now();
    job.reply.add(delta);
    if (!job.signal?.aborted) job.onDelta?.(delta);
    if (job.reply.writtenChars > job.maxLength) this.#abandon(job_id, 'The reply ran longer than the tokens asked for can hold');
    else this.#awaitMore(job_id);
  }

  #settle(session, { job_id, usage = null, finish_reason: finishReason = null, error }) {
    const job = this.#pending.get(job_id);
    if (job?.session !== session) return;
    const failure = error === undefined ? null
      : error === CREDIT_REFUSAL && job.quote ? new PeerWantsPaymentError(error, job.quote)
        : new (REFUSALS.get(error) ?? PeerError)(error);
    this.#finish(job_id, usage, failure, finishReason);
  }

  // Pays a peer for the credit it offered and resolves once the payment has settled and this
  // node believes it. Throws PaymentError when no payment was made, or none this node can confirm.
  #buyCredit(session, quote) {
    const peerId = session.remotePeerId;
    if (!this.#buying.has(peerId)) {
      const buying = this.#executeBuyCredit(session, quote).finally(() => this.#buying.delete(peerId));
      this.#buying.set(peerId, buying);
    }
    return this.#buying.get(peerId);
  }

  async #executeBuyCredit(session, quote) {
    if (!this.#sessions.has(session.link)) throw new PaymentError('no_answer', 'The peer disconnected before payment began');
    const payload = await this.#cashier.pay(partyOf(session), quote);
    if (!this.#sessions.has(session.link)) throw new PaymentError('no_answer', 'The peer disconnected before the payment could be sent');
    const { nonce } = payload.payload.authorization;
    const key = nonce.toLowerCase();
    const settlement = await new Promise((answered, failed) => {
      const timeout = setTimeout(() => failed(new PaymentError('no_answer', 'The peer did not say what became of the payment')), this.#replyInactivityMs);
      this.#paying.set(key, { session, answered, failed, timeout });
      session.send({ type: 'payment', payload });
    }).finally(() => {
      const pending = this.#paying.get(key);
      if (pending) clearTimeout(pending.timeout);
      this.#paying.delete(key);
    });
    await this.#cashier.resolve(session.remotePeerId, nonce, settlement);
    this.emit('changed');
    return BigInt(payload.accepted.amount);
  }

  // A provider's word on a payment of ours: the answer a payment in hand is waiting for, or
  // the answer to what this node asked on connecting about one whose first answer was lost.
  async #paymentAnswered(session, nonce, settlement) {
    const waiting = this.#paying.get(nonce.toLowerCase());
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
      link, remotePeerId: link.remotePeerId, publicKey: link.remotePublicKey, send: message => link.send(message), nickname: '', models: [], creditToSpend: null,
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
    // Any receipt offer that could not be delivered before a previous disconnect is re-offered now.
    for (const { jobId, offer } of this.#accounting.pendingOffersFor(session.remotePeerId)) {
      session.send({ type: 'receipt_offer', job_id: jobId, offer });
    }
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
      if (session.nickname === nickname) return;
      session.nickname = nickname;
      this.emit('changed');
    },
    catalog: (session, { models, gpu_pool = null }) => {
      // A model's id follows from the fingerprint the peer gives for it, or from its name when
      // it gives none, so no entry can pass for another model than the one it describes.
      const filtered = [...new Map(
        models.filter(model => model.model_id === modelIdOf(model.fingerprint, model.name)).map(model => [model.model_id, model]),
      ).values()];
      const nextGpuPool = gpu_pool ?? null;
      const modelsSame = JSON.stringify(session.models) === JSON.stringify(filtered);
      const gpuSame = JSON.stringify(session.gpuPool ?? null) === JSON.stringify(nextGpuPool);
      if (modelsSame && gpuSame) return;
      session.models = filtered;
      session.gpuPool = nextGpuPool;
      this.emit('changed');
    },
    request: (session, request) => this.#serve(session, request),
    fragment: (session, fragment) => this.#receive(session, fragment),
    response: (session, response) => this.#settle(session, response),
    credit: (session, { credit }) => {
      if (session.creditToSpend === credit) return;
      session.creditToSpend = credit;
      this.emit('changed');
    },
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
    payment: (session, { payload }) => {
      if (!this.#allowPaymentMessage(session.remotePeerId)) return;
      return this.#sellCredit(session, payload);
    },
    payment_response: (session, { nonce, settlement }) => this.#paymentAnswered(session, nonce, settlement),
    payment_query: async (session, { payer, nonce }) => {
      if (!this.#allowPaymentMessage(session.remotePeerId)) return;
      session.send({ type: 'payment_response', nonce, settlement: await this.#cashier.lookup(session.remotePeerId, payer, nonce) });
    },
    // A newer roster changes the groups (`changed`), which passes it on to the other members connected here.
    // Any connected peer may deliver a newer owner-signed roster for a group this node belongs to (e.g. a newly invited member).
    group_roster: (session, { roster }) => {
      if (this.#groups.rosterOf(roster.group_id)) return this.#groups.adopt(roster);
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
      // What this node booked stands. A provider that claims something else is one to ask less often for that model.
      console.warn(`[p2p] receipt from ${peerId} not signed: its ${answer.refused} is not what this node worked out`);
      this.#observe(peerId, answer.modelId, seen => afterFailure(seen, performance.now()));
      return;
    }
    session.send({ type: 'receipt_signed', job_id: jobId, receipt: answer.receipt });
    this.#gossip.advertise([await receiptId(answer.receipt)], session);
  }

  // Answers a peer from a local engine, within what this node allows.
  async #serve(session, { job_id, model_id, price, nonce, request }) {
    const peerId = session.remotePeerId;
    const refuse = reason => {
      console.warn('[p2p] request not served:', reason);
      session.send({ type: 'response', job_id, error: reason });
    };
    if (this.#accounting.withholdsReceipts(peerId)) return refuse(COUNTERSIGN_REFUSAL);
    const local = this.#findOffered(model_id, session);
    if (!local) {
      if (HEX_MODEL_ID.test(model_id)) this.#wanted.asked(this.#knownAs(model_id), peerId);
      return refuse('Model not served here');
    }
    // A request this node does not take for the model is no demand for it, and moves no price.
    const offered = this.capabilitiesOffered(local.model);
    const missing = capabilitiesNeeded(request).filter(capability => !offered.includes(capability));
    if (missing.length) return refuse(missing.includes('images') && local.model.capabilities.images ? IMAGES_REFUSAL : CAPABILITY_REFUSAL);
    // Refused as busy, so the asker moves on to another peer; demand is not counted against a node that is not serving.
    if (!this.admits()) return refuse(BUSY_REFUSAL);
    // Both sides bill at the price in the request, so it is served only while that is the posted price.
    if (!samePrice(price, this.price(local.model))) return refuse(PRICE_REFUSAL);
    // The engine is asked for no more than this node allows; embeddings generate nothing to limit.
    const asked = request.max_tokens ? { ...request, max_tokens: Math.min(request.max_tokens, this.#settings.get('max_tokens')) } : request;
    // Credit bought with money pays only for a model whose license allows paid serving. Any other is served for credit alone.
    const forSale = maySell(this.#licenses(local.model));
    // The prompt's cost is known before anything is generated, so it is set aside with the reply's worst case.
    const worstCase = cost(worstCaseTokens(asked), price);
    // Paired machines and Private Group members share freely with zero credit limits;
    // with BitTorrent-style idle seeding on (default), unpaid public seeders also serve
    // any newcomer freely while idle (0 active requests), AND always unchoke peers who are
    // actively sharing models or lending a public GPU so newcomers building ratio never get stuck.
    const trustedCoop = this.#settings.get('own_machines').includes(peerId) || this.sharesGroupWith(peerId);
    const peerIsContributing = (Array.isArray(session.models) && session.models.length > 0) || session.gpuPool?.public === true;
    const idleUnchoke = !(forSale && this.#cashier.accepting)
      && this.#settings.get('idle_seeding')
      && (this.#serving.size === 0 || peerIsContributing);
    if (this.#serving.size >= this.#settings.get('max_concurrent')) {
      // Only creditworthy demand at the posted price moves the price.
      if (trustedCoop || this.#accounting.creditLeft(peerId, forSale) >= worstCase) this.#noteDemand(local.model, true);
      return refuse(BUSY_REFUSAL);
    }
    const release = trustedCoop
      ? () => {}
      : this.#accounting.reserve(peerId, worstCase, forSale) || (idleUnchoke ? () => {} : null);
    if (!release) {
      // The offer and the credit left go out before the refusal, so the peer holds both by the time it is refused.
      if (forSale) {
        try {
          await this.#offerCredit(session, job_id, worstCase);
        } catch (e) {
          console.warn('[p2p] could not quote credit for peer:', e.message);
        }
      }
      this.#tellCredit(session);
      return refuse(CREDIT_REFUSAL);
    }

    const sent = new Reply();
    const job = { session, jobId: job_id, modelId: local.model.model_id, controller: new AbortController(), sent, startedAt: Date.now(), firstTextAt: null };
    this.#serving.add(job);
    this.#syncTransferTimer();
    this.emit('changed');
    let usage;
    let finishReason;
    let failure = null;
    let publicFailure = null;
    let declined = false;
    let engineTimer = null;
    const resetEngineTimer = () => {
      clearTimeout(engineTimer);
      engineTimer = setTimeout(() => job.controller.abort(), this.#replyInactivityMs);
      engineTimer.unref();
    };
    try {
      // The slot and the credit are held while the request is judged, so a safety model is
      // asked no more often than the engines are. No engine sees a request that is declined.
      declined = !(await this.#moderator.check(request, { signal: job.controller.signal })).allowed;
      if (!declined) {
        resetEngineTimer();
        ({ usage, finish_reason: finishReason } = await local.engine.infer(local.model.name, asked, {
          signal: job.controller.signal,
          // Forwarded at once and never batched: what this node holds back is what the peer
          // would not have if the connection dropped, though this node generated it. A piece the
          // wire would not take is never sent, and so is billed by neither side.
          onDelta: delta => {
            resetEngineTimer();
            job.firstTextAt ??= performance.now();
            for (const piece of wireDeltas(delta)) {
              session.send({ type: 'fragment', job_id, ...piece });
              sent.add(piece);
            }
          },
        }));
      }
    } catch (e) {
      failure = job.controller.signal.aborted ? CANCELED : e.message;
      // Only send protocol sentinels verbatim; never leak internal engine URLs or backend stack details to peers.
      publicFailure = failure === CANCELED || failure === UNMETERED_REFUSAL ? failure : GENERIC_ENGINE_FAILURE;
    } finally {
      clearTimeout(engineTimer);
      this.#serving.delete(job);
      this.#syncTransferTimer();
      release();
      this.emit('changed');
    }
    if (declined) {
      // The moderator has counted the refusal by category for the owner; nothing of the conversation is logged or kept.
      return refuse(CONTENT_REFUSAL);
    }
    // Billed against the request's own `max_tokens`, the one number both sides hold. When this
    // node's limit is lower, a reply that stopped early can cost a little more than was set
    // aside for it, because its text is billed at its bound and not at the engine's count.
    const billed = billedRequest(request, sent, failure ? { error: failure } : { usage });
    if (failure) console.warn('[p2p] reply not finished:', failure);
    const hasCost = cost(billed, price) > 0;
    // Book and prepare the receipt offer BEFORE sending `response` so `response` and `receipt_offer`
    // go out back-to-back, and a peer cannot dodge receipt accountability by disconnecting in the gap.
    const offer = hasCost
      ? await this.#accounting.served({ peer: partyOf(session), jobId: job_id, modelId: model_id, price, nonce }, billed, forSale)
      : null;
    // A peer that has gone cannot be told how its reply ended; it books what it received.
    if (this.#sessions.has(session.link)) {
      session.send(failure ? { type: 'response', job_id, error: publicFailure } : { type: 'response', job_id, usage, finish_reason: finishReason });
    }
    if (!hasCost) {
      // A whole reply that came to nothing was still served; one that failed first was not. Neither has a receipt.
      if (!failure) this.#noteDemand(local.model, false);
      return;
    }
    if (offer && this.#sessions.has(session.link)) {
      session.send({ type: 'receipt_offer', job_id, offer });
      this.#tellCredit(session);
    }
    this.#noteDemand(local.model, false);
  }
}
