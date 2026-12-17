// PeerNetwork, this node's place in the swarm: it connects the asking and serving sides, offers,
// receipts and groups over the links `swarm.ts` makes.
import { EventEmitter } from 'node:events';

import { receiptId } from '../../shared/economy/receipts.ts';
import { afterFailure } from '../../shared/economy/provider-score.ts';
import type { MessageType, PeerMessage } from '../../shared/protocol/protocol.ts';
import { PUBLIC_CHANNEL } from './discovery.ts';
import { modelIdOf } from '../engines/engine-registry.ts';
import { ReceiptGossip } from '../economy/receipt-gossip.ts';
import { networkModels, recordOf } from './network-catalog.ts';
import { ModelOffers } from './model-offers.ts';
import { PeerAsker } from './peer-asker.ts';
import { PeerRequests } from './peer-requests.ts';
import { PeerServer } from './peer-server.ts';
import { SwarmSeeds } from './swarm-seeds.ts';
import { joinSwarm } from './swarm.ts';
import { WantedList } from './wanted-list.ts';

import { PeerAddressError } from './peer-errors.ts';

export {
  PeerAddressError, PeerDeclinedContentError, PeerError, PeerExcludedError, PeerIncapableError, PeerShortOfCreditError, PeerUnavailableError,
} from './peer-errors.ts';
import type { PeerSession } from './peer-session.ts';
import { log } from '../core/logger.ts';

// A peer may stay silent this long: before its first fragment, which a long prompt delays, and between fragments.
const REPLY_INACTIVITY_TIMEOUT_MS = 120_000;

// How long a peer that is no longer admitted keeps its connection, for the news to reach it before the connection closes.
const REMOVAL_NOTICE_MS = 5_000;
// The circle of a peer that is in none of this node's groups. Group ids are hexadecimal, so none is this.
const PUBLIC_CIRCLE = 'public';
const TRANSFER_TICK_MS = 1000;
// How long `addPeer` waits for a dialed address to answer and authenticate. iroh gives up a dial
// to an unreachable node after thirty seconds; the owner is told sooner, and the dial goes on.
const ADD_PEER_WAIT_MS = 15_000;
const ADD_PEER_POLL_MS = 100;
// Longer than any ticket a node writes (an endpoint id, a relay URL and a few direct addresses).
const MAX_ADDRESS_LENGTH = 4096;

// This node's place in the swarm: it answers peers from the local engines and
// asks peers for models the local engines do not serve. Emits `changed`
// whenever what it knows about peers or credits changes.
//
// A node is in the public network unless its owner turns `public_network` off, and in each
// of its private groups (src/server/network/groups.ts). Each peer is seen in its circle: the groups this
// node shares with it, or the public network for a peer in none of them. A peer is offered
// the models shared publicly, while this node is public, and the models shared with each group
// in its circle, and nothing else. Two peers hear of each other from this node, and receipts
// of one peer's dealings reach another, only when their circles meet, so nothing of a group
// reaches the public network through a member that is in both.
//
// It holds the connections (one session per link) and routes each message to the part that
// handles it: `ModelOffers` (what this node offers and at what price), `PeerServer` (answering
// peers), `PeerAsker` with `PeerRequests` (asking peers), `SwarmSeeds` (models seeded across
// the swarm) and `ReceiptGossip`. Each is handed the
// part of this class's state it needs as constructor arguments.
export class PeerNetwork extends EventEmitter {
  #identity;
  #settings;
  #accounting;
  #gossip;
  #remembered;
  #groups;
  #spotChecks;
  #transfers;
  #swarm = null;
  // Connections closed because their peer is not admitted, since this node started.
  refused = 0;
  // Optional Public Swarm GPU Pool capability advertised in catalog messages.
  gpuPoolAdvertisement: (peerId: string) => any = () => null;
  // Returns true for local loopback bridges forwarding to a remote peer (e.g. GPU Pool co-op),
  // which must never be offered to other peers as local models.
  isRemoteBridge: (url: string) => boolean = () => false;
  #sessions = new Map(); // link -> what we know of the peer on it: { link, remotePeerId, publicKey, send, nickname, models, groups, creditToSpend }
  // Peers no longer admitted whose connection is kept open a moment for the roster that removed them.
  #lettingGo = new Map<string, { link: { close(reason: string): void }; timer: ReturnType<typeof setTimeout> }>();
  #transferTimer = null;
  #memory; // how peers answered our requests for each model, and how far demand moved each model's price; kept across restarts
  #wanted;
  #streamHandlers = new Map(); // 4-byte hex magic -> (peerId, stream, link) => Promise<void>
  #offers;
  #seeds;
  #requests;
  #asker;
  #server;

  // `moderator` judges a peer's conversation before an engine reads it (src/server/safety/moderation.ts);
  // `licenses` gives the license record of one of this node's models (src/server/models/licenses.ts); `receipts` is
  // the store `accounting` writes to, read here to pass receipts on. A peer that sends
  // nothing for `replyInactivityMs` while it owes a reply is given up on. `loaded` says which local
  // models an engine holds in memory (src/server/engines/loaded-models.ts). `groups` are the private groups
  // this node is in, `spotChecks` what it found out about the peers it asks (src/server/economy/spot-checks.ts),
  // and `memory` the rest of what it learned on the network (src/server/network/network-memory.ts).
  constructor({ identity, settings, registry, accounting, receipts, remembered, moderator, licenses, loaded, groups, spotChecks, memory, transfers = null, library = null, facts = null, replyInactivityMs = REPLY_INACTIVITY_TIMEOUT_MS }) {
    super();
    this.#identity = identity;
    this.#settings = settings;
    this.#accounting = accounting;
    this.#gossip = new ReceiptGossip({ receipts, learn: receipt => accounting.learn(receipt), shows: (session, receipt) => this.#shows(session, receipt) });
    accounting.on('changed', () => this.emit('changed'));
    this.#remembered = remembered;
    this.#wanted = new WantedList(identity.peerId, {
      mayShare: (askerId, targetPeerId) => (askerId === identity.peerId
        ? (this.#settings.get('public_network') || this.sharesGroupWith(targetPeerId))
        : this.#acquainted(askerId, targetPeerId)),
    });
    this.#wanted.on('changed', () => this.emit('changed'));
    this.#groups = groups;
    this.#spotChecks = spotChecks;
    this.#memory = memory;
    this.#transfers = transfers;
    const changed = () => this.emit('changed');
    const isLive = session => this.#sessions.has(session.link);
    const syncTransferTimer = () => this.#syncTransferTimer();
    this.#offers = new ModelOffers({
      settings, registry, licenses, groups, library, facts, memory, loaded,
      isRemoteBridge: url => this.isRemoteBridge(url),
    });
    this.#seeds = new SwarmSeeds({ swarm: () => this.#swarm, changed });
    this.#requests = new PeerRequests({ changed, syncTransferTimer, replyInactivityMs });
    this.#asker = new PeerAsker({
      settings, registry, accounting, spotChecks, memory, requests: this.#requests,
      peers: () => this.#byPeer().values(), isLive,
      sharesGroupWith: peerId => this.sharesGroupWith(peerId),
      changed, replyInactivityMs,
    });
    this.#server = new PeerServer({
      settings, accounting, moderator, offers: this.#offers, wanted: this.#wanted,
      knownAs: modelId => this.#knownAs(modelId),
      admits: () => this.admits(),
      sharesGroupWith: peerId => this.sharesGroupWith(peerId),
      isLive,
      tellCredit: session => this.#tellCredit(session),
      noteDemand: (model, busy) => this.#noteDemand(model, busy),
      changed, syncTransferTimer, replyInactivityMs,
      served: event => { this.emit('request.served', event); },
    });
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
      prioritizes: peerId => this.#settings.get('own_machines').includes(peerId)
        || this.sharesGroupWith(peerId)
        || this.#accounting.hasVerifiedContribution(peerId),
      mayIntroduce: (peerId, otherPeerId) => this.#acquainted(peerId, otherPeerId),
      refuses: peerId => this.blocks(peerId),
      seedModels: () => this.#offers.publicSeedSummary(),
      onSeedListing: listing => this.#seeds.record(listing),
      onPeer: link => this.#connected(link),
      onMessage: (link, message) => {
        // A message can still be on its way in when this node has let go of the peer that sent it.
        const session = this.#sessions.get(link);
        const handler = this.#handlers[message.type] as ((session, message: PeerMessage) => unknown) | undefined;
        return session && handler?.(session, message);
      },
      onStream: (link, stream) => this.#serveStream(link, stream),
      onPathChanged: link => {
        if (this.#sessions.has(link)) this.emit('changed');
      },
      onPeerGone: link => this.#disconnected(this.#sessions.get(link)),
    });
  }

  // Whether the node has joined the swarm and not yet left it. A node with every way of finding
  // peers turned off has joined too: it stays alone by choice.
  get started() {
    return this.#swarm !== null;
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
    const active = this.#server.size > 0 || this.#requests.size > 0;
    if (active && !this.#transferTimer) {
      this.#transferTimer = setInterval(() => this.emit('changed'), TRANSFER_TICK_MS);
      this.#transferTimer.unref();
    } else if (!active && this.#transferTimer) {
      clearInterval(this.#transferTimer);
      this.#transferTimer = null;
    }
  }

  get peerId() {
    return this.#identity.peerId;
  }

  isConnected(peerId) {
    return this.#byPeer().has(peerId);
  }

  // Lets another part of the node take the messages of a kind this class does not handle
  // itself, as `handler(peerId, message)`.
  handle<T extends MessageType>(type: T, handler: (peerId: string, message: PeerMessage<T>) => unknown) {
    (this.#handlers as Record<string, unknown>)[type] = (session, message: PeerMessage<T>) => handler(session.remotePeerId, message);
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
  sendTo(peerId: string, message: PeerMessage): boolean {
    const session = this.#byPeer().get(peerId);
    session?.send(message);
    return Boolean(session);
  }

  // Tells every peer who we are and what we serve; call after either changes.
  republish() {
    if (!this.#settings.get('share_model_files') || !this.admits()) this.#transfers?.abortAll?.();
    for (const session of this.#sessions.values()) this.#introduce(session);
    this.#swarm?.announceSeeds();
  }

  // Applies what this node's groups and `public_network` now say: where it announces itself,
  // who each peer is to it, and what each is offered. A member that was removed is served
  // nothing more from this moment, is sent the roster that removed it, and, unless it is
  // still a peer of this node's in the public network, is let go.
  reconsider() {
    // A peer let go a moment ago and admitted again (unblocked, or back in a group) is not left to
    // its pending close: its old connection closes now, so that the rediscovery below dials it anew.
    for (const [peerId, { link, timer }] of [...this.#lettingGo]) {
      if (!this.#admits(peerId)) continue;
      clearTimeout(timer);
      this.#lettingGo.delete(peerId);
      link.close('admitted again');
    }
    this.#swarm?.rediscover();
    const held = this.#groups.groupsOf(this.#identity.peerId);
    for (const session of [...this.#sessions.values()]) {
      const before = session.groups;
      session.groups = this.#groups.groupsOf(session.remotePeerId);
      this.#server.abortWhere(job => job.session === session && !this.#offers.findOffered(job.modelId, session));
      const removedFrom = before.filter(groupId => !session.groups.includes(groupId) && held.includes(groupId));
      for (const groupId of [...session.groups, ...removedFrom]) session.send({ type: 'group_roster', roster: this.#groups.rosterOf(groupId) });
      if (this.#admits(session.remotePeerId)) {
        this.#sendCatalog(session);
        continue;
      }
      // Forgotten at once, so it is neither served nor asked; the connection stays open a little
      // longer, for the roster that removed it to arrive. A member that reads it leaves first.
      this.#disconnected(session);
      const peerId = session.remotePeerId;
      const timer = setTimeout(() => {
        this.#lettingGo.delete(peerId);
        session.link.close('not admitted');
      }, REMOVAL_NOTICE_MS);
      timer.unref();
      this.#lettingGo.set(peerId, { link: session.link, timer });
    }
    this.emit('changed');
  }

  // Whether a peer is let in: never one the owner blocked; else anyone while this node is in the
  // public network, else only a member of one of its groups.
  #admits(peerId) {
    if (this.blocks(peerId)) return false;
    return this.#settings.get('public_network') || this.#groups.groupsOf(peerId).length > 0;
  }

  // Whether the owner blocked a peer (`blocked_peers`): it is not admitted, dialed, introduced or told of.
  blocks(peerId) {
    return this.#settings.get('blocked_peers').includes(peerId);
  }

  #circle(peerId) {
    const groups = this.#groups.groupsOf(peerId);
    return groups.length ? groups : [PUBLIC_CIRCLE];
  }

  // Whether two peers may hear of each other from this node: neither is blocked, and they are in a
  // group together, or neither is in any of its groups.
  #acquainted(peerId, otherPeerId) {
    if (this.blocks(peerId) || this.blocks(otherPeerId)) return false;
    const theirs = this.#circle(otherPeerId);
    return this.#circle(peerId).some(circle => theirs.includes(circle));
  }

  // Whether a receipt may be passed to a peer: everyone it names is someone that peer may hear of from this node.
  #shows(session, { provider, consumer }) {
    const self = this.#identity.peerId;
    return [provider, consumer].every(party => party === self || party === session.remotePeerId || this.#acquainted(session.remotePeerId, party));
  }

  // This node's own iroh address, for the owner to hand to a peer that adds it by address; null until joined.
  address(): string | null {
    return this.#swarm?.address() ?? null;
  }

  // Dials a peer at an address the owner gave, as an iroh endpoint ticket, and waits a while for
  // it to authenticate. Resolves to `{ connected, peer_id }`: once it authenticated and was
  // admitted, it is a peer like any other and remembered like one; else `connected` is false
  // and the dial may still finish later. Throws PeerAddressError for something that is no
  // address this node can dial, or before the node has joined the swarm.
  async addPeer(address: unknown, waitMs = ADD_PEER_WAIT_MS): Promise<{ connected: boolean; peer_id: string | null }> {
    if (!this.#swarm) throw new PeerAddressError('The node has not joined the swarm', { status: 409 });
    if (typeof address !== 'string' || !address.trim() || address.length > MAX_ADDRESS_LENGTH) throw new PeerAddressError('address must be a peer\'s address, as its page shows it');
    const endpointId = this.#swarm.reach(address.trim());
    if (!endpointId) throw new PeerAddressError('That is not an address this node can dial: paste the whole address a peer\'s page shows (not its peer ID), and not your own');
    const found = () => [...this.#sessions.values()].find(session => session.link.endpointId === endpointId) ?? null;
    for (const deadline = Date.now() + waitMs; Date.now() < deadline && this.#swarm; await new Promise(resolve => setTimeout(resolve, ADD_PEER_POLL_MS))) {
      const session = found();
      if (session) return { connected: true, peer_id: session.remotePeerId };
    }
    const session = found();
    return { connected: Boolean(session), peer_id: session?.remotePeerId ?? null };
  }

  // Peers this node met before and is not connected to now: those it remembers where to find
  // (with when it last met them, and the nickname they last announced), and those on its
  // leaderboard, of which no time is kept. Most recently met first; the leaderboard's after.
  seenPeers() {
    const connected = this.#byPeer();
    const selfId = this.#identity.peerId;
    const rows = new Map();
    for (const peer of this.#remembered.seen?.() ?? []) {
      if (connected.has(peer.peer_id) || peer.peer_id === selfId) continue;
      rows.set(peer.peer_id, { peer_id: peer.peer_id, nickname: peer.nickname, last_seen: peer.seen, remembered: true, on_leaderboard: false });
    }
    for (const row of this.#accounting.leaderboard()) {
      if (connected.has(row.peer_id) || row.peer_id === selfId) continue;
      const known = rows.get(row.peer_id);
      if (known) known.on_leaderboard = true;
      else rows.set(row.peer_id, { peer_id: row.peer_id, nickname: '', last_seen: null, remembered: false, on_leaderboard: true });
    }
    return [...rows.values()];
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
      ...recordOf({ recent: this.#memory.answersOf(session.remotePeerId).flatMap(seen => seen.recent) }),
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
    return [...this.#server.transfers(rateOf), ...this.#requests.transfers(rateOf)];
  }

  // Models peers serve, one per exact model, most widely served first (`networkModels` in src/server/network/network-catalog.ts).
  models() {
    return networkModels(this.#byPeer().values(), { accounting: this.#accounting, memory: this.#memory, spotChecks: this.#spotChecks });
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
    return this.#offers.wouldOffer(model);
  }

  // Whether peers may use a local model: its owner shares it, its license lets them, and it has
  // shown it can do something a peer could ask of it.
  offers(model) {
    return this.#offers.offers(model);
  }

  // What peers are offered a local model for: what it showed it can do, but images only when
  // the owner takes them from peers, since the content check cannot see them.
  capabilitiesOffered(model) {
    return this.#offers.capabilitiesOffered(model);
  }

  // Whether strangers on the public network are offered a local model, as `offers` says for anyone.
  offersPublicly(model) {
    return this.#offers.offersPublicly(model);
  }

  // What this node asks for one of its models right now, as `{ input, output }` in credits per million tokens.
  price(model) {
    return this.#offers.price(model);
  }

  // Whether a disk-only model in `models_dir` is seeded publicly (license allows, or owner override).
  seedsPublicly(model) {
    return this.#offers.seedsPublicly(model);
  }

  // Whether a disk-only model in `models_dir` is seeded to at least one peer (publicly or via groups).
  seeds(model) {
    return this.#offers.seeds(model);
  }

  // The ranking as this node sees it, from its own dealings and the receipts it holds.
  leaderboard() {
    const selfId = this.#identity.peerId;
    const nicknames = new Map([...this.#sessions.values()].map(session => [session.remotePeerId, session.nickname]));
    nicknames.set(selfId, this.#settings.get('nickname'));
    return this.#accounting.leaderboard().map(row => ({ ...row, nickname: nicknames.get(row.peer_id) ?? '', is_self: row.peer_id === selfId }));
  }

  // Asks the peers that serve any of `modelIds` until one answers (`PeerAsker.infer` in src/server/network/peer-asker.ts).
  infer(modelIds, request, options) {
    return this.#asker.infer(modelIds, request, options);
  }

  // Moves a model's price with demand, and tells every peer the new price when it moved.
  #noteDemand(model, busy) {
    if (!this.#offers.stepDemand(model, busy)) return;
    for (const session of this.#sessions.values()) this.#sendCatalog(session);
    this.emit('changed');
  }

  // One entry per peer, however many connections it has open to us.
  #byPeer() {
    return new Map([...this.#sessions.values()].map(session => [session.remotePeerId, session]));
  }

  // Models discovered across the public µSwarm swarm via Nostr seed announcements (including unconnected peers).
  swarmModels() {
    return this.#seeds.models();
  }

  // Dials any known Nostr seeders for `modelId` and triggers an on-demand Mainline DHT lookup.
  dialSeedersFor(modelId) {
    return this.#seeds.dialSeedersFor(modelId);
  }

  // Searches the Mainline DHT for `query` (exact model_id or repo/name) and dials any matching Nostr swarm seeders.
  findModel(query) {
    return this.#seeds.findModel(query);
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
        log.error('[p2p] binary stream handler failed:', e);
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
      const local = this.#offers.findOffered(modelId, session)?.model ?? this.#offers.seededModels(session).find(m => m.model_id === modelId) ?? null;
      if (!local || this.#offers.isUnseeded(local)) return null;
      return this.#offers.transferSourceOf(local);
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

  #sendCatalog(session: PeerSession) {
    const models = this.#offers.catalogModels(session);
    const gpuPool = this.gpuPoolAdvertisement?.(session.remotePeerId) ?? null;
    session.send({
      type: 'catalog',
      models,
      ...(gpuPool ? { gpu_pool: gpuPool } : {}),
    });
  }

  #introduce(session: PeerSession) {
    const nickname = this.#settings.get('privacy_relay_only') ? '' : this.#settings.get('nickname');
    session.send({ type: 'announce', nickname });
    this.#sendCatalog(session);
    this.#tellCredit(session);
  }

  // Tells a peer what it may spend here now, so that it can say so to its owner and size what it asks.
  #tellCredit(session: PeerSession) {
    session.send({ type: 'credit', credit: this.#accounting.creditLeft(session.remotePeerId) });
  }

  #connected(link) {
    const first = !this.#byPeer().has(link.remotePeerId);
    const session: PeerSession = {
      link, remotePeerId: link.remotePeerId, publicKey: link.remotePublicKey, send: (message: PeerMessage) => link.send(message), nickname: '', models: [], creditToSpend: null,
      groups: this.#groups.groupsOf(link.remotePeerId),
    };
    this.#sessions.set(link, session);
    // A member may have missed a change of the roster while it was away.
    for (const groupId of session.groups) session.send({ type: 'group_roster', roster: this.#groups.rosterOf(groupId) });
    this.#introduce(session);
    this.#gossip.connected(session);
    this.#wanted.connected(session);
    // Any receipt offer that could not be delivered before a previous disconnect is re-offered now.
    for (const { jobId, offer } of this.#accounting.pendingOffersFor(session.remotePeerId)) {
      session.send({ type: 'receipt_offer', job_id: jobId, offer });
    }
    if (first) this.emit('peer.connected', { peer_id: session.remotePeerId });
    this.emit('changed');
  }

  // A closed connection can never answer, so its jobs end now instead of waiting out the timeout,
  // and nobody is left to read what an engine is generating for it.
  #disconnected(session) {
    if (!session || !this.#sessions.delete(session.link)) return;
    this.#gossip.disconnected(session);
    this.#wanted.disconnected(session);
    this.#requests.disconnected(session);
    this.#server.abortWhere(job => job.session === session);
    if (!this.#byPeer().has(session.remotePeerId)) {
      this.emit('gone', session.remotePeerId);
      this.emit('peer.disconnected', { peer_id: session.remotePeerId });
    }
    this.emit('changed');
  }

  // What to do with each kind of message a peer sends: those this class takes itself, and those
  // another part of the node registered with `handle`. Each handler gets the message as typed.
  #handlers: { [T in MessageType]?: (session: PeerSession, message: PeerMessage<T>) => unknown } = {
    announce: (session, { nickname }) => {
      if (session.nickname === nickname) return;
      session.nickname = nickname;
      this.#remembered.noteNickname?.(session.remotePeerId, nickname).catch(e => log.error('[p2p] could not save the remembered peers:', e));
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
    request: (session, request) => this.#server.serve(session, request),
    fragment: (session, fragment) => this.#requests.received(session, fragment),
    response: (session, response) => this.#requests.settled(session, response),
    credit: (session, { credit }) => {
      if (session.creditToSpend === credit) return;
      session.creditToSpend = credit;
      this.emit('changed');
    },
    cancel: (session, { job_id }) => {
      this.#server.abortWhere(job => job.session === session && job.jobId === job_id);
    },
    wanted: (session, { models }) => this.#wanted.claimed(session.remotePeerId, models),
    receipt_offer: (session, { job_id, offer }) => this.#countersign(session, job_id, offer),
    receipt_signed: async (session, { job_id, receipt }) => {
      if (await this.#accounting.countersigned(session.remotePeerId, job_id, receipt)) this.#gossip.advertise([await receiptId(receipt)], session);
    },
    receipt_summary: (session, { ids }) => this.#gossip.summarized(session, ids),
    receipt_request: (session, { ids }) => this.#gossip.requested(session, ids),
    receipt_batch: (session, { receipts }) => this.#gossip.delivered(session, receipts),
    // A newer roster changes the groups (`changed`), which passes it on to the other members connected here.
    // Any connected peer may deliver a newer owner-signed roster for a group this node belongs to (e.g. a newly invited member).
    group_roster: (session, { roster }) => {
      if (this.#groups.rosterOf(roster.group_id)) return this.#groups.adopt(roster);
    },
  };

  // Whether peers are served right now. The node's sharing rules take this over.
  admits = () => true;

  // Signs a provider's receipt for a reply it gave this node, if it says what this node booked.
  async #countersign(session: PeerSession, jobId, offer) {
    const peerId = session.remotePeerId;
    const answer = await this.#accounting.offered(peerId, jobId, offer);
    if (!answer) return;
    if (answer.refused) {
      // What this node booked stands. A provider that claims something else is one to ask less often for that model.
      log.warn(`[p2p] receipt from ${peerId} not signed: its ${answer.refused} is not what this node worked out`);
      this.#asker.observe(peerId, answer.modelId, seen => afterFailure(seen, performance.now()));
      return;
    }
    session.send({ type: 'receipt_signed', job_id: jobId, receipt: answer.receipt });
    this.#gossip.advertise([await receiptId(answer.receipt)], session);
  }
}
