import { hkdfSync } from 'node:crypto';

import { Endpoint, EndpointAddr, EndpointTicket, presetMinimal, RelayMode } from '@number0/iroh';
import { getPublicKey } from 'nostr-tools/pure';

import { WireSession } from '../lib/peer-wire.js';
import { EXTENSION_NAME, MAX_EXCHANGED_PEERS, MAX_FRAME_BYTES } from '../lib/protocol.js';
import { joinDht } from './dht.js';
import { PUBLIC_CHANNEL, announcer, joinBulletin } from './discovery.js';

// The relays iroh's makers run for everyone. A relay helps two endpoints connect
// directly and carries their (encrypted) traffic for as long as they cannot.
export const DEFAULT_IROH_RELAYS = RelayMode.defaultMode().relayMap().urls();

const KEY_BYTES = 32;
const PORT_BYTES = 2;
// The range no service is registered in, where a port used once is likely to be free the next time.
const FIRST_DYNAMIC_PORT = 49152;
const DYNAMIC_PORTS = 16384;
const LENGTH_BYTES = 4;
// Dials that the addresses one peer passes on can start over the life of its link. Peers pass
// on whom they are connected to, so a peer that needs more than this is making them up.
export const MAX_INTRODUCTIONS_PER_PEER = 64;

// The iroh binding takes and returns bytes as arrays of numbers.
const bytes = data => Array.from(Buffer.from(data));
const ALPN = bytes(EXTENSION_NAME);

// The transport key, the announcement keys and the ports follow from the identity, so a
// node keeps one address and one announcement from one run to the next, and a peer that
// remembers where it was finds it there again.
async function deriver(identity) {
  const { d } = await crypto.subtle.exportKey('jwk', identity.privateKey);
  const derive = (purpose, length) => Buffer.from(hkdfSync('sha256', Buffer.from(d, 'base64url'), new Uint8Array(), purpose, length));
  return {
    key: purpose => new Uint8Array(derive(purpose, KEY_BYTES)),
    port: purpose => FIRST_DYNAMIC_PORT + derive(purpose, PORT_BYTES).readUInt16BE() % DYNAMIC_PORTS,
  };
}

// The public channel keeps the announcement key it always had. Every other channel has a key
// of its own, so nothing a node announces on one can be linked to what it announces on another.
const announcementKeyPurpose = channel => (channel.tag === PUBLIC_CHANNEL.tag ? 'sidecar nostr key' : `sidecar nostr key ${channel.tag}`);

// The binding reports whatever iroh refuses or fails at (a bad address, the network,
// the other end) with this code; anything else is a fault in this file.
function ifIrohFailure(e, handle) {
  if (e.code !== 'GenericFailure') throw e;
  return handle(e);
}

// What carries a connection's traffic: the one path iroh selected among those open, from the
// paths a connection reports. A relay path often stays open beside a direct one as a fallback,
// so only the selected path says whether traffic goes direct. Null while no path is selected.
export function connectionOver(paths) {
  const selected = paths.find(path => path.isSelected);
  if (!selected) return null;
  return selected.isRelay
    ? { kind: 'relayed', relay: selected.remoteAddr, address: null }
    : { kind: 'direct', relay: null, address: selected.remoteAddr };
}

// One peer on one QUIC connection. Frames share a single stream, each behind its
// length, so they arrive whole and in the order they were sent.
class Link {
  // How many dials the addresses this peer passed on have started.
  introductions = 0;
  #connection;
  #stream;
  #session;
  #writes = Promise.resolve();

  // `foundBy` says how this node came to be connected to the peer, and `claimedPeerId`
  // who was said to answer at the address, when its source named anyone.
  constructor(connection, stream, { identity, foundBy, claimedPeerId, onReady, onMessage }) {
    this.foundBy = foundBy;
    this.claimedPeerId = claimedPeerId;
    this.#connection = connection;
    this.#stream = stream;
    this.#session = new WireSession({
      identity,
      write: frame => this.#write(frame),
      onReady: () => this.#run('ready', () => onReady(this)),
      // Not awaited: a long inference must not hold up the frames behind it.
      onMessage: message => this.#run(message.type, () => onMessage(this, message)),
    });
  }

  get remotePeerId() {
    return this.#session.remotePeerId;
  }

  get remotePublicKey() {
    return this.#session.remotePublicKey;
  }

  get endpointId() {
    return this.#connection.remoteId().toString();
  }

  // Where this connection reaches the peer right now, or null while it has no open path.
  // Built from the paths in use and nothing else, so an address that was only ever claimed is never kept or passed on.
  address() {
    const paths = this.#connection.paths();
    const relay = paths.find(path => path.isRelay)?.remoteAddr ?? null;
    const direct = paths.filter(path => path.isIp).map(path => path.remoteAddr);
    if (!relay && !direct.length) return null;
    return EndpointTicket.fromAddr(new EndpointAddr(this.#connection.remoteId(), relay, direct)).toString();
  }

  // How the peer is reached right now (`connectionOver`).
  connection() {
    return connectionOver(this.#connection.paths());
  }

  // Resolves once the message is written.
  send(message) {
    return this.#session.send(message);
  }

  start() {
    this.#session.hello();
    this.#read().catch(e => this.#failed('read', e));
  }

  // Whether the connection has closed, from either end.
  get closed() {
    return this.#connection.closeReason() !== null;
  }

  // A connection that has closed already, from either end, is left as it is.
  close(reason) {
    if (!this.closed) this.#connection.close(0n, bytes(reason));
  }

  async #read() {
    for (;;) {
      const length = Buffer.from(await this.#stream.recv.readExact(LENGTH_BYTES)).readUInt32BE();
      if (length > MAX_FRAME_BYTES) throw new Error(`a frame of ${length} bytes is over the limit`);
      await this.#session.receive(Buffer.from(await this.#stream.recv.readExact(length)).toString());
    }
  }

  #write(frame) {
    const body = Buffer.from(frame);
    const header = Buffer.alloc(LENGTH_BYTES);
    header.writeUInt32BE(body.length);
    this.#writes = this.#writes
      .then(() => this.#stream.send.writeAll(bytes(Buffer.concat([header, body]))))
      .catch(e => this.#failed('write', e));
    return this.#writes;
  }

  // Reading and writing both end with an error when the connection closes; that is how a link ends, not a failure.
  #failed(action, e) {
    if (this.closed) return;
    console.error(`[p2p] ${action} failed on the link to ${this.#connection.remoteId().fmtShort()}:`, e);
    this.close(`${action} failed`);
  }

  #run(label, handler) {
    Promise.resolve().then(handler).catch(e => console.error(`[p2p] ${label} handler failed:`, e));
  }
}

// How this node reaches other nodes. Everything above this file sees only links:
// a link has `remotePeerId` and `send(message)`, and every message on it is
// already authenticated as coming from that peer.
//
// Nodes connect to each other over QUIC, directly when the network allows it and
// through one of `irohRelays` when it does not; with no iroh relays, only nodes that
// can reach each other directly connect. A node learns where the others are in four
// ways that do not depend on each other, so no one of them has to work:
//  - `remembered` holds where the peers of earlier runs were reached, and those are dialed first;
//  - connected peers tell each other whom else they are connected to;
//  - nodes post signed announcements on `nostrRelays` and read each other's;
//  - nodes announce themselves in the BitTorrent DHT, which they enter through `dhtBootstrap`.
// An empty list turns its way off. Whatever its source, an address is only a hint:
// the peer is authenticated on the connection, and only then remembered or passed on.
//
// On Nostr and the DHT a node announces itself, and looks for others, on each of the
// `channels()` (server/discovery.js): the public network's, and a private group's for each
// group it is in. Call `rediscover()` when they change. A peer is kept only if
// `admits(peerId)` once it has authenticated, and two peers are told of each other only if
// `mayIntroduce(peerId, otherPeerId)`.
//
// Calls `onPeer(link)` when a connection is authenticated and admitted, `onMessage(link, message)`
// for each message, `onPathChanged(link)` when the paths its connection uses change, and
// `onPeerGone(link)` when it closes. `link.foundBy` is `remembered`, `exchange`, `nostr` or
// `dht` for a peer this node dialed, after where its address came from, and `inbound` for a
// peer that dialed this node; `link.connection()` is how the peer is reached now.
// Resolves to `{ leave(), rediscover() }`.
export async function joinSwarm({
  identity, nostrRelays, dhtBootstrap, irohRelays, remembered, onPeer, onMessage, onPathChanged, onPeerGone,
  channels = () => [PUBLIC_CHANNEL], admits = () => true, mayIntroduce = () => true,
}) {
  const derived = await deriver(identity);
  const secretKey = Array.from(derived.key('sidecar iroh key'));
  const bind = address => {
    const builder = Endpoint.builder();
    presetMinimal(builder);
    builder.secretKey(secretKey);
    builder.relayMode(irohRelays.length ? RelayMode.customFromUrls(irohRelays) : RelayMode.disabled());
    builder.alpns([ALPN]);
    if (address) builder.bindAddr(address);
    return builder.bind();
  };
  const port = derived.port('sidecar iroh port');
  // Something else may hold the port, as an endpoint this process closed does until it exits. Then
  // any port does, and peers that remember this node have to find it again some other way.
  const endpoint = await bind(`0.0.0.0:${port}`).catch(e => ifIrohFailure(e, () => bind(null)));
  console.warn(`[p2p] listening for peers on UDP ${endpoint.boundSockets().join(' and ')}`);

  const selfId = endpoint.id().toString();
  const links = new Map(); // endpoint id -> the link to that endpoint
  const peers = new Set(); // the links whose peer has authenticated, longest connected first
  const dialing = new Map(); // endpoint id -> { address being tried, newer: one that arrived meanwhile, done: settles when the dial is over }
  let saving = Promise.resolve();
  let left = false;

  // When two nodes dial each other at the same moment, both keep the connection the lower id opened.
  const outranks = (remoteId, outgoing) => outgoing === (selfId < remoteId);

  function remember(link) {
    const address = peers.has(link) && link.address();
    if (!address) return;
    saving = remembered.record(link.endpointId, { address, peer_id: link.remotePeerId })
      .catch(e => console.error('[p2p] could not save the remembered peers:', e));
  }

  function introduce(link, others) {
    const introductions = others.map(other => ({ peer_id: other.remotePeerId, address: other.address() })).filter(peer => peer.address);
    if (introductions.length) link.send({ type: 'peers', peers: introductions });
  }

  function authenticated(link) {
    // The peer's hello can be read after the connection closed, as when the other end let it go
    // once it had read ours. Its closing has been handled already, so this link must not become a peer.
    if (link.closed) return;
    // Whoever passed this address on named another peer, so nothing it said is acted on.
    if (link.claimedPeerId && link.claimedPeerId !== link.remotePeerId) {
      link.close('not the peer it was introduced as');
      return;
    }
    if (!admits(link.remotePeerId)) {
      link.close('not admitted');
      return;
    }
    const others = [...peers];
    peers.add(link);
    remember(link);
    // One connection leads to the rest of the network: the newcomer hears of the peers
    // already here, longest connected first, and each of them hears of the newcomer, as far
    // as they may know of each other.
    const acquainted = others.filter(other => mayIntroduce(link.remotePeerId, other.remotePeerId));
    introduce(link, acquainted.slice(0, MAX_EXCHANGED_PEERS));
    for (const other of acquainted) introduce(other, [link]);
    onPeer(link);
  }

  function received(link, message) {
    if (!peers.has(link)) return;
    if (message.type !== 'peers') {
      onMessage(link, message);
      return;
    }
    for (const { peer_id, address } of message.peers) {
      if (link.introductions >= MAX_INTRODUCTIONS_PER_PEER) return;
      if (dial(address, 'exchange', peer_id)) link.introductions++;
    }
  }

  // `attempt` is the dial that opened the connection, or null when the other end opened it.
  function adopt(connection, stream, attempt) {
    const remoteId = connection.remoteId().toString();
    const current = links.get(remoteId);
    if (current && !outranks(remoteId, attempt !== null)) {
      connection.close(0n, bytes('duplicate'));
      return;
    }
    const link = new Link(connection, stream, {
      identity, foundBy: attempt?.foundBy ?? 'inbound', claimedPeerId: attempt?.claimedPeerId, onReady: authenticated, onMessage: received,
    });
    links.set(remoteId, link);
    current?.close('duplicate');
    // A connection often starts through a relay and finds a direct path later; what is remembered,
    // and what the layer above shows of the connection, follows.
    const pathWatch = connection.watchPaths(e => {
      if (e) {
        console.error('[p2p] path watch failed:', e);
        return;
      }
      remember(link);
      if (peers.has(link)) onPathChanged(link);
    });
    connection.closed().then(() => {
      if (links.get(remoteId) === link) links.delete(remoteId);
      // A link that closed before authenticating was never announced as a peer.
      if (peers.delete(link)) onPeerGone(link);
      return pathWatch.stop();
    }).catch(e => console.error('[p2p] closing a link failed:', e));
    link.start();
  }

  // Tries the attempt's address, then any newer one that arrived meanwhile.
  async function reach(remoteId, attempt) {
    for (;;) {
      try {
        const connection = await endpoint.connect(attempt.address, ALPN);
        adopt(connection, await connection.openBi(), attempt);
      } catch (e) {
        ifIrohFailure(e, () => {
          // A remembered peer that is no longer there is the usual case and worth no line.
          if (!left && !links.has(remoteId) && attempt.foundBy !== 'remembered') console.warn(`[p2p] could not reach ${attempt.address.id().fmtShort()}: ${e.message}`);
        });
      }
      if (!attempt.newer || left || links.has(remoteId)) return;
      attempt.address = attempt.newer;
      attempt.newer = null;
    }
  }

  // Dials the address in `ticket` unless its endpoint is connected or being dialed already.
  // `foundBy` names where the address came from. Returns whether a dial was started.
  function dial(ticket, foundBy, claimedPeerId) {
    let address;
    try {
      address = EndpointTicket.fromString(ticket).endpointAddr();
    } catch (e) {
      return ifIrohFailure(e, () => {
        console.warn(`[p2p] ignored something that is not an address (${foundBy})`);
        return false;
      });
    }
    const remoteId = address.id().toString();
    if (left || remoteId === selfId || links.has(remoteId)) return false;
    const inFlight = dialing.get(remoteId);
    if (inFlight) {
      // A node's first address may not be reachable from here; the next one is tried when this attempt gives up.
      if (!inFlight.address.equal(address)) inFlight.newer = address;
      return false;
    }
    const attempt = { address, newer: null, foundBy, claimedPeerId };
    attempt.done = reach(remoteId, attempt)
      .catch(e => console.error('[p2p] dial failed:', e))
      .finally(() => dialing.delete(remoteId));
    dialing.set(remoteId, attempt);
    return true;
  }

  async function welcome(incoming) {
    const connection = await (await incoming.accept()).connect();
    const remoteId = connection.remoteId().toString();
    // Our own dial to this node gives the connection both ends keep, so this one waits to learn whether it is needed.
    if (outranks(remoteId, true)) await dialing.get(remoteId)?.done;
    try {
      adopt(connection, await connection.acceptBi(), null);
    } catch (e) {
      ifIrohFailure(e, () => {
        // The other end drops its connection the same way once ours has become the link.
        if (!left && !links.has(remoteId)) console.warn(`[p2p] ${connection.remoteId().fmtShort()} connected and left: ${e.message}`);
      });
    }
  }

  async function accept() {
    for (let incoming; (incoming = await endpoint.acceptNext());) {
      welcome(incoming).catch(e => ifIrohFailure(e, () => console.warn(`[p2p] an incoming connection failed: ${e.message}`)));
    }
  }

  const accepting = accept();
  // Before any discovery service is asked, and whether or not one answers.
  for (const { address, peer_id } of remembered.list()) dial(address, 'remembered', peer_id);

  // This node's place on each channel it is on: the key it announces with there, and its announcement.
  // A place is kept for as long as its channel is, since its announcer orders what it signs.
  const ownAddress = () => EndpointTicket.fromAddr(endpoint.addr()).toString();
  const known = new Map(); // channel tag -> place
  const placeOn = channel => {
    if (!known.has(channel.tag)) {
      const key = derived.key(announcementKeyPurpose(channel));
      known.set(channel.tag, { channel, self: getPublicKey(key), announcement: announcer(key, channel, ownAddress) });
    }
    return known.get(channel.tag);
  };
  let places = channels().map(placeOn);
  const services = [];
  if (nostrRelays.length) services.push(joinBulletin({ places: () => places, relays: nostrRelays, onAddress: address => dial(address, 'nostr') }));
  if (dhtBootstrap.length) {
    services.push(await joinDht({
      places: () => places, bootstrap: dhtBootstrap, port: derived.port('sidecar dht port'), onAddress: address => dial(address, 'dht'),
    }));
  }
  // Reports the address at once, and again whenever the endpoint learns a new way to be reached.
  const addressWatch = endpoint.watchAddr(e => (e ? console.error('[p2p] address watch failed:', e) : services.forEach(service => service.announce())));

  return {
    rediscover() {
      places = channels().map(placeOn);
      for (const service of services) service.refresh();
    },
    async leave() {
      left = true;
      await addressWatch.stop();
      await Promise.all(services.map(service => service.stop()));
      for (const link of links.values()) link.close('leaving');
      await endpoint.close();
      await accepting;
      await saving;
    },
  };
}
