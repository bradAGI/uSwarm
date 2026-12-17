// The only file that knows how nodes connect: iroh QUIC links, the `uswarm_v1` handshake and
// signed frames, peer exchange, and the four ways nodes learn each other's addresses.
import { hkdfSync } from 'node:crypto';

import { Endpoint, EndpointAddr, EndpointTicket, presetMinimal, RelayMode } from '@number0/iroh';
import { getPublicKey } from 'nostr-tools/pure';

import { WireSession } from '../../shared/protocol/wire-session.ts';
import { EXTENSION_NAME, MAX_EXCHANGED_PEERS, MAX_FRAME_BYTES } from '../../shared/protocol/protocol.ts';
import type { PeerMessage } from '../../shared/protocol/protocol.ts';
import { isLoopbackAddress } from '../system/is-loopback-address.ts';
import { joinDht } from './dht.ts';
import { PUBLIC_CHANNEL, announcer, joinBulletin, modelTopicKey, seedAnnouncer } from './discovery.ts';
import { log } from '../core/logger.ts';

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
const HANDSHAKE_TIMEOUT_MS = 10_000;
const WELCOME_TIMEOUT_MS = 5_000;
// How long an inbound connection waits for a simultaneous outranking dial before adopting the live inbound link.
const SIMULTANEOUS_DIAL_WAIT_MS = 2_000;
const MAX_LINKS = 256;
// Slots reserved inside MAX_LINKS for peers with standing, paired machines, or private group members.
const RESERVED_TRUSTED_SLOTS = 32;
// Per-IP cap on non-loopback links (authenticated and pending) to prevent single-host Sybil slot exhaustion.
const MAX_LINKS_PER_IP = 8;
const MAX_PENDING_PER_IP = 4;
// Unauthenticated inbound links are capped separately so strangers cannot starve authenticated peers.
const MAX_PENDING_INBOUND = 32;
// Concurrent QUIC handshakes waiting for accept()/connect()/acceptBi().
const MAX_WELCOMING = 32;
// Large enough that one peer exhausting its own MAX_INTRODUCTIONS_PER_PEER cannot starve honest peers.
const MAX_DIALING = 256;
// Cap direct addresses carried by a peer's ticket, outbound write backlog, and secondary data streams.
const MAX_DIRECT_ADDRESSES = 8;
const MAX_OUTBOUND_BYTES = 2 * MAX_FRAME_BYTES;
const MAX_DATA_STREAMS_PER_PEER = 4;

function isDisallowedDirect(addr, allowLoopback) {
  const m = typeof addr === 'string' && /^(?:\[([^\]]+)\]|([^:]+)):(\d+)$/.exec(addr);
  if (!m) return true;
  const host = (m[1] ?? m[2]).toLowerCase();
  const port = Number(m[3]);
  if (!Number.isInteger(port) || port < 1 || port > 65535) return true;
  if (host === '0.0.0.0' || host === '::' || host === '::0' || host === '0:0:0:0:0:0:0:0') return true;
  if (host.startsWith('ff')) return true; // IPv6 multicast
  const firstOctet = Number(host.split('.')[0]);
  if (host.includes('.') && firstOctet >= 224) return true; // IPv4 multicast / reserved
  if (!allowLoopback && isLoopbackAddress(host)) return true;
  return false;
}

function withTimeout(promise, ms, label) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => {
      const e: Error & { code?: string } = new Error(`${label} timed out`);
      e.code = 'GenericFailure';
      reject(e);
    }, ms);
    timer.unref();
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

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
// of its own (keyed by its stable `keyId`), so nothing a node announces on one can be linked to
// what it announces on another, even as the group discovery `d` tag rotates hourly.
const announcementKeyPurpose = channel => (channel.tag === PUBLIC_CHANNEL.tag ? 'uswarm nostr key' : `uswarm nostr key ${channel.keyId ?? channel.tag}`);

function remoteIpOf(connection): string | null {
  try {
    const ipPath = connection.paths().find(p => p.isIp && p.remoteAddr);
    if (!ipPath) return null;
    const m = /^(?:\[([^\]]+)\]|([^:]+)):(\d+)$/.exec(ipPath.remoteAddr);
    return m ? (m[1] ?? m[2]).toLowerCase() : null;
  } catch {
    return null;
  }
}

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

// Returns a copy of `addr` containing only its relay URL (no direct IP:port addresses), or null if no relay URL is present.
export function stripDirectFromAddr(addr) {
  const relay = addr?.relayUrl?.() ?? null;
  if (!relay) return null;
  return new EndpointAddr(addr.id(), relay, []);
}

// One peer on one QUIC connection. Frames share a single stream, each behind its
// length, so they arrive whole and in the order they were sent.
class Link {
  // How many dials the addresses this peer passed on have started.
  introductions = 0;
  declare foundBy: string;
  declare claimedPeerId: string | null | undefined;
  #connection;
  #stream;
  #session;
  #relayOnly;
  #peerRelayOnly;
  #writes = Promise.resolve();
  #queuedBytes = 0;
  #activeStreams = 0;

  // `foundBy` says how this node came to be connected to the peer, and `claimedPeerId`
  // who was said to answer at the address, when its source named anyone.
  constructor(connection, stream, { identity, localEndpointId, foundBy, claimedPeerId, relayOnly = false, peerRelayOnly = false, onReady, onMessage }) {
    this.foundBy = foundBy;
    this.claimedPeerId = claimedPeerId;
    this.#connection = connection;
    this.#stream = stream;
    // Control frames always outrank bulk file or tensor data streams on the same QUIC connection.
    try { stream.send?.setPriority?.(10); } catch {}
    this.#relayOnly = relayOnly;
    this.#peerRelayOnly = peerRelayOnly;
    this.#session = new WireSession({
      identity,
      localEndpointId,
      remoteEndpointId: connection.remoteId().toString(),
      strictOrder: true,
      write: frame => this.#write(frame),
      onReady: () => this.#run('ready', () => onReady(this)),
      // Not awaited: a long inference must not hold up the frames behind it.
      onMessage: message => this.#run(message.type, () => onMessage(this, message)),
      onInvalid: reason => this.close(reason),
      logger: log,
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
  // Strips direct IP addresses when either this node or the peer announced relay-only.
  address() {
    const paths = this.#connection.paths();
    const relay = paths.find(path => path.isRelay)?.remoteAddr ?? null;
    const direct = (this.#relayOnly || this.#peerRelayOnly) ? [] : paths.filter(path => path.isIp).map(path => path.remoteAddr);
    if (!relay && !direct.length) return null;
    return EndpointTicket.fromAddr(new EndpointAddr(this.#connection.remoteId(), relay, direct)).toString();
  }

  // How the peer is reached right now (`connectionOver`).
  connection() {
    return connectionOver(this.#connection.paths());
  }

  // All live direct IP addresses (`ip:port` / `[ipv6]:port`) currently open on this link.
  directAddresses() {
    if (this.#relayOnly || this.#peerRelayOnly) return [];
    return this.#connection.paths().filter(path => path.isIp && path.remoteAddr).map(path => path.remoteAddr);
  }

  remoteIp() {
    return remoteIpOf(this.#connection);
  }

  // Resolves once the message is written.
  send(message: PeerMessage) {
    return this.#session.send(message);
  }

  start() {
    this.#session.hello();
    this.#read().catch(e => this.#failed('read', e));
  }

  // Opens a secondary bidirectional QUIC stream on this authenticated connection (e.g. for P2P model file transfer).
  openStream() {
    if (this.closed) {
      const e: Error & { code?: string } = new Error('The peer connection is closed');
      e.code = 'GenericFailure';
      return Promise.reject(e);
    }
    return this.#connection.openBi();
  }

  // Accepts secondary bidirectional QUIC streams opened by the peer once authenticated.
  acceptStreams(onStream) {
    (async () => {
      for (;;) {
        const stream = await this.#connection.acceptBi();
        if (this.closed) return;
        if (this.#activeStreams >= MAX_DATA_STREAMS_PER_PEER) {
          stream.recv.stop(0n).catch(() => {});
          stream.send.reset(0n).catch(() => {});
          continue;
        }
        this.#activeStreams++;
        Promise.resolve()
          .then(() => onStream(this, stream))
          .catch(e => log.error('[p2p] data stream handler failed:', e))
          .finally(() => { this.#activeStreams--; });
      }
    })().catch(e => {
      if (!this.closed) ifIrohFailure(e, () => {});
    });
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
    if (this.closed) return this.#writes;
    const body = Buffer.from(frame);
    const total = LENGTH_BYTES + body.length;
    if (this.#queuedBytes + total > MAX_OUTBOUND_BYTES) {
      this.close('write backlog');
      return this.#writes;
    }
    this.#queuedBytes += total;
    const header = Buffer.alloc(LENGTH_BYTES);
    header.writeUInt32BE(body.length);
    this.#writes = this.#writes
      .then(() => this.#stream.send.writeAll(bytes(Buffer.concat([header, body]))))
      .catch(e => this.#failed('write', e))
      .finally(() => {
        this.#queuedBytes = Math.max(0, this.#queuedBytes - total);
      });
    return this.#writes;
  }

  // Reading and writing both end with an error when the connection closes; that is how a link ends, not a failure.
  #failed(action, e) {
    if (this.closed) return;
    log.error(`[p2p] ${action} failed on the link to ${this.#connection.remoteId().fmtShort()}:`, e);
    this.close(`${action} failed`);
  }

  #run(label, handler) {
    Promise.resolve().then(handler).catch(e => log.error(`[p2p] ${label} handler failed:`, e));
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
// `channels()` (src/server/network/discovery.ts): the public network's, and a private group's for each
// group it is in. Call `rediscover()` when they change. A peer is kept only if
// `admits(peerId)` once it has authenticated, and two peers are told of each other only if
// `mayIntroduce(peerId, otherPeerId)`. An address said to be that of a peer `refuses(peerId)`
// names, remembered or passed on, is never dialed.
//
// Calls `onPeer(link)` when a connection is authenticated and admitted, `onMessage(link, message)`
// for each message, `onPathChanged(link)` when the paths its connection uses change, and
// `onPeerGone(link)` when it closes. `link.foundBy` is `remembered`, `exchange`, `nostr`,
// `dht` or `manual` (the owner's `reach`) for a peer this node dialed, after where its address came from, and `inbound` for a
// peer that dialed this node; `link.connection()` is how the peer is reached now.
// Resolves to `{ leave(), rediscover() }`.
export async function joinSwarm({
  identity, nostrRelays, dhtBootstrap, irohRelays, remembered, relayOnly = false, onPeer, onMessage, onStream = null, onPathChanged, onPeerGone,
  channels = () => [PUBLIC_CHANNEL], admits = () => true, prioritizes = () => false, mayIntroduce = () => true, refuses = () => false,
  seedModels = () => [], onSeedListing = null,
}: {
  identity: any;
  nostrRelays: string[];
  dhtBootstrap: string[];
  irohRelays: string[];
  remembered: any;
  relayOnly?: boolean;
  onPeer: (link: Link) => void;
  onMessage: (link: Link, message: any) => void;
  onStream?: ((link: Link, stream: any) => void) | null;
  onPathChanged?: (link: Link) => void;
  onPeerGone?: (link: Link) => void;
  channels?: () => any[];
  admits?: (peerId: string) => boolean;
  prioritizes?: (peerId: string) => boolean;
  mayIntroduce?: (peerId: string, otherPeerId: string) => boolean;
  refuses?: (peerId: string) => boolean;
  seedModels?: () => any[];
  onSeedListing?: ((listing: any) => void) | null;
}) {
  const derived = await deriver(identity);
  const secretKey = Array.from(derived.key('uswarm iroh key'));
  const bind = addresses => {
    const builder = Endpoint.builder();
    presetMinimal(builder);
    builder.secretKey(secretKey);
    builder.relayMode(irohRelays.length ? RelayMode.customFromUrls(irohRelays) : RelayMode.disabled());
    builder.alpns([ALPN]);
    for (const address of addresses) builder.bindAddr(address);
    return builder.bind();
  };
  const port = derived.port('uswarm iroh port');
  // Pin both IPv4 and IPv6 to the identity-derived port so remembered peers stay reachable across
  // restarts regardless of which address family iroh selected. Fall back to IPv4-only (on IPv4-only
  // hosts), then ephemeral ports if the derived port is already held.
  const endpoint = await bind([`0.0.0.0:${port}`, `[::]:${port}`])
    .catch(e => ifIrohFailure(e, () => bind([`0.0.0.0:${port}`])))
    .catch(e => ifIrohFailure(e, () => bind([])));
  log.info(`[p2p] listening for peers on UDP ${endpoint.boundSockets().join(' and ')}`);

  const selfId = endpoint.id().toString();
  const allowedRelayOrigins = new Set(irohRelays.flatMap(url => {
    try {
      return [new URL(url).origin];
    } catch {
      return [];
    }
  }));
  // Loopback direct addresses from external discovery are kept only when discovery itself is local (tests/LAN).
  const allowLoopbackDiscovery = nostrRelays.some(url => {
    try {
      return isLoopbackAddress(new URL(url).hostname);
    } catch {
      return false;
    }
  }) || dhtBootstrap.some(entry => isLoopbackAddress(entry.replace(/:\d+$/, '')))
    || (!nostrRelays.length && !dhtBootstrap.length);
  const links = new Map<string, Link>(); // endpoint id -> the link to that endpoint
  const peers = new Set<Link>(); // the links whose peer has authenticated, longest connected first
  const pendingInbound = new Set(); // unauthenticated inbound links, capped separately from `peers`
  let welcoming = 0;
  const handshakeTimers = new WeakMap(); // link -> timer closing links that never authenticate
  const dialing = new Map(); // endpoint id -> { address being tried, newer: { address, foundBy, claimedPeerId }, done }
  let saving = Promise.resolve();
  let left = false;

  const clearHandshakeTimer = link => {
    const timer = handshakeTimers.get(link);
    if (!timer) return;
    clearTimeout(timer);
    handshakeTimers.delete(link);
  };

  // When two nodes dial each other at the same moment, both keep the connection the lower id opened.
  const outranks = (remoteId, outgoing) => outgoing === (selfId < remoteId);

  function remember(link) {
    const address = peers.has(link) && link.address();
    if (!address) return;
    saving = remembered.record(link.endpointId, { address, peer_id: link.remotePeerId }, { protect: prioritizes })
      .catch(e => log.error('[p2p] could not save the remembered peers:', e));
  }

  function introduce(link, others) {
    const introductions = others.map(other => ({ peer_id: other.remotePeerId, address: other.address() })).filter(peer => peer.address);
    if (introductions.length) link.send({ type: 'peers', peers: introductions });
  }

  function countForIp(set: Set<any>, ip: string): number {
    let n = 0;
    for (const item of set) if (item.remoteIp?.() === ip) n++;
    return n;
  }

  function authenticated(link) {
    clearHandshakeTimer(link);
    pendingInbound.delete(link);
    // The peer's hello can be read after the connection closed, as when the other end let it go
    // once it had read ours. Its closing has been handled already, so this link must not become a peer.
    if (link.closed) return;
    const isPriority = prioritizes(link.remotePeerId);
    const slotCap = isPriority ? MAX_LINKS : (MAX_LINKS - RESERVED_TRUSTED_SLOTS);
    if (peers.size >= slotCap) {
      link.close('busy');
      return;
    }
    const ip = link.remoteIp();
    if (!isPriority && ip && !isLoopbackAddress(ip) && countForIp(peers, ip) >= MAX_LINKS_PER_IP) {
      link.close('too many links from address');
      return;
    }
    // Whoever passed this address on named another peer, so nothing it said is acted on.
    if (link.claimedPeerId && link.claimedPeerId !== link.remotePeerId) {
      link.close('not the peer it was introduced as');
      return;
    }
    if (!admits(link.remotePeerId)) {
      link.close('not admitted');
      return;
    }
    // Never let a second connection shadow an already-authenticated peer id.
    for (const other of peers) {
      if (other !== link && other.remotePeerId === link.remotePeerId) {
        link.close('duplicate peer');
        return;
      }
    }
    const others = [...peers];
    peers.add(link);
    if (onStream) link.acceptStreams(onStream);
    remember(link);
    // One connection leads to the rest of the network: the newcomer hears of the peers
    // already here, longest connected first, and each of them hears of the newcomer, as far
    // as they may know of each other.
    const acquainted = others.filter(other => mayIntroduce(link.remotePeerId, other.remotePeerId));
    introduce(link, acquainted.slice(0, MAX_EXCHANGED_PEERS));
    for (const other of acquainted) introduce(other, [link]);
    onPeer(link);
  }

  function received(link, message: PeerMessage) {
    if (!peers.has(link)) return;
    if (message.type !== 'peers') {
      onMessage(link, message);
      return;
    }
    for (const { peer_id, address } of message.peers) {
      if (link.introductions >= MAX_INTRODUCTIONS_PER_PEER) return;
      if (refuses(peer_id)) continue;
      if (dial(address, 'exchange', peer_id)) link.introductions++;
    }
  }

  // `attempt` is the dial that opened the connection, or null when the other end opened it.
  function adopt(connection, stream, attempt) {
    const remoteId = connection.remoteId().toString();
    const current = links.get(remoteId);
    if (!current && attempt === null) {
      if (pendingInbound.size >= MAX_PENDING_INBOUND) {
        connection.close(0n, bytes('busy'));
        return;
      }
      const ip = remoteIpOf(connection);
      if (ip && !isLoopbackAddress(ip) && countForIp(pendingInbound, ip) >= MAX_PENDING_PER_IP) {
        connection.close(0n, bytes('busy'));
        return;
      }
    }
    if (!current && peers.size >= MAX_LINKS) {
      connection.close(0n, bytes('busy'));
      return;
    }
    if (current && (!outranks(remoteId, attempt !== null) || (attempt === null && current.foundBy === 'inbound' && !peers.has(current)))) {
      connection.close(0n, bytes('duplicate'));
      return;
    }
    const link = new Link(connection, stream, {
      identity, localEndpointId: selfId, foundBy: attempt?.foundBy ?? 'inbound', claimedPeerId: attempt?.claimedPeerId, relayOnly, peerRelayOnly: Boolean(attempt?.peerRelayOnly), onReady: authenticated, onMessage: received,
    });
    links.set(remoteId, link);
    if (attempt === null) pendingInbound.add(link);
    current?.close('duplicate');
    const handshakeTimer = setTimeout(() => {
      if (!peers.has(link) && !link.closed) link.close('handshake timeout');
    }, HANDSHAKE_TIMEOUT_MS);
    handshakeTimer.unref();
    handshakeTimers.set(link, handshakeTimer);
    // A connection often starts through a relay and finds a direct path later; what is remembered,
    // and what the layer above shows of the connection, follows.
    const pathWatch = connection.watchPaths(e => {
      if (e) {
        log.error('[p2p] path watch failed:', e);
        return;
      }
      remember(link);
      if (peers.has(link)) onPathChanged(link);
    });
    connection.closed().then(() => {
      clearHandshakeTimer(link);
      pendingInbound.delete(link);
      if (links.get(remoteId) === link) links.delete(remoteId);
      // A link that closed before authenticating was never announced as a peer.
      if (peers.delete(link)) onPeerGone(link);
      return pathWatch.stop();
    }).catch(e => log.error('[p2p] closing a link failed:', e));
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
          if (!left && !links.has(remoteId) && attempt.foundBy !== 'remembered') log.warn(`[p2p] could not reach ${attempt.address.id().fmtShort()}: ${e.message}`);
        });
      }
      if (!attempt.newer || left || links.has(remoteId)) return;
      attempt.address = attempt.newer.address;
      attempt.foundBy = attempt.newer.foundBy;
      attempt.claimedPeerId = attempt.newer.claimedPeerId;
      attempt.newer = null;
    }
  }

  // Sanitizes an untrusted ticket's EndpointAddr so it can only use configured iroh relays
  // and bounded, valid direct addresses (defeating HTTP/WebSocket SSRF via arbitrary relayUrl).
  function sanitizeAddress(raw, foundBy) {
    let relay = null;
    const rawRelay = raw.relayUrl();
    if (rawRelay) {
      try {
        if (allowedRelayOrigins.has(new URL(rawRelay).origin)) relay = rawRelay;
      } catch {
        relay = null;
      }
    }
    // The owner's own word, or this node's memory, may name an address on this machine; strangers may not.
    const allowLoopback = foundBy === 'remembered' || foundBy === 'manual' || allowLoopbackDiscovery;
    const direct = relayOnly
      ? []
      : raw.directAddresses()
        .filter(addr => !isDisallowedDirect(addr, allowLoopback))
        .slice(0, MAX_DIRECT_ADDRESSES);
    if (!relay && !direct.length) return null;
    return new EndpointAddr(raw.id(), relay, direct);
  }

  // Dials the address in `ticket` unless its endpoint is connected or being dialed already.
  // `foundBy` names where the address came from. Returns whether a dial was started.
  function dial(ticket, foundBy: string, claimedPeerId?: string | null) {
    let rawAddr;
    let address;
    try {
      rawAddr = EndpointTicket.fromString(ticket).endpointAddr();
      address = sanitizeAddress(rawAddr, foundBy);
    } catch (e) {
      return ifIrohFailure(e, () => {
        log.warn(`[p2p] ignored something that is not an address (${foundBy})`);
        return false;
      });
    }
    if (!address) return false;
    const peerRelayOnly = rawAddr.directAddresses().length === 0 && Boolean(rawAddr.relayUrl());
    const remoteId = address.id().toString();
    // A connection already closing (a peer let go and admitted again) does not stand in the way of a new one.
    if (left || remoteId === selfId || (links.has(remoteId) && !links.get(remoteId).closed)) return false;
    const inFlight = dialing.get(remoteId);
    if (inFlight) {
      // A node's first address may not be reachable from here; the next one is tried when this attempt gives up.
      if (!inFlight.address.equal(address)) inFlight.newer = { address, foundBy, claimedPeerId, peerRelayOnly };
      return false;
    }
    if (dialing.size >= MAX_DIALING) return false;
    const attempt: { address: any; newer: any; foundBy: string; claimedPeerId?: string | null; peerRelayOnly?: boolean; done?: Promise<void> } = { address, newer: null, foundBy, claimedPeerId, peerRelayOnly };
    attempt.done = reach(remoteId, attempt)
      .catch(e => log.error('[p2p] dial failed:', e))
      .finally(() => dialing.delete(remoteId));
    dialing.set(remoteId, attempt);
    return true;
  }

  async function welcome(incoming) {
    if (welcoming >= MAX_WELCOMING || pendingInbound.size >= MAX_PENDING_INBOUND) {
      incoming.refuse().catch(() => {});
      return;
    }
    welcoming++;
    let connection = null;
    try {
      const accepting = await withTimeout(incoming.accept(), WELCOME_TIMEOUT_MS, 'incoming accept');
      connection = await withTimeout(accepting.connect(), WELCOME_TIMEOUT_MS, 'incoming connect');
      const remoteId = connection.remoteId().toString();
      // Our own dial to this node gives the connection both ends keep, so this one waits briefly
      // to learn whether our dial succeeds, without stalling if our dial is stuck on a dead address.
      if (outranks(remoteId, true) && dialing.has(remoteId)) {
        await Promise.race([dialing.get(remoteId).done, new Promise(resolve => setTimeout(resolve, SIMULTANEOUS_DIAL_WAIT_MS).unref())]);
      }
      const stream = await withTimeout(connection.acceptBi(), WELCOME_TIMEOUT_MS, 'incoming stream');
      adopt(connection, stream, null);
    } catch (e) {
      if (connection && connection.closeReason() === null) connection.close(0n, bytes('timeout'));
      ifIrohFailure(e, () => {
        // The other end drops its connection the same way once ours has become the link.
        if (!left && (!connection || !links.has(connection.remoteId().toString()))) {
          log.warn(`[p2p] an incoming connection ended before ready: ${e.message}`);
        }
      });
    } finally {
      welcoming--;
    }
  }

  async function accept() {
    for (let incoming; (incoming = await endpoint.acceptNext());) {
      welcome(incoming).catch(e => ifIrohFailure(e, () => log.warn(`[p2p] an incoming connection failed: ${e.message}`)));
    }
  }

  const accepting = accept();
  // Before any discovery service is asked, and whether or not one answers.
  for (const { address, peer_id } of remembered.list()) if (!refuses(peer_id)) dial(address, 'remembered', peer_id);

  // This node's place on each channel it is on: the key it announces with there, and its announcement.
  // A place is kept for as long as its channel is, since its announcer orders what it signs.
  const ownAddress = () => {
    const raw = endpoint.addr();
    const addr = relayOnly ? (stripDirectFromAddr(raw) ?? new EndpointAddr(raw.id(), null, [])) : raw;
    return EndpointTicket.fromAddr(addr).toString();
  };
  const known = new Map(); // channel keyId -> place
  const placeOn = channel => {
    const channelKey = channel.keyId ?? channel.tag;
    if (!known.has(channelKey)) {
      const key = derived.key(announcementKeyPurpose(channel));
      known.set(channelKey, { channel, self: getPublicKey(key), announcement: announcer(key, channel, ownAddress) });
    }
    return known.get(channelKey);
  };
  let places = channels().map(placeOn);
  const publicKey = derived.key(announcementKeyPurpose(PUBLIC_CHANNEL));
  const seedAnnouncement = seedAnnouncer(publicKey, ownAddress, seedModels);
  const modelTopics = () => {
    const topics = [];
    for (const model of seedModels()) {
      for (const candidate of [model.model_id, model.repository, model.converted_from, model.name]) {
        const key = modelTopicKey(candidate);
        if (key) topics.push(key);
      }
    }
    return topics;
  };
  const services = [];
  let dhtService = null;
  let dhtSync = Promise.resolve();
  let addressWatch;
  // Only join the Mainline DHT for the public network — never announce private groups on the
  // shared public DHT socket, where looking up a group topic would tie member IPs to their public identity.
  const dhtPlaces = () => places.filter(p => p.channel.tag === PUBLIC_CHANNEL.tag);
  const syncDht = () => {
    const work = dhtSync.catch(() => {}).then(async () => {
      const wantDht = !left && dhtPlaces().length > 0 && dhtBootstrap.length > 0 && !relayOnly;
      if (wantDht && !dhtService) {
        const started = await joinDht({
          places: dhtPlaces,
          bootstrap: dhtBootstrap,
          port: derived.port('uswarm dht port'),
          onAddress: address => dial(address, 'dht'),
          modelTopics,
        });
        if (left || dhtPlaces().length === 0) {
          await started.stop();
          return;
        }
        dhtService = started;
        services.push(dhtService);
      } else if (!wantDht && dhtService) {
        const stopped = dhtService;
        dhtService = null;
        const idx = services.indexOf(stopped);
        if (idx >= 0) services.splice(idx, 1);
        await stopped.stop();
      }
    });
    dhtSync = work.catch(err => log.warn('[p2p] DHT sync failed:', err?.message ?? err));
    return work;
  };
  try {
    if (nostrRelays.length) {
      services.push(joinBulletin({
        places: () => places,
        relays: nostrRelays,
        onAddress: address => dial(address, 'nostr'),
        seedAnnouncement,
        onSeedListing,
      }));
    }
    await syncDht();
    // Reports the address at once, and again whenever the endpoint learns a new way to be reached.
    addressWatch = endpoint.watchAddr(e => (e ? log.error('[p2p] address watch failed:', e) : services.forEach(service => service.announce())));
  } catch (e) {
    left = true;
    await dhtSync.catch(() => {});
    await Promise.allSettled(services.map(service => service.stop()));
    for (const link of links.values()) link.close('startup failed');
    await endpoint.close().catch(() => {});
    await accepting.catch(() => {});
    throw e;
  }

  return {
    dialAddress(ticket, foundBy = 'swarm') {
      return dial(ticket, foundBy);
    },
    // Dials an address the owner gave (an iroh endpoint ticket, as `address()` writes one), and
    // returns the endpoint id it names, or null when it is no address this node may dial. The
    // address is a hint like any other: the peer is kept only once it authenticates and is admitted.
    reach(ticket: string): string | null {
      let address;
      try {
        address = sanitizeAddress(EndpointTicket.fromString(ticket).endpointAddr(), 'manual');
      } catch (e) {
        return ifIrohFailure(e, () => null);
      }
      if (!address) return null;
      const remoteId = address.id().toString();
      if (remoteId === selfId) return null;
      dial(ticket, 'manual');
      return remoteId;
    },
    // This node's own address, as peers dial it: what it announces, for the owner to hand on.
    address() {
      return left ? null : ownAddress();
    },
    lookupModel(term) {
      const key = modelTopicKey(term);
      return key && dhtService ? dhtService.lookupTopic(key) : false;
    },
    announceSeeds() {
      for (const service of services) service.announce();
    },
    rediscover() {
      places = channels().map(placeOn);
      for (const service of services) service.refresh();
      syncDht().catch(() => {});
    },
    async leave() {
      left = true;
      await addressWatch.stop();
      await dhtSync.catch(() => {});
      await Promise.all(services.map(service => service.stop()));
      for (const link of links.values()) link.close('leaving');
      await endpoint.close();
      await accepting;
      await saving;
    },
  };
}
