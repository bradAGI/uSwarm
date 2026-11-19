import { hkdfSync } from 'node:crypto';

import { Endpoint, EndpointTicket, presetMinimal, RelayMode } from '@number0/iroh';

import { WireSession } from '../lib/peer-wire.js';
import { EXTENSION_NAME } from '../lib/protocol.js';
import { joinBulletin } from './discovery.js';

// The relays iroh's makers run for everyone. A relay helps two endpoints connect
// directly and carries their (encrypted) traffic for as long as they cannot.
export const DEFAULT_IROH_RELAYS = RelayMode.defaultMode().relayMap().urls();

const KEY_BYTES = 32;
const LENGTH_BYTES = 4;
// Enough for the longest conversation an engine takes, and a bound on what a peer can make us hold.
const MAX_FRAME_BYTES = 8 * 1024 * 1024;

// The iroh binding takes and returns bytes as arrays of numbers.
const bytes = data => Array.from(Buffer.from(data));
const ALPN = bytes(EXTENSION_NAME);

// The transport and bulletin keys follow from the identity, so a node keeps one
// address and one announcement from one run to the next.
async function deriveKey(identity, purpose) {
  const { d } = await crypto.subtle.exportKey('jwk', identity.privateKey);
  return new Uint8Array(hkdfSync('sha256', Buffer.from(d, 'base64url'), new Uint8Array(), purpose, KEY_BYTES));
}

// The binding reports whatever iroh refuses or fails at (a bad address, the network,
// the other end) with this code; anything else is a fault in this file.
function ifIrohFailure(e, handle) {
  if (e.code !== 'GenericFailure') throw e;
  return handle(e);
}

// One peer on one QUIC connection. Frames share a single stream, each behind its
// length, so they arrive whole and in the order they were sent.
class Link {
  #connection;
  #stream;
  #session;
  #writes = Promise.resolve();

  constructor(connection, stream, { identity, onPeer, onMessage }) {
    this.#connection = connection;
    this.#stream = stream;
    this.#session = new WireSession({
      identity,
      write: frame => this.#write(frame),
      onReady: () => this.#run('ready', () => onPeer(this)),
      // Not awaited: a long inference must not hold up the frames behind it.
      onMessage: message => this.#run(message.type, () => onMessage(this, message)),
    });
  }

  get remotePeerId() {
    return this.#session.remotePeerId;
  }

  send(message) {
    this.#session.send(message);
  }

  start() {
    this.#session.hello();
    this.#read().catch(e => this.#failed('read', e));
  }

  close(reason) {
    this.#connection.close(0n, bytes(reason));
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
    if (this.#connection.closeReason() !== null) return;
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
// Nodes post their iroh addresses on `nostrRelays` and connect to each other over
// QUIC, directly when the network allows it and through one of `irohRelays` when
// it does not; with no iroh relays, only nodes that can reach each other directly connect.
//
// Calls `onPeer(link)` when a connection is authenticated, `onMessage(link, message)`
// for each message, and `onPeerGone(link)` when it closes. Resolves to `{ leave() }`.
export async function joinSwarm({ identity, nostrRelays, irohRelays, onPeer, onMessage, onPeerGone }) {
  const builder = Endpoint.builder();
  presetMinimal(builder);
  builder.secretKey(Array.from(await deriveKey(identity, 'sidecar iroh key')));
  builder.relayMode(irohRelays.length ? RelayMode.customFromUrls(irohRelays) : RelayMode.disabled());
  builder.alpns([ALPN]);
  const endpoint = await builder.bind();

  const selfId = endpoint.id().toString();
  const links = new Map(); // endpoint id -> the link to that endpoint
  const dialing = new Map(); // endpoint id -> { address being tried, newer: one that arrived meanwhile, done: settles when the dial is over }
  let left = false;

  // When two nodes dial each other at the same moment, both keep the connection the lower id opened.
  const outranks = (remoteId, outgoing) => outgoing === (selfId < remoteId);

  function adopt(connection, stream, outgoing) {
    const remoteId = connection.remoteId().toString();
    const current = links.get(remoteId);
    if (current && !outranks(remoteId, outgoing)) {
      connection.close(0n, bytes('duplicate'));
      return;
    }
    const link = new Link(connection, stream, { identity, onPeer, onMessage });
    links.set(remoteId, link);
    current?.close('duplicate');
    connection.closed().then(() => {
      if (links.get(remoteId) === link) links.delete(remoteId);
      // A link that closed before authenticating was never announced as a peer.
      if (link.remotePeerId) onPeerGone(link);
    });
    link.start();
  }

  // Tries the attempt's address, then any newer one that arrived meanwhile.
  async function reach(remoteId, attempt) {
    for (;;) {
      try {
        const connection = await endpoint.connect(attempt.address, ALPN);
        adopt(connection, await connection.openBi(), true);
      } catch (e) {
        ifIrohFailure(e, () => {
          if (!left && !links.has(remoteId)) console.warn(`[p2p] could not reach ${attempt.address.id().fmtShort()}: ${e.message}`);
        });
      }
      if (!attempt.newer || left || links.has(remoteId)) return;
      attempt.address = attempt.newer;
      attempt.newer = null;
    }
  }

  function dial(ticket) {
    let address;
    try {
      address = EndpointTicket.fromString(ticket).endpointAddr();
    } catch (e) {
      ifIrohFailure(e, () => console.warn('[p2p] ignored an announcement that carries no address'));
      return;
    }
    const remoteId = address.id().toString();
    if (left || links.has(remoteId)) return;
    const inFlight = dialing.get(remoteId);
    if (inFlight) {
      // A node's first address may not be reachable from here; the next one is tried when this attempt gives up.
      if (!inFlight.address.equal(address)) inFlight.newer = address;
      return;
    }
    const attempt = { address, newer: null };
    attempt.done = reach(remoteId, attempt)
      .catch(e => console.error('[p2p] dial failed:', e))
      .finally(() => dialing.delete(remoteId));
    dialing.set(remoteId, attempt);
  }

  async function welcome(incoming) {
    const connection = await (await incoming.accept()).connect();
    const remoteId = connection.remoteId().toString();
    // Our own dial to this node gives the connection both ends keep, so this one waits to learn whether it is needed.
    if (outranks(remoteId, true)) await dialing.get(remoteId)?.done;
    try {
      adopt(connection, await connection.acceptBi(), false);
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
  const bulletin = joinBulletin({
    relays: nostrRelays,
    secretKey: await deriveKey(identity, 'sidecar nostr key'),
    address: () => EndpointTicket.fromAddr(endpoint.addr()).toString(),
    onAddress: dial,
  });
  // Reports the address at once, and again whenever the endpoint learns a new way to be reached.
  const addressWatch = endpoint.watchAddr(e => (e ? console.error('[p2p] address watch failed:', e) : bulletin.announce()));

  return {
    async leave() {
      left = true;
      await addressWatch.stop();
      bulletin.stop();
      for (const link of links.values()) link.close('leaving');
      await endpoint.close();
      await accepting;
    },
  };
}
