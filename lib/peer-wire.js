import { createSigner, createVerifier, importPeerKey, newNonce } from './identity.js';
import { EXTENSION_NAME, parseFrame, parseMessage } from './protocol.js';

// One authenticated conversation with a peer. The peer introduces its public
// key with an unsigned `hello`; from then on every frame is signed, so each
// message is attributed to the key holder and never to an id inside the message.
export class WireSession {
  remotePeerId = null;
  #identity;
  #write;
  #onReady;
  #onMessage;
  #localNonce = newNonce();
  #sign = null;
  #verify = null;
  // Signing and verifying are asynchronous, but frames must keep their order.
  #inbound = Promise.resolve();
  #outbound = Promise.resolve();

  constructor({ identity, write, onReady, onMessage }) {
    this.#identity = identity;
    this.#write = write;
    this.#onReady = onReady;
    this.#onMessage = onMessage;
  }

  hello() {
    this.#write(JSON.stringify({ type: 'hello', public_key: this.#identity.publicKey, nonce: this.#localNonce }));
  }

  receive(json) {
    this.#inbound = this.#inbound
      .then(() => this.#accept(json))
      .catch(e => console.error('[wire] inbound frame failed:', e));
    return this.#inbound;
  }

  // Before the peer's hello there is no nonce to sign against, so nothing is sent.
  send(message) {
    if (!this.#sign) return this.#outbound;
    this.#outbound = this.#outbound
      .then(async () => this.#write(JSON.stringify({ type: 'signed', ...(await this.#sign(JSON.stringify(message))) })))
      .catch(e => console.error(`[wire] failed to send ${message.type}:`, e));
    return this.#outbound;
  }

  async #accept(json) {
    const frame = parseFrame(json);
    if (frame?.type === 'hello') {
      await this.#introduce(frame);
      return;
    }
    const payload = frame && this.#verify ? await this.#verify(frame) : null;
    const message = payload === null ? null : parseMessage(payload);
    if (!message) {
      console.warn('[wire] dropped an invalid frame');
      return;
    }
    this.#onMessage(message);
  }

  async #introduce({ public_key, nonce }) {
    if (this.remotePeerId) return;
    const peer = await importPeerKey(public_key);
    // A connection to our own key (another tab or process sharing it) has nothing to exchange.
    if (!peer || peer.peerId === this.#identity.peerId) return;
    this.#verify = createVerifier(peer.key, this.#localNonce);
    this.#sign = createSigner(this.#identity.privateKey, nonce);
    this.remotePeerId = peer.peerId;
    this.#onReady();
  }
}

const HANDLER_METHODS = {
  announce: 'onAnnounce',
  catalog: 'onCatalog',
  request: 'onRequest',
  loading: 'onLoading',
  response: 'onResponse',
  interested: 'onInterested',
  not_interested: 'onNotInterested',
  choke: 'onChoke',
  unchoke: 'onUnchoke',
  leaderboard: 'onLeaderboard',
};

// bittorrent-protocol extension that carries a WireSession. Subclasses provide
// `identity`, `onReady()` and an `on<Message>()` method for each message type
// they act on; types without a method are ignored.
export class PeerWire {
  constructor(wire) {
    this.wire = wire;
    wire[EXTENSION_NAME] = this;
    this.session = new WireSession({
      identity: this.identity,
      write: frame => wire.extended(EXTENSION_NAME, new TextEncoder().encode(frame)),
      onReady: () => this.#run('ready', () => this.onReady()),
      // Not awaited: a long inference must not hold up the frames behind it.
      onMessage: message => this.#run(message.type, () => this[HANDLER_METHODS[message.type]]?.(message)),
    });
  }

  get remotePeerId() {
    return this.session.remotePeerId;
  }

  onExtendedHandshake(handshake) {
    if (handshake.m?.[EXTENSION_NAME]) this.session.hello();
  }

  onMessage(buf) {
    this.session.receive(new TextDecoder().decode(buf));
  }

  send(message) {
    this.session.send(message);
  }

  #run(label, handler) {
    Promise.resolve().then(handler).catch(e => console.error(`[wire] ${label} handler failed:`, e));
  }
}
PeerWire.prototype.name = EXTENSION_NAME;
