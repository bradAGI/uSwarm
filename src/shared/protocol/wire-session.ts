// The authenticated session over one peer link: the unsigned `hello` that introduces a peer's key,
// the signed `auth` that proves it, and then every frame signed by its sender and checked on arrival.
import { createSigner, createVerifier, importPeerKey, newNonce } from './identity.ts';
import { parseFrame, parseMessage } from './protocol.ts';
import type { PeerMessage } from './protocol.ts';

const AUTH_PAYLOAD = JSON.stringify({ type: 'auth' });

// One authenticated conversation with a peer. The peer introduces its public
// key with an unsigned `hello`; both sides then prove possession of their
// private keys by signing a frame over the other's nonce before `onReady` fires
// or any application message is accepted.
export class WireSession {
  remotePeerId = null;
  // The key the peer id is derived from, as the peer sent it: what a receipt naming that peer carries.
  remotePublicKey = null;
  #identity;
  #write;
  #onReady;
  #onMessage;
  #onInvalid;
  #localEndpointId;
  #remoteEndpointId;
  #strictOrder;
  #logger;
  #localNonce = newNonce();
  #helloSent = false;
  #authSent = false;
  #pendingPeer = null;
  #sign = null;
  #verify = null;
  // Signing and verifying are asynchronous, but frames must keep their order.
  #inbound = Promise.resolve();
  #outbound = Promise.resolve();

  constructor({ identity, write, onReady, onMessage, onInvalid = null, localEndpointId = '', remoteEndpointId = '', strictOrder = false, logger = null }) {
    this.#identity = identity;
    this.#write = write;
    this.#onReady = onReady;
    this.#onMessage = onMessage;
    this.#onInvalid = onInvalid;
    this.#localEndpointId = localEndpointId;
    this.#remoteEndpointId = remoteEndpointId;
    this.#strictOrder = strictOrder;
    this.#logger = logger;
  }

  hello() {
    this.#helloSent = true;
    this.#write(JSON.stringify({ type: 'hello', public_key: this.#identity.publicKey, nonce: this.#localNonce }));
    this.#sendAuth();
  }

  receive(json) {
    this.#inbound = this.#inbound
      .then(() => this.#accept(json))
      .catch(e => this.#logger?.error?.('[wire] inbound frame failed:', e));
    return this.#inbound;
  }

  // Before the peer's hello there is no nonce to sign against, so nothing is sent.
  send(message: PeerMessage) {
    if (!this.#sign) return this.#outbound;
    this.#outbound = this.#outbound
      .then(async () => this.#write(JSON.stringify({ type: 'signed', ...(await this.#sign(JSON.stringify(message))) })))
      .catch(e => this.#logger?.error?.(`[wire] failed to send ${message.type}:`, e));
    return this.#outbound;
  }

  // Proves possession of our private key over the peer's nonce once both hellos are in motion.
  #sendAuth() {
    if (this.#authSent || !this.#helloSent || !this.#sign) return;
    this.#authSent = true;
    this.#outbound = this.#outbound
      .then(async () => this.#write(JSON.stringify({ type: 'signed', ...(await this.#sign(AUTH_PAYLOAD)) })))
      .catch(e => this.#logger?.error?.('[wire] failed to send auth:', e));
  }

  async #accept(json) {
    const frame = parseFrame(json);
    if (frame?.type === 'hello') {
      await this.#introduce(frame);
      return;
    }
    const payload = frame && this.#verify ? await this.#verify(frame) : null;
    if (payload === null) {
      this.#logger?.warn?.('[wire] dropped an invalid frame');
      this.#onInvalid?.('invalid frame');
      return;
    }
    if (!this.remotePeerId && this.#pendingPeer) {
      this.remotePeerId = this.#pendingPeer.peerId;
      this.remotePublicKey = this.#pendingPeer.publicKey;
      this.#pendingPeer = null;
      this.#onReady();
    }
    if (payload === AUTH_PAYLOAD) return;
    const message = parseMessage(payload);
    if (!message) {
      this.#logger?.warn?.('[wire] dropped an invalid message');
      return;
    }
    this.#onMessage(message);
  }

  async #introduce({ public_key, nonce }) {
    if (this.remotePeerId || this.#pendingPeer) {
      this.#onInvalid?.('unexpected hello');
      return;
    }
    const peer = await importPeerKey(public_key);
    // A connection to our own key (another tab or process sharing it) has nothing to exchange.
    if (!peer || peer.peerId === this.#identity.peerId) {
      this.#onInvalid?.('invalid hello');
      return;
    }
    const endpoints = { localEndpointId: this.#localEndpointId, remoteEndpointId: this.#remoteEndpointId };
    this.#verify = createVerifier(peer.key, this.#localNonce, { ...endpoints, strictOrder: this.#strictOrder });
    this.#sign = createSigner(this.#identity.privateKey, nonce, endpoints);
    this.#pendingPeer = { peerId: peer.peerId, publicKey: public_key };
    this.#sendAuth();
  }
}
