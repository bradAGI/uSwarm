// Peer identity: an ECDSA P-256 key pair. The peer id is derived from the public
// key, and every message after `hello` is signed, so a peer cannot act under an
// id whose private key it does not hold.
const KEY_ALGORITHM = { name: 'ECDSA', namedCurve: 'P-256' };
const SIGN_ALGORITHM = { name: 'ECDSA', hash: 'SHA-256' };
const SIGNING_CONTEXT = 'sidecar-wire-v2';
const NONCE_BYTES = 16;
const PEER_ID_BYTES = 16;

const toBase64 = bytes => btoa(String.fromCharCode(...new Uint8Array(bytes)));
const fromBase64 = text => Uint8Array.from(atob(text), c => c.charCodeAt(0));
const toHex = bytes => [...new Uint8Array(bytes)].map(b => b.toString(16).padStart(2, '0')).join('');

async function peerIdOf(rawPublicKey) {
  const digest = await crypto.subtle.digest('SHA-256', rawPublicKey);
  return toHex(digest.slice(0, PEER_ID_BYTES));
}

// Browsers keep the key non-extractable: IndexedDB stores it and it can be used but
// never read. A process that persists its key to a file needs it extractable.
export const generateKeyPair = ({ extractable = false } = {}) =>
  crypto.subtle.generateKey(KEY_ALGORITHM, extractable, ['sign', 'verify']);

export async function exportKeyPair({ privateKey, publicKey }) {
  return {
    privateKey: await crypto.subtle.exportKey('jwk', privateKey),
    publicKey: await crypto.subtle.exportKey('jwk', publicKey),
  };
}

export async function importKeyPair(jwk) {
  return {
    privateKey: await crypto.subtle.importKey('jwk', jwk.privateKey, KEY_ALGORITHM, true, ['sign']),
    publicKey: await crypto.subtle.importKey('jwk', jwk.publicKey, KEY_ALGORITHM, true, ['verify']),
  };
}

export async function identityFrom({ privateKey, publicKey }) {
  const raw = await crypto.subtle.exportKey('raw', publicKey);
  return { privateKey, publicKey: toBase64(raw), peerId: await peerIdOf(raw) };
}

// Returns null when the text is not a valid P-256 public key.
export async function importPeerKey(publicKeyBase64) {
  try {
    const raw = fromBase64(publicKeyBase64);
    const key = await crypto.subtle.importKey('raw', raw, KEY_ALGORITHM, false, ['verify']);
    return { key, peerId: await peerIdOf(raw) };
  } catch (e) {
    if (e instanceof DOMException || e instanceof TypeError) return null;
    throw e;
  }
}

export const newNonce = () => toBase64(crypto.getRandomValues(new Uint8Array(NONCE_BYTES)));

// The receiver's nonce ties a signature to one connection and the sequence
// number to one position in it, so a recorded message cannot be replayed.
const signedBytes = (nonce, seq, payload) =>
  new TextEncoder().encode([SIGNING_CONTEXT, nonce, seq, payload].join('\n'));

// Signs outgoing payloads for the connection whose remote end chose `remoteNonce`.
export function createSigner(privateKey, remoteNonce) {
  let seq = 0;
  return async payload => {
    const frameSeq = ++seq;
    const signature = await crypto.subtle.sign(SIGN_ALGORITHM, privateKey, signedBytes(remoteNonce, frameSeq, payload));
    return { payload, seq: frameSeq, signature: toBase64(signature) };
  };
}

// Verifies incoming frames on the connection for which we chose `localNonce`.
// Resolves to the payload, or null for a bad signature or an out-of-order frame.
export function createVerifier(remoteKey, localNonce) {
  let lastSeq = 0;
  return async ({ payload, seq, signature }) => {
    if (seq <= lastSeq) return null;
    let signatureBytes;
    try {
      signatureBytes = fromBase64(signature);
    } catch (e) {
      if (e instanceof DOMException) return null;
      throw e;
    }
    const valid = await crypto.subtle.verify(SIGN_ALGORITHM, remoteKey, signatureBytes, signedBytes(localNonce, seq, payload));
    if (!valid) return null;
    lastSeq = seq;
    return payload;
  };
}
