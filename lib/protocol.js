// Wire format of the Sidecar inference extension.
//
// A connection carries two kinds of frame: one unsigned `hello` that introduces
// a peer's public key, then `signed` frames whose payload is one of the messages
// below. Everything inbound is normalized here, so the rest of the app never
// sees a peer-controlled value of the wrong type.
import { normalizeAddress, normalizeBinding, normalizeHash, normalizePaymentPayload, normalizePaymentRequired, normalizeSettlement } from './payment-wire.js';
import { normalizeNonce, normalizeOffer, normalizeReceipt, normalizeReceiptIds, normalizeReceipts } from './receipts.js';

export const EXTENSION_NAME = 'sidecar_v5';
export const CHAT_ROLES = ['system', 'user', 'assistant'];

// Reasons a provider sends as a response's `error`. They are sent verbatim, so
// the asking side can tell them from any other failure.
export const BUSY_REFUSAL = 'Serving as many peer requests as this node allows at once';
export const CREDIT_REFUSAL = 'This request could take your balance below the credit limit';
export const PRICE_REFUSAL = 'This model no longer costs what the request offers';
// Ends a reply whose engine never said how many tokens it generated: neither side bills it.
export const UNMETERED_REFUSAL = 'The inference server did not report token usage';
// The asking peer has left too many receipts unsigned, so nothing it is served could be shown to anyone else.
export const COUNTERSIGN_REFUSAL = 'This node stopped serving you because receipts it offered you came back unsigned';
// The provider's content check declined the conversation. It says nothing of why: another provider may judge otherwise.
export const CONTENT_REFUSAL = 'This node declined the request after checking its content';

const MAX_ID_LENGTH = 64;
const MAX_KEY_LENGTH = 256;
export const MAX_NICKNAME_LENGTH = 24;
export const MAX_NAME_LENGTH = 256;
const MAX_CATALOG_MODELS = 500;
const MAX_CHAT_MESSAGES = 256;
// Engines send a few characters at a time; this only keeps one frame from growing without limit.
export const MAX_FRAGMENT_LENGTH = 16_384;
const MAX_ADDRESS_LENGTH = 1024;
const MAX_LICENSE_LENGTH = 64;
// No format stores a weight in more bits than this.
const MAX_BITS_PER_WEIGHT = 64;

const SHA256_HEX = /^[0-9a-f]{64}$/;
// How a model's exact weights are named, and what a name of each kind looks like:
//   sha256        the SHA-256 of the one file that holds them
//   sha256-parts  for a model split over several files, the SHA-256 of their SHA-256s, one per line
//   hf-revision   a Hugging Face repository in lowercase, "@", and the commit it was downloaded at
// The kinds are separate spaces: the same weights named in two ways are two models to the network.
const FINGERPRINT_VALUES = {
  sha256: SHA256_HEX,
  'sha256-parts': SHA256_HEX,
  'hf-revision': /^[a-z0-9_.-]+(?:\/[a-z0-9_.-]+)?@[0-9a-f]{40}$/,
};
export const FINGERPRINT_KINDS = Object.keys(FINGERPRINT_VALUES);
const MAX_FINGERPRINT_LENGTH = 256;
// Addresses taken from one peer-exchange message; a bound on the dials one message can start.
export const MAX_EXCHANGED_PEERS = 16;
// Models one `wanted` message may name; a longer list is refused whole.
export const MAX_WANTED_MODELS = 32;
const MODEL_ID = /^[0-9a-f]{64}$/;
// How Ollama names a model to pull: an optional registry and namespace, the model, and a tag.
const OLLAMA_TAG = /^[a-z0-9][a-z0-9._\/-]*(?::[a-z0-9][a-z0-9._-]*)?$/i;
// Peers one private group can list.
export const MAX_GROUP_MEMBERS = 256;
const HEX_ID = /^[0-9a-f]{32}$/;

const bounded = (v, max) => (typeof v === 'string' && v.length > 0 && v.length <= max ? v : null);
const id = v => bounded(v, MAX_ID_LENGTH);
const text = (v, max) => (typeof v === 'string' ? v.slice(0, max) : '');
const count = v => (Number.isFinite(v) && v >= 0 ? v : 0);
// Credits per token: whole and exact, so both sides multiply to the same number.
const price = v => (Number.isSafeInteger(v) && v > 0 ? v : null);
const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const wholeCount = v => (Number.isSafeInteger(v) && v > 0 ? v : null);
const bitsPerWeight = v => (Number.isFinite(v) && v > 0 && v <= MAX_BITS_PER_WEIGHT ? v : null);
const ollamaTag = v => (typeof v === 'string' && v.length <= MAX_NAME_LENGTH && OLLAMA_TAG.test(v) ? v : null);
const modelId = v => (typeof v === 'string' && MODEL_ID.test(v) ? v : null);

// A fingerprint of a known kind and shape, or null.
export function normalizeFingerprint(f) {
  if (!isObject(f) || !Object.hasOwn(FINGERPRINT_VALUES, f.kind)) return null;
  const value = bounded(f.value, MAX_FINGERPRINT_LENGTH);
  return value && FINGERPRINT_VALUES[f.kind].test(value) ? { kind: f.kind, value } : null;
}

function parseJson(json) {
  try {
    return JSON.parse(json);
  } catch (e) {
    if (e instanceof SyntaxError) return null;
    throw e;
  }
}

function normalize(normalizers, json) {
  const raw = parseJson(json);
  if (!isObject(raw) || !Object.hasOwn(normalizers, raw.type)) return null;
  const body = normalizers[raw.type](raw);
  return body ? { type: raw.type, ...body } : null;
}

const FRAMES = {
  hello: f => {
    const public_key = bounded(f.public_key, MAX_KEY_LENGTH);
    const nonce = id(f.nonce);
    return public_key && nonce && { public_key, nonce };
  },
  signed: f => {
    const signature = bounded(f.signature, MAX_KEY_LENGTH);
    const valid = signature && typeof f.payload === 'string' && Number.isSafeInteger(f.seq) && f.seq > 0;
    return valid && { payload: f.payload, seq: f.seq, signature };
  },
};

// A model the peer says it answers for, at the price it posts. Without a usable price it is
// not listed. Everything else in an entry is that peer's claim and nothing here checks it:
// the fingerprint of the weights it says it serves (`verified` is whether it gave one), and
// the facts it read from its copy, each null when it gave none. `loaded` says whether its engine
// holds the model in memory now (null when the engine does not say), and `ollama_tag` is the
// name its Ollama pulls the model by.
function catalogModel(m) {
  const model_id = isObject(m) ? id(m.model_id) : null;
  const posted = model_id && price(m.price);
  if (!posted) return null;
  const fingerprint = normalizeFingerprint(m.fingerprint);
  return {
    model_id,
    name: text(m.name, MAX_NAME_LENGTH),
    price: posted,
    fingerprint,
    verified: fingerprint !== null,
    parameters: wholeCount(m.parameters),
    bits_per_weight: bitsPerWeight(m.bits_per_weight),
    file_bytes: wholeCount(m.file_bytes),
    declared_name: bounded(m.declared_name, MAX_NAME_LENGTH),
    license: bounded(m.license, MAX_LICENSE_LENGTH),
    loaded: typeof m.loaded === 'boolean' ? m.loaded : null,
    ollama_tag: ollamaTag(m.ollama_tag),
  };
}

// A model the sender says is asked for and nobody serves it: its id, and whatever the sender
// knows of how to find it. All of it is a claim.
function wantedModel(m) {
  const model_id = isObject(m) ? modelId(m.model_id) : null;
  return model_id && {
    model_id,
    name: bounded(m.name, MAX_NAME_LENGTH),
    fingerprint: normalizeFingerprint(m.fingerprint),
    ollama_tag: ollamaTag(m.ollama_tag),
  };
}

// Where another peer can be reached, as the sender reports it. Nothing here is trusted until a connection proves it.
function exchangedPeer(p) {
  const peer_id = isObject(p) ? id(p.peer_id) : null;
  const address = peer_id && bounded(p.address, MAX_ADDRESS_LENGTH);
  return address && { peer_id, address };
}

const MAX_PAIRING_CODE_LENGTH = 32;
// 32 random bytes in lowercase hexadecimal: the key of a cluster tunnel (server/cluster-tunnel.js).
const TUNNEL_TOKEN = /^[0-9a-f]{64}$/;
// An IPv4 address or a bracketed IPv6 one, then a port: something to dial, and nothing else.
const HOST_AND_PORT = /^(?:\d{1,3}(?:\.\d{1,3}){3}|\[[0-9a-f:.]+\]):\d{1,5}$/i;
const MAX_REASON_LENGTH = 512;
const mebibytes = v => (Number.isSafeInteger(v) && v >= 0 ? v : null);

// How much memory a cluster helper has, in MiB, as it reports it.
function memory(m) {
  if (!isObject(m)) return null;
  const [total, free] = [mebibytes(m.total_mib), mebibytes(m.free_mib)];
  return total !== null && free !== null ? { total_mib: total, free_mib: free } : null;
}

// Chat messages in the OpenAI shape. Returns null unless every message is well formed.
export function chatMessages(value) {
  if (!Array.isArray(value) || value.length === 0 || value.length > MAX_CHAT_MESSAGES) return null;
  const messages = value.map(m =>
    isObject(m) && CHAT_ROLES.includes(m.role) && typeof m.content === 'string'
      ? { role: m.role, content: m.content }
      : null);
  return messages.every(Boolean) ? messages : null;
}

const MESSAGES = {
  announce: m => ({ nickname: text(m.nickname, MAX_NICKNAME_LENGTH) }),
  peers: m => Array.isArray(m.peers) && {
    peers: m.peers.slice(0, MAX_EXCHANGED_PEERS).map(exchangedPeer).filter(Boolean),
  },
  catalog: m => Array.isArray(m.models) && {
    models: m.models.slice(0, MAX_CATALOG_MODELS).map(catalogModel).filter(Boolean),
  },
  // The models the sender has been asked for, or asked for itself, that nobody served. It
  // replaces whatever the sender said before.
  wanted: m => Array.isArray(m.models) && m.models.length <= MAX_WANTED_MODELS && {
    models: [...new Map(m.models.map(wantedModel).filter(Boolean).map(model => [model.model_id, model])).values()],
  },
  request: m => {
    const job_id = id(m.job_id);
    const model_id = id(m.model_id);
    const messages = chatMessages(m.messages);
    const agreed = price(m.price);
    // Fresh for every request, so that each reply has a receipt of its own.
    const nonce = normalizeNonce(m.nonce);
    const valid = job_id && model_id && messages && agreed && nonce && Number.isInteger(m.max_tokens) && m.max_tokens > 0;
    return valid && { job_id, model_id, messages, max_tokens: m.max_tokens, price: agreed, nonce };
  },
  // A piece of a reply, in the order it was generated. One that is too long is dropped
  // whole, never shortened: both sides bill the text that crossed the wire.
  fragment: m => {
    const job_id = id(m.job_id);
    const piece = bounded(m.text, MAX_FRAGMENT_LENGTH);
    return job_id && piece && { job_id, text: piece };
  },
  // The asking side no longer wants the reply.
  cancel: m => {
    const job_id = id(m.job_id);
    return job_id && { job_id };
  },
  // Ends a reply: with the engine's token usage when all of it was sent, else with the reason.
  response: m => {
    const job_id = id(m.job_id);
    if (!job_id) return null;
    if (Object.hasOwn(m, 'error')) return typeof m.error === 'string' ? { job_id, error: m.error } : null;
    const usage = isObject(m.usage) ? m.usage : {};
    return {
      job_id,
      usage: {
        completion_tokens: count(usage.completion_tokens),
        prompt_tokens: count(usage.prompt_tokens),
      },
    };
  },
  // After a reply that cost something: the provider's signed record of it, for the asking side to check and sign.
  receipt_offer: m => {
    const job_id = id(m.job_id);
    const offer = normalizeOffer(m.offer);
    return job_id && offer && { job_id, offer };
  },
  // The offer back with the asking side's signature. Neither signature has been checked yet.
  receipt_signed: m => {
    const job_id = id(m.job_id);
    const receipt = normalizeReceipt(m.receipt);
    return job_id && receipt && { job_id, receipt };
  },
  // Receipts travel in three steps: a peer names some it holds, is asked for the ones
  // the other lacks, and sends those. All three are refused whole when over their limit.
  receipt_summary: m => {
    const ids = normalizeReceiptIds(m.ids);
    return ids && { ids };
  },
  receipt_request: m => {
    const ids = normalizeReceiptIds(m.ids);
    return ids && { ids };
  },
  receipt_batch: m => {
    const receipts = normalizeReceipts(m.receipts);
    return receipts && { receipts };
  },
  // Payments, for a provider that takes them and an asker that makes them. The x402 objects
  // inside are the standard's own (lib/payment-wire.js).
  // Sent ahead of a refusal for lack of credit: what credit the provider sells and on what
  // terms, with the binding that shows the wallet to be paid is the provider's.
  payment_required: m => {
    const job_id = id(m.job_id);
    const required = normalizePaymentRequired(m.required);
    const binding = normalizeBinding(m.binding);
    return job_id && required && binding && { job_id, required, binding };
  },
  // The asker's signed payment for credit it was offered.
  payment: m => {
    const payload = normalizePaymentPayload(m.payload);
    return payload && { payload };
  },
  // What became of the payment whose transfer authorization carries `nonce`.
  payment_response: m => {
    const nonce = normalizeHash(m.nonce);
    const settlement = normalizeSettlement(m.settlement);
    return nonce && settlement && { nonce, settlement };
  },
  // Asks what became of a payment whose answer never arrived; answered with a `payment_response`.
  payment_query: m => {
    const payer = normalizeAddress(m.payer);
    const nonce = normalizeHash(m.nonce);
    return payer && nonce && { payer, nonce };
  },
  // Between machines of one owner (server/cluster.js): pairing with a code the owner read off
  // the other machine, then asking a paired helper to start or stop lending its memory. Each
  // is answered with a `cluster_reply` of the same `request_id`.
  cluster: m => {
    const request_id = id(m.request_id);
    if (!request_id) return null;
    if (m.action === 'pair') {
      const code = bounded(m.code, MAX_PAIRING_CODE_LENGTH);
      return code && { request_id, action: m.action, code };
    }
    if (m.action === 'start') return typeof m.token === 'string' && TUNNEL_TOKEN.test(m.token) && { request_id, action: m.action, token: m.token };
    return m.action === 'stop' && { request_id, action: m.action };
  },
  // A refusal with its reason, or what was done: where the helper's tunnel listens and how much memory the helper has.
  cluster_reply: m => {
    const request_id = id(m.request_id);
    if (!request_id) return null;
    if (Object.hasOwn(m, 'error')) return typeof m.error === 'string' && { request_id, error: text(m.error, MAX_REASON_LENGTH) };
    const address = typeof m.address === 'string' && HOST_AND_PORT.test(m.address) ? m.address : null;
    return { request_id, address, memory: memory(m.memory) };
  },
  // The members of a private group, as its owner signed them (server/groups.js). Whether the
  // signature holds is for the receiver to check against the owner's key it already holds.
  group_roster: m => {
    const roster = isObject(m.roster) ? m.roster : {};
    const { group_id, version, members } = roster;
    const signature = bounded(roster.signature, MAX_KEY_LENGTH);
    const valid = typeof group_id === 'string' && HEX_ID.test(group_id) && Number.isSafeInteger(version) && version > 0 && signature
      && Array.isArray(members) && members.length <= MAX_GROUP_MEMBERS && members.every(member => typeof member === 'string' && HEX_ID.test(member))
      && new Set(members).size === members.length;
    return valid && { roster: { group_id, version, members, signature } };
  },
};

// Both return the normalized value, or null when the input is malformed or of an unknown type.
export const parseFrame = json => normalize(FRAMES, json);
export const parseMessage = json => normalize(MESSAGES, json);
