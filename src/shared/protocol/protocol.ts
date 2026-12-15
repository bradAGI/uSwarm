// The peer protocol's wire contract (`sidecar_v9`): its frames, its messages, their limits and the
// refusals matched verbatim across the wire.
//
// A connection carries two kinds of frame: one unsigned `hello` that introduces
// a peer's public key, then `signed` frames whose payload is one of the messages
// below. Everything inbound is normalized here, so the rest of the app never
// sees a peer-controlled value of the wrong type. The inference request a `request`
// message carries is read by inference-request.ts.
import {
  InvalidRequestError, MAX_EMBEDDING_DIMENSIONS, MAX_EMBEDDING_INPUTS, MAX_NAME_LENGTH, MAX_TOOL_CALLS,
  MAX_TOOL_CALL_ID_LENGTH, TOOL_NAME, bitsPerWeight, inferenceRequest, isKeyOf,
} from './inference-request.ts';
import { normalizeAddress, normalizeBinding, normalizeHash, normalizePaymentPayload, normalizePaymentRequired, normalizeSettlement } from './payment-wire.ts';
import { normalizeQuantization } from '../models/quantization.ts';
import { normalizeNonce, normalizeOffer, normalizeReceipt, normalizeReceiptIds, normalizeReceipts } from '../economy/receipts.ts';

export const EXTENSION_NAME = 'sidecar_v9';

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
// The provider's engine cannot do what the request needs with this model (tools, images, embeddings...).
export const CAPABILITY_REFUSAL = 'This node cannot do what the request needs with this model';
// The provider's owner does not let peers send it images, which its content check cannot see.
export const IMAGES_REFUSAL = 'This node does not take images from peers';

// What a request can ask of a model, and what a model has shown it can do when its engine was asked.
export const CAPABILITIES = ['chat', 'completions', 'embeddings', 'tools', 'images'];
// How a generated reply ended, in OpenAI's words.
export const FINISH_REASONS = ['stop', 'length', 'tool_calls'];

// The most bytes one frame may hold on a connection (src/server/network/swarm.ts): enough for the longest
// conversation an engine takes, and a bound on what a peer can make another hold.
export const MAX_FRAME_BYTES = 8 * 1024 * 1024;

const MAX_ID_LENGTH = 64;
const MAX_KEY_LENGTH = 256;
export const MAX_NICKNAME_LENGTH = 24;
const MAX_CATALOG_MODELS = 500;
// Engines send a few characters at a time; this only keeps one frame from growing without limit.
export const MAX_FRAGMENT_LENGTH = 16_384;
const MAX_ADDRESS_LENGTH = 1024;
const MAX_LICENSE_LENGTH = 64;

const SHA256_HEX = /^[0-9a-f]{64}$/;
// How a model's exact weights are named, and what a name of each kind looks like:
//   sha256        the SHA-256 of the one file that holds them
//   sha256-parts  for a model split over several files, the SHA-256 of their SHA-256s, one per line
//   hf-revision   a Hugging Face repository in lowercase, "@", and the commit it was downloaded at
// The kinds are separate spaces: the same weights named in two ways are two models to the network.
// A Hugging Face repository id in lowercase, as fingerprints name one. The hub takes a name in any
// case, so one spelling stands for all in a fingerprint; a catalog names a repository as it is written.
const HUB_SEGMENT = '(?!\\.\\.?$)[a-z0-9_.-]+';
const HUB_REPO = `${HUB_SEGMENT}(?:\\/${HUB_SEGMENT})?`;
const FINGERPRINT_VALUES = {
  sha256: SHA256_HEX,
  'sha256-parts': SHA256_HEX,
  'hf-revision': new RegExp(`^${HUB_REPO}@[0-9a-f]{40}$`),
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
const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const wholeCount = v => (Number.isSafeInteger(v) && v > 0 ? v : null);
// How a model's weights are stored, as src/server/models/model-facts.ts reads it.
const MODEL_FORMATS = ['gguf', 'rad', 'safetensors'];
const HUB_REPO_ID = new RegExp(`^${HUB_REPO}$`, 'i');
const hubRepo = v => (typeof v === 'string' && v.length <= MAX_NAME_LENGTH && HUB_REPO_ID.test(v) ? v : null);
// The repository a revision fingerprint names, as `repository` writes it, or null when it names another.
const servedRepo = (fingerprint, repository) => {
  const written = fingerprint?.kind === 'hf-revision' ? hubRepo(repository) : null;
  return written && fingerprint.value.startsWith(`${written.toLowerCase()}@`) ? written : null;
};
const ollamaTag = v => (typeof v === 'string' && v.length <= MAX_NAME_LENGTH && OLLAMA_TAG.test(v) ? v : null);
const modelId = v => (typeof v === 'string' && MODEL_ID.test(v) ? v : null);
// A price (src/shared/economy/pricing.ts): whole base units of credit per million tokens read and written, so both sides
// work out the same cost. Null unless both parts are there.
function price(v) {
  const [input, output] = isObject(v) ? [wholeCount(v.input), wholeCount(v.output)] : [];
  return input && output ? { input, output } : null;
}

// A fingerprint of a known kind and shape, or null.
export function normalizeFingerprint(f) {
  if (!isObject(f) || !FINGERPRINT_KINDS.includes(f.kind)) return null;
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
  if (!isObject(raw) || !isKeyOf(normalizers, raw.type)) return null;
  const body = normalizers[raw.type](raw);
  return body ? { type: raw.type, ...body } : null;
}

const STRICT_BASE64 = /^[A-Za-z0-9+/=_-]+$/;
// Canonical standard base64 of a 65-byte uncompressed P-256 public key (87 chars + '=').
const PUBLIC_KEY_BASE64 = /^[A-Za-z0-9+/]{87}=$/;

const FRAMES = {
  hello: f => {
    const public_key = typeof f.public_key === 'string' && PUBLIC_KEY_BASE64.test(f.public_key) ? f.public_key : null;
    const nonce = id(f.nonce);
    return public_key && nonce && STRICT_BASE64.test(nonce) && { public_key, nonce };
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
// the facts it read from its copy, each null when it gave none: `quantization` is how its weights
// are stored (src/shared/models/quantization.ts), as it read or its owner stated it. `active_bytes` is the part of
// `file_bytes` its engine reads for a token, so never more than that, and `context_length` the context
// in tokens the model was trained for, as its weights state it. `loaded` says whether its engine
// holds the model in memory now (null when the engine does not say), and `ollama_tag` is the
// name its Ollama pulls the model by. `format` is how the weights are stored, `converted_from`
// the Hugging Face repository the sender says they are a copy of (src/shared/models/listings.ts), with
// `source_stated` true when that is only its owner's word and nothing read from the weights, and
// `repository`, for weights served straight from one, that repository as its engine writes it.
function catalogModel(m) {
  const model_id = isObject(m) ? id(m.model_id) : null;
  const posted = model_id && price(m.price);
  if (!posted) return null;
  const fingerprint = normalizeFingerprint(m.fingerprint);
  const file_bytes = wholeCount(m.file_bytes);
  const active_bytes = wholeCount(m.active_bytes);
  return {
    model_id,
    name: text(m.name, MAX_NAME_LENGTH),
    price: posted,
    fingerprint,
    verified: fingerprint !== null,
    parameters: wholeCount(m.parameters),
    bits_per_weight: bitsPerWeight(m.bits_per_weight),
    quantization: normalizeQuantization(m.quantization),
    format: MODEL_FORMATS.includes(m.format) ? m.format : null,
    converted_from: hubRepo(m.converted_from),
    source_stated: hubRepo(m.converted_from) !== null && m.source_stated === true,
    repository: servedRepo(fingerprint, m.repository),
    file_bytes,
    active_bytes: file_bytes && active_bytes && active_bytes <= file_bytes ? active_bytes : file_bytes,
    context_length: wholeCount(m.context_length),
    declared_name: bounded(m.declared_name, MAX_NAME_LENGTH),
    license: bounded(m.license, MAX_LICENSE_LENGTH),
    loaded: typeof m.loaded === 'boolean' ? m.loaded : null,
    ollama_tag: ollamaTag(m.ollama_tag),
    capabilities: Array.isArray(m.capabilities) ? CAPABILITIES.filter(capability => m.capabilities.includes(capability)) : [],
    downloadable: m.downloadable === true,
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

const PAIRING_NONCE = /^[0-9a-f]{32}$/;
// 32 random bytes in lowercase hexadecimal: a cluster tunnel key or pairing HMAC proof.
const TUNNEL_TOKEN = /^[0-9a-f]{64}$/;
// An IPv4 address (octets 0..255) or a bracketed IPv6 one, then a port (1..65535).
const IPV4_OCTET = '(?:25[0-5]|2[0-4]\\d|1\\d\\d|[1-9]?\\d)';
const HOST_AND_PORT = new RegExp(`^(?:${IPV4_OCTET}(?:\\.${IPV4_OCTET}){3}|\\[[0-9a-f:.]+\\]):([1-9]\\d{0,4})$`, 'i');
const isHostAndPort = value => {
  const m = typeof value === 'string' && HOST_AND_PORT.exec(value);
  return Boolean(m && Number(m[1]) <= 65535 && URL.canParse(`tcp://${value}`));
};
const MAX_REASON_LENGTH = 512;
const mebibytes = v => (Number.isSafeInteger(v) && v >= 0 ? v : null);

// How much memory a cluster helper has, in MiB, as it reports it.
function memory(m) {
  if (!isObject(m)) return null;
  const [total, free] = [mebibytes(m.total_mib), mebibytes(m.free_mib)];
  return total !== null && free !== null ? { total_mib: total, free_mib: free } : null;
}

function wireRequest(raw) {
  try {
    return inferenceRequest(raw);
  } catch (e) {
    if (e instanceof InvalidRequestError) return null;
    throw e;
  }
}

// The pieces of a reply that are text: the answer, and the reasoning a thinking model writes before it.
const TEXT_DELTAS = ['text', 'reasoning'];

// One piece of a reply, as an engine produces it and as it crosses the wire: some text, some
// reasoning, part of a tool call (the first part of each names the call), or one embedding.
// Null when malformed.
export function replyDelta(m) {
  const kind = TEXT_DELTAS.find(key => Object.hasOwn(m, key));
  if (kind) {
    const text = bounded(m[kind], MAX_FRAGMENT_LENGTH);
    return text && { [kind]: text };
  }
  if (isObject(m.tool_call)) {
    const { index, id: callId, name, arguments: args } = m.tool_call;
    if (!Number.isInteger(index) || index < 0 || index >= MAX_TOOL_CALLS) return null;
    const call = {
      index,
      ...(typeof callId === 'string' && callId && { id: callId.slice(0, MAX_TOOL_CALL_ID_LENGTH) }),
      ...(typeof name === 'string' && TOOL_NAME.test(name) && { name }),
      ...(bounded(args, MAX_FRAGMENT_LENGTH) && { arguments: args }),
    };
    return Object.keys(call).length > 1 ? { tool_call: call } : null;
  }
  if (isObject(m.embedding)) {
    const { index, vector } = m.embedding;
    const valid = Number.isInteger(index) && index >= 0 && index < MAX_EMBEDDING_INPUTS && Array.isArray(vector)
      && vector.length > 0 && vector.length <= MAX_EMBEDDING_DIMENSIONS && vector.every(Number.isFinite);
    return valid ? { embedding: { index, vector } } : null;
  }
  return null;
}

// Whether a piece of a reply is one the request could have, whoever sent it.
export function deltaFits(request, delta) {
  if (delta.embedding) return request.kind === 'embedding' && delta.embedding.index < request.input.length;
  if (delta.tool_call) return Boolean(request.tools);
  if (delta.reasoning !== undefined) return request.kind === 'chat';
  return request.kind !== 'embedding';
}

// Splits a piece of a reply into pieces of the size the wire takes, dropping what it would not.
export function wireDeltas(delta) {
  const kind = TEXT_DELTAS.find(key => delta[key] !== undefined);
  const long = kind ? delta[kind] : delta.tool_call?.arguments ?? '';
  if (long.length <= MAX_FRAGMENT_LENGTH) return [replyDelta(delta)].filter(Boolean);
  const pieces = [];
  for (let at = 0; at < long.length; at += MAX_FRAGMENT_LENGTH) {
    const piece = long.slice(at, at + MAX_FRAGMENT_LENGTH);
    // The first piece of a tool call keeps its id and name; the rest carry only arguments.
    pieces.push(kind ? { [kind]: piece }
      : { tool_call: at ? { index: delta.tool_call.index, arguments: piece } : { ...delta.tool_call, arguments: piece } });
  }
  return pieces.map(replyDelta).filter(Boolean);
}

// A reply as it is put together from its pieces, on whichever side.
export class Reply {
  text = '';
  reasoning = '';
  // Running character count of everything written (reasoning + text + tool call names & arguments).
  writtenChars = 0;
  // By index: { id, name, arguments }. Indexes a sender skipped stay empty.
  toolCalls = [];
  // By the index of the input each embeds.
  embeddings = [];

  add(delta) {
    if (delta.text !== undefined) {
      this.text += delta.text;
      this.writtenChars += delta.text.length;
    } else if (delta.reasoning !== undefined) {
      this.reasoning += delta.reasoning;
      this.writtenChars += delta.reasoning.length;
    } else if (delta.tool_call) {
      const { index, id: callId, name, arguments: args } = delta.tool_call;
      const call = (this.toolCalls[index] ??= { id: null, name: '', arguments: '' });
      call.id ??= callId ?? null;
      if (name) {
        call.name += name;
        this.writtenChars += name.length;
      }
      if (args) {
        call.arguments += args;
        this.writtenChars += args.length;
      }
    } else this.embeddings[delta.embedding.index] = delta.embedding.vector;
  }

  get calls() {
    return this.toolCalls.filter(Boolean);
  }

  // What a model wrote, its reasoning and tool calls included: the engine counts every token
  // of it, so it is what a reply is billed for, and bounded by.
  get written() {
    return this.reasoning + this.text + this.calls.map(call => call.name + call.arguments).join('');
  }

  get empty() {
    return this.writtenChars === 0 && !this.toolCalls.some(Boolean) && !this.embeddings.some(Boolean);
  }
}

function normalizeGpuPool(raw) {
  if (!isObject(raw) || (raw.public !== true && raw.private !== true)) return null;
  const cached_models = Array.isArray(raw.cached_models)
    ? [...new Set<string>(raw.cached_models
        .map(v => (typeof v === 'string' ? v.trim() : ''))
        .filter(v => v.length > 0 && v.length <= MAX_NAME_LENGTH && /^[\w.-]+\/[\w.-]+$/.test(v)))]
        .slice(0, 16)
    : [];
  return {
    public: raw.public === true,
    private: raw.private === true,
    label: bounded(raw.label, MAX_NAME_LENGTH) || 'GPU',
    backend: bounded(raw.backend, 32) || 'auto',
    vram_mb: mebibytes(raw.vram_mb) || 0,
    busy: raw.busy === true,
    cached_models,
  };
}

const MESSAGES = {
  announce: m => ({ nickname: text(m.nickname, MAX_NICKNAME_LENGTH) }),
  peers: m => Array.isArray(m.peers) && {
    peers: m.peers.slice(0, MAX_EXCHANGED_PEERS).map(exchangedPeer).filter(Boolean),
  },
  catalog: m => {
    if (!Array.isArray(m.models)) return null;
    const gpu_pool = normalizeGpuPool(m.gpu_pool);
    return {
      models: [...new Map((m.models as unknown[]).slice(0, MAX_CATALOG_MODELS).map(catalogModel).filter(Boolean).map(model => [model.model_id, model] as const)).values()],
      ...(gpu_pool ? { gpu_pool } : {}),
    };
  },
  // The models the sender has been asked for, or asked for itself, that nobody served. It
  // replaces whatever the sender said before.
  wanted: m => Array.isArray(m.models) && m.models.length <= MAX_WANTED_MODELS && {
    models: [...new Map((m.models as unknown[]).map(wantedModel).filter(Boolean).map(model => [model.model_id, model] as const)).values()],
  },
  request: m => {
    const job_id = id(m.job_id);
    const model_id = id(m.model_id);
    const agreed = price(m.price);
    // Fresh for every request, so that each reply has a receipt of its own.
    const nonce = normalizeNonce(m.nonce);
    const request = job_id && model_id && agreed && nonce && wireRequest(m.request);
    return request && { job_id, model_id, price: agreed, nonce, request };
  },
  // A piece of a reply, in the order it was generated. One that is too long is dropped
  // whole, never shortened: both sides bill the text that crossed the wire.
  fragment: m => {
    const job_id = id(m.job_id);
    const delta = job_id && replyDelta(m);
    return delta && { job_id, ...delta };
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
    if (Object.hasOwn(m, 'error')) return typeof m.error === 'string' ? { job_id, error: m.error.slice(0, MAX_REASON_LENGTH) } : null;
    const usage = isObject(m.usage) ? m.usage : {};
    return {
      job_id,
      usage: {
        completion_tokens: count(usage.completion_tokens),
        prompt_tokens: count(usage.prompt_tokens),
      },
      finish_reason: FINISH_REASONS.includes(m.finish_reason) ? m.finish_reason : FINISH_REASONS[0],
    };
  },
  // How many base units of credit the sender would serve the receiver right now, for models that are not
  // sold: its credit line less what requests in flight hold. Its own claim, for the receiver to
  // show and to size a request by, never something to bill from.
  credit: m => Number.isSafeInteger(m.credit) && m.credit >= 0 && { credit: m.credit },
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
  // inside are the standard's own (src/shared/protocol/payment-wire.ts).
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
  // Between machines of one owner (src/server/cluster/cluster.ts): pairing with a code the owner read off
  // the other machine, then asking a paired helper to start or stop lending its memory. Each
  // is answered with a `cluster_reply` of the same `request_id`.
  cluster: m => {
    const request_id = id(m.request_id);
    if (!request_id) return null;
    if (m.action === 'pair') {
      const valid = typeof m.nonce === 'string' && PAIRING_NONCE.test(m.nonce)
        && typeof m.proof === 'string' && TUNNEL_TOKEN.test(m.proof);
      return valid && { request_id, action: m.action, nonce: m.nonce, proof: m.proof };
    }
    if (m.action === 'start') return typeof m.token === 'string' && TUNNEL_TOKEN.test(m.token) && { request_id, action: m.action, token: m.token };
    return m.action === 'stop' && { request_id, action: m.action };
  },
  // A refusal with its reason, or what was done: where the helper's tunnel listens and how much memory the helper has.
  cluster_reply: m => {
    const request_id = id(m.request_id);
    if (!request_id) return null;
    if (Object.hasOwn(m, 'error')) return typeof m.error === 'string' && { request_id, error: text(m.error, MAX_REASON_LENGTH) };
    const address = isHostAndPort(m.address) ? m.address : null;
    const confirm = typeof m.confirm === 'string' && TUNNEL_TOKEN.test(m.confirm) ? m.confirm : undefined;
    return { request_id, address, memory: memory(m.memory), ...(confirm && { confirm }) };
  },
  // The members of a private group, as its owner signed them (src/server/network/groups.ts). Whether the
  // signature holds is for the receiver to check against the owner's key it already holds.
  group_roster: m => {
    const roster = normalizeRoster(m.roster);
    return roster && { roster };
  },
  // Live shard-download / GPU-load progress sent by a pipeline helper to the pool head during OP_OPEN.
  pipeline_progress: m => {
    const attempt_id = id(m.attempt_id);
    const phase = ['downloading', 'loading', 'ready'].includes(m.phase) ? m.phase : null;
    if (!attempt_id || !phase) return null;
    const start_layer = Number.isSafeInteger(m.start_layer) && m.start_layer >= 0 ? m.start_layer : 0;
    const end_layer = Number.isSafeInteger(m.end_layer) && m.end_layer >= start_layer ? m.end_layer : start_layer;
    return {
      attempt_id,
      phase,
      start_layer,
      end_layer,
      done_files: count(m.done_files),
      total_files: count(m.total_files),
      bytes_done: count(m.bytes_done),
      bytes_total: count(m.bytes_total),
      bps: count(m.bps),
    };
  },
  // Tells a helper to abort an in-flight OP_OPEN (shard download or weight load) immediately when
  // the pool head stops or switches models so the GPU frees up right away.
  pipeline_cancel: m => {
    if (!m.attempt_id) return { attempt_id: '' };
    const attempt_id = id(m.attempt_id);
    return attempt_id ? { attempt_id } : null;
  },
};

// The members of a private group as its owner signed them, as a message or an invite carries
// them, or null. The signature is not checked here.
export function normalizeRoster(raw) {
  const { group_id, version, members, signature: signed } = isObject(raw) ? raw : {};
  const signature = bounded(signed, MAX_KEY_LENGTH);
  const valid = typeof group_id === 'string' && HEX_ID.test(group_id) && Number.isSafeInteger(version) && version > 0 && signature
    && Array.isArray(members) && members.length <= MAX_GROUP_MEMBERS && members.every(member => typeof member === 'string' && HEX_ID.test(member))
    && new Set(members).size === members.length;
  return valid ? { group_id, version, members, signature } : null;
}

// The messages peers send each other, typed from what their normalizers above keep, so a
// message's type here is exactly what a receiving node accepts of it. The `type` strings cross
// the wire and must never change.
export type MessageType = keyof typeof MESSAGES;
export const MESSAGE_TYPES = Object.freeze(Object.keys(MESSAGES)) as readonly MessageType[];
type Accepted<T extends (raw: any) => unknown> = Exclude<ReturnType<T>, false | null | undefined | 0 | ''>;
// One message, or (with no type named) any of them: `PeerMessage<'request'>`, `PeerMessage`.
export type PeerMessage<T extends MessageType = MessageType> = T extends MessageType ? { type: T } & Accepted<(typeof MESSAGES)[T]> : never;

// The two frames a message travels in: an unsigned `hello`, then `signed` ones (wire-session.ts).
export type FrameType = keyof typeof FRAMES;
export type PeerFrame<T extends FrameType = FrameType> = T extends FrameType ? { type: T } & Accepted<(typeof FRAMES)[T]> : never;

// Both return the normalized value, or null when the input is malformed or of an unknown type.
export const parseFrame = (json: unknown): PeerFrame | null => normalize(FRAMES, json);
export const parseMessage = (json: unknown): PeerMessage | null => normalize(MESSAGES, json);
