// Wire format of the Sidecar inference extension.
//
// A connection carries two kinds of frame: one unsigned `hello` that introduces
// a peer's public key, then `signed` frames whose payload is one of the messages
// below. Everything inbound is normalized here, so the rest of the app never
// sees a peer-controlled value of the wrong type.
export const EXTENSION_NAME = 'sidecar_v2';
export const CHAT_ROLES = ['system', 'user', 'assistant'];

const MAX_ID_LENGTH = 64;
const MAX_KEY_LENGTH = 256;
const MAX_NICKNAME_LENGTH = 24;
const MAX_NAME_LENGTH = 256;
const MAX_URL_LENGTH = 2048;
const MAX_CATALOG_MODELS = 500;
const MAX_LEADERBOARD_ENTRIES = 1000;
const MAX_CHAT_MESSAGES = 256;

const bounded = (v, max) => (typeof v === 'string' && v.length > 0 && v.length <= max ? v : null);
const id = v => bounded(v, MAX_ID_LENGTH);
const text = (v, max) => (typeof v === 'string' ? v.slice(0, max) : '');
const count = v => (Number.isFinite(v) && v >= 0 ? v : 0);
const httpUrl = v => (typeof v === 'string' && v.length <= MAX_URL_LENGTH && /^https?:\/\//.test(v) ? v : null);
const infoHash = v => (typeof v === 'string' && /^[0-9a-f]{40}$/.test(v) ? v : null);
const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const empty = () => ({});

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

function catalogModel(m) {
  const model_id = isObject(m) ? id(m.model_id) : null;
  return model_id && {
    model_id,
    name: text(m.name, MAX_NAME_LENGTH),
    size_bytes: count(m.size_bytes),
    source_url: httpUrl(m.source_url),
    can_infer: m.can_infer === true,
    // The peer holds the file and has the memory to load it when asked.
    can_load: m.can_load === true,
    license: text(m.license, MAX_ID_LENGTH) || 'unknown',
    // Set while the peer is sharing the model's file.
    torrent_id: infoHash(m.torrent_id),
  };
}

function leaderboardEntry(e) {
  const peer_id = isObject(e) ? id(e.peer_id) : null;
  return peer_id && { peer_id, served_to_me: count(e.served_to_me) };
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
  interested: empty,
  not_interested: empty,
  choke: empty,
  unchoke: empty,
  announce: m => ({
    nickname: text(m.nickname, MAX_NICKNAME_LENGTH),
    can_infer: m.can_infer === true,
    model_id: id(m.model_id),
  }),
  catalog: m => Array.isArray(m.models) && {
    models: m.models.slice(0, MAX_CATALOG_MODELS).map(catalogModel).filter(Boolean),
    free_memory_bytes: count(m.free_memory_bytes),
  },
  request: m => {
    const job_id = id(m.job_id);
    const model_id = id(m.model_id);
    const messages = chatMessages(m.messages);
    const valid = job_id && model_id && messages && Number.isInteger(m.max_tokens) && m.max_tokens > 0;
    return valid && { job_id, model_id, messages, max_tokens: m.max_tokens };
  },
  // Sent ahead of a response when the provider has to load the model first.
  loading: m => {
    const job_id = id(m.job_id);
    return job_id && { job_id };
  },
  response: m => {
    const job_id = id(m.job_id);
    if (!job_id) return null;
    if (typeof m.error === 'string') return { job_id, error: m.error };
    if (typeof m.output_text !== 'string') return null;
    const usage = isObject(m.usage) ? m.usage : {};
    return {
      job_id,
      output_text: m.output_text,
      usage: {
        completion_tokens: count(usage.completion_tokens),
        prompt_tokens: count(usage.prompt_tokens),
      },
    };
  },
  leaderboard: m => ({
    entries: (Array.isArray(m.entries) ? m.entries : [])
      .slice(0, MAX_LEADERBOARD_ENTRIES).map(leaderboardEntry).filter(Boolean),
    my_total_served: count(m.my_total_served),
  }),
};

// Both return the normalized value, or null when the input is malformed or of an unknown type.
export const parseFrame = json => normalize(FRAMES, json);
export const parseMessage = json => normalize(MESSAGES, json);
