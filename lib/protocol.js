// Wire format of the mt_infer extension. Every inbound message is normalized
// here, so the rest of the app never sees a peer-controlled value of the wrong type.
const MAX_ID_LENGTH = 64;
const MAX_NICKNAME_LENGTH = 24;
const MAX_NAME_LENGTH = 256;
const MAX_URL_LENGTH = 2048;
const MAX_CATALOG_MODELS = 500;
const MAX_LEADERBOARD_ENTRIES = 1000;

const id = v => (typeof v === 'string' && v.length > 0 && v.length <= MAX_ID_LENGTH ? v : null);
const text = (v, max) => (typeof v === 'string' ? v.slice(0, max) : '');
const count = v => (Number.isFinite(v) && v >= 0 ? v : 0);
const httpUrl = v => (typeof v === 'string' && v.length <= MAX_URL_LENGTH && /^https?:\/\//.test(v) ? v : null);
const nickname = v => text(v, MAX_NICKNAME_LENGTH);
const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const empty = () => ({});

function announce(m) {
  const peer_id = id(m.peer_id);
  return peer_id && {
    peer_id,
    nickname: nickname(m.nickname),
    can_infer: m.can_infer === true,
    model_id: id(m.model_id),
  };
}

function catalogModel(m) {
  const model_id = isObject(m) ? id(m.model_id) : null;
  return model_id && {
    model_id,
    name: text(m.name, MAX_NAME_LENGTH),
    size_bytes: count(m.size_bytes),
    source_url: httpUrl(m.source_url),
    can_infer: m.can_infer === true,
    license: text(m.license, MAX_ID_LENGTH) || 'unknown',
  };
}

function leaderboardEntry(e) {
  const peer_id = isObject(e) ? id(e.peer_id) : null;
  return peer_id && { peer_id, served_to_me: count(e.served_to_me), nickname: nickname(e.nickname) };
}

const NORMALIZERS = {
  announce,
  announce_ack: announce,
  catalog_request: empty,
  interested: empty,
  not_interested: empty,
  choke: empty,
  unchoke: empty,
  catalog: m => Array.isArray(m.models) && {
    nickname: nickname(m.nickname),
    models: m.models.slice(0, MAX_CATALOG_MODELS).map(catalogModel).filter(Boolean),
  },
  request: m => {
    const job_id = id(m.job_id);
    const model_id = id(m.model_id);
    const valid = job_id && model_id && typeof m.prompt === 'string' && m.prompt.length > 0
      && Number.isInteger(m.max_tokens) && m.max_tokens > 0;
    return valid && { job_id, model_id, prompt: m.prompt, max_tokens: m.max_tokens };
  },
  response: m => {
    const job_id = id(m.job_id);
    if (!job_id) return null;
    if (typeof m.error === 'string') return { job_id, error: m.error };
    if (typeof m.output_text !== 'string') return null;
    const usage = isObject(m.usage_est) ? m.usage_est : {};
    return {
      job_id,
      output_text: m.output_text,
      usage_est: {
        completion_tokens: count(usage.completion_tokens),
        prompt_tokens: count(usage.prompt_tokens),
      },
    };
  },
  ack: m => ({ model_id: id(m.model_id), completion_tokens: count(m.completion_tokens) }),
  leaderboard: m => ({
    nickname: nickname(m.nickname),
    entries: (Array.isArray(m.entries) ? m.entries : [])
      .slice(0, MAX_LEADERBOARD_ENTRIES).map(leaderboardEntry).filter(Boolean),
    my_total_served: count(m.my_total_served),
  }),
};

// Returns the normalized message, or null when it is malformed or of an unknown type.
export function parseMessage(json) {
  let raw;
  try {
    raw = JSON.parse(json);
  } catch (e) {
    if (e instanceof SyntaxError) return null;
    throw e;
  }
  if (!isObject(raw) || !Object.hasOwn(NORMALIZERS, raw.type)) return null;
  const body = NORMALIZERS[raw.type](raw);
  return body ? { type: raw.type, ...body } : null;
}
