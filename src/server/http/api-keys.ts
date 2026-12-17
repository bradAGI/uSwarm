// The owner's API keys: what lets people the owner chose use this node's API from elsewhere
// (the keyed listener in src/server/http/http-server.ts). A key is a random secret shown once when it is made;
// the node keeps only its SHA-256, which is enough for a secret of 256 random bits: nobody can
// guess one, so nothing slower is needed to stop a guess being checked. Each key carries its
// own limits and is counted per UTC day, in `api-keys.json` in the data directory.
import { createHash, randomBytes, randomUUID, timingSafeEqual } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { readFile, rename, writeFile } from 'node:fs/promises';

import { ACTIVITY_PERIODS, dayOf } from '../../shared/economy/activity.ts';
import { MAX_NAME_LENGTH } from '../../shared/protocol/inference-request.ts';
import { UswarmError } from '../core/uswarm-error.ts';
import type { ErrorCode } from '../core/error-codes.ts';
import { log } from '../core/logger.ts';

const KEY_PREFIX = 'sk-uswarm-';
const SECRET_BYTES = 32;
// How much of a key the page shows, so its owner can tell keys apart: a few characters of the secret, which leave it unguessable.
const SHOWN_CHARACTERS = 4;
// Revoked keys stay listed with what they used until a new key needs their place.
export const MAX_KEYS = 64;
// Usage is kept for as many days as the Activity view shows.
export const USAGE_DAYS = Math.max(...ACTIVITY_PERIODS);
const SHOWN_PERIOD_DAYS = 30;
const MAX_KEY_NAME_LENGTH = 64;
const MAX_ALLOWED_MODELS = 64;
const MINUTE_MS = 60_000;
const DAY_MS = 86_400_000;
// A burst of requests is one write.
const SAVE_DELAY_MS = 1_000;
const OWNER_ONLY = 0o600;
const NO_USAGE = Object.freeze({ requests: 0, prompt_tokens: 0, completion_tokens: 0, credits: 0 });
// Every limit a key can have; null, or left out, for none.
const LIMITS = {
  requests_per_minute: v => Number.isSafeInteger(v) && v > 0,
  tokens_per_day: v => Number.isSafeInteger(v) && v > 0,
  // Base units of credit per million tokens, read or written: no peer that asks more is asked for this key.
  max_price_per_million: v => Number.isSafeInteger(v) && v > 0,
  // The model names a request may ask for, as the API's `model` field names them.
  models: v => Array.isArray(v) && v.length > 0 && v.length <= MAX_ALLOWED_MODELS && v.every(name => typeof name === 'string' && name.length > 0 && name.length <= MAX_NAME_LENGTH),
};
const NO_LIMITS = Object.freeze(Object.fromEntries(Object.keys(LIMITS).map(limit => [limit, null])));

// A key or a request through one that is refused, with the HTTP status that says why. A request
// over a limit is told in `retryAfter` how many seconds to wait.
const CODE_OF_STATUS: Record<number, ErrorCode> = { 401: 'invalid_api_key', 403: 'model_not_allowed', 404: 'not_found', 409: 'too_many_keys', 429: 'rate_limited' };

export class ApiKeyError extends UswarmError {
  declare retryAfter: number | null;
  constructor(status, message, retryAfter = null) {
    super(message, { status, code: CODE_OF_STATUS[status] ?? 'invalid_request' });
    this.retryAfter = retryAfter;
  }
}

const hashOf = secret => createHash('sha256').update(secret).digest();
const isMap = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const isUsage = v => isMap(v) && Object.keys(NO_USAGE).every(field => Number.isSafeInteger(v[field]) && v[field] >= 0);
const sum = rows => rows.reduce((total, row) => Object.fromEntries(Object.keys(NO_USAGE).map(field => [field, total[field] + row[field]])), { ...NO_USAGE });

function limitsOf(limits = {}) {
  if (!isMap(limits)) throw new ApiKeyError(400, 'limits must be an object');
  for (const [limit, value] of Object.entries(limits)) {
    if (!Object.hasOwn(LIMITS, limit)) throw new ApiKeyError(400, `${limit} is not a limit a key can have: ${Object.keys(LIMITS).join(', ')}`);
    if (value !== null && !LIMITS[limit](value)) {
      throw new ApiKeyError(400, limit === 'models'
        ? `models must be a list of 1 to ${MAX_ALLOWED_MODELS} model names, or null for every model`
        : `${limit} must be a whole number ${limit === 'max_price_per_million' ? 'of base units of credit ' : ''}above 0, or null for no limit`);
    }
  }
  return { ...NO_LIMITS, ...limits };
}

// A key as stored, or null when it does not hold up.
function storedKey(v) {
  const valid = isMap(v) && typeof v.id === 'string' && typeof v.name === 'string' && typeof v.prefix === 'string' && Number.isSafeInteger(v.created_at)
    && (v.hash === null || (typeof v.hash === 'string' && /^[0-9a-f]{64}$/.test(v.hash)));
  if (!valid) return null;
  try {
    // A key stored before its last use was recorded has none yet.
    const lastUsed = Number.isSafeInteger(v.last_used_at) && v.last_used_at > 0 ? v.last_used_at : null;
    return { id: v.id, name: v.name, prefix: v.prefix, created_at: v.created_at, last_used_at: lastUsed, hash: v.hash, limits: limitsOf(v.limits) };
  } catch (e) {
    if (e instanceof ApiKeyError) return null;
    throw e;
  }
}

export class ApiKeys extends EventEmitter {
  #path;
  #keys; // in the order they were made
  #usage; // key id -> Map(day -> usage)
  #recent = new Map(); // key id -> times of the requests admitted in the last minute; on this run's clock, never kept
  #reserved = new Map(); // `${key.id} ${day}` -> tokens held for in-flight requests today
  #timer = null;
  #saving = Promise.resolve();

  constructor(path, keys, usage) {
    super();
    this.#path = path;
    this.#keys = keys;
    this.#usage = usage;
  }

  // A file that does not parse stops the node, as a broken settings file does: dropping it would
  // quietly forget its owner's keys. A key or a day that does not hold up is dropped with one logged line.
  static async open(path) {
    let stored = { keys: [], usage: {} };
    try {
      stored = JSON.parse(await readFile(path, 'utf8'));
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
    }
    const keys = (Array.isArray(stored.keys) ? stored.keys : []).map(storedKey).filter(Boolean).slice(-MAX_KEYS);
    const usage = new Map(keys.map(key => [key.id, new Map(Object.entries(stored.usage?.[key.id] ?? {}).filter(([day, used]) => /^\d{4}-\d{2}-\d{2}$/.test(day) && isUsage(used)))]));
    const dropped = (stored.keys?.length ?? 0) - keys.length;
    if (dropped) log.warn(`[api keys] dropped ${dropped} stored keys that do not hold up`);
    return new ApiKeys(path, keys, usage);
  }

  // Makes a key named `name` with `limits` (each optional). Resolves to { id, key }; the key is
  // never shown again. Past MAX_KEYS the oldest revoked key makes room.
  async create({ name, limits }: { name?: string; limits?: any } = {}) {
    if (typeof name !== 'string' || !name.trim() || name.length > MAX_KEY_NAME_LENGTH) throw new ApiKeyError(400, `name must be 1 to ${MAX_KEY_NAME_LENGTH} characters`);
    const checked = limitsOf(limits);
    if (this.#keys.length >= MAX_KEYS) {
      const oldestRevoked = this.#keys.find(key => key.hash === null);
      if (!oldestRevoked) throw new ApiKeyError(409, `There are ${MAX_KEYS} keys already: revoke one first`);
      this.#keys = this.#keys.filter(key => key !== oldestRevoked);
      this.#usage.delete(oldestRevoked.id);
    }
    const secret = `${KEY_PREFIX}${randomBytes(SECRET_BYTES).toString('base64url')}`;
    const key = {
      id: randomUUID(), name: name.trim(), prefix: `${secret.slice(0, KEY_PREFIX.length + SHOWN_CHARACTERS)}…`,
      created_at: Date.now(), last_used_at: null, hash: hashOf(secret).toString('hex'), limits: checked,
    };
    this.#keys.push(key);
    this.#usage.set(key.id, new Map());
    await this.#write();
    this.emit('changed');
    return { id: key.id, key: secret };
  }

  // Revokes a key: from now on it opens nothing, and only what it used is kept.
  async revoke(id) {
    const key = this.#keys.find(held => held.id === id);
    if (!key) throw new ApiKeyError(404, 'No such key');
    key.hash = null;
    this.#recent.delete(id);
    await this.#write();
    this.emit('changed');
  }

  // The key `secret` is, as { id, limits }. Every key held is compared, each in constant time, so
  // how long this takes says nothing of how close a guess came.
  authenticate(secret) {
    const presented = hashOf(typeof secret === 'string' ? secret : '');
    let found = null;
    for (const key of this.#keys) {
      if (key.hash !== null && timingSafeEqual(presented, Buffer.from(key.hash, 'hex'))) found = key;
    }
    if (!found) throw new ApiKeyError(401, 'Invalid API key');
    return { id: found.id, limits: found.limits };
  }

  // Enforces only the per-minute request limit (used for lightweight read endpoints like GET /v1/models).
  admitRate(key, now = Date.now()) {
    const perMinute = key.limits.requests_per_minute;
    if (perMinute === null) return this.#markUsed(key.id, now);
    const recent = (this.#recent.get(key.id) ?? []).filter(at => at > now - MINUTE_MS);
    if (recent.length >= perMinute) {
      throw new ApiKeyError(429, `This key may make ${perMinute} requests a minute`, Math.ceil((recent[recent.length - perMinute] + MINUTE_MS - now) / 1000));
    }
    this.#recent.set(key.id, [...recent, now]);
    this.#markUsed(key.id, now);
  }

  // Lets a request through `key` in, within its requests a minute and its tokens a day, and counts
  // it. Refused requests are not counted, so they hold nothing up.
  admit(key, now = Date.now()) {
    const perMinute = key.limits.requests_per_minute;
    const recent = (this.#recent.get(key.id) ?? []).filter(at => at > now - MINUTE_MS);
    if (perMinute !== null && recent.length >= perMinute) {
      throw new ApiKeyError(429, `This key may make ${perMinute} requests a minute`, Math.ceil((recent[recent.length - perMinute] + MINUTE_MS - now) / 1000));
    }
    this.#assertDayLeft(key, now);
    if (perMinute !== null) this.#recent.set(key.id, [...recent, now]);
    this.#markUsed(key.id, now);
    this.#count(key.id, now, { requests: 1 });
  }

  // Refuses a request through `key` that names a model the key may not use. `names` are the
  // model the request asks for and its fallbacks; a key limited to some models must name one.
  assertModels(key, names) {
    const allowed = key.limits.models;
    if (!allowed) return;
    if (names.includes(undefined)) throw new ApiKeyError(403, 'This key may use only the models it names, so the request must name one');
    const refused = names.find(name => !allowed.includes(name));
    if (refused !== undefined) throw new ApiKeyError(403, `This key may not use the model "${refused}"`);
  }

  // The most tokens a reply may still have today under the key's limit, or null when it has none.
  // Throws ApiKeyError (429) when none are left, which requests admitted together can bring about.
  replyTokensLeft(key, now = Date.now()) {
    this.#assertDayLeft(key, now);
    const perDay = key.limits.tokens_per_day;
    return perDay === null ? null : perDay - this.#tokensOn(key.id, dayOf(now));
  }

  // Reserves tokens for an in-flight request so concurrent calls (or huge prompts) on one key
  // cannot bypass `tokens_per_day`. Accepts either `{ prompt, reply }` or a plain token count.
  // Returns `{ left, release }` where `left` is the cap for `max_tokens` (or null when unlimited).
  reserveTokens(key, wanted, now = Date.now()) {
    const left = this.replyTokensLeft(key, now);
    if (left === null) return { left: null, release: () => {} };
    const day = dayOf(now);
    const bucket = `${key.id} ${day}`;
    let hold;
    let replyCap = left;
    if (wanted && typeof wanted === 'object') {
      const prompt = Math.max(0, wanted.prompt ?? 0);
      const reply = Math.max(0, wanted.reply ?? 0);
      const retryAfter = Math.ceil((DAY_MS - (now % DAY_MS)) / 1000);
      if (reply > 0) {
        replyCap = left - prompt;
        if (replyCap < 1) {
          throw new ApiKeyError(429, `This key has ${left} tokens left today, which is not enough for this prompt`, retryAfter);
        }
        hold = prompt + Math.min(reply, replyCap);
      } else {
        if (prompt > left) {
          throw new ApiKeyError(429, `This key has ${left} tokens left today, which is not enough for this request`, retryAfter);
        }
        hold = Math.max(1, prompt);
      }
    } else {
      hold = Math.max(1, Math.min(left, wanted || left));
    }
    this.#reserved.set(bucket, (this.#reserved.get(bucket) ?? 0) + hold);
    let freed = false;
    return {
      left: replyCap,
      release: () => {
        if (freed) return;
        freed = true;
        const next = (this.#reserved.get(bucket) ?? 0) - hold;
        if (next > 0) this.#reserved.set(bucket, next);
        else this.#reserved.delete(bucket);
      },
    };
  }

  // Counts what a request through key `id` used: tokens read and written, and credits spent on peers.
  used(id, { prompt_tokens, completion_tokens, credits }, now = Date.now()) {
    this.#count(id, now, { prompt_tokens, completion_tokens, credits });
  }

  // Every key as the page shows it, newest first: never the key nor its hash.
  list(now = Date.now()) {
    const today = dayOf(now);
    const since = dayOf(now - (SHOWN_PERIOD_DAYS - 1) * DAY_MS);
    return this.#keys.map(({ id, name, prefix, created_at, last_used_at, hash, limits }) => {
      const days = this.#usage.get(id);
      return {
        id, name, prefix, created_at, last_used_at, revoked: hash === null, limits,
        today: { ...NO_USAGE, ...days.get(today) },
        last_30_days: sum([...days].filter(([day]) => day >= since && day <= today).map(([, used]) => used)),
      };
    }).reverse();
  }

  // Resolves once every count so far is on disk.
  close() {
    if (this.#timer) this.#write();
    return this.#saving.catch(() => {});
  }

  #assertDayLeft(key, now) {
    const perDay = key.limits.tokens_per_day;
    if (perDay !== null && this.#tokensOn(key.id, dayOf(now)) >= perDay) {
      throw new ApiKeyError(429, `This key has used its ${perDay} tokens for the day (UTC)`, Math.ceil((DAY_MS - (now % DAY_MS)) / 1000));
    }
  }

  #tokensOn(id, day) {
    const used = this.#usage.get(id)?.get(day) ?? NO_USAGE;
    return used.prompt_tokens + used.completion_tokens + (this.#reserved.get(`${id} ${day}`) ?? 0);
  }

  // Notes when a key last let a request in; kept with the next write.
  #markUsed(id, now) {
    const key = this.#keys.find(held => held.id === id);
    if (!key) return;
    key.last_used_at = now;
    this.#timer ??= setTimeout(() => this.#write().catch(e => log.error(`[api keys] could not save ${this.#path}:`, e.message)), SAVE_DELAY_MS).unref();
  }

  #count(id, now, added) {
    const days = this.#usage.get(id);
    if (!days) return;
    const day = dayOf(now);
    const used = { ...NO_USAGE, ...days.get(day) };
    for (const [field, amount] of Object.entries(added)) used[field] += amount;
    days.set(day, used);
    // Days past those kept go as a new one comes.
    const oldest = dayOf(now - (USAGE_DAYS - 1) * DAY_MS);
    for (const kept of days.keys()) if (kept < oldest) days.delete(kept);
    this.emit('changed');
    this.#timer ??= setTimeout(() => this.#write().catch(e => log.error(`[api keys] could not save ${this.#path}:`, e.message)), SAVE_DELAY_MS).unref();
  }

  // Chained so writes land in order, and through a rename so a crash never leaves half a file.
  #write() {
    clearTimeout(this.#timer);
    this.#timer = null;
    const write = async () => {
      const usage = Object.fromEntries([...this.#usage].map(([id, days]) => [id, Object.fromEntries(days)]));
      await writeFile(`${this.#path}.tmp`, JSON.stringify({ keys: this.#keys, usage }), { mode: OWNER_ONLY, flush: true });
      await rename(`${this.#path}.tmp`, this.#path);
    };
    this.#saving = this.#saving.then(write, write);
    return this.#saving;
  }
}
