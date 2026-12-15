// Asks Hugging Face what the card of a repository declares: for a model whose card is not
// on this device, and for the model a conversion names as its base, to see whether the
// two agree. This is the only place the node asks an outside service about a model, so
// it says as little as it can: the repository's name and a revision, in the URL, under a
// client name every node shares. No token is sent, whatever the environment or the
// Hugging Face cache holds, and no cookie.
//
// The question is the hub's own model information at one revision, cut down to the card:
//   GET <hub>/api/models/<repository>/revision/<revision>?expand[]=cardData
// The hub answers it with the card's front matter already parsed, for a gated repository
// too, and at the revision asked: a license the publisher changed later is not the one
// the weights held here came under, and is not read. A base model this device does not
// hold has no revision to pin, and is asked about at CURRENT_REVISION. A repository that
// moved is read where the hub redirects to, on the hub only. One that is private, or
// gone, is indistinguishable from one that never existed (the hub asks for a sign-in),
// and is a failure like any other.
//
// Every answer is input from a stranger: read up to a bound, taken only in the shapes a
// card has, and never run or shown as markup. An answer is kept for good, since a
// commit never changes, and a base model's current card is shown with the day it was
// read; a failure is kept with its reason and tried again after a wait that doubles
// each time.
import { EventEmitter } from 'node:events';
import { log } from '../core/logger.ts';

export const HUB_URL = 'https://huggingface.co';
// The revision asked for of a repository none of whose revisions this device holds.
export const CURRENT_REVISION = 'main';
// All a request says of its sender.
const CLIENT_NAME = 'sidecar';
const REQUEST_TIMEOUT_MS = 10_000;
export const MAX_CONCURRENT = 2;
// A renamed repository takes one; a second allows for a renamed owner as well.
const MAX_REDIRECTS = 2;
const REDIRECT_STATUSES = [301, 302, 307, 308];
const SIGN_IN_STATUS = 401;
const NOT_FOUND_STATUS = 404;
const RATE_LIMITED_STATUS = 429;
// The largest card data met was a few dozen kilobytes, a license text quoted in a gating prompt.
const MAX_ANSWER_BYTES = 2 ** 18;
const MAX_FIELD_LENGTH = 512;
const MAX_LIST_LENGTH = 16;
// More repositories than one machine serves, and a bound on the cache file.
const MAX_RECORDS = 1024;
export const RETRY_BASE_MS = 15 * 60_000;
export const RETRY_MAX_MS = 7 * 24 * 3_600_000;
// What a card says of the license and of what the model was made from, and how.
const CARD_FIELDS = ['license', 'license_name', 'license_link', 'base_model', 'base_model_relation'];
// `RateLimit: "api";r=<requests left>;t=<seconds until the window ends>`
const RATE_LIMIT = /;r=(\d+);t=(\d+)/;

const FAILURES = {
  signIn: 'Hugging Face asks for a sign-in, as it does for a repository that is private, deleted or was never there',
  noRevision: 'Hugging Face has the repository but no such revision of it',
  rateLimited: 'Hugging Face answered that its rate limit was reached',
  elsewhere: 'Hugging Face redirected to another site, which is not asked',
  redirects: 'Hugging Face answered with one redirect after another',
  tooLong: 'the answer was too long to be a model\'s card',
  unexpected: 'the answer is not what a model\'s information looks like',
  noAnswer: 'no answer came in time',
  unreachable: 'huggingface.co could not be reached',
};

const isObject = value => typeof value === 'object' && value !== null && !Array.isArray(value);
const isShortText = value => typeof value === 'string' && value.length <= MAX_FIELD_LENGTH;
// A card field is one string or a list of them.
const bounded = value => (isShortText(value) || (Array.isArray(value) && value.length <= MAX_LIST_LENGTH && value.every(isShortText)) ? value : null);

// What the card in the hub's model information declares, as { license, license_name,
// license_link, base_model }, each as the card has it or null. A repository without a
// card declares nothing. Null when `text` is not a model's information at all.
export function cardFromModelInfo(text) {
  let info;
  try {
    info = JSON.parse(text);
  } catch (e) {
    if (e instanceof SyntaxError) return null;
    throw e;
  }
  if (!isObject(info) || typeof info.id !== 'string') return null;
  const card = isObject(info.cardData) ? info.cardData : {};
  return Object.fromEntries(CARD_FIELDS.map(field => [field, bounded(card[field])]));
}

// How long the hub asks to be left alone, in milliseconds: zero unless it refused for
// the rate limit or the answer used up the window.
function waitAsked(response) {
  const [, left, seconds] = RATE_LIMIT.exec(response.headers.get('ratelimit') ?? '') ?? [];
  const limited = response.status === RATE_LIMITED_STATUS;
  if (!limited && left !== '0') return 0;
  const retryAfter = Number(response.headers.get('retry-after'));
  const asked = limited && retryAfter > 0 ? retryAfter : Number(seconds ?? 0);
  // A refusal that names no time is given the wait of a first failure.
  return asked > 0 ? Math.min(asked * 1000, RETRY_MAX_MS) : RETRY_BASE_MS;
}

// The body as text, or null when it is longer than any card's.
async function boundedText(response) {
  const chunks = [];
  let bytes = 0;
  for await (const chunk of response.body ?? []) {
    bytes += chunk.length;
    if (bytes > MAX_ANSWER_BYTES) return null;
    chunks.push(chunk);
  }
  return Buffer.concat(chunks).toString('utf8');
}

// What Hugging Face says the cards of repositories declare, each at one revision.
// `records` is what an earlier run learned (see `records()`), `enabled()` the owner's
// switch, read before every request, and `baseUrl` where the hub is. Emits `recorded`
// each time there is something new to keep: a card read, or a failure.
// What asking the hub for a card came to: the card, or why there is none and, for a rate
// limit, when to ask again.
export interface HubAnswer {
  card?: Record<string, any>;
  failure?: string;
  url: string;
  retryIn?: number;
}

export class HubCards extends EventEmitter {
  #baseUrl;
  #timeoutMs;
  #enabled;
  #records; // `<repository>@<commit>` -> an answer or a failure
  #pending = new Set(); // the keys waiting their turn, under way, or waiting to be tried again
  #queue = [];
  #underWay = 0;
  #pausedUntil = 0; // no request is sent before this time: the hub's rate limit
  #waking = false;
  #timers = new Set<NodeJS.Timeout>();
  #closing = new AbortController();

  constructor({ baseUrl = HUB_URL, timeoutMs = REQUEST_TIMEOUT_MS, enabled, records = {} }) {
    super();
    this.#baseUrl = baseUrl.replace(/\/+$/, '');
    this.#timeoutMs = timeoutMs;
    this.#enabled = enabled;
    this.#records = new Map(Object.entries(records));
  }

  // What the hub answered about `repo` at `revision`, a commit or CURRENT_REVISION: the
  // card, as { card, url, revision, checked_at }; the last failure to read it, as
  // { failure, url, revision, checked_at, attempts, retry_at }; or null when it was never
  // asked. Until a card is read, asking is started or left to its time, and `recorded`
  // tells of the outcome. Both names come from the local cache's directory names or from
  // a card's `base_model` that matched the shape of a repository id, which is what makes
  // them safe to put in a URL.
  cardOf(repo, revision) {
    // The hub takes a repository's name in any case, so one spelling stands for all.
    const key = `${repo.toLowerCase()}@${revision}`;
    const record = this.#records.get(key) ?? null;
    if (record?.card) return record;
    if (this.#enabled() && !this.#pending.has(key)) {
      this.#pending.add(key);
      this.#after(record ? Date.parse(record.retry_at) - Date.now() : 0, () => this.#enqueue({ key, repo, revision }));
    }
    return record;
  }

  // Everything learned so far, to be stored and given back as `records` the next time.
  records() {
    return Object.fromEntries(this.#records);
  }

  // Gives up what is under way and what was waiting.
  close() {
    this.#closing.abort();
    for (const timer of this.#timers) clearTimeout(timer);
  }

  // Runs `act` in `ms` milliseconds, or at once when that time has passed. A wait never keeps the process alive.
  #after(ms, act) {
    if (ms <= 0) return void act();
    const timer = setTimeout(() => {
      this.#timers.delete(timer);
      act();
    }, ms).unref();
    this.#timers.add(timer);
  }

  #enqueue(lookup) {
    this.#queue.push(lookup);
    this.#drain();
  }

  #drain() {
    const pause = this.#pausedUntil - Date.now();
    if (pause > 0) {
      // One wake-up serves the whole queue.
      if (this.#queue.length && !this.#waking) {
        this.#waking = true;
        this.#after(pause, () => {
          this.#waking = false;
          this.#drain();
        });
      }
      return;
    }
    while (this.#queue.length && this.#underWay < MAX_CONCURRENT) this.#run(this.#queue.shift());
  }

  async #run(lookup) {
    this.#underWay++;
    // The owner may have turned lookups off while this one waited.
    const outcome = this.#enabled() ? await this.#ask(lookup) : null;
    this.#underWay--;
    this.#pending.delete(lookup.key);
    if (outcome) this.#record(lookup, outcome);
    this.#drain();
  }

  #record({ key, repo, revision }, { card, failure, url, retryIn }: HubAnswer) {
    const now = Date.now();
    const kept = { url, revision, checked_at: new Date(now).toISOString() };
    if (card) {
      this.#keep(key, { card, ...kept });
    } else {
      const attempts = (this.#records.get(key)?.attempts ?? 0) + 1;
      // A rate limit says itself when to come back; any other failure waits twice as long each time.
      const wait = retryIn ?? Math.min(RETRY_BASE_MS * 2 ** (attempts - 1), RETRY_MAX_MS);
      this.#keep(key, { failure, ...kept, attempts, retry_at: new Date(now + wait).toISOString() });
      log.warn(`[licenses] could not look up ${repo} on Hugging Face: ${failure}`);
      // Tried again by itself, so that a node that was offline at start still learns the license.
      this.#pending.add(key);
      this.#after(wait, () => this.#enqueue({ key, repo, revision }));
    }
    this.emit('recorded');
  }

  #keep(key, record) {
    this.#records.delete(key);
    this.#records.set(key, record);
    if (this.#records.size > MAX_RECORDS) this.#records.delete(this.#records.keys().next().value);
  }

  // Resolves to { card, url } or { failure, url, retryIn }, or to null when the node is closing.
  async #ask({ repo, revision }): Promise<HubAnswer | null> {
    let url = `${this.#baseUrl}/api/models/${repo}/revision/${revision}?expand[]=cardData`;
    const { origin } = new URL(url);
    const signal = AbortSignal.any([this.#closing.signal, AbortSignal.timeout(this.#timeoutMs)]);
    try {
      for (let redirects = 0; ; redirects++) {
        const response = await fetch(url, { redirect: 'manual', signal, headers: { 'User-Agent': CLIENT_NAME, Accept: 'application/json' } });
        const wait = waitAsked(response);
        if (wait) this.#pausedUntil = Math.max(this.#pausedUntil, Date.now() + wait);
        if (REDIRECT_STATUSES.includes(response.status)) {
          await response.body?.cancel();
          if (redirects === MAX_REDIRECTS) return { failure: FAILURES.redirects, url };
          const next = new URL(response.headers.get('location') ?? '', url);
          if (next.origin !== origin) return { failure: FAILURES.elsewhere, url };
          url = next.href;
          continue;
        }
        if (!response.ok) {
          await response.body?.cancel();
          if (response.status === RATE_LIMITED_STATUS) return { failure: FAILURES.rateLimited, url, retryIn: wait };
          const known = { [SIGN_IN_STATUS]: FAILURES.signIn, [NOT_FOUND_STATUS]: FAILURES.noRevision };
          return { failure: known[response.status] ?? `Hugging Face answered ${response.status}`, url };
        }
        const text = await boundedText(response);
        if (text === null) return { failure: FAILURES.tooLong, url };
        const card = cardFromModelInfo(text);
        return card ? { card, url } : { failure: FAILURES.unexpected, url };
      }
    } catch (e) {
      if (this.#closing.signal.aborted) return null;
      if (e.name === 'TimeoutError') return { failure: FAILURES.noAnswer, url };
      // What fetch throws when nothing listens, the name does not resolve, or the connection breaks.
      if (e instanceof TypeError) return { failure: FAILURES.unreachable, url };
      throw e;
    }
  }
}
