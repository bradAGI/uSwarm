import { readFile, rename, writeFile } from 'node:fs/promises';

import { DEFAULT_REFUSE_THRESHOLD } from '../lib/credits.js';
import { MAX_NAME_LENGTH, MAX_NICKNAME_LENGTH } from '../lib/protocol.js';
import { DEFAULT_NOSTR_RELAYS } from './discovery.js';
import { DEFAULT_IROH_RELAYS } from './swarm.js';

const MAX_URLS = 16;
export const MAX_PRIVATE_MODELS = 256;

export const DEFAULT_SETTINGS = {
  nickname: '',
  // Base URLs of OpenAI-compatible inference servers, e.g. http://localhost:11434/v1
  engines: [],
  // Nostr relays where nodes post their addresses to find each other.
  nostr_relays: DEFAULT_NOSTR_RELAYS,
  // iroh relays that help two nodes connect and carry their traffic while they cannot connect directly.
  iroh_relays: DEFAULT_IROH_RELAYS,
  // A peer whose balance with us falls below this is refused.
  refuse_threshold: DEFAULT_REFUSE_THRESHOLD,
  // Most tokens one peer request may generate.
  max_tokens: 2048,
  // Names of models, as the engines report them, that are never offered to peers.
  private_models: [],
  // Name of a safety model one of the engines serves, asked about every peer request before it is answered. Empty for none.
  moderation_model: '',
  // Most peer requests served at once, across all peers.
  max_concurrent: 4,
  // Demand moves each model's price between these two multiples of its default price.
  price_floor: 1,
  price_ceiling: 4,
  // A peer asking more than this multiple of a model's default price is never asked.
  max_price: 4,
};

function isUrl(value, protocols) {
  if (typeof value !== 'string' || !URL.canParse(value)) return false;
  return protocols.includes(new URL(value).protocol);
}

const urlList = protocols => value =>
  Array.isArray(value) && value.length <= MAX_URLS && value.every(url => isUrl(url, protocols));

const positiveInteger = [v => Number.isInteger(v) && v > 0, 'Must be a positive integer'];
const positiveNumber = [v => Number.isFinite(v) && v > 0, 'Must be a positive number'];

const RULES = {
  nickname: [v => typeof v === 'string' && v.length <= MAX_NICKNAME_LENGTH, `Must be ${MAX_NICKNAME_LENGTH} characters or less`],
  engines: [urlList(['http:', 'https:']), 'Each engine must be an http or https URL'],
  nostr_relays: [urlList(['ws:', 'wss:']), 'Each Nostr relay must be a ws or wss URL'],
  iroh_relays: [urlList(['http:', 'https:']), 'Each iroh relay must be an http or https URL'],
  refuse_threshold: [v => Number.isInteger(v) && v < 0, 'Must be a negative integer'],
  max_tokens: positiveInteger,
  moderation_model: [v => typeof v === 'string' && v.length <= MAX_NAME_LENGTH, `Must be a model name of ${MAX_NAME_LENGTH} characters or less`],
  max_concurrent: positiveInteger,
  price_floor: positiveNumber,
  price_ceiling: positiveNumber,
  max_price: positiveNumber,
  private_models: [
    v => Array.isArray(v) && v.length <= MAX_PRIVATE_MODELS && v.every(name => typeof name === 'string'),
    `Must be a list of at most ${MAX_PRIVATE_MODELS} model names`,
  ],
};

export class InvalidSettings extends Error {
  constructor(errors) {
    super(`Invalid settings: ${Object.entries(errors).map(([key, reason]) => `${key}: ${reason}`).join('; ')}`);
    this.errors = errors;
  }
}

// Returns `current` with `patch` applied. Throws InvalidSettings unless every key in `patch` is
// a known setting with an acceptable value and the result still makes sense as a whole.
function applySettings(current, patch) {
  const errors = {};
  for (const [key, value] of Object.entries(patch)) {
    if (!Object.hasOwn(RULES, key)) errors[key] = 'Unknown setting';
    else if (!RULES[key][0](value)) errors[key] = RULES[key][1];
  }
  const next = { ...current, ...structuredClone(patch) };
  if (!Object.keys(errors).length && next.price_ceiling < next.price_floor) errors.price_ceiling = 'Must be at least price_floor';
  if (Object.keys(errors).length) throw new InvalidSettings(errors);
  return next;
}

// Settings persisted as JSON. A change is validated as a whole and saved before it takes effect.
export class SettingsStore {
  #path;
  #values;

  constructor(path, values) {
    this.#path = path;
    this.#values = values;
  }

  static async open(path) {
    let stored = {};
    try {
      stored = JSON.parse(await readFile(path, 'utf8'));
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
    }
    return new SettingsStore(path, applySettings(DEFAULT_SETTINGS, stored));
  }

  get(key) {
    return this.#values[key];
  }

  all() {
    return structuredClone(this.#values);
  }

  async update(patch) {
    const next = applySettings(this.#values, patch);
    // Through a rename, so a crash never leaves half a file.
    await writeFile(`${this.#path}.tmp`, JSON.stringify(next, null, 2));
    await rename(`${this.#path}.tmp`, this.#path);
    this.#values = next;
  }
}
