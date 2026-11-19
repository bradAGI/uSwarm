import { readFile, rename, writeFile } from 'node:fs/promises';

import { DEFAULT_REFUSE_THRESHOLD } from '../lib/credits.js';
import { MAX_NICKNAME_LENGTH } from '../lib/protocol.js';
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
  // Most peer requests served at once, across all peers.
  max_concurrent: 4,
};

function isUrl(value, protocols) {
  if (typeof value !== 'string' || !URL.canParse(value)) return false;
  return protocols.includes(new URL(value).protocol);
}

const urlList = protocols => value =>
  Array.isArray(value) && value.length <= MAX_URLS && value.every(url => isUrl(url, protocols));

const positiveInteger = [v => Number.isInteger(v) && v > 0, 'Must be a positive integer'];

const RULES = {
  nickname: [v => typeof v === 'string' && v.length <= MAX_NICKNAME_LENGTH, `Must be ${MAX_NICKNAME_LENGTH} characters or less`],
  engines: [urlList(['http:', 'https:']), 'Each engine must be an http or https URL'],
  nostr_relays: [urlList(['ws:', 'wss:']), 'Each Nostr relay must be a ws or wss URL'],
  iroh_relays: [urlList(['http:', 'https:']), 'Each iroh relay must be an http or https URL'],
  refuse_threshold: [v => Number.isInteger(v) && v < 0, 'Must be a negative integer'],
  max_tokens: positiveInteger,
  max_concurrent: positiveInteger,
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

// Throws InvalidSettings unless every key in `patch` is a known setting with an acceptable value.
export function validateSettings(patch) {
  const errors = {};
  for (const [key, value] of Object.entries(patch)) {
    if (!Object.hasOwn(RULES, key)) errors[key] = 'Unknown setting';
    else if (!RULES[key][0](value)) errors[key] = RULES[key][1];
  }
  if (Object.keys(errors).length) throw new InvalidSettings(errors);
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
    validateSettings(stored);
    return new SettingsStore(path, { ...DEFAULT_SETTINGS, ...stored });
  }

  get(key) {
    return this.#values[key];
  }

  all() {
    return structuredClone(this.#values);
  }

  async update(patch) {
    validateSettings(patch);
    const next = { ...this.#values, ...structuredClone(patch) };
    // Through a rename, so a crash never leaves half a file.
    await writeFile(`${this.#path}.tmp`, JSON.stringify(next, null, 2));
    await rename(`${this.#path}.tmp`, this.#path);
    this.#values = next;
  }
}
