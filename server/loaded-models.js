import { EventEmitter } from 'node:events';

import { loadedModels } from './engines.js';

// Engines send no event when they load or unload a model, so they are asked this often, and
// again whenever their models are listed. A model loaded or unloaded meanwhile shows late by up to this much.
// An engine that answered without saying what is loaded is asked only when models are listed: a request
// that learns nothing would still keep awake an engine that sleeps when nobody uses it.
export const LOADED_CHECK_MS = 30_000;

// Which of this node's models are loaded in an engine's memory right now: the ones that
// answer without first spending seconds or minutes reading their weights. Emits `changed`
// when that changes for any model. `keyOf(url)` is the bearer key of the engine at `url`.
export class LoadedModels extends EventEmitter {
  #registry;
  #keyOf;
  #timer;
  #loaded = new Map(); // model id -> true, false, or null when no engine serving it says
  #silent = new Set(); // URLs of engines that answered without saying what is loaded
  #checking = Promise.resolve();

  constructor({ registry, keyOf, intervalMs = LOADED_CHECK_MS }) {
    super();
    this.#registry = registry;
    this.#keyOf = keyOf;
    this.#timer = setInterval(() => this.#queue(url => !this.#silent.has(url)), intervalMs);
    this.#timer.unref();
  }

  // Whether a model of this node is loaded: true, false, or null when its engine cannot say.
  of(model) {
    return this.#loaded.get(model.model_id) ?? null;
  }

  // Asks every engine afresh.
  check() {
    return this.#queue(() => true);
  }

  // Checks run one at a time, so an older answer never replaces a newer one.
  #queue(asks) {
    const check = () => this.#check(asks);
    // A check that failed was reported to whoever asked for it, and the next one runs all the same.
    this.#checking = this.#checking.then(check, check);
    return this.#checking;
  }

  close() {
    clearInterval(this.#timer);
  }

  // Asks the engines whose URL `asks` accepts. One that is not asked is one that does not say what is loaded.
  async #check(asks) {
    const answers = await Promise.all(this.#registry.status().map(async engine => ({ engine, loaded: asks(engine.url) ? await loadedModels(engine.url, this.#keyOf(engine.url)) : new Map() })));
    this.#silent = new Set(answers.filter(({ loaded }) => loaded?.size === 0).map(({ engine }) => engine.url));
    const now = new Map();
    // Two engines may hold the same weights: the model is loaded if either has it in memory.
    for (const { engine, loaded } of answers) {
      for (const model of engine.models) {
        const here = loaded?.get(model.name) ?? null;
        const before = now.get(model.model_id);
        now.set(model.model_id, before === true || here === true ? true : before === false || here === false ? false : null);
      }
    }
    const changed = now.size !== this.#loaded.size || [...now].some(([id, loaded]) => this.#loaded.get(id) !== loaded);
    this.#loaded = now;
    if (changed) this.emit('changed');
  }
}
