// The engines this node talks to and the models they serve: listing them, asking each model
// what it can do, and the ids peers know them by.
import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { isAbsolute, win32 } from 'node:path';

import { SERVICES } from '../../shared/models/model-status.ts';
import { KNOWN_ENGINES, detectEngines } from './engine-detection.ts';
import { engineKindOf, samplingOf } from './engine-kind.ts';
import type { EngineKind } from './engine-kind.ts';
import { Engine, EngineError } from './engine.ts';
import type { Capabilities } from './engine.ts';
import { log } from '../core/logger.ts';

// How long until a model the engine could not be asked about is asked again: the engine may be
// starting, or loading the model. Each failure in a row doubles the wait, up to the cap.
const ASK_AGAIN_MS = 2000;
const ASK_AGAIN_MAX_MS = 300_000;
// Stands where a fingerprint's kind would, for a model that has none.
const NAMED = 'name';

// The id peers know a model by. A model is its exact weights: with a fingerprint the
// id follows from it alone, so every node holding those weights derives the same id
// whatever it calls them, and the id never changes again. Without one the name is all
// there is, and equal names are taken for the same model. The two never share an id.
export const modelIdOf = (fingerprint, name?) =>
  createHash('sha256').update(fingerprint ? `${fingerprint.kind}\n${fingerprint.value}` : `${NAMED}\n${name}`).digest('hex');

// The name peers are told a model by. An engine started on a file (llama-server without
// --alias) names the model by its absolute path, which would show every peer how the owner's
// disk is laid out, user name included; the file's own name is all a peer needs.
// win32.basename splits on both separators, so it serves paths from either kind of system.
export const publicName = name => (isAbsolute(name) || win32.isAbsolute(name) ? win32.basename(name) : name);

// A model an engine serves, as the registry keeps it.
export interface EngineModel {
  model_id: string;
  former_id: string | null;
  name: string;
  fingerprint: { kind: string; value: string } | null;
  verified: boolean;
  hashing: boolean;
  facts: Record<string, any>;
  capabilities: Capabilities | null;
  // The sampling fields its engine honors (src/server/engines/engine-kind.ts); none when the engine's kind is not known.
  sampling: string[];
}

// Whether `model` reasons apart from its answer: as its engine states it (`facts.thinking`), else
// as it showed when asked (`capabilities.thinking`); null while neither has said.
export const thinks = (model: Pick<EngineModel, 'facts' | 'capabilities'>): boolean | null =>
  model.facts?.thinking ?? model.capabilities?.thinking ?? null;

// An engine and what it answered when last asked.
export interface EngineListing {
  url: string;
  engine: Engine;
  kind: EngineKind | null;
  error: string | null;
  models: EngineModel[];
}

// An engine on this machine answers at once; this bounds the wait on one that accepts and then says nothing.
const LOADED_CHECK_TIMEOUT_MS = 5000;
// What llama-server's router reports of a model it holds in memory.
const ROUTER_LOADED = 'loaded';
// Engines that keep every model they list in memory for as long as they run.
const ALWAYS_LOADED_OWNERS = ['vllm', 'llamacpp'];

// The JSON an engine answers a GET with, or null when it has no such endpoint or does not answer.
async function askEngine(url, apiKey) {
  try {
    const response = await fetch(url, { headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {}, signal: AbortSignal.timeout(LOADED_CHECK_TIMEOUT_MS), redirect: 'error' });
    if (!response.ok) {
      await response.body?.cancel();
      return null;
    }
    return await response.json();
  } catch (e) {
    if (e instanceof TypeError || e instanceof SyntaxError || e.name === 'TimeoutError') return null;
    throw e;
  }
}

// Which models the engine at `url` (its OpenAI base URL, with `apiKey` its own key) holds in memory now, as a Map from
// the name it lists a model under to true or false: empty when the engine does not say, null when it
// does not list its models at all.
//  - llama-server in router mode states each model's `status`; on its own it serves the one
//    model it loaded at start, and vLLM likewise keeps its model loaded while it runs.
//  - Ollama lists what it holds in memory at /api/ps.
//  - LM Studio lists each model's `loaded_instances` at /api/v1/models.
//  - mlx_lm.server loads a model at its first request and says nothing about it.
export async function loadedModels(url, apiKey?) {
  const api = url.replace(/\/+$/, '');
  const root = api.replace(/\/v1$/, '');
  const listed = await askEngine(`${api}/models`, apiKey);
  if (!Array.isArray(listed?.data)) return null;
  const entries = listed.data.filter(entry => typeof entry?.id === 'string');
  const answer = isLoaded => new Map(entries.map(entry => [entry.id, isLoaded(entry)]));
  if (entries.some(entry => typeof entry.status?.value === 'string')) return answer(entry => entry.status?.value === ROUTER_LOADED);
  if (entries.length && entries.every(entry => ALWAYS_LOADED_OWNERS.includes(entry.owned_by))) return answer(() => true);
  const ollama = await askEngine(`${root}/api/ps`, apiKey);
  if (Array.isArray(ollama?.models)) {
    const loaded = new Set(ollama.models.map(model => model?.name));
    return answer(entry => loaded.has(entry.id));
  }
  const lmStudio = await askEngine(`${root}/api/v1/models`, apiKey);
  if (Array.isArray(lmStudio?.models)) {
    const loaded = new Set(lmStudio.models.filter(model => model?.loaded_instances?.length).flatMap(model => [model.key, ...model.loaded_instances.map(instance => instance?.id)]));
    return answer(entry => loaded.has(entry.id));
  }
  return new Map();
}

// The engines this node is configured with and the models each one serves. A model is
// { model_id, former_id, name, fingerprint, verified, hashing, facts, capabilities }: `facts`
// is what src/server/models/model-facts.ts read of it, `verified` whether it has a fingerprint, and
// `capabilities` what it showed it can do when asked (Engine.capabilities), null until then.
// Emits `due` when a model the engine could not be asked about should be asked again.
// `keyOf(url)` is the bearer key of the engine at `url`, and `pathsOf(url)` the folders it names
// files by that the owner mapped to this machine's (`engine_paths`), both read at every refresh.
export class EngineRegistry extends EventEmitter {
  #keyOf;
  #pathsOf;
  #facts;
  #engines: EngineListing[] = []; // { url, engine, error, models }
  #asked = new Map(); // model id -> its capabilities, as found out since this node started
  #asking = new Map(); // model id -> the question in flight
  #turns = new Map(); // engine url -> the last question asked of it
  #failures = new Map(); // model id -> { inARow, timer }: questions the engine could not answer
  #closed = false;
  #refreshing = Promise.resolve();

  constructor(keyOf, facts, pathsOf) {
    super();
    this.#keyOf = keyOf;
    this.#facts = facts;
    this.#pathsOf = pathsOf;
  }

  // Asks every engine what it serves. An engine that cannot be reached is kept, with the
  // reason. `stated` is what the owner stated of models by name, as { sizes, sources, quantizations }
  // (ModelFacts.describe). One refresh runs at a time, so an older answer never replaces a newer one.
  refresh(urls, stated) {
    const refresh = () => this.#refresh(urls, stated);
    // A refresh that failed was reported to whoever asked for it, and the next one runs all the same.
    this.#refreshing = this.#refreshing.then(refresh, refresh);
    return this.#refreshing;
  }

  async #refresh(urls, stated) {
    const key = (url, name) => `${url} ${name}`;
    const before = new Map<string, EngineModel>(this.#engines.flatMap(({ url, models }) => models.map(model => [key(url, model.name), model])));
    const answered = new Map(this.#engines.map(({ url, error }) => [url, error === null]));
    this.#engines = await Promise.all(urls.map(async url => {
      const apiKey = this.#keyOf(url);
      const engine = new Engine(url, apiKey);
      try {
        const [names, kind] = await Promise.all([engine.models(), engineKindOf(url, apiKey)]);
        const facts = await this.#facts.describe({ url, apiKey, paths: this.#pathsOf(url), stated }, names);
        return { url, engine, kind, error: null, models: names.map(name => this.#model(name, facts.get(name), before.get(key(url, name)), kind)) };
      } catch (e) {
        if (!(e instanceof EngineError)) throw e;
        return { url, engine, kind: null, error: e.message, models: [] };
      }
    }));
    // An engine listed for the first time, or that started or stopped answering, is told of.
    for (const { url, error } of this.#engines) {
      if (answered.get(url) !== (error === null)) this.emit(error === null ? 'engine.up' : 'engine.down', { url, error });
    }
    for (const { url, models } of this.#engines) {
      for (const model of models) {
        const was = before.get(key(url, model.name));
        // A model that was asked while its fingerprint was being worked out is the same model now that it has one.
        if (was?.hashing && was.capabilities !== null && model.capabilities === null) await this.#learned(model, was.capabilities);
      }
    }
  }

  #model(name, { fingerprint, hashing, ...facts }, before: EngineModel | undefined, kind: EngineKind | null): EngineModel {
    const model_id = modelIdOf(fingerprint, publicName(name));
    const verified = fingerprint !== null;
    return {
      model_id,
      // The id the model went by until its fingerprint was ready. A request that left a
      // peer before the new id reached it still names this one.
      former_id: before && before.model_id !== model_id ? before.model_id : before?.former_id ?? null,
      name,
      fingerprint,
      verified,
      hashing,
      facts,
      capabilities: this.#asked.get(model_id) ?? (verified ? this.#facts.capabilities(model_id) : null),
      sampling: samplingOf(kind),
    };
  }

  // Asks each model `wanted` picks, and that has not been asked yet, what it can do: only
  // models about to be shared, because an engine loads a model to answer and may list many
  // large ones. Resolves to whether anything was learned.
  async askCapabilities(wanted) {
    const due = this.entries().filter(({ model }) => model.capabilities === null && wanted(model));
    // A model no longer due, because it is no longer to be shared or was answered some other way, is not asked again.
    for (const model_id of this.#failures.keys()) if (!due.some(({ model }) => model.model_id === model_id)) this.#forgetFailures(model_id);
    const answers = await Promise.all(due.map(({ url, engine, model }) => {
      if (!this.#asking.has(model.model_id)) {
        // An engine is asked about one model at a time: each question may load a model, and
        // an engine with a short listen backlog (mlx_lm.server) refuses connections past it.
        const ask = () => this.#ask(engine, model);
        // A question that failed was reported to whoever asked it, and the next one runs all the same.
        const turn = (this.#turns.get(url) ?? Promise.resolve()).then(ask, ask);
        this.#turns.set(url, turn);
        this.#asking.set(model.model_id, turn.finally(() => this.#asking.delete(model.model_id)));
      }
      return this.#asking.get(model.model_id);
    }));
    return answers.includes(true);
  }

  // Resolves to whether the engine gave an answer, yes or no.
  async #ask(engine, model) {
    let capabilities;
    try {
      capabilities = await engine.capabilities(model.name);
    } catch (e) {
      if (!(e instanceof EngineError)) throw e;
      this.#askAgainLater(model, e);
      return false;
    }
    this.#forgetFailures(model.model_id);
    await this.#learned(model, capabilities);
    return true;
  }

  // Whoever listens to `due` asks again only the models still to be shared, so a model the
  // owner stopped sharing meanwhile is not asked.
  #askAgainLater({ model_id, name }, e) {
    if (this.#closed) return;
    const inARow = (this.#failures.get(model_id)?.inARow ?? 0) + 1;
    const wait = Math.min(ASK_AGAIN_MS * 2 ** (inARow - 1), ASK_AGAIN_MAX_MS);
    log.warn(`[engine] could not find out what "${name}" can do, asking again in ${wait / 1000} s: ${e.message}`);
    clearTimeout(this.#failures.get(model_id)?.timer);
    const timer = setTimeout(() => this.emit('due'), wait);
    this.#failures.set(model_id, { inARow, timer });
  }

  #forgetFailures(model_id) {
    clearTimeout(this.#failures.get(model_id)?.timer);
    this.#failures.delete(model_id);
  }

  close() {
    this.#closed = true;
    for (const model_id of this.#failures.keys()) this.#forgetFailures(model_id);
  }

  async #learned({ model_id, verified }, capabilities) {
    this.#asked.set(model_id, capabilities);
    // An id that follows from a name could stand for other weights tomorrow, so only a fingerprinted model's answer is kept.
    if (verified) await this.#facts.rememberCapabilities(model_id, capabilities);
    for (const listed of this.models()) if (listed.model_id === model_id) listed.capabilities = capabilities;
  }

  // Forgets that the models with these names were found to do nothing peers could ask of
  // them, so they are asked again: an engine also refuses a model it had no memory for at that moment.
  async askAgain(names) {
    for (const model of this.models()) {
      if (model.capabilities === null || SERVICES.some(service => model.capabilities[service]) || !names.includes(model.name)) continue;
      this.#asked.delete(model.model_id);
      if (model.verified) await this.#facts.rememberCapabilities(model.model_id, null);
      model.capabilities = null;
    }
  }

  // Engines found running at their default addresses. `ownPort` is left out: this node
  // answers the same API there, and an empty µSwarm node looks just like an empty engine.
  // No key is sent: a key belongs to an engine the owner chose, and these are only candidates.
  detect(ownPort) {
    const candidates = KNOWN_ENGINES.filter(({ url }) => Number(new URL(url).port) !== ownPort);
    return detectEngines({ candidates, ownPort, discoverProcesses: true });
  }

  status() {
    return this.#engines.map(({ url, error, models }) => ({ url, error, models }));
  }

  // Every model with the engine that serves it. Two engines that hold the same weights list the same id twice.
  entries() {
    return this.#engines.flatMap(({ url, engine, models }) => models.map(model => ({ url, engine, model })));
  }

  models() {
    return this.entries().map(({ model }) => model);
  }

  // The canonical host path for a verified single-file local model, or null when unavailable.
  filePathOf(model) {
    return this.#facts.filePathOf(model?.fingerprint);
  }

  // The local file or HF/MLX snapshot directory backing a verified local model, or null.
  transferSourceOf(model) {
    return this.#facts.transferSourceOf(model?.fingerprint);
  }

  // The engine and model for a model id or name, or null; the first engine listed answers for a model two serve.
  find(reference) {
    return this.entries().find(({ model }) => model.model_id === reference || model.name === reference) ?? null;
  }
}
