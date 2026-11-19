import { createHash } from 'node:crypto';
import { isAbsolute, win32 } from 'node:path';

import { UNMETERED_REFUSAL } from '../lib/protocol.js';
import { sseEvents } from '../lib/sse.js';
import { KNOWN_ENGINES, detectEngines } from './detect.js';

const TEMPERATURE = 0; // the network's deterministic policy
// What a model is asked to find out whether it chats at all, and how long it may take to
// answer: an engine may have to load the model first.
const CHAT_PROBE = [{ role: 'user', content: 'Hello' }];
const CHAT_PROBE_TIMEOUT_MS = 300_000;
// Stands where a fingerprint's kind would, for a model that has none.
const NAMED = 'name';

const isCount = value => Number.isInteger(value) && value >= 0;

// The id peers know a model by. A model is its exact weights: with a fingerprint the
// id follows from it alone, so every node holding those weights derives the same id
// whatever it calls them, and the id never changes again. Without one the name is all
// there is, and equal names are taken for the same model. The two never share an id.
export const modelIdOf = (fingerprint, name) =>
  createHash('sha256').update(fingerprint ? `${fingerprint.kind}\n${fingerprint.value}` : `${NAMED}\n${name}`).digest('hex');

// The name peers are told a model by. An engine started on a file (llama-server without
// --alias) names the model by its absolute path, which would show every peer how the owner's
// disk is laid out, user name included; the file's own name is all a peer needs.
// win32.basename splits on both separators, so it serves paths from either kind of system.
export const publicName = name => (isAbsolute(name) || win32.isAbsolute(name) ? win32.basename(name) : name);

export class EngineError extends Error {}

// The engine was reached and would not do what it was asked.
class EngineRefusal extends EngineError {}

// Client for one OpenAI-compatible inference server: vLLM, Ollama, llama-server, LM Studio, MLX.
export class Engine {
  #baseUrl;
  #apiKey;

  constructor(baseUrl, apiKey) {
    this.#baseUrl = baseUrl.replace(/\/+$/, '');
    this.#apiKey = apiKey;
  }

  // Resolves to the engine's response once it has answered with success; the body is still unread.
  async #request(path, body, signal) {
    const headers = { 'Content-Type': 'application/json' };
    if (this.#apiKey) headers.Authorization = `Bearer ${this.#apiKey}`;
    let response;
    let refusal;
    try {
      response = await fetch(this.#baseUrl + path, { method: body ? 'POST' : 'GET', headers, body: body && JSON.stringify(body), signal });
      if (!response.ok) refusal = await response.text();
    } catch (e) {
      throw this.#failure(e, signal);
    }
    if (!response.ok) throw new EngineRefusal(`${this.#baseUrl} answered ${response.status}: ${refusal.slice(0, 300)}`);
    return response;
  }

  // What went wrong while talking to the engine, as an EngineError. Anything else is a bug and comes back as it is.
  #failure(e, signal) {
    if (signal?.aborted) return new EngineError('The request was canceled');
    // fetch reports every network failure as a TypeError whose cause says what happened.
    if (e instanceof TypeError) return new EngineError(`Could not reach ${this.#baseUrl}: ${e.cause?.message ?? e.message}`);
    if (e instanceof SyntaxError) return new EngineError(`${this.#baseUrl} did not answer with JSON`);
    return e;
  }

  // The names of the models the engine lists.
  async models() {
    const response = await this.#request('/models');
    let data;
    try {
      ({ data } = await response.json());
    } catch (e) {
      throw this.#failure(e);
    }
    if (!Array.isArray(data)) throw new EngineError(`${this.#baseUrl} did not list its models`);
    return data.map(model => model?.id).filter(id => typeof id === 'string');
  }

  // Whether `model` answers a chat, found out by asking it for one token: an engine lists
  // speech, embedding and other models beside the ones that chat, and nothing it says
  // about a model tells them apart. Rejects with an EngineError when the engine could not
  // be asked, which says nothing about the model.
  async answersChat(model) {
    const heard = new AbortController();
    const signal = AbortSignal.any([heard.signal, AbortSignal.timeout(CHAT_PROBE_TIMEOUT_MS)]);
    try {
      const response = await this.#request('/chat/completions', { model, messages: CHAT_PROBE, max_tokens: 1, temperature: TEMPERATURE, stream: true }, signal);
      for await (const chunk of sseEvents(response.body)) {
        if (chunk.error) return false;
        if (Array.isArray(chunk.choices) && chunk.choices.length) return true;
      }
      return false;
    } catch (e) {
      if (e instanceof EngineRefusal || e instanceof SyntaxError) return false;
      throw this.#failure(e, signal);
    } finally {
      // The first piece of a reply is the whole answer; the engine need not write the rest.
      heard.abort();
    }
  }

  // Generates a reply, calling `onText` with each piece of text as the engine produces it, and
  // resolves to the whole text and the engine's token usage. Aborting `signal` closes the
  // connection, which is what makes the engine stop generating.
  async chat(model, messages, maxTokens, { onText, signal } = {}) {
    const response = await this.#request('/chat/completions', {
      model, messages, max_tokens: maxTokens, temperature: TEMPERATURE, stream: true, stream_options: { include_usage: true },
    }, signal);
    let text = '';
    let usage;
    try {
      for await (const chunk of sseEvents(response.body)) {
        if (chunk.error) throw new EngineError(`${this.#baseUrl} stopped the reply: ${chunk.error.message ?? JSON.stringify(chunk.error)}`);
        const piece = chunk.choices?.[0]?.delta?.content;
        if (piece) {
          text += piece;
          onText?.(piece);
        }
        usage = chunk.usage ?? usage;
      }
    } catch (e) {
      throw this.#failure(e, signal);
    }
    const { completion_tokens, prompt_tokens } = usage ?? {};
    // Billing a count the engine never gave would be billing a guess.
    if (!isCount(completion_tokens) || !isCount(prompt_tokens)) throw new EngineError(UNMETERED_REFUSAL);
    return { text, usage: { completion_tokens, prompt_tokens } };
  }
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
    const response = await fetch(url, { headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {}, signal: AbortSignal.timeout(LOADED_CHECK_TIMEOUT_MS) });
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

// Which models the engine at `url` (its OpenAI base URL) holds in memory now, as a Map from
// the name it lists a model under to true or false; null when the engine does not say.
//  - llama-server in router mode states each model's `status`; on its own it serves the one
//    model it loaded at start, and vLLM likewise keeps its model loaded while it runs.
//  - Ollama lists what it holds in memory at /api/ps.
//  - LM Studio lists each model's `loaded_instances` at /api/v1/models.
//  - mlx_lm.server loads a model at its first request and says nothing about it.
export async function loadedModels(url, apiKey) {
  const api = url.replace(/\/+$/, '');
  const root = api.replace(/\/v1$/, '');
  const listed = await askEngine(`${api}/models`, apiKey);
  const entries = Array.isArray(listed?.data) ? listed.data.filter(entry => typeof entry?.id === 'string') : [];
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
  return null;
}

// The engines this node is configured with and the models each one serves. A model is
// { model_id, former_id, name, fingerprint, verified, hashing, facts, can_chat }: `facts`
// is what server/model-facts.js read of it, `verified` whether it has a fingerprint, and
// `can_chat` whether it answered a chat, null until it has been asked.
export class EngineRegistry {
  #apiKey;
  #facts;
  #engines = []; // { url, engine, error, models }
  #asked = new Map(); // model id -> whether it answered a chat, as found out since this node started
  #asking = new Map(); // model id -> the question in flight
  #refreshing = Promise.resolve();

  constructor(apiKey, facts) {
    this.#apiKey = apiKey;
    this.#facts = facts;
  }

  // Asks every engine what it serves. An engine that cannot be reached is kept, with the
  // reason. One refresh runs at a time, so an older answer never replaces a newer one.
  refresh(urls) {
    const refresh = () => this.#refresh(urls);
    // A refresh that failed was reported to whoever asked for it, and the next one runs all the same.
    this.#refreshing = this.#refreshing.then(refresh, refresh);
    return this.#refreshing;
  }

  async #refresh(urls) {
    const key = (url, name) => `${url} ${name}`;
    const before = new Map(this.#engines.flatMap(({ url, models }) => models.map(model => [key(url, model.name), model])));
    this.#engines = await Promise.all(urls.map(async url => {
      const engine = new Engine(url, this.#apiKey);
      try {
        const names = await engine.models();
        const facts = await this.#facts.describe({ url, apiKey: this.#apiKey }, names);
        return { url, engine, error: null, models: names.map(name => this.#model(name, facts.get(name), before.get(key(url, name)))) };
      } catch (e) {
        if (!(e instanceof EngineError)) throw e;
        return { url, engine, error: e.message, models: [] };
      }
    }));
    for (const { url, models } of this.#engines) {
      for (const model of models) {
        const was = before.get(key(url, model.name));
        // A model that was asked while its fingerprint was being worked out is the same model now that it has one.
        if (was?.hashing && was.can_chat !== null && model.can_chat === null) await this.#learned(model, was.can_chat);
      }
    }
  }

  #model(name, { fingerprint, hashing, ...facts }, before) {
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
      can_chat: this.#asked.get(model_id) ?? (verified ? this.#facts.chatAbility(model_id) : null),
    };
  }

  // Asks each model `wanted` picks, and that has not been asked yet, whether it can chat:
  // only models about to be shared, because an engine loads a model to answer and may
  // list many large ones. Resolves to whether anything was learned.
  async askToChat(wanted) {
    const due = this.entries().filter(({ model }) => model.can_chat === null && wanted(model));
    const answers = await Promise.all(due.map(({ engine, model }) => {
      if (!this.#asking.has(model.model_id)) {
        this.#asking.set(model.model_id, this.#ask(engine, model).finally(() => this.#asking.delete(model.model_id)));
      }
      return this.#asking.get(model.model_id);
    }));
    return answers.includes(true);
  }

  // Resolves to whether the engine gave an answer, yes or no.
  async #ask(engine, model) {
    let able;
    try {
      able = await engine.answersChat(model.name);
    } catch (e) {
      if (!(e instanceof EngineError)) throw e;
      console.warn(`[engine] could not find out whether "${model.name}" can chat: ${e.message}`);
      return false;
    }
    await this.#learned(model, able);
    return true;
  }

  async #learned({ model_id, verified }, able) {
    this.#asked.set(model_id, able);
    // An id that follows from a name could stand for other weights tomorrow, so only a fingerprinted model's answer is kept.
    if (verified) await this.#facts.rememberChatAbility(model_id, able);
    for (const listed of this.models()) if (listed.model_id === model_id) listed.can_chat = able;
  }

  // Forgets that the models with these names would not chat, so they are asked again:
  // an engine also refuses a model it had no memory for at that moment.
  async askAgain(names) {
    for (const model of this.models()) {
      if (model.can_chat !== false || !names.includes(model.name)) continue;
      this.#asked.delete(model.model_id);
      if (model.verified) await this.#facts.rememberChatAbility(model.model_id, null);
      model.can_chat = null;
    }
  }

  // Engines found running at their default addresses. `ownPort` is left out: this node
  // answers the same API there, and an empty Sidecar node looks just like an empty engine.
  detect(ownPort) {
    const candidates = KNOWN_ENGINES.filter(({ url }) => Number(new URL(url).port) !== ownPort);
    return detectEngines({ candidates, apiKey: this.#apiKey });
  }

  status() {
    return this.#engines.map(({ url, error, models }) => ({ url, error, models }));
  }

  // Every model with the engine that serves it. Two engines that hold the same weights list the same id twice.
  entries() {
    return this.#engines.flatMap(({ engine, models }) => models.map(model => ({ engine, model })));
  }

  models() {
    return this.entries().map(({ model }) => model);
  }

  // The engine and model for a model id or name, or null; the first engine listed answers for a model two serve.
  find(reference) {
    return this.entries().find(({ model }) => model.model_id === reference || model.name === reference) ?? null;
  }
}
