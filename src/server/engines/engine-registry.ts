import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { isAbsolute, win32 } from 'node:path';

import { SERVICES } from '../../shared/models/model-status.ts';
import { FINISH_REASONS, UNMETERED_REFUSAL } from '../../shared/protocol/protocol.ts';
import { sseEvents } from '../../shared/protocol/sse.ts';
import { KNOWN_ENGINES, detectEngines } from './engine-detection.ts';

// How long a model may take to answer a probe: an engine may have to load the model first.
const PROBE_TIMEOUT_MS = 300_000;
const MODELS_TIMEOUT_MS = 10_000;
const MAX_ERROR_BODY_BYTES = 16_384;
const PROBE_TEXT = 'Hello';
// A 1x1 PNG: the smallest image a vision model is asked to look at.
const PROBE_IMAGE = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
const PROBE_TOOL = { type: 'function', function: { name: 'get_time', description: 'The current time', parameters: { type: 'object', properties: {} } } };
const probeChat = (content, extra = {}) => ({ path: '/chat/completions', body: { messages: [{ role: 'user', content }], max_tokens: 1, stream: true, ...extra } });
// What a model is asked, one token at most, to find out what it can do. An engine lists chat,
// embedding, speech and vision models side by side, and nothing it says about a model tells
// them apart; whether it takes tools or images depends on its template and on how the engine
// was started. So each is asked of the model itself, and a refusal is a no. Tools and images
// are asked only of a model that chats.
const PROBES = {
  chat: probeChat(PROBE_TEXT),
  completions: { path: '/completions', body: { prompt: PROBE_TEXT, max_tokens: 1, stream: true } },
  embeddings: { path: '/embeddings', body: { input: PROBE_TEXT } },
  tools: probeChat(PROBE_TEXT, { tools: [PROBE_TOOL] }),
  images: probeChat([{ type: 'text', text: PROBE_TEXT }, { type: 'image_url', image_url: { url: PROBE_IMAGE } }]),
};
const CHAT_ONLY = ['tools', 'images'];
// Answers that say the engine cannot answer yet rather than that it refuses: llama-server
// answers 503 while it loads a model, and a proxy in front of an engine 502 or 504 while it is down.
const NOT_YET_STATUSES = [408, 429, 502, 503, 504];
// How long until a model the engine could not be asked about is asked again: the engine may be
// starting, or loading the model. Each failure in a row doubles the wait, up to the cap.
const ASK_AGAIN_MS = 2000;
const ASK_AGAIN_MAX_MS = 300_000;
// Where engines put what a thinking model reasons before it answers: llama-server
// (`--reasoning-format deepseek`) and vLLM in `reasoning_content`, mlx_lm.server and Ollama in
// `reasoning`, and Ollama's own API in `thinking`.
const REASONING_FIELDS = ['reasoning_content', 'reasoning', 'thinking'];
// How engines are asked to answer without thinking. A chat template reads `enable_thinking`
// (llama-server, mlx_lm.server, vLLM), and Ollama reads `reasoning_effort`. Each engine
// ignores the field it does not know, and a model that cannot stop thinking simply thinks.
const NO_THINKING = { chat_template_kwargs: { enable_thinking: false }, reasoning_effort: 'none' };
const ENDPOINTS = { chat: '/chat/completions', completion: '/completions' };
// Stands where a fingerprint's kind would, for a model that has none.
const NAMED = 'name';

const isCount = value => Number.isInteger(value) && value >= 0;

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

// What a model can do, each found out by asking it.
export interface Capabilities {
  chat: boolean;
  completions: boolean;
  embeddings: boolean;
  tools: boolean;
  images: boolean;
}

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
}

// An engine and what it answered when last asked.
export interface EngineListing {
  url: string;
  engine: Engine;
  error: string | null;
  models: EngineModel[];
}

export class EngineError extends Error {}

// The engine was reached and would not do what it was asked.
class EngineRefusalError extends EngineError {}

// Client for one OpenAI-compatible inference server: vLLM, Ollama, llama-server, LM Studio, MLX.
// `apiKey` is that server's own bearer key, if it needs one.
export class Engine {
  #baseUrl;
  #apiKey;

  constructor(baseUrl, apiKey?) {
    this.#baseUrl = baseUrl.replace(/\/+$/, '');
    this.#apiKey = apiKey;
  }

  // Reads up to MAX_ERROR_BODY_BYTES of a non-OK response body so a misbehaving server cannot OOM us.
  async #readErrorSnippet(response) {
    if (!response.body) return '';
    const reader = response.body.getReader();
    const chunks = [];
    let received = 0;
    try {
      while (received < MAX_ERROR_BODY_BYTES) {
        const { done, value } = await reader.read();
        if (done) break;
        const take = Math.min(value.byteLength, MAX_ERROR_BODY_BYTES - received);
        chunks.push(Buffer.from(value.buffer, value.byteOffset, take));
        received += take;
      }
    } finally {
      reader.cancel().catch(() => {});
    }
    return Buffer.concat(chunks).toString('utf8');
  }

  // Resolves to the engine's response once it has answered with success; the body is still unread.
  async #request(path, body, signal) {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (this.#apiKey) headers.Authorization = `Bearer ${this.#apiKey}`;
    let response;
    let refusal;
    try {
      response = await fetch(this.#baseUrl + path, { method: body ? 'POST' : 'GET', headers, body: body && JSON.stringify(body), signal, redirect: 'error' });
      if (!response.ok) refusal = await this.#readErrorSnippet(response);
    } catch (e) {
      throw this.#failure(e, signal);
    }
    if (!response.ok) {
      // An engine that cannot answer yet has said nothing about the model it was asked of.
      const Failure = NOT_YET_STATUSES.includes(response.status) ? EngineError : EngineRefusalError;
      throw new Failure(`${this.#baseUrl} answered ${response.status}: ${refusal.slice(0, 300)}`);
    }
    return response;
  }

  // What went wrong while talking to the engine, as an EngineError. Anything else is a bug and comes back as it is.
  #failure(e, signal) {
    if (e?.name === 'TimeoutError') return new EngineError(`${this.#baseUrl} did not answer in time`);
    if (signal?.aborted) return new EngineError('The request was canceled');
    // fetch reports every network failure as a TypeError whose cause says what happened. A
    // refused connection is an AggregateError (one per address tried) whose message is empty.
    if (e instanceof TypeError) return new EngineError(`Could not reach ${this.#baseUrl}: ${(e.cause as NodeJS.ErrnoException)?.message || (e.cause as NodeJS.ErrnoException)?.code || e.message}`);
    if (e instanceof SyntaxError) return new EngineError(`${this.#baseUrl} did not answer with JSON`);
    return e;
  }

  // The names of the models the engine lists.
  async models() {
    const signal = AbortSignal.timeout(MODELS_TIMEOUT_MS);
    const response = await this.#request('/models', undefined, signal);
    let data;
    try {
      ({ data } = await response.json());
    } catch (e) {
      throw this.#failure(e, signal);
    }
    if (!Array.isArray(data)) throw new EngineError(`${this.#baseUrl} did not list its models`);
    return data.map(model => model?.id).filter(id => typeof id === 'string');
  }

  // What `model` can do, as { chat, completions, embeddings, tools, images }, each found out by
  // asking it (PROBES). Rejects with an EngineError when the engine could not be asked, which
  // says nothing about the model.
  async capabilities(model: string): Promise<Capabilities> {
    const found = {} as Capabilities;
    for (const [capability, { path, body }] of Object.entries(PROBES)) {
      found[capability] = CHAT_ONLY.includes(capability) && !found.chat ? false : await this.#answers(path, { model, ...body });
    }
    return found;
  }

  async #answers(path, body) {
    const heard = new AbortController();
    const signal = AbortSignal.any([heard.signal, AbortSignal.timeout(PROBE_TIMEOUT_MS)]);
    try {
      const response = await this.#request(path, body, signal);
      if (!body.stream) return Array.isArray((await response.json()).data);
      for await (const chunk of sseEvents(response.body)) {
        if (chunk.error) return false;
        if (Array.isArray(chunk.choices) && chunk.choices.length) return true;
      }
      return false;
    } catch (e) {
      if (e instanceof EngineRefusalError || e instanceof SyntaxError) return false;
      throw this.#failure(e, signal);
    } finally {
      // The first piece of a reply is the whole answer; the engine need not write the rest.
      heard.abort();
    }
  }

  // Answers a request (src/shared/protocol/protocol.ts) with `model`, calling `onDelta` with each piece of the
  // reply as the engine produces it: { text }, { tool_call: { index, id, name, arguments } } or
  // { embedding: { index, vector } }. Resolves to the engine's token usage and how the reply
  // ended. Aborting `signal` closes the connection, which is what makes the engine stop.
  async infer(model, { kind, thinking, ...fields }: { kind: string; thinking?: boolean; [field: string]: any }, { onDelta, signal }: { onDelta: (delta: any) => void; signal?: AbortSignal }) {
    const ended = kind === 'embedding'
      ? await this.#embed(model, fields.input, onDelta, signal)
      : await this.#generate(ENDPOINTS[kind], { model, ...fields, ...(thinking === false && NO_THINKING) }, onDelta, signal);
    const { completion_tokens, prompt_tokens } = ended.usage ?? {};
    // Billing a count the engine never gave would be billing a guess.
    if (!isCount(completion_tokens) || !isCount(prompt_tokens)) throw new EngineError(UNMETERED_REFUSAL);
    return { usage: { completion_tokens, prompt_tokens }, finish_reason: ended.finish_reason };
  }

  async #generate(path, body, onDelta, signal) {
    const response = await this.#request(path, { ...body, stream: true, stream_options: { include_usage: true } }, signal);
    let usage;
    let finish = null;
    let calledTools = false;
    try {
      for await (const chunk of sseEvents(response.body)) {
        if (chunk.error) throw new EngineError(`${this.#baseUrl} stopped the reply: ${String(chunk.error.message ?? JSON.stringify(chunk.error)).slice(0, 300)}`);
        const choice = chunk.choices?.[0];
        const text = choice?.delta?.content ?? choice?.text;
        if (typeof text === 'string' && text) onDelta({ text });
        const reasoning = REASONING_FIELDS.map(field => choice?.delta?.[field]).find(value => typeof value === 'string' && value);
        if (reasoning) onDelta({ reasoning });
        // An engine that sends whole calls at once may leave out their index.
        (Array.isArray(choice?.delta?.tool_calls) ? choice.delta.tool_calls : []).forEach(({ index, id, function: call }, position) => {
          calledTools = true;
          onDelta({ tool_call: { index: index ?? position, id, name: call?.name, arguments: call?.arguments } });
        });
        finish = choice?.finish_reason ?? finish;
        usage = chunk.usage ?? usage;
      }
    } catch (e) {
      throw this.#failure(e, signal);
    }
    // Some engines end a reply that called tools as if it had simply stopped.
    const finish_reason = calledTools && finish !== 'length' ? 'tool_calls' : FINISH_REASONS.includes(finish) ? finish : FINISH_REASONS[0];
    return { usage, finish_reason };
  }

  // The engine is asked for floats whatever the client wants: the vectors cross the wire as numbers.
  async #embed(model, input, onDelta, signal) {
    const response = await this.#request('/embeddings', { model, input, encoding_format: 'float' }, signal);
    let answer;
    try {
      answer = await response.json();
    } catch (e) {
      throw this.#failure(e, signal);
    }
    if (!Array.isArray(answer?.data)) throw new EngineError(`${this.#baseUrl} did not answer with embeddings`);
    // Embedding is reading: whatever the engine says, nothing was generated.
    const usage = answer.usage && { prompt_tokens: answer.usage.prompt_tokens, completion_tokens: 0 };
    if (isCount(usage?.prompt_tokens)) answer.data.forEach(({ index, embedding }, position) => onDelta({ embedding: { index: index ?? position, vector: embedding } }));
    return { usage, finish_reason: FINISH_REASONS[0] };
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
    this.#engines = await Promise.all(urls.map(async url => {
      const apiKey = this.#keyOf(url);
      const engine = new Engine(url, apiKey);
      try {
        const names = await engine.models();
        const facts = await this.#facts.describe({ url, apiKey, paths: this.#pathsOf(url), stated }, names);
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
        if (was?.hashing && was.capabilities !== null && model.capabilities === null) await this.#learned(model, was.capabilities);
      }
    }
  }

  #model(name, { fingerprint, hashing, ...facts }, before: EngineModel | undefined): EngineModel {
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
    console.warn(`[engine] could not find out what "${name}" can do, asking again in ${wait / 1000} s: ${e.message}`);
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
  // answers the same API there, and an empty Sidecar node looks just like an empty engine.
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
