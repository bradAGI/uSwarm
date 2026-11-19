import { createHash } from 'node:crypto';

import { UNMETERED_REFUSAL } from '../lib/protocol.js';
import { sseEvents } from '../lib/sse.js';
import { KNOWN_ENGINES, detectEngines } from './detect.js';

const TEMPERATURE = 0; // the network's deterministic policy

const isCount = value => Number.isInteger(value) && value >= 0;

// Peers need an id that every node serving a model derives the same way from its name.
export const modelIdOf = name => createHash('sha1').update(name).digest('hex');

export class EngineError extends Error {}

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
    if (!response.ok) throw new EngineError(`${this.#baseUrl} answered ${response.status}: ${refusal.slice(0, 300)}`);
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

  async models() {
    const response = await this.#request('/models');
    let data;
    try {
      ({ data } = await response.json());
    } catch (e) {
      throw this.#failure(e);
    }
    if (!Array.isArray(data)) throw new EngineError(`${this.#baseUrl} did not list its models`);
    return data.filter(model => typeof model?.id === 'string').map(model => ({
      model_id: modelIdOf(model.id),
      name: model.id,
      // llama-server reports both; most engines report neither, and 0 stands for unknown.
      size_bytes: isCount(model.meta?.size) ? model.meta.size : 0,
      parameters: isCount(model.meta?.n_params) ? model.meta.n_params : 0,
    }));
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

// The engines this node is configured with and the models each one serves.
export class EngineRegistry {
  #apiKey;
  #engines = []; // { url, engine, error, models }

  constructor(apiKey) {
    this.#apiKey = apiKey;
  }

  // Asks every engine what it serves. An engine that cannot be reached is kept, with the reason.
  async refresh(urls) {
    this.#engines = await Promise.all(urls.map(async url => {
      const engine = new Engine(url, this.#apiKey);
      try {
        return { url, engine, error: null, models: await engine.models() };
      } catch (e) {
        if (!(e instanceof EngineError)) throw e;
        return { url, engine, error: e.message, models: [] };
      }
    }));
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

  // One entry per model; when two engines serve the same model the first listed answers for it.
  models() {
    const byId = new Map();
    for (const { models } of this.#engines) {
      for (const model of models) if (!byId.has(model.model_id)) byId.set(model.model_id, model);
    }
    return [...byId.values()];
  }

  // The engine and model for a model id or name, or null.
  find(reference) {
    for (const { engine, models } of this.#engines) {
      const model = models.find(m => m.model_id === reference || m.name === reference);
      if (model) return { engine, model };
    }
    return null;
  }
}
