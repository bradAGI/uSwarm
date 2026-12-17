// Client for one OpenAI-compatible inference server (vLLM, Ollama, llama-server, LM Studio,
// MLX, radiance): lists its models, asks a model what it can do, and streams a reply.
import { FINISH_REASONS, UNMETERED_REFUSAL } from '../../shared/protocol/protocol.ts';
import { sseEvents } from '../../shared/protocol/sse-events.ts';
import { UswarmError } from '../core/uswarm-error.ts';
import type { ErrorCode } from '../core/error-codes.ts';

// How long a model may take to answer a probe: an engine may have to load the model first.
const PROBE_TIMEOUT_MS = 300_000;
const MODELS_TIMEOUT_MS = 10_000;
const MAX_ERROR_BODY_BYTES = 16_384;
const PROBE_TEXT = 'Hello';
// A 1x1 PNG: the smallest image a vision model is asked to look at.
const PROBE_IMAGE = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
const PROBE_TOOL = { type: 'function', function: { name: 'get_time', description: 'The current time', parameters: { type: 'object', properties: {} } } };
// Enough tokens for a model that reasons to begin its reasoning: an engine keeps back the tag that opens it.
const THINKING_PROBE_TOKENS = 16;
const probeChat = (content, extra = {}) => ({ path: '/chat/completions', body: { messages: [{ role: 'user', content }], max_tokens: 1, stream: true, ...extra } });
// What a model is asked, one token at most, to find out what it can do. An engine lists chat,
// embedding, speech and vision models side by side, and nothing it says about a model tells
// them apart; whether it takes tools or images depends on its template and on how the engine
// was started. So each is asked of the model itself, and a refusal is a no. Tools and images
// are asked only of a model that chats. `thinking` is whether the model's first words are
// reasoning written apart from its answer (REASONING_FIELDS).
const PROBES = {
  chat: probeChat(PROBE_TEXT),
  completions: { path: '/completions', body: { prompt: PROBE_TEXT, max_tokens: 1, stream: true } },
  embeddings: { path: '/embeddings', body: { input: PROBE_TEXT } },
  tools: probeChat(PROBE_TEXT, { tools: [PROBE_TOOL] }),
  images: probeChat([{ type: 'text', text: PROBE_TEXT }, { type: 'image_url', image_url: { url: PROBE_IMAGE } }]),
  thinking: probeChat(PROBE_TEXT, { max_tokens: THINKING_PROBE_TOKENS }),
};
const CHAT_ONLY = ['tools', 'images', 'thinking'];
// Answers that say the engine cannot answer yet rather than that it refuses: llama-server
// answers 503 while it loads a model, and a proxy in front of an engine 502 or 504 while it is down.
const NOT_YET_STATUSES = [408, 429, 502, 503, 504];
// Where engines put what a thinking model reasons before it answers: llama-server
// (`--reasoning-format deepseek`) and vLLM in `reasoning_content`, mlx_lm.server and Ollama in
// `reasoning`, and Ollama's own API in `thinking`.
const REASONING_FIELDS = ['reasoning_content', 'reasoning', 'thinking'];
// How engines are asked to answer without thinking. A chat template reads `enable_thinking`
// (llama-server, mlx_lm.server, vLLM), and Ollama reads `reasoning_effort`. Some engines
// (such as vLLM with Mistral tokenizers or strict reasoning_effort validation) return 400
// instead of ignoring unsupported fields; we step down to whichever form the engine accepts,
// down to omitting both so a model that cannot stop thinking simply thinks.
const NO_THINKING_ATTEMPTS: readonly Record<string, any>[] = [
  { chat_template_kwargs: { enable_thinking: false }, reasoning_effort: 'none' },
  { reasoning_effort: 'none' },
  {},
];
const NO_THINKING_REJECTED = /chat_template|reasoning_effort/i;
const ENDPOINTS = { chat: '/chat/completions', completion: '/completions' };
const isCount = value => Number.isInteger(value) && value >= 0;

// What a model can do, each found out by asking it.
export interface Capabilities {
  chat: boolean;
  completions: boolean;
  embeddings: boolean;
  tools: boolean;
  images: boolean;
  thinking: boolean;
}

export class EngineError extends UswarmError {
  static status = 502;
  static code: ErrorCode = 'engine_failed';
}

// The engine was reached and would not do what it was asked.
class EngineRefusalError extends EngineError {
  static code: ErrorCode = 'engine_refused';
}

// Client for one OpenAI-compatible inference server: vLLM, Ollama, llama-server, LM Studio, MLX.
// `apiKey` is that server's own bearer key, if it needs one.
export class Engine {
  #baseUrl;
  #apiKey;
  #noThinkingLevel = new Map<string, number>();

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

  // What `model` can do, as { chat, completions, embeddings, tools, images, thinking }, each found out by
  // asking it (PROBES). Rejects with an EngineError when the engine could not be asked, which
  // says nothing about the model.
  async capabilities(model: string): Promise<Capabilities> {
    const found = {} as Capabilities;
    for (const [capability, { path, body }] of Object.entries(PROBES)) {
      found[capability] = CHAT_ONLY.includes(capability) && !found.chat ? false : await this.#answers(path, { model, ...body }, capability === 'thinking');
    }
    return found;
  }

  // Whether the engine answered `body` at `path`; with `reasoning`, whether the answer began with reasoning.
  async #answers(path, body, reasoning = false) {
    const heard = new AbortController();
    const signal = AbortSignal.any([heard.signal, AbortSignal.timeout(PROBE_TIMEOUT_MS)]);
    try {
      const response = await this.#request(path, body, signal);
      if (!body.stream) return Array.isArray((await response.json()).data);
      for await (const chunk of sseEvents(response.body)) {
        if (chunk.error) return false;
        if (!Array.isArray(chunk.choices) || !chunk.choices.length) continue;
        if (!reasoning) return true;
        // Whichever the model writes first, reasoning or answer, tells whether it reasons.
        const delta = chunk.choices[0]?.delta;
        if (REASONING_FIELDS.some(field => typeof delta?.[field] === 'string' && delta[field])) return true;
        if (typeof delta?.content === 'string' && delta.content) return false;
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

  // Answers a request (src/shared/protocol/inference-request.ts) with `model`, calling `onDelta` with each piece of the
  // reply as the engine produces it: { text }, { tool_call: { index, id, name, arguments } } or
  // { embedding: { index, vector } }. Resolves to the engine's token usage and how the reply
  // ended. Aborting `signal` closes the connection, which is what makes the engine stop.
  async infer(model, { kind, thinking, ...fields }: { kind: string; thinking?: boolean; [field: string]: any }, { onDelta, signal }: { onDelta: (delta: any) => void; signal?: AbortSignal }) {
    const ended = kind === 'embedding'
      ? await this.#embed(model, fields.input, onDelta, signal)
      : await this.#generate(ENDPOINTS[kind], model, fields, thinking, onDelta, signal);
    const { completion_tokens, prompt_tokens } = ended.usage ?? {};
    // Billing a count the engine never gave would be billing a guess.
    if (!isCount(completion_tokens) || !isCount(prompt_tokens)) throw new EngineError(UNMETERED_REFUSAL);
    return { usage: { completion_tokens, prompt_tokens }, finish_reason: ended.finish_reason };
  }

  async #openStream(path, model, fields, thinking, signal) {
    const base = { model, ...fields, stream: true, stream_options: { include_usage: true } };
    if (thinking !== false) return this.#request(path, base, signal);
    let level = this.#noThinkingLevel.get(model) ?? 0;
    for (;;) {
      try {
        return await this.#request(path, { ...base, ...NO_THINKING_ATTEMPTS[level] }, signal);
      } catch (e) {
        if (e instanceof EngineRefusalError && level + 1 < NO_THINKING_ATTEMPTS.length && NO_THINKING_REJECTED.test(e.message)) {
          level += 1;
          if (this.#noThinkingLevel.size >= 256) this.#noThinkingLevel.clear();
          this.#noThinkingLevel.set(model, level);
          continue;
        }
        throw e;
      }
    }
  }

  async #generate(path, model, fields, thinking, onDelta, signal) {
    const response = await this.#openStream(path, model, fields, thinking, signal);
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
