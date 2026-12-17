// The OpenAI-compatible routes, translated to and from the node's one request shape
// (src/shared/protocol/inference-request.ts). Only the formats live here: routing, billing and moderation are the node's.
import { randomUUID } from 'node:crypto';

import { CAPABILITIES } from '../../shared/protocol/protocol.ts';
import { InvalidRequestError, inferenceRequest, routePreferences } from '../../shared/protocol/inference-request.ts';
import type { EmbeddingRequest } from '../../shared/protocol/inference-request.ts';
import { CHAT_MODES, ChatError } from '../facade/node-facade.ts';

// What a chat may generate when the client sets no limit.
const DEFAULT_CHAT_TOKENS = 512;
// OpenAI's own default for a legacy completion.
const DEFAULT_COMPLETION_TOKENS = 16;
const ENCODINGS = ['float', 'base64'];

const given = v => v !== undefined && v !== null;
const unixTime = () => Math.floor(Date.now() / 1000);
const newCallId = () => `call_${randomUUID().replaceAll('-', '')}`;

function refuse(message) {
  throw new InvalidRequestError(message);
}

// What every route reads beside the request itself: which model, through what (`mode`, µSwarm's
// own field), what is asked of its providers (`route`, src/shared/protocol/inference-request.ts), and whether to stream. A field that asks for what this node does not do is refused,
// so no client gets an answer to another question than the one it asked.
function routing(body) {
  if (body === null || typeof body !== 'object' || Array.isArray(body)) refuse('The body must be a JSON object');
  if (given(body.model) && typeof body.model !== 'string') refuse('model must be a string');
  if (given(body.stream) && typeof body.stream !== 'boolean') refuse('stream must be true or false');
  if (given(body.mode) && !CHAT_MODES.includes(body.mode)) refuse(`mode must be one of: ${CHAT_MODES.join(', ')}`);
  if (given(body.n) && body.n !== 1) refuse('n must be 1: this node generates one choice per request');
  if (body.logprobs === true || (given(body.logprobs) && typeof body.logprobs === 'number')) refuse('logprobs are not supported');
  return {
    model: body.model ?? undefined,
    mode: body.mode ?? CHAT_MODES[0],
    route: routePreferences(body),
    stream: body.stream === true,
    includeUsage: body.stream_options?.include_usage === true,
  };
}

const usageOf = usage => usage && { ...usage, total_tokens: usage.prompt_tokens + usage.completion_tokens };
// A reply that was cut short ends with the reason OpenAI gives for an unfinished one.
const finishOf = result => (result.truncated ? 'length' : result.finish_reason ?? 'stop');
// Who answered and how fast: an engine on this device for nothing (`price` is then null), or a
// peer at its price, `{ input, output }` in credits per million tokens; what the request
// cost, in credits (`cost`); which exact model (`model_id`); how long the first token took to
// arrive and how fast the rest was written.
export const answeredBy = ({ source, peer, nickname, model_id, price, credits, truncated, first_token_ms, tokens_per_second }) =>
  ({ mode: source, peer, nickname, model_id, price, cost: credits, truncated, first_token_ms, tokens_per_second });

const toolCallsOf = reply => reply.calls.map(call => ({
  id: call.id ?? newCallId(), type: 'function', function: { name: call.name, arguments: call.arguments },
}));

// Streams a chat in OpenAI's chunks. The first chunk carries the role; the first chunk of each
// tool call carries its id, type and name, and the rest only more of its arguments.
function chatChunks(send, includeUsage) {
  const base = { id: `chatcmpl-${randomUUID()}`, object: 'chat.completion.chunk', created: unixTime() };
  let started = false;
  const called = new Set();
  const chunk = (model, choices, extra?) => send({ ...base, model, choices, ...extra });
  return {
    delta(delta, model) {
      const opening = started ? {} : { role: 'assistant' };
      started = true;
      if (delta.text !== undefined) return chunk(model, [{ index: 0, delta: { ...opening, content: delta.text }, finish_reason: null }]);
      if (delta.reasoning !== undefined) return chunk(model, [{ index: 0, delta: { ...opening, reasoning_content: delta.reasoning }, finish_reason: null }]);
      const { index, id, name, arguments: args } = delta.tool_call;
      const first = !called.has(index);
      called.add(index);
      const call = {
        index,
        ...(first && { id: id ?? newCallId(), type: 'function' }),
        function: { ...((first || name) && { name: name ?? '' }), arguments: args ?? '' },
      };
      return chunk(model, [{ index: 0, delta: { ...opening, tool_calls: [call] }, finish_reason: null }]);
    },
    end(result) {
      chunk(result.model, [{ index: 0, delta: {}, finish_reason: finishOf(result) }], { uswarm: answeredBy(result) });
      if (includeUsage && result.usage) chunk(result.model, [], { usage: usageOf(result.usage) });
    },
  };
}

function chatCompletion(result) {
  const calls = toolCallsOf(result.reply);
  return {
    id: `chatcmpl-${randomUUID()}`,
    object: 'chat.completion',
    created: unixTime(),
    model: result.model,
    choices: [{
      index: 0,
      message: {
        role: 'assistant',
        content: result.reply.text || (calls.length ? null : ''),
        ...(result.reply.reasoning && { reasoning_content: result.reply.reasoning }),
        ...(calls.length && { tool_calls: calls }),
      },
      finish_reason: finishOf(result),
    }],
    ...(result.usage && { usage: usageOf(result.usage) }),
    uswarm: answeredBy(result),
  };
}

// POST /v1/chat/completions
export function chatCompletions(body) {
  const route = routing(body);
  // OpenAI's way to ask a reasoning model not to reason; other efforts are left to the engine's default.
  const thinking = body.reasoning_effort === 'none' ? false : undefined;
  const request = inferenceRequest({ ...body, kind: 'chat', thinking, max_tokens: body.max_completion_tokens ?? body.max_tokens ?? DEFAULT_CHAT_TOKENS });
  return { ...route, request, whole: chatCompletion, chunks: send => chatChunks(send, route.includeUsage) };
}

function completionChunks(send, includeUsage) {
  const base = { id: `cmpl-${randomUUID()}`, object: 'text_completion', created: unixTime() };
  const chunk = (model, choices, extra?) => send({ ...base, model, choices, ...extra });
  return {
    delta: ({ text }, model) => chunk(model, [{ text, index: 0, logprobs: null, finish_reason: null }]),
    end(result) {
      chunk(result.model, [{ text: '', index: 0, logprobs: null, finish_reason: finishOf(result) }], { uswarm: answeredBy(result) });
      if (includeUsage && result.usage) chunk(result.model, [], { usage: usageOf(result.usage) });
    },
  };
}

const textCompletion = result => ({
  id: `cmpl-${randomUUID()}`,
  object: 'text_completion',
  created: unixTime(),
  model: result.model,
  choices: [{ text: result.reply.text, index: 0, logprobs: null, finish_reason: finishOf(result) }],
  ...(result.usage && { usage: usageOf(result.usage) }),
  uswarm: answeredBy(result),
});

// POST /v1/completions
export function completions(body) {
  const route = routing(body);
  if (body.echo === true) refuse('echo is not supported');
  if (given(body.suffix)) refuse('suffix is not supported');
  if (given(body.best_of) && body.best_of !== 1) refuse('best_of must be 1');
  const request = inferenceRequest({ ...body, kind: 'completion', max_tokens: body.max_tokens ?? DEFAULT_COMPLETION_TOKENS });
  return { ...route, request, whole: textCompletion, chunks: send => completionChunks(send, route.includeUsage) };
}

// Embeddings go to the client as numbers or, as OpenAI's SDKs ask by default, as the bytes of little-endian 32-bit floats in base64.
const encoded = (vector, encoding) =>
  (encoding === 'base64' ? Buffer.from(new Float32Array(vector).buffer).toString('base64') : vector);

// POST /v1/embeddings
export function embeddings(body) {
  const route = routing(body);
  if (route.stream) refuse('Embeddings are not streamed');
  const encoding = body.encoding_format ?? ENCODINGS[0];
  if (!ENCODINGS.includes(encoding)) refuse(`encoding_format must be one of: ${ENCODINGS.join(', ')}`);
  if (given(body.dimensions)) refuse('dimensions is not supported: the model gives embeddings of its own size');
  const request = inferenceRequest({ ...body, kind: 'embedding' }) as EmbeddingRequest;
  const whole = result => {
    const { embeddings: vectors } = result.reply;
    if (result.truncated || request.input.some((_, index) => vectors[index] === undefined)) {
      throw new ChatError(502, 'The answer stopped before every input was embedded');
    }
    return {
      object: 'list',
      data: request.input.map((_, index) => ({ object: 'embedding', index, embedding: encoded(vectors[index], encoding) })),
      model: result.model,
      usage: { prompt_tokens: result.usage.prompt_tokens, total_tokens: result.usage.prompt_tokens },
      uswarm: answeredBy(result),
    };
  };
  return { ...route, request, whole };
}

// What a model listed here was found to do, by name; null for a local model not yet asked. A local
// model reasons as the state says (`thinking`: its engine's word, else what it showed when asked).
const capabilityNames = ({ capabilities, thinking }) =>
  (Array.isArray(capabilities) ? capabilities : capabilities && CAPABILITIES.filter(capability => (capability === 'thinking' ? thinking === true : capabilities[capability])));

// GET /v1/models, from the node's state.
export function modelList({ engines, network_models: networkModels }) {
  const entry = owner => model => ({
    id: model.name,
    object: 'model',
    created: 0,
    owned_by: owner,
    uswarm: { model_id: model.model_id, verified: model.verified, capabilities: capabilityNames(model) },
  });
  return {
    object: 'list',
    data: [...engines.flatMap(engine => engine.models).map(entry('local')), ...networkModels.map(entry('network'))],
  };
}

export const errorBody = (status, message, details = {}) => ({ error: { message, type: status < 500 ? 'invalid_request_error' : 'server_error', ...details } });
