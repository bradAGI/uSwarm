// The Anthropic Messages routes, translated to and from the node's one request shape
// (src/shared/protocol/inference-request.ts), so that an Anthropic client is routed, billed and checked exactly as an
// OpenAI one. Only the formats live here.
import { randomUUID } from 'node:crypto';

import { InvalidRequestError, MAX_SCHEMA_DEPTH, inferenceRequest, isKeyOf, nestsWithin, routePreferences } from '../../shared/protocol/inference-request.ts';
import { CHAT_MODES, ChatError } from '../facade/node-facade.ts';
import { answeredBy } from './openai-api.ts';

const given = v => v !== undefined && v !== null;
const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const newId = prefix => `${prefix}_${randomUUID().replaceAll('-', '')}`;
// Earlier reasoning is the model's own working, which is not shown to it again.
const SKIPPED_BLOCKS = ['thinking', 'redacted_thinking'];
const TOOL_CHOICES = { auto: 'auto', any: 'required', none: 'none' };
// Anthropic's error type for each status this node answers with.
const ERROR_TYPES = { 400: 'invalid_request_error', 401: 'authentication_error', 403: 'permission_error', 404: 'not_found_error', 413: 'request_too_large', 415: 'invalid_request_error', 422: 'invalid_request_error', 429: 'rate_limit_error', 503: 'overloaded_error' };

function refuse(message) {
  throw new InvalidRequestError(message);
}

const textPart = (block, where) =>
  (typeof block.text === 'string' ? { type: 'text', text: block.text } : refuse(`${where}.text must be a text`));

function imagePart({ source }, where) {
  if (source?.type !== 'base64' || typeof source.media_type !== 'string' || typeof source.data !== 'string') refuse(`${where}.source must be { type: "base64", media_type, data }; this node fetches no URLs`);
  return { type: 'image_url', image_url: { url: `data:${source.media_type};base64,${source.data}` } };
}

// A tool result's content: a text, or text blocks.
function resultContent(content, where) {
  if (!given(content)) return '';
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) refuse(`${where}.content must be a text or a list of text blocks`);
  return content.map((block, i) => (block?.type === 'text' ? textPart(block, `${where}.content[${i}]`) : refuse(`${where}.content[${i}] must be a text block`)));
}

// One Anthropic message as OpenAI messages: tool results become `tool` messages, ahead of
// whatever else the user says, and tool uses become the assistant's tool calls.
function messagesOf(message, i) {
  const where = `messages[${i}]`;
  if (!isObject(message) || !['user', 'assistant'].includes(message.role)) refuse(`${where}.role must be user or assistant`);
  const { role } = message;
  if (typeof message.content === 'string') return [{ role, content: message.content }];
  if (!Array.isArray(message.content)) refuse(`${where}.content must be a text or a list of content blocks`);
  const parts = [];
  const results = [];
  const calls = [];
  message.content.forEach((block, j) => {
    const at = `${where}.content[${j}]`;
    if (block?.type === 'text') parts.push(textPart(block, at));
    else if (block?.type === 'image' && role === 'user') parts.push(imagePart(block, at));
    else if (block?.type === 'tool_result' && role === 'user') {
      results.push({ role: 'tool', tool_call_id: block.tool_use_id, content: resultContent(block.content, at) });
    } else if (block?.type === 'tool_use' && role === 'assistant') {
      // Arguments follow the tool's schema, which nests no deeper than MAX_SCHEMA_DEPTH either.
      if (!isObject(block.input) || !nestsWithin(block.input, MAX_SCHEMA_DEPTH)) refuse(`${at}.input must be an object nested at most ${MAX_SCHEMA_DEPTH} deep`);
      calls.push({ id: block.id, type: 'function', function: { name: block.name, arguments: JSON.stringify(block.input) } });
    } else if (typeof block?.type !== 'string') refuse(`${at}.type must be a text`);
    else if (!SKIPPED_BLOCKS.includes(block.type)) refuse(`${at} is a ${block.type} block, which this node does not take from a ${role}`);
  });
  if (role === 'assistant') return [{ role, content: parts.length ? parts : null, ...(calls.length && { tool_calls: calls }) }].filter(m => m.content || m.tool_calls);
  return [...results, ...(parts.length ? [{ role, content: parts }] : [])];
}

function systemOf(system) {
  if (!given(system)) return [];
  if (typeof system === 'string') return [{ role: 'system', content: system }];
  if (!Array.isArray(system)) refuse('system must be a text or a list of text blocks');
  return [{ role: 'system', content: system.map((block, i) => textPart(block ?? {}, `system[${i}]`)) }];
}

function toolOf(tool, i) {
  // Anthropic's own tools (web search, code execution...) run on Anthropic's servers, and no engine here has them.
  if (given(tool?.type) && typeof tool.type !== 'string') refuse(`tools[${i}].type must be a text`);
  if (given(tool?.type) && tool.type !== 'custom') refuse(`tools[${i}] is a ${tool.type} tool, which runs only on Anthropic's servers`);
  return { type: 'function', function: { name: tool?.name, ...(given(tool?.description) && { description: tool.description }), parameters: tool?.input_schema } };
}

function toolChoiceOf(choice) {
  if (!given(choice)) return {};
  const parallel = choice.disable_parallel_tool_use === true ? { parallel_tool_calls: false } : {};
  if (choice.type === 'tool') return { tool_choice: { type: 'function', function: { name: choice.name } }, ...parallel };
  if (!isKeyOf(TOOL_CHOICES, choice.type)) refuse('tool_choice.type must be auto, any, tool or none');
  return { tool_choice: TOOL_CHOICES[choice.type], ...parallel };
}

// What ended a reply, in Anthropic's words. Engines speaking OpenAI's API do not say which stop
// sequence matched, so a reply that ended at one reads as the end of the turn.
const STOP_REASONS = { stop: 'end_turn', length: 'max_tokens', tool_calls: 'tool_use' };
const stopReasonOf = result => STOP_REASONS[result.truncated ? 'length' : result.finish_reason ?? 'stop'];
const usageOf = usage => ({ input_tokens: usage?.prompt_tokens ?? 0, output_tokens: usage?.completion_tokens ?? 0 });

function toolInput(call) {
  try {
    return JSON.parse(call.arguments || '{}');
  } catch (e) {
    if (!(e instanceof SyntaxError)) throw e;
    throw new ChatError(502, `The model called ${call.name} with arguments that are not JSON`);
  }
}

function message(result) {
  const { reply } = result;
  return {
    id: newId('msg'),
    type: 'message',
    role: 'assistant',
    model: result.model,
    content: [
      ...(reply.reasoning ? [{ type: 'thinking', thinking: reply.reasoning, signature: '' }] : []),
      ...(reply.text ? [{ type: 'text', text: reply.text }] : []),
      ...reply.calls.map(call => ({ type: 'tool_use', id: call.id ?? newId('toolu'), name: call.name, input: toolInput(call) })),
    ],
    stop_reason: stopReasonOf(result),
    stop_sequence: null,
    usage: usageOf(result.usage),
    sidecar: answeredBy(result),
  };
}

// Streams a reply as Anthropic's events: the message opens, each block (thinking, text or a
// tool use) opens, grows by deltas and closes in turn, and the message closes with its stop
// reason and usage. The engine's count comes at the end, so the opening usage is zero.
function messageEvents(send) {
  const event = (type, data) => send({ type, ...data }, type);
  let opened = false;
  let block = null; // { index, key }: the block being written, and what it holds
  let next = 0;
  const open = model => {
    if (opened) return;
    opened = true;
    event('message_start', { message: { id: newId('msg'), type: 'message', role: 'assistant', model, content: [], stop_reason: null, stop_sequence: null, usage: usageOf(null) } });
  };
  const close = () => block && event('content_block_stop', { index: block.index });
  const enter = (key, contentBlock) => {
    if (block?.key === key) return block.index;
    close();
    block = { index: next++, key };
    event('content_block_start', { index: block.index, content_block: contentBlock() });
    return block.index;
  };
  return {
    delta(delta, model) {
      open(model);
      if (delta.reasoning !== undefined) {
        const index = enter('thinking', () => ({ type: 'thinking', thinking: '', signature: '' }));
        return event('content_block_delta', { index, delta: { type: 'thinking_delta', thinking: delta.reasoning } });
      }
      if (delta.text !== undefined) {
        const index = enter('text', () => ({ type: 'text', text: '' }));
        return event('content_block_delta', { index, delta: { type: 'text_delta', text: delta.text } });
      }
      const { index: call, id, name, arguments: args } = delta.tool_call;
      const index = enter(`tool ${call}`, () => ({ type: 'tool_use', id: id ?? newId('toolu'), name: name ?? '', input: {} }));
      return args && event('content_block_delta', { index, delta: { type: 'input_json_delta', partial_json: args } });
    },
    end(result) {
      open(result.model);
      close();
      event('message_delta', { delta: { stop_reason: stopReasonOf(result), stop_sequence: null }, usage: usageOf(result.usage), sidecar: answeredBy(result) });
      event('message_stop', {});
    },
  };
}

// POST /v1/messages
export function messages(body) {
  if (!isObject(body)) refuse('The body must be a JSON object');
  if (given(body.model) && typeof body.model !== 'string') refuse('model must be a string');
  if (given(body.stream) && typeof body.stream !== 'boolean') refuse('stream must be true or false');
  if (given(body.mode) && !CHAT_MODES.includes(body.mode)) refuse(`mode must be one of: ${CHAT_MODES.join(', ')}`);
  // Anthropic's API needs it, so a client written for it always sends it.
  if (!given(body.max_tokens)) refuse('max_tokens is required');
  if (!Array.isArray(body.messages)) refuse('messages must be a list');
  if (given(body.tools) && !Array.isArray(body.tools)) refuse('tools must be a list');
  const request = inferenceRequest({
    kind: 'chat',
    messages: [...systemOf(body.system), ...body.messages.flatMap(messagesOf)],
    max_tokens: body.max_tokens,
    temperature: body.temperature,
    top_p: body.top_p,
    stop: body.stop_sequences,
    ...(given(body.tools) && { tools: body.tools.map(toolOf) }),
    ...toolChoiceOf(body.tool_choice),
    thinking: body.thinking?.type === 'disabled' ? false : undefined,
  });
  return { model: body.model ?? undefined, mode: body.mode ?? CHAT_MODES[0], route: routePreferences(body), stream: body.stream === true, request, whole: message, chunks: messageEvents };
}

// GET /v1/models, as an Anthropic client reads it. Nothing records when a model was made, so
// every one is dated at the start of the epoch.
export function modelList({ engines, network_models: networkModels }) {
  const data = [...engines.flatMap(engine => engine.models), ...networkModels]
    .map(model => ({ type: 'model', id: model.name, display_name: model.name, created_at: new Date(0).toISOString() }));
  return { data, has_more: false, first_id: data[0]?.id ?? null, last_id: data.at(-1)?.id ?? null };
}

// `details` are the node's own fields, such as `code` and `retry_max_tokens` when credit ran out.
export const errorBody = (status, message, details = {}) => ({ type: 'error', error: { type: ERROR_TYPES[status] ?? 'api_error', message, ...details } });
