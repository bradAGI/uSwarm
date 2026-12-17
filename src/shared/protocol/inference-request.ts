// The inference request: the one shape every route (OpenAI's and Anthropic's) and the peer wire
// share, with the limits on what one may carry, and the routing a client asks for, which stays
// with the asker and never crosses the wire.
import { toBaseUnits } from '../economy/money.ts';
import { ROUTE_SORTS } from '../economy/provider-score.ts';
import { QUANTIZATION_LEVELS } from '../models/quantization.ts';
import { TRUST_SCOPES, trustAllows, trustRank } from './trust-scope.ts';
import type { TrustScope } from './trust-scope.ts';
export { TRUST_SCOPES, trustAllows, trustRank };
export type { TrustScope };

// Bounds on what one request may carry, so that it fits one frame with room to spare. Its size
// is counted as a frame holds it (`frameBytes`).
export const MAX_REQUEST_BYTES = 6 * 1024 * 1024;
export const MAX_IMAGES = 8;
// Decoded bytes of one image.
export const MAX_IMAGE_BYTES = 2 * 1024 * 1024;
const IMAGE_TYPES = ['image/png', 'image/jpeg', 'image/gif', 'image/webp'];
export const MAX_TOOLS = 128;
// Tool calls in one assistant message, and in one reply.
export const MAX_TOOL_CALLS = 64;
// A JSON schema (a tool's parameters, a response format) as JSON text, and how deep it may nest.
export const MAX_SCHEMA_CHARS = 64 * 1024;
export const MAX_SCHEMA_DEPTH = 32;
export const MAX_STOP_SEQUENCES = 16;
const MAX_STOP_LENGTH = 256;
export const MAX_EMBEDDING_INPUTS = 256;
export const MAX_EMBEDDING_DIMENSIONS = 16_384;
// Tool names as OpenAI and Anthropic both accept them.
export const TOOL_NAME = /^[a-zA-Z0-9_-]{1,128}$/;
export const MAX_TOOL_CALL_ID_LENGTH = 128;
const TOOL_CALL_ID = /^[a-zA-Z0-9_.:-]{1,128}$/;
const MAX_DESCRIPTION_LENGTH = 4096;
const IMAGE_DATA_URL = /^data:([\w.+-]+\/[\w.+-]+);base64,([A-Za-z0-9+/]*={0,2})$/;
const MAX_CHAT_MESSAGES = 256;
export const MAX_NAME_LENGTH = 256;
// No format stores a weight in more bits than this.
const MAX_BITS_PER_WEIGHT = 64;

const bounded = (v, max) => (typeof v === 'string' && v.length > 0 && v.length <= max ? v : null);
const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
export const bitsPerWeight = v => (Number.isFinite(v) && v > 0 && v <= MAX_BITS_PER_WEIGHT ? v : null);

// Whether `key` names an entry of `map`. Object.hasOwn and indexing turn any other key into text
// first: a list of one name into that name, and a list nested deep enough into a stack overflow.
export const isKeyOf = (map, key) => typeof key === 'string' && Object.hasOwn(map, key);

// An inference request, the one shape every route and the wire share. Its fields are OpenAI's
// own, so it goes to an engine as it is, and nothing is in it that was not read here:
//   { kind: 'chat', messages, max_tokens, tools?, tool_choice?, parallel_tool_calls?, response_format?, thinking?, ...sampling }
// `thinking: false` asks a reasoning model to answer without thinking first; it is absent otherwise.
//   { kind: 'completion', prompt, max_tokens, ...sampling }
//   { kind: 'embedding', input: [text, ...] }
// A malformed request throws InvalidRequestError, whose message says what is wrong with it.
export class InvalidRequestError extends Error {}

const invalid = message => {
  throw new InvalidRequestError(message);
};
// Clients send null for a field they leave unset as often as they leave it out.
const given = v => v !== undefined && v !== null;
const CHAT_ROLES = ['system', 'user', 'assistant', 'tool'];
// OpenAI's newer name for the system role, which engines do not all know.
const ROLE_ALIASES = { developer: 'system' };

const SAMPLING: Record<string, [(v: any) => boolean, string]> = {
  temperature: [v => Number.isFinite(v) && v >= 0 && v <= 2, 'a number from 0 to 2'],
  top_p: [v => Number.isFinite(v) && v >= 0 && v <= 1, 'a number from 0 to 1'],
  frequency_penalty: [v => Number.isFinite(v) && v >= -2 && v <= 2, 'a number from -2 to 2'],
  presence_penalty: [v => Number.isFinite(v) && v >= -2 && v <= 2, 'a number from -2 to 2'],
  seed: [Number.isSafeInteger, 'an integer'],
};
// Every sampling field a request may carry, `stop` included: what an engine may say it honors
// (src/server/engines/engine-kind.ts) and a catalog entry's `sampling` is drawn from.
export const SAMPLING_PARAMETERS = [...Object.keys(SAMPLING), 'stop'];

// The sampling fields a completion or chat request may carry, as OpenAI names them.
export interface Sampling {
  temperature?: number;
  top_p?: number;
  frequency_penalty?: number;
  presence_penalty?: number;
  seed?: number;
  stop?: string[];
}

function samplingOf(raw): Sampling {
  const sampling: Sampling = {};
  for (const [field, [valid, what]] of Object.entries(SAMPLING)) {
    if (!given(raw[field])) continue;
    if (!valid(raw[field])) invalid(`${field} must be ${what}`);
    sampling[field] = raw[field];
  }
  if (given(raw.stop)) sampling.stop = stopOf(raw.stop);
  return sampling;
}

function stopOf(stop) {
  const list = typeof stop === 'string' ? [stop] : stop;
  const valid = Array.isArray(list) && list.length <= MAX_STOP_SEQUENCES
    && list.every(sequence => typeof sequence === 'string' && sequence.length > 0 && sequence.length <= MAX_STOP_LENGTH);
  if (!valid) invalid(`stop must be a text or a list of at most ${MAX_STOP_SEQUENCES} texts of 1 to ${MAX_STOP_LENGTH} characters`);
  return list;
}

const MAX_TOKENS_CAP = 1_000_000;

function maxTokensOf(value) {
  if (!Number.isSafeInteger(value) || value <= 0 || value > MAX_TOKENS_CAP) invalid(`max_tokens must be a positive integer up to ${MAX_TOKENS_CAP}`);
  return value;
}

// Whether `value` nests objects and lists no deeper than `max`. It is walked a level at a time:
// JSON.parse reads any depth, and a recursive walk or JSON.stringify of a deep enough value overflows the stack.
export function nestsWithin(value, max) {
  const container = v => v !== null && typeof v === 'object';
  let level = [value];
  for (let depth = 0; level.some(container); depth++) {
    if (depth === max) return false;
    level = level.filter(container).flatMap(Object.values);
  }
  return true;
}

// A JSON schema is passed on, not read, so all that is checked is that it is a JSON object of bounded size and depth.
function schemaOf(value, what) {
  if (!isObject(value) || !nestsWithin(value, MAX_SCHEMA_DEPTH) || JSON.stringify(value).length > MAX_SCHEMA_CHARS) {
    invalid(`${what} must be a JSON object of at most ${MAX_SCHEMA_CHARS} characters, nested at most ${MAX_SCHEMA_DEPTH} deep`);
  }
  return value;
}

function toolNameOf(name, what) {
  if (typeof name !== 'string' || !TOOL_NAME.test(name)) invalid(`${what} must be 1 to 128 letters, digits, _ or -`);
  return name;
}

function toolCallIdOf(value, what) {
  if (typeof value !== 'string' || !TOOL_CALL_ID.test(value)) {
    invalid(`${what} must be 1 to ${MAX_TOOL_CALL_ID_LENGTH} letters, digits, _, ., : or -`);
  }
  return value;
}

// An image travels in the request itself, as a data URL: a node never fetches what a request points at.
function imageOf(part, where) {
  const url = typeof part.image_url === 'string' ? part.image_url : part.image_url?.url;
  const [, type, data] = (typeof url === 'string' && url.match(IMAGE_DATA_URL)) || [];
  if (!type) invalid(`${where}: an image must be a data URL (data:image/png;base64,...); this node fetches no URLs`);
  if (!IMAGE_TYPES.includes(type)) invalid(`${where}: an image must be one of ${IMAGE_TYPES.join(', ')}`);
  if (data.length % 4 !== 0) invalid(`${where}: the image is not valid base64`);
  const bytes = data.length / 4 * 3 - (data.endsWith('==') ? 2 : data.endsWith('=') ? 1 : 0);
  if (bytes > MAX_IMAGE_BYTES) invalid(`${where}: an image may be at most ${MAX_IMAGE_BYTES} bytes, and this one is ${bytes}`);
  const detail = ['auto', 'low', 'high'].includes(part.image_url?.detail) ? { detail: part.image_url.detail } : {};
  return { type: 'image_url', image_url: { url, ...detail } };
}

function partOf(part, role, where) {
  if (part?.type === 'text' && typeof part.text === 'string') return { type: 'text', text: part.text };
  if (part?.type === 'image_url' && role === 'user') return imageOf(part, where);
  return invalid(`${where} must be { type: "text", text }${role === 'user' ? ' or { type: "image_url", image_url: { url } }' : ''}`);
}

// A string, or a list of parts. An assistant message that only calls tools may have none.
function contentOf(content, role, where) {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) return content.map((part, i) => partOf(part, role, `${where}.content[${i}]`));
  if (!given(content) && role === 'assistant') return null;
  return invalid(`${where}.content must be a text or a list of parts`);
}

function toolCallOf(call, where) {
  if (!isObject(call) || call.type !== 'function' || !isObject(call.function) || typeof call.function.arguments !== 'string') {
    invalid(`${where} must be { id, type: "function", function: { name, arguments } }`);
  }
  return {
    id: toolCallIdOf(call.id, `${where}.id`),
    type: 'function',
    function: { name: toolNameOf(call.function.name, `${where}.function.name`), arguments: call.function.arguments },
  };
}

// A content part of a chat message: some text, or an image by URL.
export type ContentPart =
  | { type: 'text'; text: string }
  | { type: 'image_url'; image_url: { url: string; detail?: string } };

export interface ToolCall {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
}

// One message of a chat request, normalized by `messageOf`.
export interface ChatMessage {
  role: string;
  content: string | ContentPart[] | null;
  tool_calls?: ToolCall[];
  tool_call_id?: string;
}

function messageOf(m, i): ChatMessage {
  const where = `messages[${i}]`;
  const role = isKeyOf(ROLE_ALIASES, m?.role) ? ROLE_ALIASES[m.role] : m?.role;
  if (!isObject(m) || !CHAT_ROLES.includes(role)) invalid(`${where}.role must be one of ${[...CHAT_ROLES, ...Object.keys(ROLE_ALIASES)].join(', ')}`);
  const message: ChatMessage = { role, content: contentOf(m.content, role, where) as ChatMessage['content'] };
  if (role === 'assistant' && given(m.tool_calls)) {
    if (!Array.isArray(m.tool_calls) || m.tool_calls.length > MAX_TOOL_CALLS) invalid(`${where}.tool_calls must be a list of at most ${MAX_TOOL_CALLS} calls`);
    message.tool_calls = m.tool_calls.map((call, j) => toolCallOf(call, `${where}.tool_calls[${j}]`));
  }
  if (message.content === null && !message.tool_calls?.length) invalid(`${where}.content must be given when the message calls no tool`);
  if (role === 'tool') message.tool_call_id = toolCallIdOf(m.tool_call_id, `${where}.tool_call_id`);
  return message;
}

function toolOf(tool, i) {
  const where = `tools[${i}]`;
  if (!isObject(tool) || tool.type !== 'function' || !isObject(tool.function)) invalid(`${where} must be { type: "function", function: { name, description, parameters } }`);
  const { name, description, parameters, strict } = tool.function;
  return {
    type: 'function',
    function: {
      name: toolNameOf(name, `${where}.function.name`),
      ...(given(description) && { description: typeof description === 'string' ? description : invalid(`${where}.function.description must be a text`) }),
      ...(given(parameters) && { parameters: schemaOf(parameters, `${where}.function.parameters`) }),
      ...(typeof strict === 'boolean' && { strict }),
    },
  };
}

function toolChoiceOf(choice, tools) {
  if (['none', 'auto', 'required'].includes(choice)) return choice;
  const name = isObject(choice) && choice.type === 'function' ? choice.function?.name : undefined;
  if (!tools.some(tool => tool.function.name === name)) invalid('tool_choice must be "none", "auto", "required", or { type: "function", function: { name } } naming one of the tools');
  return { type: 'function', function: { name } };
}

function responseFormatOf(format) {
  if (format?.type === 'text' || format?.type === 'json_object') return { type: format.type };
  if (format?.type !== 'json_schema' || !isObject(format.json_schema)) invalid('response_format must be { type: "text" }, { type: "json_object" } or { type: "json_schema", json_schema: { name, schema } }');
  const { name, description, schema, strict } = format.json_schema;
  return {
    type: 'json_schema',
    json_schema: {
      name: toolNameOf(name, 'response_format.json_schema.name'),
      ...(typeof description === 'string' && {
        description: description.length <= MAX_DESCRIPTION_LENGTH
          ? description
          : invalid(`response_format.json_schema.description may be at most ${MAX_DESCRIPTION_LENGTH} characters`),
      }),
      ...(given(schema) && { schema: schemaOf(schema, 'response_format.json_schema.schema') }),
      ...(typeof strict === 'boolean' && { strict }),
    },
  };
}

// The text of a message's content, whether a string or a list of parts; images have none.
export const contentText = content =>
  (typeof content === 'string' ? content : (content ?? []).filter(part => part.type === 'text').map(part => part.text).join('\n'));

export const imageCount = request =>
  (request.kind !== 'chat' ? 0 : request.messages.reduce((sum, { content }) =>
    sum + (Array.isArray(content) ? content.filter(part => part.type === 'image_url').length : 0), 0));

// What a model must be able to do to answer the request.
export function capabilitiesNeeded(request) {
  if (request.kind === 'completion') return ['completions'];
  if (request.kind === 'embedding') return ['embeddings'];
  return ['chat', ...(request.tools ? ['tools'] : []), ...(imageCount(request) ? ['images'] : [])];
}

// The one request shape (`inferenceRequest`), with OpenAI's own field names.
export interface ChatRequest extends Sampling {
  kind: 'chat';
  messages: ChatMessage[];
  max_tokens: number;
  tools?: any[];
  tool_choice?: any;
  parallel_tool_calls?: boolean;
  response_format?: any;
  thinking?: false;
}
export interface CompletionRequest extends Sampling {
  kind: 'completion';
  prompt: string;
  max_tokens: number;
}
export interface EmbeddingRequest {
  kind: 'embedding';
  input: string[];
}
export type InferenceRequest = ChatRequest | CompletionRequest | EmbeddingRequest;

function chatRequestOf(raw): ChatRequest {
  if (!Array.isArray(raw.messages) || raw.messages.length === 0 || raw.messages.length > MAX_CHAT_MESSAGES) {
    invalid(`messages must be a list of 1 to ${MAX_CHAT_MESSAGES} messages`);
  }
  const request: ChatRequest = { kind: 'chat', messages: raw.messages.map(messageOf), max_tokens: maxTokensOf(raw.max_tokens), ...samplingOf(raw) };
  if (given(raw.tools)) {
    if (!Array.isArray(raw.tools) || raw.tools.length > MAX_TOOLS) invalid(`tools must be a list of at most ${MAX_TOOLS} tools`);
    // An empty list asks for no tools, which is what leaving it out says to every engine.
    if (raw.tools.length) request.tools = raw.tools.map(toolOf);
  }
  if (given(raw.tool_choice) && request.tools) request.tool_choice = toolChoiceOf(raw.tool_choice, request.tools);
  if (typeof raw.parallel_tool_calls === 'boolean' && request.tools) request.parallel_tool_calls = raw.parallel_tool_calls;
  if (given(raw.response_format)) request.response_format = responseFormatOf(raw.response_format);
  if (given(raw.thinking) && typeof raw.thinking !== 'boolean') invalid('thinking must be true or false');
  if (raw.thinking === false) request.thinking = false;
  if (imageCount(request) > MAX_IMAGES) invalid(`A request may carry at most ${MAX_IMAGES} images`);
  return request;
}

function completionRequestOf(raw): CompletionRequest {
  // A list of one prompt is how some clients send a single one.
  const prompt = Array.isArray(raw.prompt) && raw.prompt.length === 1 ? raw.prompt[0] : raw.prompt;
  if (typeof prompt !== 'string') invalid('prompt must be a text (one prompt per request)');
  return { kind: 'completion', prompt, max_tokens: maxTokensOf(raw.max_tokens), ...samplingOf(raw) };
}

function embeddingRequestOf(raw): EmbeddingRequest {
  const input = typeof raw.input === 'string' ? [raw.input] : raw.input;
  const valid = Array.isArray(input) && input.length > 0 && input.length <= MAX_EMBEDDING_INPUTS
    && input.every(text => typeof text === 'string' && text.length > 0);
  if (!valid) invalid(`input must be a text or a list of 1 to ${MAX_EMBEDDING_INPUTS} texts, none empty`);
  return { kind: 'embedding', input };
}

const REQUEST_KINDS = { chat: chatRequestOf, completion: completionRequestOf, embedding: embeddingRequestOf };

// The bytes `value` takes in a frame: its JSON inside the message's JSON, which the frame holds
// as a string, as UTF-8. A quote or a backslash is four bytes there, and a character of CJK three.
const frameBytes = value => new TextEncoder().encode(JSON.stringify(JSON.stringify(value))).length;

// The request `raw` describes, in the shared shape, with `raw.kind` saying which kind it is.
export function inferenceRequest(raw): InferenceRequest {
  if (!isObject(raw) || !isKeyOf(REQUEST_KINDS, raw.kind)) invalid(`kind must be one of ${Object.keys(REQUEST_KINDS).join(', ')}`);
  const request = REQUEST_KINDS[raw.kind](raw);
  if (frameBytes(request) > MAX_REQUEST_BYTES) invalid(`The request is larger than the ${MAX_REQUEST_BYTES} bytes a node takes`);
  return request;
}

// What a client asks of the providers that answer it, read from OpenRouter's `provider` object,
// its `models` list of fallbacks, and µSwarm's own `uswarm` object. It is the asker's alone:
// none of it is sent to a peer. Peers are named by peer id, since a nickname is not unique.
//   models               more models to try, in order, when the one asked for finds no provider that answers
//   sort                 one of ROUTE_SORTS (src/shared/economy/provider-score.ts), or null for the balanced order
//   order, only, ignore  peer ids: asked first in this order, the only ones asked, never asked
//   allow_fallbacks      false: only the peers in `order`, or the best-ranked one when it names none
//   max_price            { input, output }, either part null: the most this request pays, in credits per million
//                        tokens, from OpenRouter's `provider.max_price` { prompt, completion } (routeMaxPriceOf)
//   quantizations        OpenRouter's quantization levels a copy may be in (src/shared/models/quantization.ts), or null for any
//   min_bits_per_weight  the least bits per weight a copy may have, or null
// OpenRouter's fields that cannot be honored here are refused, never ignored, so no client is
// answered by a provider it ruled out. Malformed fields throw InvalidRequestError.
export const MAX_ROUTE_PEERS = 64;
export const MAX_FALLBACK_MODELS = 8;
// A request's routing (`routePreferences`), the asker's alone.
export interface Route {
  models: readonly string[];
  sort: string | null;
  order: readonly string[];
  only: readonly string[] | null;
  ignore: readonly string[];
  allow_fallbacks: boolean;
  max_price: { input: number | null; output: number | null } | null;
  quantizations: string[] | null;
  min_bits_per_weight: number | null;
  trust_scope: TrustScope | null;
}
export const DEFAULT_ROUTE: Readonly<Route> = Object.freeze({
  models: Object.freeze([]), sort: null, order: Object.freeze([]), only: null, ignore: Object.freeze([]), allow_fallbacks: true, max_price: null, quantizations: null, min_bits_per_weight: null, trust_scope: null,
});
// Peer ids are the first 16 bytes of a SHA-256, in hexadecimal (src/shared/protocol/identity.ts).
const PEER_ID = /^[0-9a-f]{32}$/;
// OpenRouter's fields that ask for what this network cannot know or do, and why. A value in
// `NO_EFFECT` asks for nothing, as OpenRouter itself reads it, and is taken.
const NOT_HONORED = {
  preferred_min_throughput: 'provider.preferred_min_throughput is not supported: give provider.sort "throughput"',
  preferred_max_latency: 'provider.preferred_max_latency is not supported: give provider.sort "latency"',
  data_collection: 'provider.data_collection "deny" cannot be honored: no node can tell what a peer keeps of a request',
  zdr: 'provider.zdr cannot be honored: no node can tell what a peer keeps of a request',
  enforce_distillable_text: 'provider.enforce_distillable_text is not supported',
};
const NO_EFFECT = { data_collection: 'allow', zdr: false, enforce_distillable_text: false };
// `require_parameters` is taken whatever its value: every peer asked must already be able to do what the request needs (capabilitiesNeeded).
const TAKEN = ['sort', 'order', 'only', 'ignore', 'allow_fallbacks', 'require_parameters', 'max_price', 'quantizations'];
const OWN = ['min_bits_per_weight', 'trust_scope'];
// The parts of OpenRouter's `max_price` a price here has, by the part of a price each limits.
const MAX_PRICE_PARTS = { prompt: 'input', completion: 'output' };

function peerIdsOf(value, what) {
  const valid = Array.isArray(value) && value.length <= MAX_ROUTE_PEERS && value.every(peerId => typeof peerId === 'string' && PEER_ID.test(peerId));
  if (!valid) invalid(`${what} must be a list of at most ${MAX_ROUTE_PEERS} peer ids (32 hexadecimal digits each)`);
  return [...new Set<string>(value)];
}

function sortOf(sort) {
  const by = isObject(sort) ? sort.by : sort;
  if (isObject(sort) && given(sort.partition) && sort.partition !== 'model') invalid('provider.sort.partition must be "model": each model\'s providers are tried before the next model\'s');
  if (!ROUTE_SORTS.includes(by)) invalid(`provider.sort must be one of ${ROUTE_SORTS.join(', ')}, or { by } naming one`);
  return by;
}

// OpenRouter's limit as a price here. Each whole 1 of it is a million base units of credit
// (100 credits), read to 6 decimals at most and never rounded into a limit the client did not set.
const MAX_PRICE_DECIMALS = 6;
const MAX_PRICE_TERMS = `per million tokens, above 0 and to ${MAX_PRICE_DECIMALS} decimals at most: each 1 is ${(10 ** MAX_PRICE_DECIMALS).toLocaleString('en-US')} base units of credit`;
function routeMaxPriceOf(value): Route['max_price'] {
  if (!isObject(value)) invalid(`provider.max_price must be { prompt, completion }, ${MAX_PRICE_TERMS}`);
  for (const [field, limit] of Object.entries(value)) {
    if (given(limit) && !isKeyOf(MAX_PRICE_PARTS, field)) invalid('provider.max_price takes prompt and completion only: image and request prices are not supported, since an image is billed as prompt tokens and nothing is priced per request');
  }
  const part = v => {
    if (!given(v)) return null;
    const credits = typeof v === 'number' && v > 0 ? toBaseUnits(String(v), MAX_PRICE_DECIMALS) : null;
    return credits ?? invalid(`provider.max_price.prompt and .completion must be ${MAX_PRICE_TERMS}`);
  };
  return Object.fromEntries(Object.entries(MAX_PRICE_PARTS).map(([field, pricePart]) => [pricePart, part(value[field])])) as Route['max_price'];
}

// The levels a request takes, each once, as OpenRouter writes them. A body is bounded in bytes,
// so a list of repeated levels is short work, and comes out no longer than the levels there are.
function quantizationsOf(value) {
  const valid = Array.isArray(value) && value.every(level => typeof level === 'string' && QUANTIZATION_LEVELS.includes(level));
  if (!valid) invalid(`provider.quantizations must be a list of ${QUANTIZATION_LEVELS.join(', ')}`);
  return [...new Set<string>(value)];
}

function objectOrNothing(value, what) {
  if (!given(value)) return {};
  return isObject(value) ? value : invalid(`${what} must be an object`);
}

export function routePreferences(body): Route {
  const route: Route = { ...DEFAULT_ROUTE };
  if (given(body.models)) {
    const valid = Array.isArray(body.models) && body.models.length <= MAX_FALLBACK_MODELS && body.models.every(model => bounded(model, MAX_NAME_LENGTH));
    if (!valid) invalid(`models must be a list of at most ${MAX_FALLBACK_MODELS} model names or ids`);
    route.models = [...new Set<string>(body.models)];
  }
  const provider = objectOrNothing(body.provider, 'provider');
  for (const [field, value] of Object.entries(provider)) {
    if (!given(value)) continue;
    if (isKeyOf(NOT_HONORED, field) && !(isKeyOf(NO_EFFECT, field) && NO_EFFECT[field] === value)) invalid(NOT_HONORED[field]);
    if (!isKeyOf(NOT_HONORED, field) && !TAKEN.includes(field)) invalid(`provider.${field} is not supported`);
  }
  if (given(provider.sort)) route.sort = sortOf(provider.sort);
  for (const field of ['order', 'ignore']) if (given(provider[field])) route[field] = peerIdsOf(provider[field], `provider.${field}`);
  if (given(provider.only)) route.only = peerIdsOf(provider.only, 'provider.only');
  for (const field of ['allow_fallbacks', 'require_parameters']) {
    if (given(provider[field]) && typeof provider[field] !== 'boolean') invalid(`provider.${field} must be true or false`);
  }
  if (provider.allow_fallbacks === false) route.allow_fallbacks = false;
  if (given(provider.max_price)) route.max_price = routeMaxPriceOf(provider.max_price);
  if (given(provider.quantizations)) route.quantizations = quantizationsOf(provider.quantizations);
  // Deprecated, read for one release only: the object under the earlier name, where `uswarm` is not given.
  const ownName = given(body.uswarm) || !given(body.sidecar) ? 'uswarm' : 'sidecar';
  const own = objectOrNothing(body[ownName], ownName);
  for (const field of Object.keys(own)) if (given(own[field]) && !OWN.includes(field)) invalid(`${ownName}.${field} is not supported`);
  if (given(own.min_bits_per_weight)) {
    if (!bitsPerWeight(own.min_bits_per_weight)) invalid(`${ownName}.min_bits_per_weight must be a number above 0 and at most ${MAX_BITS_PER_WEIGHT}`);
    route.min_bits_per_weight = own.min_bits_per_weight;
  }
  if (given(own.trust_scope)) {
    if (typeof own.trust_scope !== 'string' || !TRUST_SCOPES.includes(own.trust_scope as TrustScope)) {
      invalid(`${ownName}.trust_scope must be one of ${TRUST_SCOPES.join(', ')}`);
    }
    route.trust_scope = own.trust_scope as TrustScope;
  }
  return route;
}
