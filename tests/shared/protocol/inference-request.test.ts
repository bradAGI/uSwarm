import { test } from 'node:test';
import assert from 'node:assert/strict';

import { QUANTIZATION_LEVELS } from '../../../src/shared/models/quantization.ts';
import {
  InvalidRequestError, MAX_IMAGES, MAX_IMAGE_BYTES, MAX_REQUEST_BYTES, MAX_SCHEMA_CHARS, MAX_STOP_SEQUENCES, MAX_TOOLS,
  DEFAULT_ROUTE, MAX_FALLBACK_MODELS, MAX_ROUTE_PEERS, capabilitiesNeeded, imageCount, inferenceRequest, routePreferences,
} from '../../../src/shared/protocol/inference-request.ts';
import { CHAT_REQUEST, FULL_CHAT, TOOLS } from '../../support/protocol-fixtures.ts';

test('a request keeps the fields it was read for and nothing else, and says what is wrong with one it refuses', () => {
  // Fields nobody reads are left behind at every level, so no blob reaches an engine or a peer unread.
  const extra = {
    ...FULL_CHAT, user: 'someone', logit_bias: { 50256: -100 }, metadata: { x: 1 },
    messages: FULL_CHAT.messages.map(message => ({ ...message, name: 'x', cache_control: { type: 'ephemeral' } })),
    tools: [{ ...TOOLS[0], cache_control: {}, function: { ...TOOLS[0].function, extra: 1 } }],
  };
  assert.deepEqual(inferenceRequest(extra), FULL_CHAT);
  // OpenAI's newer name for the system role reaches engines under the old one, and null stands for a field left out.
  assert.deepEqual(inferenceRequest({ ...CHAT_REQUEST, messages: [{ role: 'developer', content: 'Be brief.' }], temperature: null, stop: null }),
    { ...CHAT_REQUEST, messages: [{ role: 'system', content: 'Be brief.' }] });
  assert.deepEqual(inferenceRequest({ kind: 'completion', prompt: ['Once'], max_tokens: 3, stop: '.' }), { kind: 'completion', prompt: 'Once', max_tokens: 3, stop: ['.'] });
  assert.deepEqual(inferenceRequest({ kind: 'embedding', input: 'one' }), { kind: 'embedding', input: ['one'] });
  // Tools offered as an empty list are no tools at all, and a choice among none is no choice.
  assert.deepEqual(inferenceRequest({ ...CHAT_REQUEST, tools: [], tool_choice: 'auto' }), CHAT_REQUEST);

  assert.deepEqual(capabilitiesNeeded(FULL_CHAT), ['chat', 'tools', 'images']);
  assert.deepEqual(capabilitiesNeeded(CHAT_REQUEST), ['chat']);
  assert.deepEqual(capabilitiesNeeded({ kind: 'completion' }), ['completions']);
  assert.deepEqual(capabilitiesNeeded({ kind: 'embedding' }), ['embeddings']);

  const image = bytes => ({ type: 'image_url', image_url: { url: `data:image/png;base64,${Buffer.alloc(bytes).toString('base64')}` } });
  const userSays = (...parts) => ({ ...CHAT_REQUEST, messages: [{ role: 'user', content: parts }] });
  const refused = {
    'kind must be': { ...CHAT_REQUEST, kind: 'audio' },
    'messages must be a list': { ...CHAT_REQUEST, messages: [] },
    'role must be': { ...CHAT_REQUEST, messages: [{ role: 'root', content: 'hi' }] },
    'content must be a text or a list': { ...CHAT_REQUEST, messages: [{ role: 'user', content: 7 }] },
    'content\\[0\\] must be': { ...CHAT_REQUEST, messages: [{ role: 'user', content: ['hi'] }] },
    'content must be given': { ...CHAT_REQUEST, messages: [{ role: 'assistant', content: null }] },
    'max_tokens must be': { ...CHAT_REQUEST, max_tokens: 1.5 },
    'temperature must be': { ...CHAT_REQUEST, temperature: 3 },
    'seed must be': { ...CHAT_REQUEST, seed: 'x' },
    'stop must be': { ...CHAT_REQUEST, stop: Array(MAX_STOP_SEQUENCES + 1).fill('.') },
    'tool_call_id must be': { ...CHAT_REQUEST, messages: [{ role: 'tool', content: 'x' }] },
    'tool_calls\\[0\\] must be': { ...CHAT_REQUEST, messages: [{ role: 'assistant', content: null, tool_calls: [{ id: 'c', type: 'function', function: { name: 'f', arguments: {} } }] }] },
    'tools must be a list': { ...CHAT_REQUEST, tools: Array(MAX_TOOLS + 1).fill(TOOLS[0]) },
    'name must be 1 to 128': { ...CHAT_REQUEST, tools: [{ type: 'function', function: { name: 'get weather!' } }] },
    'parameters must be a JSON object of at most': { ...CHAT_REQUEST, tools: [{ type: 'function', function: { name: 'f', parameters: { d: 'x'.repeat(MAX_SCHEMA_CHARS) } } }] },
    'nested at most': { ...CHAT_REQUEST, tools: [{ type: 'function', function: { name: 'f', parameters: JSON.parse(`${'{"a":'.repeat(40)}1${'}'.repeat(40)}`) } }] },
    'tool_choice must be': { ...CHAT_REQUEST, tools: TOOLS, tool_choice: { type: 'function', function: { name: 'other' } } },
    'response_format must be': { ...CHAT_REQUEST, response_format: { type: 'xml' } },
    'fetches no URLs': userSays({ type: 'image_url', image_url: { url: 'https://example.com/cat.png' } }),
    'must be one of image/png': userSays({ type: 'image_url', image_url: { url: 'data:image/svg+xml;base64,PHN2Zz4=' } }),
    'not valid base64': userSays({ type: 'image_url', image_url: { url: 'data:image/png;base64,abcde' } }),
    [`at most ${MAX_IMAGE_BYTES} bytes`]: userSays(image(MAX_IMAGE_BYTES + 1)),
    [`at most ${MAX_IMAGES} images`]: userSays(...Array(MAX_IMAGES + 1).fill(image(10))),
    'content\\[0\\] must be \\{ type: "text", text \\}$': { ...CHAT_REQUEST, messages: [{ role: 'system', content: [image(10)] }] },
    'prompt must be': { kind: 'completion', prompt: ['a', 'b'], max_tokens: 1 },
    'input must be': { kind: 'embedding', input: ['one', ''] },
    [`larger than the ${MAX_REQUEST_BYTES}`]: { ...CHAT_REQUEST, messages: [{ role: 'user', content: 'x'.repeat(MAX_REQUEST_BYTES) }] },
  };
  for (const [reason, request] of Object.entries(refused)) assert.throws(() => inferenceRequest(request), { name: 'Error', constructor: InvalidRequestError, message: new RegExp(reason) });
  // Exactly at its limits, a request is taken.
  assert.equal(imageCount(inferenceRequest(userSays(...Array(MAX_IMAGES - 1).fill(image(10)), image(MAX_IMAGE_BYTES)))), MAX_IMAGES);
});

test('a client\'s routing fields are read into what the node can honor, and every field it cannot honor is refused, not ignored', () => {
  const [a, b] = ['a'.repeat(32), 'b'.repeat(32)];
  assert.deepEqual(routePreferences({}), DEFAULT_ROUTE);
  assert.deepEqual(routePreferences({ provider: null, uswarm: null, models: null }), DEFAULT_ROUTE);
  assert.deepEqual(routePreferences({
    models: ['second', 'third', 'second'],
    provider: {
      sort: { by: 'throughput', partition: 'model' }, order: [b, a, b], only: [a, b], ignore: [], allow_fallbacks: false, require_parameters: true, data_collection: 'allow', zdr: false,
      max_price: { completion: 0.5 }, quantizations: ['fp8', 'int4', 'fp8', 'unknown'],
    },
    uswarm: { min_bits_per_weight: 4.5 },
  }), {
    models: ['second', 'third'], sort: 'throughput', order: [b, a], only: [a, b], ignore: [], allow_fallbacks: false, max_price: { input: null, output: 500_000 }, quantizations: ['fp8', 'int4', 'unknown'], min_bits_per_weight: 4.5, trust_scope: null,
  });
  // The object's deprecated name is read for one release, and `uswarm` wins where both are given.
  assert.equal(routePreferences({ sidecar: { min_bits_per_weight: 6 } }).min_bits_per_weight, 6);
  assert.equal(routePreferences({ sidecar: { min_bits_per_weight: 6 }, uswarm: { min_bits_per_weight: 8 } }).min_bits_per_weight, 8);
  // Every level OpenRouter names is taken, and an empty list takes no copy at all.
  assert.deepEqual(routePreferences({ provider: { quantizations: QUANTIZATION_LEVELS } }).quantizations, QUANTIZATION_LEVELS);
  assert.deepEqual(routePreferences({ provider: { quantizations: [] } }).quantizations, []);
  for (const sort of ['price', 'latency']) assert.equal(routePreferences({ provider: { sort } }).sort, sort);
  // OpenRouter's limit per million tokens is read at the payment token's peg, a credit for each of its base units, exactly.
  const limits = [[{ prompt: 1, completion: 2 }, { input: 1_000_000, output: 2_000_000 }], [{ prompt: 0.000001 }, { input: 1, output: null }], [{ completion: 0.15 }, { input: null, output: 150_000 }]];
  for (const [given, read] of limits) assert.deepEqual(routePreferences({ provider: { max_price: given } }).max_price, read);

  const refused = {
    'image and request prices': { provider: { max_price: { prompt: 1, image: 0.01 } } },
    'max_price.prompt and .completion must be': { provider: { max_price: { completion: 0.0000001 } } },
    'each 1 is 1,000,000 base units of credit': { provider: { max_price: { prompt: -1 } } },
    'provider.max_price must be': { provider: { max_price: 5 } },
    'provider.sort "throughput"': { provider: { preferred_min_throughput: 50 } },
    'provider.sort "latency"': { provider: { preferred_max_latency: 2 } },
    'data_collection "deny"': { provider: { data_collection: 'deny' } },
    'zdr cannot be honored': { provider: { zdr: true } },
    'provider.surprise is not supported': { provider: { surprise: 1 } },
    'provider.sort must be one of': { provider: { sort: 'cheapest' } },
    'partition must be "model"': { provider: { sort: { by: 'price', partition: 'none' } } },
    'provider.order must be a list of at most': { provider: { order: ['ada'] } },
    'provider.only must be a list': { provider: { only: a } },
    'provider.ignore must be a list': { provider: { ignore: Array.from({ length: MAX_ROUTE_PEERS + 1 }, (_, i) => i.toString(16).padStart(32, '0')) } },
    'allow_fallbacks must be true or false': { provider: { allow_fallbacks: 'no' } },
    'provider must be an object': { provider: ['price'] },
    'models must be a list of at most': { models: Array.from({ length: MAX_FALLBACK_MODELS + 1 }, (_, i) => `m${i}`) },
    'models must be a list': { models: [''] },
    'uswarm.max_price is not supported': { uswarm: { max_price: { input: 5 } } },
    'uswarm.min_bits_per_weight must be': { uswarm: { min_bits_per_weight: 65 } },
    'uswarm.surprise is not supported': { uswarm: { surprise: true } },
    // The deprecated spelling is held to the same rules, under its own name.
    'sidecar.surprise is not supported': { sidecar: { surprise: true } },
  };
  for (const [reason, body] of Object.entries(refused)) assert.throws(() => routePreferences(body), { constructor: InvalidRequestError, message: new RegExp(reason) }, reason);
  // Only OpenRouter's own levels, as it writes them, in a list.
  for (const quantizations of [['int3'], 'int4', ['INT4'], [['int4']], { 0: 'int4' }, ['mixed']]) {
    assert.throws(() => routePreferences({ provider: { quantizations } }), { constructor: InvalidRequestError, message: /provider.quantizations must be a list of/ }, JSON.stringify(quantizations));
  }
});

// A list is looked up by its text, which is written out one level at a time.
const deepList = (value, depth = 100_000) => JSON.parse(`${'['.repeat(depth)}${JSON.stringify(value)}${']'.repeat(depth)}`);

test('a kind or role given as a list nested too deep to write as text is refused as invalid', () => {
  assert.throws(() => inferenceRequest({ ...CHAT_REQUEST, kind: deepList('chat') }), InvalidRequestError);
  assert.throws(() => inferenceRequest({ ...CHAT_REQUEST, messages: [{ role: deepList('developer'), content: 'Hi' }] }), InvalidRequestError);
});
