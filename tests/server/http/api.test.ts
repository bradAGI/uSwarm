// The local API as clients use it: OpenAI's and Anthropic's own SDKs, pointed at a node, against
// real engines, answered by the node's engine and by a peer's. Every request a peer answers is
// checked in both ledgers and in the receipt both sides signed.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { crc32, deflateSync } from 'node:zlib';

import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';

import { IMAGE_PROMPT_TOKENS, billedRequest } from '../../../src/shared/economy/credits.ts';
import { TOKEN_DECIMALS, fromBaseUnits } from '../../../src/shared/economy/money.ts';
import { cost } from '../../../src/shared/economy/pricing.ts';
import { CAPABILITY_REFUSAL, IMAGES_REFUSAL, Reply } from '../../../src/shared/protocol/protocol.ts';
import { MAX_IMAGES, MAX_IMAGE_BYTES, inferenceRequest } from '../../../src/shared/protocol/inference-request.ts';
import { ALONE, ENGINES, llamaServerOrStandIn, MODEL, MODEL_ID, ON_APPLE_SILICON, joinAsPeer, request, scratchDir, sharing, startNode, startRelay, stateWhen } from '../../support/helpers.ts';

const TIMEOUT_MS = 600_000;
// A price as OpenRouter's `provider.max_price` takes it: numbers per million tokens, each 1 a million credits.
const atThePeg = ({ input, output }) => ({ prompt: Number(fromBaseUnits(input, TOKEN_DECIMALS)), completion: Number(fromBaseUnits(output, TOKEN_DECIMALS)) });
// Real models for what the tiny fixture cannot do, each a GGUF file named by an environment variable:
// a chat model whose template takes tools (Qwen2.5-0.5B-Instruct), a thinking model (Qwen3-0.6B),
// and a vision model with its projector (SmolVLM-256M-Instruct and its mmproj).
// The real models run under a name of their own, as an owner names them with --alias: an engine
// started on a bare path is known to peers by the file's name only, which node.test.ts covers.
const ALIAS = 'api-model';
const { SIDECAR_TOOL_MODEL: TOOL_MODEL, SIDECAR_THINKING_MODEL: THINKING_MODEL, SIDECAR_VISION_MODEL: VISION_MODEL, SIDECAR_VISION_MMPROJ: VISION_MMPROJ } = process.env;
const MLX_THINKING_MODEL = 'mlx-community/Qwen3-0.6B-4bit';
const needs = (value, name) => (value ? false : `set ${name} to the model's GGUF file`);

const WEATHER_TOOL = {
  type: 'function',
  function: { name: 'get_weather', description: 'The current weather in a city', parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } },
};
const WEATHER_QUESTION = { role: 'user', content: 'What is the weather in Paris right now? Use the tool.' };
const WEATHER_REPORT = JSON.stringify({ temperature_c: 18, sky: 'clear' });

// The node's answers carry fields the SDKs' types do not name (`sidecar`, `reasoning_content`), and the
// requests here carry OpenRouter's and the node's own, so the clients are untyped.
const openai = (node): any => new OpenAI({ baseURL: `${node.url}/v1`, apiKey: 'unused' });
// Anthropic's SDK adds /v1 itself.
const anthropic = (node): any => new Anthropic({ baseURL: node.url, apiKey: 'unused' });

const receiptsIn = async dataDir => (await readFile(join(dataDir, 'receipts.jsonl'), 'utf8')).trimEnd().split('\n').map(line => JSON.parse(line));

// A provider that shares `engine` at a pinned price, and a consumer with no engine that has it in view.
async function pair(t, engine, providerSettings = {}) {
  const relay = await startRelay(t);
  const swarm = { ...ALONE, nostr_relays: [relay.url], price_floor: 1, price_ceiling: 1 };
  const [providerDir, consumerDir] = [await scratchDir(), await scratchDir()];
  const provider = await startNode(t, { ...swarm, ...sharing(engine), ...providerSettings }, providerDir);
  const consumer = await startNode(t, swarm, consumerDir);
  const [{ price }] = (await stateWhen(consumer, state => state.network_models.length > 0) as any).network_models;
  return { provider, consumer, providerDir, consumerDir, price, booked: 0, receipts: 0 };
}

// Checks that a peer's answer was booked the same on both sides, `credits` more than before,
// and that both sides hold the same receipt for it, for those credits.
async function agreed(nodes, credits) {
  assert.ok(Number.isSafeInteger(credits) && credits > 0, `${credits} credits`);
  nodes.booked += credits;
  nodes.receipts += 1;
  // Waited for until it is there or past it, so that a booking that differs fails rather than waits.
  for (const [node, side] of [[nodes.provider, 'served'], [nodes.consumer, 'used']]) {
    const { totals, receipts_held: held } = await stateWhen(node, state => state.totals[side] >= nodes.booked && state.receipts_held >= nodes.receipts) as any;
    assert.deepEqual([totals[side], held], [nodes.booked, nodes.receipts], side);
  }
  const [given, kept] = [(await receiptsIn(nodes.providerDir)).at(-1), (await receiptsIn(nodes.consumerDir)).at(-1)];
  assert.deepEqual(given, kept);
  assert.equal(given.credits, credits);
}

// The same, for an answer whose credits the client's SDK does not pass on: the consumer's books say what they were.
async function agreedOnNext(nodes) {
  const { totals } = await stateWhen(nodes.consumer, state => state.totals.used > nodes.booked) as any;
  await agreed(nodes, totals.used - nodes.booked);
}

// What both sides bill for a chat as the client sent it and the reply it received.
function billedChat(nodes, body, { text = '', reasoning = '', calls = [] }, usage) {
  const reply = new Reply();
  for (const piece of [{ reasoning }, { text }].filter(piece => Object.values(piece)[0])) reply.add(piece);
  calls.forEach((call, index) => reply.add({ tool_call: { index, id: call.id, name: call.function.name, arguments: call.function.arguments } }));
  return cost(billedRequest(inferenceRequest({ kind: 'chat', ...body }), reply, { usage }), nodes.price);
}

// Each of the two ways a client reaches a model: the provider's own engine, and a peer.
const routes = nodes => [['local', nodes.provider], ['peer', nodes.consumer]];

test('OpenAI SDK: a tool-call round trip whole and streamed, legacy completions and JSON output, locally and through a peer', { timeout: TIMEOUT_MS, skip: needs(TOOL_MODEL, 'SIDECAR_TOOL_MODEL') }, async t => {
  const engine = await ENGINES['llama-server'](t, TOOL_MODEL, { alias: ALIAS, options: ['--jinja'] } as any);
  const nodes = await pair(t, engine);
  const listed = await openai(nodes.consumer).models.list();
  assert.deepEqual(listed.data.map(model => [model.id, model.owned_by, model.sidecar.capabilities]), [[engine.model, 'network', ['chat', 'completions', 'tools']]]);

  for (const [where, node] of routes(nodes)) {
    const client = openai(node);
    const asked = { model: engine.model, messages: [WEATHER_QUESTION], tools: [WEATHER_TOOL], tool_choice: 'required', max_tokens: 64, temperature: 0, seed: 7 };
    const called = await client.chat.completions.create(asked);
    const [choice] = called.choices;
    assert.equal(choice.finish_reason, 'tool_calls', where);
    const [call] = choice.message.tool_calls;
    assert.equal(call.function.name, 'get_weather');
    assert.equal(typeof JSON.parse(call.function.arguments).city, 'string');
    // The arguments the model wrote are reply text, billed as such on both sides.
    if (where === 'peer') {
      assert.equal(called.sidecar.cost, billedChat(nodes, asked, { text: choice.message.content ?? '', calls: [call] }, called.usage));
      await agreed(nodes, called.sidecar.cost);
    }

    // The SDK puts the streamed deltas back together into the same call.
    const streamed = await client.chat.completions.stream(asked).finalChatCompletion();
    const [streamedCall] = streamed.choices[0].message.tool_calls;
    assert.deepEqual([streamed.choices[0].finish_reason, streamedCall.function.name, typeof JSON.parse(streamedCall.function.arguments)], ['tool_calls', 'get_weather', 'object']);
    assert.match(streamedCall.id, /\S/);
    if (where === 'peer') await agreedOnNext(nodes);

    // The client runs the tool and returns its result; the model answers from it.
    const answer = await client.chat.completions.create({
      model: engine.model, max_tokens: 48, temperature: 0, tools: [WEATHER_TOOL], tool_choice: 'none',
      messages: [WEATHER_QUESTION, choice.message, { role: 'tool', tool_call_id: call.id, content: WEATHER_REPORT }],
    });
    assert.ok(answer.choices[0].message.content.length > 0, where);
    assert.equal(answer.choices[0].message.tool_calls, undefined);
    if (where === 'peer') await agreed(nodes, answer.sidecar.cost);

    // A legacy completion, whole and streamed.
    const completion = await client.completions.create({ model: engine.model, prompt: 'The capital of France is', max_tokens: 8, temperature: 0, stop: ['\n'] });
    assert.equal(completion.object, 'text_completion');
    assert.ok(completion.choices[0].text.length > 0, where);
    if (where === 'peer') await agreed(nodes, completion.sidecar.cost);
    let streamedText = '';
    for await (const chunk of await client.completions.create({ model: engine.model, prompt: 'The capital of France is', max_tokens: 8, temperature: 0, stop: ['\n'], stream: true, stream_options: { include_usage: true } })) {
      streamedText += chunk.choices[0]?.text ?? '';
      if (chunk.sidecar && where === 'peer') await agreed(nodes, chunk.sidecar.cost);
    }
    assert.equal(streamedText, completion.choices[0].text);

    // Output held to a JSON schema by the engine's grammar.
    const json = await client.chat.completions.create({
      model: engine.model, max_tokens: 32, temperature: 0,
      messages: [{ role: 'user', content: 'Give the number of legs a cat has.' }],
      response_format: { type: 'json_schema', json_schema: { name: 'legs', schema: { type: 'object', properties: { legs: { type: 'integer' } }, required: ['legs'] } } },
    });
    assert.equal(typeof JSON.parse(json.choices[0].message.content).legs, 'number');
    if (where === 'peer') await agreed(nodes, json.sidecar.cost);
  }

  // Asking for more than one choice is refused plainly, in OpenAI's error shape.
  await assert.rejects(openai(nodes.consumer).chat.completions.create({ model: engine.model, messages: [WEATHER_QUESTION], n: 2 }), { status: 400, message: /n must be 1/ });
});

test('Anthropic SDK: tool use and its result, the exact event stream, models and errors, locally and through a peer', { timeout: TIMEOUT_MS, skip: needs(TOOL_MODEL, 'SIDECAR_TOOL_MODEL') }, async t => {
  const engine = await ENGINES['llama-server'](t, TOOL_MODEL, { alias: ALIAS, options: ['--jinja'] } as any);
  const nodes = await pair(t, engine);
  const tool = { name: WEATHER_TOOL.function.name, description: WEATHER_TOOL.function.description, input_schema: WEATHER_TOOL.function.parameters };
  const question = { role: 'user', content: [{ type: 'text', text: WEATHER_QUESTION.content }] };

  for (const [where, node] of routes(nodes)) {
    const client = anthropic(node);
    const asked = { model: engine.model, max_tokens: 64, temperature: 0, system: 'You answer weather questions.', tools: [tool], tool_choice: { type: 'any' }, messages: [question] };
    const called = await client.messages.create(asked);
    assert.deepEqual([called.type, called.role, called.stop_reason], ['message', 'assistant', 'tool_use'], where);
    const use = called.content.find(block => block.type === 'tool_use');
    assert.deepEqual([use.name, typeof use.input.city], ['get_weather', 'string']);
    assert.ok(called.usage.input_tokens > 0 && called.usage.output_tokens > 0, `${where}: ${JSON.stringify(called.usage)}`);
    if (where === 'peer') await agreed(nodes, called.sidecar.cost);

    const answered = await client.messages.create({
      model: engine.model, max_tokens: 48, temperature: 0, tools: [tool], tool_choice: { type: 'none' },
      messages: [question, { role: 'assistant', content: called.content }, { role: 'user', content: [{ type: 'tool_result', tool_use_id: use.id, content: WEATHER_REPORT }] }],
    });
    assert.ok(['end_turn', 'max_tokens'].includes(answered.stop_reason), `${where}: ${answered.stop_reason}`);
    assert.ok(answered.content.some(block => block.type === 'text' && block.text.length > 0), where);
    if (where === 'peer') await agreed(nodes, answered.sidecar.cost);

    // The stream is exactly Anthropic's sequence: the message opens, each block opens, grows and
    // closes, and the message closes. The SDK assembles the same tool use from it.
    const stream = client.messages.stream(asked);
    const events = [];
    for await (const event of stream) events.push(event);
    const shape = events.map(event => (event.type === 'content_block_delta' ? `delta:${event.delta.type}` : event.type === 'content_block_start' ? `start:${event.content_block.type}` : event.type)).join(' ');
    assert.match(shape, /^message_start( start:(text|tool_use)( delta:(text_delta|input_json_delta))* content_block_stop)+ message_delta message_stop$/, shape);
    assert.match(shape, /start:tool_use( delta:input_json_delta)+ content_block_stop/);
    const final = await stream.finalMessage();
    assert.equal(final.stop_reason, 'tool_use');
    assert.equal(typeof final.content.find(block => block.type === 'tool_use').input.city, 'string');
    if (where === 'peer') await agreed(nodes, events.find(event => event.type === 'message_delta').sidecar.cost);
  }

  // Models are listed in Anthropic's shape for an Anthropic client, and in OpenAI's for anyone else.
  const models = await anthropic(nodes.consumer).models.list();
  assert.deepEqual(models.data.map(model => [model.type, model.id]), [['model', engine.model]]);
  assert.equal((await request(nodes.consumer, 'GET', '/v1/models')).body.object, 'list');
  // A request without max_tokens is refused, in Anthropic's error shape; an x-api-key header is accepted and ignored.
  await assert.rejects(anthropic(nodes.consumer).messages.create({ model: engine.model, messages: [question] }), (error => error.status === 400 && error.error.error.type === 'invalid_request_error') as (error: any) => boolean);
  const keyed = await request(nodes.provider, 'POST', '/v1/messages', { model: engine.model, max_tokens: 4, messages: [{ role: 'user', content: 'Hi' }] },
    { 'Content-Type': 'application/json', 'x-api-key': 'sk-anything', 'anthropic-version': '2023-06-01' } as any);
  assert.equal(keyed.status, 200, JSON.stringify(keyed.body));
  assert.equal(keyed.body.type, 'message');
});

// llama-server gives the same input the same vector when requests come one at a time, but not
// when they overlap: it batches them differently, and the results moved by up to 2e-4 in a run
// of 24 overlapping requests. Two separate asks are compared within ten times that; a vector
// handed over wrongly, cut short or given for another input is off by orders of magnitude more.
const ENGINE_NOISE = 2e-3;
const distance = (a, b) => Math.max(...a.map((value, i) => Math.abs(value - b[i])));
// Each vector matches its counterpart, and is nearer to it than to the vector of any other input.
function sameVectors(actual, expected, what) {
  assert.equal(actual.length, expected.length, what);
  actual.forEach((vector, index) => {
    assert.equal(vector.length, expected[index].length, what);
    assert.ok(distance(vector, expected[index]) < ENGINE_NOISE, `${what}: input ${index} is off by ${distance(vector, expected[index])}`);
    expected.forEach((other, j) => j === index || assert.ok(distance(vector, other) > distance(vector, expected[index]), `${what}: input ${index} matches input ${j}`));
  });
}

test('embeddings come back the same from the node\'s engine and from a peer, in floats or base64, billed as prompt tokens', { timeout: TIMEOUT_MS }, async t => {
  const engine = await llamaServerOrStandIn(t, MODEL, { options: ['--embedding', '--pooling', 'mean'] });
  const nodes = await pair(t, engine);
  const input = ['Once upon a time', 'there was a little dog'];
  const [listed] = (await openai(nodes.consumer).models.list()).data;
  assert.ok(listed.sidecar.capabilities.includes('embeddings'), JSON.stringify(listed.sidecar));

  const vectors: Record<string, number[][]> = {};
  for (const [where, node] of routes(nodes)) {
    // Each answer through a peer is billed for every input it embedded, as prompt tokens.
    const embedded = async asked => {
      // By id, the one name the node and its peer share: peers know a file only by its file's name.
      const answer = await openai(node).embeddings.create({ model: MODEL_ID, input, ...asked });
      if (where === 'peer') {
        const reply = new Reply();
        answer.data.forEach((_, index) => reply.add({ embedding: { index, vector: [0] } }));
        assert.equal(answer.sidecar.cost, cost(billedRequest({ kind: 'embedding', input }, reply, { usage: { prompt_tokens: answer.usage.prompt_tokens, completion_tokens: 0 } }), nodes.price));
        await agreed(nodes, answer.sidecar.cost);
      }
      return answer;
    };
    // The SDK asks for base64 unless told otherwise, and decodes it.
    const encoded = await embedded({});
    const plain = await embedded({ encoding_format: 'float' });
    assert.deepEqual(encoded.data.map(item => item.index), [0, 1]);
    assert.ok(plain.data.every(({ embedding }) => embedding.length > 0), where);
    sameVectors(encoded.data.map(item => item.embedding), plain.data.map(item => item.embedding), `${where}, base64 against floats`);
    vectors[where] = plain.data.map(item => item.embedding);
    assert.ok(plain.usage.prompt_tokens > 0, where);
  }
  sameVectors(vectors.peer, vectors.local, 'a peer passes on what its engine gave');
});

test('both SDKs pass OpenRouter\'s routing fields and fallback models through, refuse the ones the node cannot honor, and are told who answered and how fast', { timeout: TIMEOUT_MS }, async t => {
  const engine = await llamaServerOrStandIn(t);
  const nodes = await pair(t, engine);
  const providerId = nodes.provider.sidecar.peerId;
  // The SDKs send fields they do not know as they are. The first model is served by nobody, so the
  // next answers: by id, the one name the node and its peer share.
  const routing = {
    models: [MODEL_ID], provider: { sort: 'latency', only: [providerId], require_parameters: true, max_price: atThePeg(nodes.price) }, sidecar: { min_bits_per_weight: 1 },
  };
  const asked = { model: 'nobody-serves-this', messages: [{ role: 'user', content: 'Once upon a time' }], max_tokens: 8, temperature: 0, ...routing };
  const answeredFast = (sidecar, where) => {
    assert.deepEqual([sidecar.model_id, sidecar.peer], [MODEL_ID, where === 'peer' ? providerId : null], where);
    assert.ok(Number.isInteger(sidecar.first_token_ms) && sidecar.first_token_ms >= 0 && sidecar.tokens_per_second > 0, JSON.stringify(sidecar));
  };

  for (const [where, node] of routes(nodes)) {
    const whole = await openai(node).chat.completions.create(asked);
    answeredFast(whole.sidecar, where);
    if (where === 'peer') await agreed(nodes, whole.sidecar.cost);
    let closing;
    for await (const chunk of await openai(node).chat.completions.create({ ...asked, stream: true })) closing = chunk.sidecar ?? closing;
    answeredFast(closing, where);
    if (where === 'peer') await agreed(nodes, closing.cost);

    const message = await anthropic(node).messages.create({ ...asked, system: 'Tell a story.' });
    assert.equal(message.model, whole.model);
    answeredFast(message.sidecar, where);
    if (where === 'peer') await agreed(nodes, message.sidecar.cost);
    const events = [];
    for await (const event of anthropic(node).messages.stream({ ...asked, system: 'Tell a story.' })) events.push(event);
    const delta = events.find(event => event.type === 'message_delta');
    answeredFast(delta.sidecar, where);
    if (where === 'peer') await agreed(nodes, delta.sidecar.cost);
  }

  // A per-image limit of OpenRouter's has nothing here to hold to: refused, never ignored.
  const perImage = { ...asked, provider: { max_price: { prompt: 1, image: 0.01 } } };
  await assert.rejects(openai(nodes.consumer).chat.completions.create(perImage), (error => error.status === 400 && /image and request prices/.test(error.message)) as (error: any) => boolean);
  await assert.rejects(anthropic(nodes.consumer).messages.create(perImage), (error => error.status === 400 && error.error.error.type === 'invalid_request_error') as (error: any) => boolean);
  // A route that leaves no provider finds none, in each API's own error shape.
  const nobody = { ...asked, provider: { max_price: atThePeg({ ...nodes.price, output: nodes.price.output - 1 }) } };
  await assert.rejects(openai(nodes.consumer).chat.completions.create(nobody), (error => error.status === 404) as (error: any) => boolean);
  await assert.rejects(anthropic(nodes.consumer).messages.create(nobody), (error => error.status === 404 && error.error.error.type === 'not_found_error') as (error: any) => boolean);
});

test('a provider refuses what its model cannot do with a typed refusal, and the asker never sends what no provider offers', { timeout: TIMEOUT_MS }, async t => {
  const engine = await llamaServerOrStandIn(t);
  const relay = await startRelay(t);
  const provider = await startNode(t, { ...ALONE, nostr_relays: [relay.url], ...sharing(engine) });
  const consumer = await startNode(t, { ...ALONE, nostr_relays: [relay.url] });
  const [seen] = (await stateWhen(consumer, state => state.network_models.length > 0) as any).network_models;
  // The tiny model chats and completes, but its engine was not started to embed or to read images.
  assert.deepEqual(seen.capabilities, ['chat', 'completions', 'tools']);
  const refused = await request(consumer, 'POST', '/v1/embeddings', { model: MODEL_ID, input: 'x' });
  assert.deepEqual([refused.status, refused.body.error.message], [400, 'No peer that serves this model says it can do what the request needs (embeddings)']);

  // A peer that sends one anyway is told why, in words the asker matches.
  const peer = await joinAsPeer(t, relay.url);
  await peer.until(() => [...peer.links as Set<any>].some(link => link.remotePeerId === provider.sidecar.peerId));
  const link = [...peer.links as Set<any>].find(each => each.remotePeerId === provider.sidecar.peerId);
  await peer.until(() => peer.inbox.some(message => message.type === 'catalog' && message.models.length));
  const { model_id, price } = peer.inbox.findLast(message => message.type === 'catalog').models[0];
  const answerTo = async (job_id, asked) => {
    link.send({ type: 'request', job_id, model_id, price, nonce: `nonce-${job_id}`, request: asked });
    await peer.until(() => peer.inbox.some(message => message.type === 'response' && message.job_id === job_id));
    return peer.inbox.find(message => message.type === 'response' && message.job_id === job_id).error;
  };
  assert.equal(await answerTo('embed', { kind: 'embedding', input: ['x'] }), CAPABILITY_REFUSAL);
  assert.equal(await answerTo('look', { kind: 'chat', max_tokens: 4, messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url: pngDataUrl(2) } }] }] }), CAPABILITY_REFUSAL);
  assert.equal(provider.sidecar.state().totals.served, 0);

  // Images past the limits are refused before anything is asked of anyone.
  const tooBig = `data:image/png;base64,${Buffer.alloc(MAX_IMAGE_BYTES + 3).toString('base64')}`;
  for (const content of [[{ type: 'image_url', image_url: { url: tooBig } }], Array(MAX_IMAGES + 1).fill({ type: 'image_url', image_url: { url: pngDataUrl(2) } })]) {
    const answer = await request(provider, 'POST', '/v1/chat/completions', { model: engine.model, max_tokens: 4, messages: [{ role: 'user', content }] });
    assert.equal(answer.status, 400);
    assert.match(answer.body.error.message, /at most/);
  }
});

// A square PNG of one color, `size` pixels a side.
function pngDataUrl(size, [r, g, b] = [255, 0, 0]) {
  const chunk = (type, data) => {
    const body = Buffer.concat([Buffer.from(type), data]);
    const framed = Buffer.alloc(body.length + 8);
    framed.writeUInt32BE(data.length);
    body.copy(framed, 4);
    framed.writeUInt32BE(crc32(body), body.length + 4);
    return framed;
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(size, 0);
  header.writeUInt32BE(size, 4);
  header.set([8, 2], 8);
  const rows = Buffer.concat(Array.from({ length: size }, () => Buffer.from([0, ...Array(size).fill([r, g, b]).flat()])));
  const png = Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', header), chunk('IDAT', deflateSync(rows)), chunk('IEND', Buffer.alloc(0))]);
  return `data:image/png;base64,${png.toString('base64')}`;
}

test('a vision model reads an image sent through a peer that takes images, billed at the flat image charge, and a peer that does not refuses it', { timeout: TIMEOUT_MS, skip: needs(VISION_MODEL && VISION_MMPROJ, 'SIDECAR_VISION_MODEL and SIDECAR_VISION_MMPROJ') }, async t => {
  const engine = await ENGINES['llama-server'](t, VISION_MODEL, { alias: ALIAS, options: ['--mmproj', VISION_MMPROJ] } as any);
  const nodes = await pair(t, engine, { peer_images: true });
  const red = pngDataUrl(32);
  const asked = { model: engine.model, max_tokens: 8, temperature: 0, messages: [{ role: 'user', content: [{ type: 'text', text: 'What color is this image? One word.' }, { type: 'image_url', image_url: { url: red } }] }] };

  const seen = await openai(nodes.consumer).chat.completions.create(asked);
  assert.match(seen.choices[0].message.content, /red/i);
  const billed = billedChat(nodes, asked, { text: seen.choices[0].message.content }, seen.usage);
  assert.equal(seen.sidecar.cost, billed);
  assert.ok(billed >= cost({ prompt: IMAGE_PROMPT_TOKENS, reply: 0 }, nodes.price), 'the image is billed at its flat figure, as prompt tokens');
  await agreed(nodes, seen.sidecar.cost);
  const [, data] = red.split(',');
  const described = await anthropic(nodes.consumer).messages.create({
    model: engine.model, max_tokens: 8, temperature: 0,
    messages: [{ role: 'user', content: [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data } }, { type: 'text', text: 'What color is this image? One word.' }] }],
  });
  assert.match(described.content[0].text, /red/i);
  await agreed(nodes, described.sidecar.cost);

  // Images off: the provider stops offering them, and refuses a peer that sends one all the same.
  await nodes.provider.sidecar.updateSettings({ peer_images: false });
  await stateWhen(nodes.consumer, state => state.network_models[0]?.capabilities.includes('images') === false);
  const refused = await request(nodes.consumer, 'POST', '/v1/chat/completions', asked);
  assert.deepEqual([refused.status, refused.body.error.message], [400, 'No peer that serves this model says it can do what the request needs (chat, images)']);
  const peer = await joinAsPeer(t, nodes.consumer.sidecar.state().settings.nostr_relays[0]);
  await peer.until(() => peer.inbox.some(message => message.type === 'catalog' && message.models.length));
  const link = [...peer.links as Set<any>].find(each => each.remotePeerId === nodes.provider.sidecar.peerId);
  const { model_id, price } = peer.inbox.findLast(message => message.type === 'catalog' && message.models.length).models[0];
  link.send({ type: 'request', job_id: 'look', model_id, price, nonce: 'nonce-look', request: inferenceRequest({ kind: 'chat', ...asked }) });
  await peer.until(() => peer.inbox.some(message => message.type === 'response' && message.job_id === 'look'));
  assert.equal(peer.inbox.find(message => message.type === 'response' && message.job_id === 'look').error, IMAGES_REFUSAL);
  // The owner's own requests carry images whatever peers may send.
  assert.match((await openai(nodes.provider).chat.completions.create(asked)).choices[0].message.content, /red/i);
});

// A thinking model's reasoning arrives apart from its answer, locally and through a peer, is
// billed as written text on both sides, and is skipped when the client turns thinking off.
async function thinksApart(t, engine) {
  const nodes = await pair(t, engine);
  const asked = { model: engine.model, max_tokens: 1024, temperature: 0, messages: [{ role: 'user', content: 'What is 2 + 3? Answer with the number only.' }] };
  for (const [where, node] of routes(nodes)) {
    const client = openai(node);
    const whole = await client.chat.completions.create(asked);
    const { message } = whole.choices[0];
    assert.ok(message.reasoning_content.length > 0, `${where}: ${JSON.stringify(message)}`);
    assert.match(message.content, /5/);
    assert.doesNotMatch(message.content, /<think>/);
    if (where === 'peer') {
      assert.equal(whole.sidecar.cost, billedChat(nodes, asked, { text: message.content, reasoning: message.reasoning_content }, whole.usage));
      await agreed(nodes, whole.sidecar.cost);
    }

    // Streamed, the reasoning comes first, then the answer.
    const order = [];
    for await (const chunk of await client.chat.completions.create({ ...asked, stream: true })) {
      const delta = chunk.choices[0]?.delta ?? {};
      if (delta.reasoning_content && order.at(-1) !== 'reasoning') order.push('reasoning');
      if (delta.content && order.at(-1) !== 'answer') order.push('answer');
      if (chunk.sidecar && where === 'peer') await agreed(nodes, chunk.sidecar.cost);
    }
    assert.deepEqual(order, ['reasoning', 'answer']);

    // Thinking off, the answer comes straight away.
    const direct = await client.chat.completions.create({ ...asked, reasoning_effort: 'none' });
    assert.equal(direct.choices[0].message.reasoning_content, undefined, where);
    assert.match(direct.choices[0].message.content, /5/);
    if (where === 'peer') await agreed(nodes, direct.sidecar.cost);

    // Anthropic's client sees the reasoning as a thinking block, streamed as thinking deltas.
    const stream = anthropic(node).messages.stream(asked);
    const kinds = [];
    for await (const event of stream) if (event.type === 'content_block_delta') kinds.push(event.delta.type);
    assert.ok(kinds.includes('thinking_delta') && kinds.includes('text_delta') && kinds.indexOf('thinking_delta') < kinds.indexOf('text_delta'), `${where}: ${kinds.join(' ')}`);
    const final = await stream.finalMessage();
    assert.deepEqual(final.content.map(block => block.type), ['thinking', 'text']);
    if (where === 'peer') await agreedOnNext(nodes);
    const plain = await anthropic(node).messages.create({ ...asked, thinking: { type: 'disabled' } });
    assert.deepEqual(plain.content.map(block => block.type), ['text']);
    if (where === 'peer') await agreed(nodes, plain.sidecar.cost);
  }
}

test('a thinking model under llama-server thinks apart from its answer, locally and through a peer, and answers directly when asked not to think', { timeout: TIMEOUT_MS, skip: needs(THINKING_MODEL, 'SIDECAR_THINKING_MODEL') }, async t => {
  await thinksApart(t, await ENGINES['llama-server'](t, THINKING_MODEL, { alias: ALIAS, options: ['--jinja', '--reasoning-format', 'deepseek'] } as any));
});

test('a thinking model under MLX thinks apart from its answer, locally and through a peer, and answers directly when asked not to think', { timeout: TIMEOUT_MS, skip: !ON_APPLE_SILICON && 'MLX runs on Apple Silicon only' }, async t => {
  await thinksApart(t, await ENGINES.mlx(t, MLX_THINKING_MODEL));
});
