// Everything a stranger can send this node, fed hostile input. Each target is given random values
// of every type and mutations of valid input made by the real code, and must hold its invariants:
// it never throws anything but its own typed refusal, its output is a fixed point of it, keeps
// every documented limit, and holds no field it did not read and no prototype key.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { mkdtemp } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { finalizeEvent, generateSecretKey, getPublicKey } from 'nostr-tools/pure';

import { newNonce } from '../../src/shared/protocol/identity.ts';
import * as paymentWire from '../../src/shared/protocol/payment-wire.ts';
import { WireSession } from '../../src/shared/protocol/wire-session.ts';
import { suggestedPrice } from '../../src/shared/economy/pricing.ts';
import { ROUTE_SORTS } from '../../src/shared/economy/provider-score.ts';
import * as protocol from '../../src/shared/protocol/protocol.ts';
import * as inference from '../../src/shared/protocol/inference-request.ts';
import { MAX_QUANT_LABEL_LENGTH, QUANTIZATION_LEVELS, QUANT_SCHEMES } from '../../src/shared/models/quantization.ts';
import * as receipts from '../../src/shared/economy/receipts.ts';
import * as anthropic from '../../src/server/http/anthropic-api.ts';
import { PUBLIC_CHANNEL, announcedAddress, announcer } from '../../src/server/network/discovery.ts';
import { modelIdOf } from '../../src/server/engines/engine-registry.ts';
import { GroupError, Groups, groupChannel } from '../../src/server/network/groups.ts';
import { MAX_BODY_BYTES } from '../../src/server/http/read-json.ts';
import * as openai from '../../src/server/http/openai-api.ts';
import { NOW, newIdentities, signedReceipt } from '../support/receipt-fixtures.ts';
import { FUZZ_RUNS, assertPlain, assertUntouched, fuzz, garble, limitsOf, mutate, plant, prototypeKeys, toJson, values, vocabularyOf } from './fuzz.ts';
import { startNode } from '../support/helpers.ts';

const {
  MAX_EXCHANGED_PEERS, MAX_FRAGMENT_LENGTH, MAX_GROUP_MEMBERS, MAX_FRAME_BYTES, MAX_NICKNAME_LENGTH, MAX_WANTED_MODELS,
  Reply, parseFrame, parseMessage, replyDelta, wireDeltas,
} = protocol;
const {
  InvalidRequestError, MAX_EMBEDDING_INPUTS, MAX_IMAGES, MAX_NAME_LENGTH, MAX_SCHEMA_CHARS, MAX_STOP_SEQUENCES, MAX_TOOLS, MAX_TOOL_CALLS,
  DEFAULT_ROUTE, MAX_FALLBACK_MODELS, MAX_ROUTE_PEERS, imageCount, inferenceRequest,
} = inference;
const { MAX_RECEIPT_IDS, MAX_RECEIPTS_PER_MESSAGE } = receipts;

const VOCABULARY = vocabularyOf(
  '../../src/shared/protocol/protocol.ts', '../../src/shared/protocol/inference-request.ts', '../../src/shared/protocol/payment-wire.ts', '../../src/shared/economy/receipts.ts',
  '../../src/server/http/openai-api.ts', '../../src/server/http/anthropic-api.ts', '../../src/server/network/groups.ts', '../../src/server/network/discovery.ts',
);
// Limits a list may be grown to: those of strings are reached by the generator's long strings instead.
const LIST_LIMITS = [MAX_EXCHANGED_PEERS, MAX_WANTED_MODELS, MAX_RECEIPT_IDS, MAX_RECEIPTS_PER_MESSAGE, MAX_IMAGES, MAX_TOOLS,
  MAX_FALLBACK_MODELS, MAX_ROUTE_PEERS, MAX_TOOL_CALLS, MAX_STOP_SEQUENCES, MAX_EMBEDDING_INPUTS, MAX_GROUP_MEMBERS, paymentWire.MAX_PAYMENT_OPTIONS];
const STRING_LIMITS = limitsOf(protocol, inference, receipts, paymentWire).filter(limit => limit < MAX_FRAME_BYTES);
// JSON schemas are passed on unread, so whatever they hold is theirs.
const OPAQUE = ['parameters', 'schema'];

const generator = (rng, json = true) => values(rng, { vocabulary: VOCABULARY, limits: STRING_LIMITS, json });

// Holds for the text of a request every route and the wire share.
function assertRequestWithinLimits(request) {
  // Sent to a peer, it fits one frame, whatever else the message and the frame carry beside it.
  const message = { type: 'request', job_id: randomUUID(), model_id: 'f'.repeat(64), nonce: 'n'.repeat(64), request };
  const frame = { type: 'signed', payload: JSON.stringify(message), seq: Number.MAX_SAFE_INTEGER, signature: 's'.repeat(88) };
  assert.ok(Buffer.byteLength(JSON.stringify(frame)) <= MAX_FRAME_BYTES, 'a request too large for a frame was taken');
  if (request.kind === 'embedding') {
    assert.ok(request.input.length <= MAX_EMBEDDING_INPUTS);
    return;
  }
  assert.ok((request.stop ?? []).length <= MAX_STOP_SEQUENCES);
  if (request.kind !== 'chat') return;
  assert.ok(imageCount(request) <= MAX_IMAGES);
  assert.ok((request.tools ?? []).length <= MAX_TOOLS);
  for (const tool of request.tools ?? []) assert.ok(JSON.stringify(tool.function.parameters ?? {}).length <= MAX_SCHEMA_CHARS);
  for (const message of request.messages) assert.ok((message.tool_calls ?? []).length <= MAX_TOOL_CALLS);
}

// Holds for what a client asked of its providers: the fields routePreferences reads and no other,
// each of the kind it is read as, within its limits.
function assertRouteWithinLimits(route) {
  assertPlain(route);
  assert.deepEqual(Object.keys(route).sort(), Object.keys(DEFAULT_ROUTE).sort());
  assert.ok(route.models.length <= MAX_FALLBACK_MODELS && route.models.every(model => typeof model === 'string' && model.length <= MAX_NAME_LENGTH));
  for (const peers of [route.order, route.ignore, route.only ?? []]) {
    assert.ok(peers.length <= MAX_ROUTE_PEERS && new Set(peers).size === peers.length && peers.every(peerId => /^[0-9a-f]{32}$/.test(peerId)));
  }
  assert.ok(route.sort === null || ROUTE_SORTS.includes(route.sort));
  assert.equal(typeof route.allow_fallbacks, 'boolean');
  if (route.max_price) assert.deepEqual(Object.keys(route.max_price).sort(), ['input', 'output']);
  assert.ok(route.min_bits_per_weight === null || Number.isFinite(route.min_bits_per_weight));
  if (route.quantizations) assert.ok(new Set(route.quantizations).size === route.quantizations.length && route.quantizations.every(level => QUANTIZATION_LEVELS.includes(level)));
}

// The request a client's body becomes, on whichever route.
const ROUTES = { chat: openai.chatCompletions, completion: openai.completions, embedding: openai.embeddings, messages: anthropic.messages };
// What a client may ask of its providers, the same on every route.
const ROUTING = {
  models: ['second', 'third'],
  provider: { sort: { by: 'latency', partition: 'model' }, order: ['a'.repeat(32)], only: ['a'.repeat(32), 'b'.repeat(32)], ignore: ['c'.repeat(32)], allow_fallbacks: false, require_parameters: true, data_collection: 'allow', max_price: { prompt: 0.0001, completion: 0.0004 }, quantizations: ['int4', 'fp8', 'unknown'] },
  sidecar: { min_bits_per_weight: 4 },
};
const PIXEL = `data:image/png;base64,${Buffer.from('a pixel').toString('base64')}`;
const SCHEMA = { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] };
const CLIENT_BODIES = {
  chat: [
    { model: 'm', messages: [{ role: 'user', content: 'Hello' }] },
    { model: 'm', messages: [{ role: 'user', content: 'Hello' }], ...ROUTING },
    {
      model: 'm', stream: true, stream_options: { include_usage: true }, max_completion_tokens: 64, temperature: 0.7, top_p: 0.9, seed: 3, stop: ['\n'],
      reasoning_effort: 'none', response_format: { type: 'json_schema', json_schema: { name: 'weather', schema: SCHEMA } },
      tools: [{ type: 'function', function: { name: 'get_weather', description: 'The weather', parameters: SCHEMA } }], tool_choice: 'auto', parallel_tool_calls: false,
      messages: [
        { role: 'developer', content: 'Be brief.' },
        { role: 'user', content: [{ type: 'text', text: 'And here?' }, { type: 'image_url', image_url: { url: PIXEL, detail: 'low' } }] },
        { role: 'assistant', content: null, tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Oslo"}' } }] },
        { role: 'tool', tool_call_id: 'call_1', content: 'Rain' },
      ],
    },
  ],
  completion: [{ model: 'm', prompt: 'Once upon a time', max_tokens: 8, stop: '.', provider: { sort: 'price' } }],
  embedding: [{ model: 'm', input: ['one', 'two'], encoding_format: 'base64', ...ROUTING }],
  messages: [{
    ...ROUTING,
    model: 'm', max_tokens: 64, system: [{ type: 'text', text: 'Be brief.' }], stop_sequences: ['\n'], thinking: { type: 'disabled' },
    tools: [{ name: 'get_weather', description: 'The weather', input_schema: SCHEMA }], tool_choice: { type: 'any', disable_parallel_tool_use: true },
    messages: [
      { role: 'user', content: [{ type: 'text', text: 'Weather?' }, { type: 'image', source: { type: 'base64', media_type: 'image/png', data: PIXEL.split(',')[1] } }] },
      { role: 'assistant', content: [{ type: 'thinking', thinking: 'hm' }, { type: 'tool_use', id: 'toolu_1', name: 'get_weather', input: { city: 'Oslo' } }] },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_1', content: [{ type: 'text', text: 'Rain' }] }] },
    ],
  }],
};
const clientRequests = () => Object.entries(CLIENT_BODIES).flatMap(([route, bodies]) => bodies.map(body => ROUTES[route](body).request));

// One valid message of every type the wire carries, each made the way a node makes it where
// that can be done outside a node. Prices are the real suggestion for the model's size.
async function wireSamples() {
  const [provider, consumer] = await newIdentities(2);
  const fingerprint = { kind: 'sha256', value: 'ab'.repeat(32) };
  const model_id = modelIdOf(fingerprint, 'qwen2.5:0.5b');
  const file_bytes = 397_821_952;
  const price = suggestedPrice(file_bytes);
  const receipt = await signedReceipt(provider, consumer);
  const { consumer_signature: _, ...offer } = receipt;
  const job_id = randomUUID();
  const requests = clientRequests();
  const groups = await Groups.open(join(await mkdtemp(join(tmpdir(), 'sidecar-fuzz-')), 'groups.json'), provider);
  const roster = groups.rosterOf(await groups.create('friends'));

  const address = fill => `0x${fill.repeat(40)}`;
  const hash = fill => `0x${fill.repeat(64)}`;
  const accepted = { scheme: 'exact', network: 'eip155:8453', asset: address('a'), amount: '3150', payTo: address('b'), maxTimeoutSeconds: 120, extra: { name: 'USD Coin', version: '2' } };
  const resource = { url: `sidecar://${provider.peerId}/credits/63`, description: '63 µSwarm credits' };
  const authorization = { from: address('d'), to: address('b'), value: '3150', validAfter: '0', validBefore: '1795000000', nonce: hash('e') };

  return [
    { type: 'announce', nickname: 'ada' },
    { type: 'peers', peers: [{ peer_id: consumer.peerId, address: 'endpointabc' }] },
    {
      type: 'catalog',
      models: [{
        model_id, name: 'qwen2.5:0.5b', price, fingerprint, verified: true, parameters: 494_032_768, bits_per_weight: 6.44, quantization: { label: 'Q4_K_M', bits: 4, scheme: 'int' }, format: 'gguf', converted_from: 'Qwen/Qwen2.5-0.5B-Instruct', source_stated: false, repository: null, file_bytes, active_bytes: file_bytes, context_length: 32_768,
        declared_name: 'Qwen2.5 0.5B Instruct', license: 'apache-2.0', loaded: true, ollama_tag: 'qwen2.5:0.5b', capabilities: protocol.CAPABILITIES, downloadable: false,
      }],
    },
    { type: 'wanted', models: [{ model_id, name: 'qwen2.5:0.5b', fingerprint, ollama_tag: 'hf.co/org/model:Q4_K_M' }] },
    ...requests.map(request => ({ type: 'request', job_id, model_id, price, nonce: newNonce(), request })),
    ...[{ text: 'Once' }, { reasoning: 'hm' }, { tool_call: { index: 0, id: 'call_1', name: 'get_weather', arguments: '{}' } }, { embedding: { index: 0, vector: [0.5, -1] } }]
      .flatMap(wireDeltas).map(delta => ({ type: 'fragment', job_id, ...delta })),
    { type: 'cancel', job_id },
    { type: 'response', job_id, usage: { completion_tokens: 2, prompt_tokens: 1 }, finish_reason: 'tool_calls' },
    { type: 'response', job_id, error: protocol.BUSY_REFUSAL },
    { type: 'credit', credit: 2048 },
    { type: 'receipt_offer', job_id, offer },
    { type: 'receipt_signed', job_id, receipt },
    { type: 'receipt_summary', ids: [await receipts.receiptId(receipt)] },
    { type: 'receipt_request', ids: [await receipts.receiptId(receipt)] },
    { type: 'receipt_batch', receipts: [receipt] },
    {
      type: 'payment_required', job_id, required: { x402Version: paymentWire.X402_VERSION, resource, accepts: [accepted] },
      binding: { address: address('b'), peer_signature: 'c2lnbmF0dXJl', wallet_signature: `0x${'1'.repeat(130)}` },
    },
    { type: 'payment', payload: { x402Version: paymentWire.X402_VERSION, resource, accepted, payload: { signature: `0x${'f'.repeat(130)}`, authorization } } },
    { type: 'payment_response', nonce: hash('e'), settlement: { success: true, transaction: hash('2'), network: 'eip155:8453', payer: address('d') } },
    { type: 'payment_response', nonce: hash('e'), settlement: { success: false, transaction: '', network: 'eip155:8453', errorReason: 'expired' } },
    { type: 'payment_query', payer: address('d'), nonce: hash('e') },
    { type: 'cluster', request_id: job_id, action: 'pair', nonce: 'a'.repeat(32), proof: 'b'.repeat(64) },
    { type: 'cluster', request_id: job_id, action: 'start', token: 'c'.repeat(64) },
    { type: 'cluster', request_id: job_id, action: 'stop' },
    { type: 'cluster_reply', request_id: job_id, address: '192.168.1.2:50052', memory: { total_mib: 16384, free_mib: 8000 } },
    { type: 'cluster_reply', request_id: job_id, error: 'Not paired' },
    { type: 'group_roster', roster },
  ];
}

const SAMPLES = await wireSamples();
const TYPES = [...new Set(SAMPLES.map(message => message.type))];

test('every sample the fuzz starts from is a message the wire takes as it is', () => {
  for (const sample of SAMPLES) assert.deepEqual(parseMessage(JSON.stringify(sample)), sample, sample.type);
});

// Lists a message is refused whole for carrying more of than its limit, and lists cut to it.
const REFUSED_PAST = { wanted: ['models', MAX_WANTED_MODELS], receipt_summary: ['ids', MAX_RECEIPT_IDS], receipt_request: ['ids', MAX_RECEIPT_IDS], receipt_batch: ['receipts', MAX_RECEIPTS_PER_MESSAGE] };
const CUT_TO = { peers: ['peers', MAX_EXCHANGED_PEERS] };

function assertMessageWithinLimits(message, raw) {
  const refused = REFUSED_PAST[message.type];
  if (refused) assert.ok(raw[refused[0]].length <= refused[1], `a ${message.type} over its limit was taken`);
  const cut = CUT_TO[message.type];
  if (cut) assert.ok(message[cut[0]].length <= cut[1]);
  if (message.type === 'announce') assert.ok(message.nickname.length <= MAX_NICKNAME_LENGTH);
  if (message.type === 'catalog') for (const model of message.models) assert.ok(model.name.length <= MAX_NAME_LENGTH);
  // A quantization is a claim of three plain parts, or none.
  for (const { quantization: claim } of message.type === 'catalog' ? message.models : []) {
    if (claim === null) continue;
    assertPlain(claim);
    assert.deepEqual(Object.keys(claim).sort(), ['bits', 'label', 'scheme']);
    assert.ok(typeof claim.label === 'string' && claim.label.length <= MAX_QUANT_LABEL_LENGTH && (claim.bits === null || Number.isInteger(claim.bits)) && (claim.scheme === null || QUANT_SCHEMES.includes(claim.scheme)));
  }
  for (const model of ['catalog', 'wanted'].includes(message.type) ? message.models : []) {
    assert.ok(model.fingerprint === null || protocol.FINGERPRINT_KINDS.includes(model.fingerprint.kind));
  }
  if (message.type === 'wanted') assert.equal(new Set(message.models.map(model => model.model_id)).size, message.models.length);
  if (message.type === 'request') assertRequestWithinLimits(message.request);
  if (message.type === 'fragment') {
    for (const text of [message.text, message.reasoning, message.tool_call?.arguments]) assert.ok((text ?? '').length <= MAX_FRAGMENT_LENGTH);
  }
  if (message.type === 'payment_required') assert.ok(message.required.accepts.length <= paymentWire.MAX_PAYMENT_OPTIONS);
  if (message.type === 'group_roster') assert.ok(message.roster.members.length <= MAX_GROUP_MEMBERS);
}

// What a peer could send: a mutated valid message, one cut or corrupted as text, an object of
// a known type with random fields, or any value at all.
function wireInput(rng, generate) {
  switch (rng.int(4)) {
    case 0: return toJson(plant(rng, mutate(rng, rng.pick(SAMPLES), generate, LIST_LIMITS)));
    case 1: return garble(rng, JSON.stringify(rng.pick(SAMPLES)));
    case 2: return toJson(plant(rng, { ...generate.object(), type: rng.pick(TYPES) }));
    default: return toJson(generate.value());
  }
}

test('a message from a peer is read as null or as a message of its type that reads the same again, within its limits and with nothing unread in it', async () => {
  const prototypes = prototypeKeys();
  await fuzz('parseMessage', async (rng, timed) => {
    const json = wireInput(rng, generator(rng));
    // A connection drops a frame this long before anything reads it.
    if (Buffer.byteLength(json) > MAX_FRAME_BYTES) return;
    const message = await timed(() => parseMessage(json));
    if (message === null) return;
    const raw = JSON.parse(json);
    assert.ok(TYPES.includes(message.type), `a message of type ${JSON.stringify(message.type)} came out`);
    assert.equal(message.type, raw.type);
    assert.deepEqual(parseMessage(JSON.stringify(message)), message);
    assertPlain(message, OPAQUE);
    assertMessageWithinLimits(message, raw);
  });
  assertUntouched(prototypes);
});

test('a frame is read as null, a hello or a signed envelope, the same when read again', async () => {
  const [peer] = await newIdentities(1);
  const frames = [
    { type: 'hello', public_key: peer.publicKey, nonce: newNonce() },
    { type: 'signed', payload: JSON.stringify(SAMPLES[0]), seq: 1, signature: peer.publicKey.slice(0, 86) },
  ];
  await fuzz('parseFrame', async (rng, timed) => {
    const generate = generator(rng);
    const json = rng.chance(0.5) ? toJson(plant(rng, mutate(rng, rng.pick(frames), generate))) : rng.chance(0.5) ? garble(rng, JSON.stringify(rng.pick(frames))) : toJson(generate.value());
    const frame = await timed(() => parseFrame(json));
    if (frame === null) return;
    assert.ok(['hello', 'signed'].includes(frame.type));
    assert.deepEqual(parseFrame(JSON.stringify(frame)), frame);
    assertPlain(frame);
  });
});

// Throws `refusal`'s own error or returns what `read` returns.
function readOrRefuse(read, input, refusal) {
  try {
    return read(input);
  } catch (e) {
    if (e instanceof refusal) return null;
    throw e;
  }
}

test('a request is refused with InvalidRequestError or read into one that reads the same again, also across the wire', async () => {
  const valid = clientRequests();
  await fuzz('inferenceRequest', async (rng, timed) => {
    const generate = generator(rng, false);
    const raw = rng.chance(0.8) ? plant(rng, mutate(rng, rng.pick(valid), generate, LIST_LIMITS)) : { ...generate.object(), kind: rng.pick(['chat', 'completion', 'embedding']) };
    const request = await timed(() => readOrRefuse(inferenceRequest, raw, InvalidRequestError));
    if (request === null) return;
    assert.deepEqual(inferenceRequest(request), request);
    const sent = JSON.parse(JSON.stringify(request));
    assert.deepEqual(inferenceRequest(sent), sent);
    assertPlain(request, OPAQUE);
    assertRequestWithinLimits(request);
  });
});

test('a local client\'s body is refused with InvalidRequestError or becomes a request the wire takes as it is', async () => {
  await fuzz('translators', async (rng, timed) => {
    const generate = generator(rng, false);
    const route = rng.pick(Object.keys(ROUTES));
    const body = rng.chance(0.8) ? plant(rng, mutate(rng, rng.pick(CLIENT_BODIES[route]), generate, LIST_LIMITS)) : generate.value();
    const answer = await timed(() => readOrRefuse(ROUTES[route], body, InvalidRequestError));
    if (answer === null) return;
    assert.deepEqual(inferenceRequest(answer.request), answer.request);
    assertPlain(answer.request, OPAQUE);
    assertRequestWithinLimits(answer.request);
    assertRouteWithinLimits(answer.route);
  });
});

// A piece of a reply as Engine.infer hands it over (src/server/engines/engine-registry.ts): text and reasoning are
// text it found, and the rest is whatever the engine, another program, put in its JSON.
function engineDelta(rng, generate) {
  const long = () => (rng.chance(0.3) ? 'x\u{1F642}"'.repeat(1 + rng.int(3 * MAX_FRAGMENT_LENGTH)) : `${generate.string()}.`);
  const field = make => (rng.chance(0.8) ? make() : generate.value());
  switch (rng.int(4)) {
    case 0: return { text: long() };
    case 1: return { reasoning: long() };
    case 2: return { tool_call: { index: field(() => rng.int(MAX_TOOL_CALLS + 2)), id: field(generate.string), name: field(generate.string), arguments: field(long) } };
    default: return { embedding: { index: field(() => rng.int(MAX_EMBEDDING_INPUTS + 2)), vector: field(() => Array.from({ length: rng.int(4) }, () => rng.next() - 0.5)) } };
  }
}

const replyOf = deltas => deltas.reduce((reply, delta) => {
  reply.add(delta);
  return reply;
}, new Reply());

test('the pieces a provider sends are the pieces the asker reads, so both put the same reply together, and every one fits the wire', async () => {
  const job_id = randomUUID();
  await fuzz('wireDeltas', async (rng, timed) => {
    const delta = engineDelta(rng, generator(rng));
    const pieces = await timed(() => wireDeltas(delta));
    const received = await timed(() => pieces.map(piece => parseMessage(JSON.stringify({ type: 'fragment', job_id, ...piece }))));
    assert.deepEqual(received.map(message => message && JSON.stringify(replyDelta(message))), pieces.map(piece => JSON.stringify(piece)));
    for (const message of received) assertMessageWithinLimits(message, message);
    const sent = replyOf(pieces);
    assert.deepEqual(JSON.stringify(replyOf(received)), JSON.stringify(sent));
    // Text of any length crosses whole.
    const kind = ['text', 'reasoning'].find(key => typeof delta[key] === 'string');
    if (kind) assert.equal(sent[kind], delta[kind]);
  });
});

test('a receipt or offer that is not exactly one both peers signed is never verified or countersigned, and checking one never throws', async () => {
  const [provider, consumer] = await newIdentities(2);
  const receipt = await signedReceipt(provider, consumer);
  const { consumer_signature: _, ...offer } = receipt;
  const { provider_signature: __, ...body } = offer;
  const fields = Object.keys(receipt);
  const sameFields = (a, b) => fields.every(field => a[field] === b[field]);
  await fuzz('receipts', async (rng, timed) => {
    const generate = generator(rng);
    const raw = rng.chance(0.9) ? plant(rng, mutate(rng, receipt, generate)) : generate.value();
    const normalized = await timed(() => receipts.normalizeReceipt(raw));
    if (normalized) {
      assert.deepEqual(receipts.normalizeReceipt(normalized), normalized);
      assertPlain(normalized);
    }
    const verified = await timed(() => receipts.verifyReceipt(raw, NOW));
    if (verified) assert.ok(sameFields(verified.receipt, receipt), 'a changed receipt verified');
    const offered = rng.chance(0.9) ? plant(rng, mutate(rng, offer, generate)) : generate.value();
    const countersigned = await timed(() => receipts.countersign(offered, body, consumer.privateKey));
    if (countersigned.receipt) assert.equal(receipts.bodyMismatch(body, countersigned.receipt), null);
    else assert.equal(typeof countersigned.refused, 'string');
  }, FUZZ_RUNS / 4);
});

test('an x402 object is read as null or as exactly the object it reads again', async () => {
  const samples = SAMPLES.filter(message => message.type.startsWith('payment'));
  const readers = [
    [paymentWire.normalizePaymentRequired, message => message.required],
    [paymentWire.normalizePaymentPayload, message => message.payload],
    [paymentWire.normalizeSettlement, message => message.settlement],
    [paymentWire.normalizeBinding, message => message.binding],
  ];
  await fuzz('payment-wire', async (rng, timed) => {
    const generate = generator(rng, false);
    const [read, part] = rng.pick(readers);
    const valid = samples.map(part).filter(Boolean);
    const raw = rng.chance(0.9) ? plant(rng, mutate(rng, rng.pick(valid), generate, LIST_LIMITS)) : generate.value();
    const object = await timed(() => read(raw));
    if (object === null) return;
    assert.deepEqual(read(object), object);
    assert.deepEqual(read(JSON.parse(JSON.stringify(object))), object);
    assertPlain(object);
    if (object.accepts) assert.ok(object.accepts.length <= paymentWire.MAX_PAYMENT_OPTIONS);
  });
});

test('frames a stranger slips into a connection are never delivered and never stop or reorder the peer\'s own', async () => {
  const [alice, bob, mallory] = await newIdentities(3);
  await fuzz('WireSession', async (rng, timed) => {
    const generate = generator(rng);
    const [outbox, toAlice, delivered] = [[], [], []];
    const fromAlice = new WireSession({ identity: alice, write: frame => outbox.push(frame), onReady: () => {}, onMessage: () => {} });
    const toBob = new WireSession({ identity: bob, write: frame => toAlice.push(frame), onReady: () => {}, onMessage: message => delivered.push(message) });
    toBob.hello();
    await fromAlice.receive(toAlice[0]);
    fromAlice.hello();
    const sent = Array.from({ length: 1 + rng.int(4) }, () => rng.pick(SAMPLES));
    await Promise.all(sent.map(message => fromAlice.send(message)));
    const [hello, ...signed] = outbox;
    // Copies of what was sent so far, changed or not, and anything else.
    const strangers = seen => [
      toJson(plant(rng, mutate(rng, JSON.parse(rng.pick(seen)), generate))),
      garble(rng, rng.pick(seen)),
      rng.pick(seen),
      JSON.stringify({ type: 'hello', public_key: mallory.publicKey, nonce: newNonce() }),
      toJson(generate.value()),
    ].filter(() => rng.chance(0.4));
    await toBob.receive(hello);
    for (const [i, frame] of signed.entries()) {
      for (const stranger of strangers([hello, ...signed.slice(0, i + 1)])) await timed(() => toBob.receive(stranger));
      await timed(() => toBob.receive(frame));
    }
    assert.equal(toBob.remotePeerId, alice.peerId);
    assert.deepEqual(delivered, sent.map(message => parseMessage(JSON.stringify(message))));
  }, FUZZ_RUNS / 8);
});

test('an invite or roster changed in any way is refused with GroupError or changes nothing the owner signed', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'sidecar-fuzz-groups-'));
  const [owner, member, later] = await newIdentities(3);
  const owned = await Groups.open(join(dir, 'owner.json'), owner);
  const groupId = await owned.create('friends');
  const invite = await owned.invite(groupId, member.peerId) as unknown as string;
  await owned.invite(groupId, later.peerId);
  const newer = owned.rosterOf(groupId);
  const content = JSON.parse(Buffer.from(invite.slice('sidecar-invite:'.length), 'base64url').toString());
  const encode = value => `sidecar-invite:${Buffer.from(toJson(value)).toString('base64url')}`;
  const signedPart = roster => ({ group_id: roster.group_id, version: roster.version, members: roster.members });
  let joiner = 0;
  await fuzz('groups', async (rng, timed) => {
    const generate = generator(rng);
    const groups = await Groups.open(join(dir, `member-${joiner++}.json`), member);
    const text = [encode(plant(rng, mutate(rng, content, generate))), garble(rng, invite), generate.value()][rng.int(3)];
    const joined = await timed(() => groups.join(text).catch(e => {
      if (e instanceof GroupError) return null;
      throw e;
    }));
    if (joined) assert.deepEqual(signedPart(groups.rosterOf(joined)), signedPart(content.roster));
    else await groups.join(invite);
    // A roster a peer passes on reaches the group only as the wire reads it.
    const json = toJson(plant(rng, mutate(rng, { type: 'group_roster', roster: newer }, generate, LIST_LIMITS)));
    const passedOn = await timed(() => parseMessage(json));
    if (passedOn && await timed(() => groups.adopt(passedOn.roster))) assert.deepEqual(signedPart(groups.rosterOf(groupId)), signedPart(newer));
  }, FUZZ_RUNS / 8);
});

test('an announcement from anywhere opens to an address only when it is a current, signed one on the channel, and reading one never throws', async () => {
  const self = generateSecretKey();
  const stranger = generateSecretKey();
  const address = 'endpointabc';
  const channels = [PUBLIC_CHANNEL, groupChannel(Buffer.alloc(32, 7).toString('base64url'))];
  const announcements = await Promise.all(channels.map(channel => announcer(stranger, channel, () => address)()));
  await fuzz('announcedAddress', async (rng, timed) => {
    const generate = generator(rng);
    const at = rng.int(channels.length);
    const channel = channels[at];
    const valid = announcements[at];
    const tag = (name, fallback) => [name, rng.chance(0.7) ? fallback : generate.string()];
    // As a relay or the DHT hands it over, any JSON; or signed by its own key and saying anything.
    const event = rng.chance(0.5)
      ? JSON.parse(toJson(rng.chance(0.7) ? plant(rng, mutate(rng, valid, generate)) : generate.value()))
      : finalizeEvent({
        kind: rng.chance(0.8) ? valid.kind : rng.int(70000),
        created_at: valid.created_at,
        tags: [tag('d', channel.tag), tag('expiration', valid.tags[1][1])].filter(() => rng.chance(0.9)),
        content: rng.chance(0.5) ? valid.content : generate.string(),
      }, rng.chance(0.9) ? stranger : self);
    const opened = await timed(() => announcedAddress(event, channel, getPublicKey(self)));
    assert.ok(opened === null || typeof opened === 'string');
    if (opened !== null) {
      assert.notEqual(event.pubkey, getPublicKey(self));
      assert.equal(event.tags.find(([name]) => name === 'd')?.[1], channel.tag);
    }
  });
});

test('whatever body a local program posts, the node answers with an error in the route\'s shape and never an internal error', async t => {
  const node = await startNode(t, { engines: [], nostr_relays: [], dht_bootstrap: [], iroh_relays: [] });
  const paths = { chat: '/v1/chat/completions', completion: '/v1/completions', embedding: '/v1/embeddings', messages: '/v1/messages' };
  // Routes that read fields out of the body and do nothing that leaves the node.
  const pageRoutes = ['/api/groups/join', '/api/groups/leave', '/api/groups/invite', '/api/groups/remove', '/api/cluster/pair', '/api/payments/disclosure'];
  await fuzz('http', async (rng, timed) => {
    const generate = generator(rng);
    const route = rng.pick([...Object.keys(paths), 'page']);
    const path = route === 'page' ? rng.pick(pageRoutes) : paths[route];
    const body = toJson(route !== 'page' && rng.chance(0.7) ? mutate(rng, rng.pick(CLIENT_BODIES[route]), generate, LIST_LIMITS) : generate.value());
    // The node answers a longer one before it has all of it, which a client may not stay to read.
    if (Buffer.byteLength(body) > MAX_BODY_BYTES) return;
    const response = await timed(() => fetch(`${node.url}${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body }));
    const answer = await response.text();
    assert.notEqual(response.status, 500, `${path} ${body.slice(0, 300)}: ${answer.slice(0, 300)}`);
    if (['application/json', 'application/problem+json'].includes(response.headers.get('content-type'))) JSON.parse(answer);
  }, FUZZ_RUNS / 4);
});
