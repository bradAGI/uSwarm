import { test } from 'node:test';
import assert from 'node:assert/strict';

import { MAX_RECEIPT_IDS, MAX_RECEIPTS_PER_MESSAGE, receiptId } from '../../../src/shared/economy/receipts.ts';
import { QUANTIZATION_LEVELS } from '../../../src/shared/models/quantization.ts';
import { createSigner, newNonce } from '../../../src/shared/protocol/identity.ts';
import {
  InvalidRequestError, MAX_EMBEDDING_INPUTS, MAX_EXCHANGED_PEERS, MAX_FRAGMENT_LENGTH, MAX_FRAME_BYTES, MAX_IMAGES, MAX_IMAGE_BYTES, MAX_NICKNAME_LENGTH, MAX_REQUEST_BYTES, MAX_SCHEMA_CHARS, MAX_STOP_SEQUENCES, MAX_TOOLS, MAX_WANTED_MODELS,
  DEFAULT_ROUTE, MAX_FALLBACK_MODELS, MAX_ROUTE_PEERS, capabilitiesNeeded, imageCount, inferenceRequest, normalizeFingerprint, parseFrame, routePreferences,
} from '../../../src/shared/protocol/protocol.ts';
import { CHAT_REQUEST, PIXEL, PRICE, REQUEST, TOOLS, parseMessage, replyOf, replyOverTheWire, sampleDeltas } from '../../support/protocol-fixtures.ts';
import { generator, newIdentities, signedReceipt } from '../../support/receipt-fixtures.ts';

test('a reply cut into wire-sized pieces is put back together whole, tool calls and embeddings included', () => {
  const random = generator(9);
  const long = 'x'.repeat(MAX_FRAGMENT_LENGTH * 2 + 7);
  for (const deltas of [
    [{ text: long }],
    [{ tool_call: { index: 0, id: 'call_a', name: 'get_weather', arguments: long } }, { tool_call: { index: 1, id: 'call_b', name: 'f', arguments: '{}' } }],
    ...Array.from({ length: 200 }, () => sampleDeltas(random)),
  ]) {
    const sent = replyOf(deltas);
    const received = replyOverTheWire(deltas);
    assert.deepEqual([received.text, received.calls], [sent.text, sent.calls]);
  }
  assert.deepEqual(replyOverTheWire([{ embedding: { index: 3, vector: [0.5, -1] } }]).embeddings[3], [0.5, -1]);
});

// A request that uses every field a chat may carry, each in its own shape.
const FULL_CHAT = {
  kind: 'chat',
  messages: [
    { role: 'system', content: [{ type: 'text', text: 'Be brief.' }] },
    { role: 'user', content: [{ type: 'text', text: 'Weather in this city?' }, { type: 'image_url', image_url: { url: PIXEL, detail: 'low' } }] },
    { role: 'assistant', content: null, tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } }] },
    { role: 'tool', content: '18 C', tool_call_id: 'call_1' },
  ],
  max_tokens: 64,
  temperature: 0.7, top_p: 0.9, frequency_penalty: 0.5, presence_penalty: -0.5, seed: 42, stop: ['\n\n'],
  tools: TOOLS, tool_choice: { type: 'function', function: { name: 'get_weather' } }, parallel_tool_calls: false,
  response_format: { type: 'json_schema', json_schema: { name: 'weather', schema: { type: 'object' }, strict: true } },
};
const FINGERPRINT = { kind: 'sha256', value: 'ab'.repeat(32) };
const CATALOG_ENTRY = {
  model_id: 'f'.repeat(64), name: 'qwen2.5:0.5b', price: { input: 100_000, output: 400_000 }, fingerprint: FINGERPRINT, verified: true,
  parameters: 494_032_768, bits_per_weight: 6.44, quantization: { label: 'Q4_K_M', bits: 4, scheme: 'int' }, format: 'gguf', converted_from: 'Qwen/Qwen2.5-0.5B-Instruct', source_stated: false, repository: null, file_bytes: 397_821_952, active_bytes: 120_000_000, context_length: 32_768,
  declared_name: 'Qwen2.5 0.5B Instruct', license: 'apache-2.0', loaded: true, ollama_tag: 'qwen2.5:0.5b',
  capabilities: ['chat', 'completions', 'tools'], downloadable: false,
};
const WANTED_ENTRY = { model_id: 'f'.repeat(64), name: 'qwen2.5:0.5b', fingerprint: FINGERPRINT, ollama_tag: 'hf.co/org/model:Q4_K_M' };
const VALID_MESSAGES = [
  REQUEST,
  { type: 'announce', nickname: 'ada' },
  { type: 'announce', nickname: '' },
  { type: 'peers', peers: [{ peer_id: 'b'.repeat(32), address: 'endpointabc' }] },
  { type: 'catalog', models: [CATALOG_ENTRY, { ...CATALOG_ENTRY, model_id: 'e'.repeat(64), fingerprint: null, verified: false, parameters: null, bits_per_weight: null, quantization: null, format: null, converted_from: null, source_stated: false, repository: null, file_bytes: null, active_bytes: null, context_length: null, declared_name: null, license: null, loaded: false, ollama_tag: null, capabilities: [] },
    { ...CATALOG_ENTRY, model_id: 'd'.repeat(64), fingerprint: { kind: 'hf-revision', value: `huggingfacetb/smollm2-360m-instruct@${'c'.repeat(40)}` }, converted_from: null, source_stated: false, repository: 'HuggingFaceTB/SmolLM2-360M-Instruct' },
    // A radiance container whose weights are stored at several widths.
    { ...CATALOG_ENTRY, model_id: 'c'.repeat(64), format: 'rad', quantization: { label: 'Mixed 4+8-bit', bits: null, scheme: null }, context_length: 262_144 }] },
  { type: 'wanted', models: [WANTED_ENTRY, { model_id: 'e'.repeat(64), name: null, fingerprint: null, ollama_tag: null }] },
  { type: 'wanted', models: [] },
  { type: 'request', job_id: 'job1', model_id: 'f'.repeat(40), price: { input: 3, output: 12 }, nonce: 'bm9uY2U=', request: FULL_CHAT },
  { type: 'request', job_id: 'job1', model_id: 'f'.repeat(40), price: { input: 3, output: 12 }, nonce: 'bm9uY2U=', request: { kind: 'completion', prompt: 'Once', max_tokens: 16, stop: ['.'] } },
  { type: 'request', job_id: 'job1', model_id: 'f'.repeat(40), price: { input: 3, output: 12 }, nonce: 'bm9uY2U=', request: { kind: 'embedding', input: ['one', 'two'] } },
  { type: 'fragment', job_id: 'job1', text: 'Hi' },
  { type: 'fragment', job_id: 'job1', text: 'x'.repeat(MAX_FRAGMENT_LENGTH) },
  { type: 'fragment', job_id: 'job1', tool_call: { index: 0, id: 'call_1', name: 'get_weather', arguments: '{"ci' } },
  { type: 'fragment', job_id: 'job1', tool_call: { index: 0, arguments: 'ty":"Paris"}' } },
  { type: 'fragment', job_id: 'job1', embedding: { index: 1, vector: [0.25, -1, 3e-8] } },
  { type: 'cancel', job_id: 'job1' },
  { type: 'response', job_id: 'job1', usage: { completion_tokens: 2, prompt_tokens: 1 }, finish_reason: 'stop' },
  { type: 'response', job_id: 'job1', usage: { completion_tokens: 2, prompt_tokens: 1 }, finish_reason: 'tool_calls' },
  { type: 'response', job_id: 'job1', error: 'Model not served here' },
  { type: 'credit', credit: 2048 },
  { type: 'credit', credit: 0 },
  { type: 'receipt_summary', ids: ['a'.repeat(64)] },
  { type: 'receipt_request', ids: [] },
  { type: 'receipt_batch', receipts: [] },
];

test('every well-formed protocol message survives parsing unchanged', () => {
  for (const message of VALID_MESSAGES) {
    assert.deepEqual(parseMessage(JSON.stringify(message)), message, JSON.stringify(message).slice(0, 200));
  }
});

test('receipts cross the wire whole, and a batch keeps only the well-formed ones', async () => {
  const [provider, consumer] = await newIdentities(2);
  const receipt = await signedReceipt(provider, consumer);
  const { consumer_signature, ...offer } = receipt;
  for (const message of [
    { type: 'receipt_offer', job_id: 'job1', offer },
    { type: 'receipt_signed', job_id: 'job1', receipt },
    { type: 'receipt_summary', ids: [await receiptId(receipt)] },
    { type: 'receipt_batch', receipts: [receipt] },
  ]) assert.deepEqual(parseMessage(JSON.stringify(message)), message, message.type);
  // An offer carries one signature and a receipt two; neither passes for the other.
  assert.equal(parseMessage(JSON.stringify({ type: 'receipt_signed', job_id: 'job1', receipt: offer })), null);
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'receipt_offer', job_id: 'job1', offer: receipt })).offer, offer);
  // A total that is not what its tokens cost at its prices is not a receipt, wherever it turns up.
  const padded = { ...receipt, credits: receipt.credits + 1 };
  assert.equal(parseMessage(JSON.stringify({ type: 'receipt_offer', job_id: 'job1', offer: padded })), null);
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'receipt_batch', receipts: [padded, receipt, null, 'x'] })).receipts, [receipt]);
});

test('malformed or hostile protocol messages are rejected or stripped to safe types', () => {
  const rejected = [
    'not json', 'null', '[]', '42', '{}',
    { type: 'constructor' }, { type: 'toString' }, { type: 'unknown' }, { type: 'hello' },
    { type: 'catalog', models: 'all of them' },
    { ...REQUEST, request: undefined },
    { ...REQUEST, request: { ...CHAT_REQUEST, messages: 'hi' } },
    { ...REQUEST, request: { ...CHAT_REQUEST, kind: 'image' } },
    { ...REQUEST, request: { ...CHAT_REQUEST, max_tokens: -1 } },
    { type: 'fragment', job_id: 'j', tool_call: { index: 0 } },
    { type: 'fragment', job_id: 'j', tool_call: { index: -1, arguments: 'x' } },
    { type: 'fragment', job_id: 'j', tool_call: { index: 0, arguments: 'x'.repeat(MAX_FRAGMENT_LENGTH + 1) } },
    { type: 'fragment', job_id: 'j', embedding: { index: 0, vector: [] } },
    { type: 'fragment', job_id: 'j', embedding: { index: MAX_EMBEDDING_INPUTS, vector: [1] } },
    { type: 'fragment', job_id: 'j', embedding: { index: 0, vector: [1, '2'] } },
    ...[undefined, 0, -1, 1.5, '1', 1e300, 4, {}, [1, 4], { input: 1 }, { output: 4 }, { input: 0, output: 4 }, { input: 1, output: 2.5 }, { input: '1', output: 4 }, { input: 1, output: 1e300 }]
      .map(price => ({ ...REQUEST, price })),
    // A request whose nonce could not stand in a receipt would be one no receipt can be made for.
    ...[undefined, '', 7, 'two\nlines', 'x'.repeat(65)].map(nonce => ({ ...REQUEST, nonce })),
    // Lists of receipts or of their ids are refused whole when malformed or over their limit, never cut to fit.
    ...['receipt_summary', 'receipt_request'].flatMap(type => [
      { type }, { type, ids: 'all' }, { type, ids: ['short'] }, { type, ids: Array.from({ length: MAX_RECEIPT_IDS + 1 }, (_, i) => i.toString(16).padStart(64, '0')) },
    ]),
    { type: 'receipt_batch' }, { type: 'receipt_batch', receipts: Array(MAX_RECEIPTS_PER_MESSAGE + 1).fill({}) },
    { type: 'receipt_offer', job_id: 'j' }, { type: 'receipt_offer', job_id: 'j', offer: {} },
    { type: 'receipt_signed', job_id: 'j', receipt: {} },
    // The unsigned vouches this message carried are gone: only receipts say who served whom.
    { type: 'leaderboard', entries: [], my_total_served: 5 },
    { type: 'response', usage: { completion_tokens: 2, prompt_tokens: 1 } },
    { type: 'response', job_id: 'j', error: 7 },
    ...[undefined, -1, 1.5, '9', 1e300, null].map(credit => ({ type: 'credit', credit })),
    { type: 'fragment', text: 'no job id' },
    { type: 'fragment', job_id: 'j', text: 7 },
    { type: 'fragment', job_id: 'j', text: '' },
    // Cutting a fragment short would leave the two sides billing different text.
    { type: 'fragment', job_id: 'j', text: 'x'.repeat(MAX_FRAGMENT_LENGTH + 1) },
    { type: 'cancel' },
    // A list of wanted models is refused whole when it is not a list or is over its limit.
    { type: 'wanted' }, { type: 'wanted', models: 'all' }, { type: 'wanted', models: Array(MAX_WANTED_MODELS + 1).fill(WANTED_ENTRY) },
  ];
  for (const message of rejected) {
    const json = typeof message === 'string' ? message : JSON.stringify(message);
    assert.equal(parseMessage(json), null, json.slice(0, 200));
  }

  const catalog = parseMessage(JSON.stringify({
    type: 'catalog',
    models: [null, 'x', { name: 'no id', price: PRICE },
      {
        model_id: '"><img src=x>', name: 9, price: { ...PRICE, per_request: 5 }, extra: 'dropped', verified: true, fingerprint: { kind: 'sha256', value: 'short' },
        file_bytes: '<b>', active_bytes: 5, context_length: 2 ** 60, parameters: -4, bits_per_weight: 1e300, declared_name: 'x'.repeat(5000), license: ['mit'],
        loaded: 'yes', downloadable: 'yes', ollama_tag: 'x; rm -rf /', format: 'pickle', converted_from: 'https://huggingface.co/Qwen/Qwen3-0.6B', source_stated: true, quantization: { label: '<b>Q4</b>', bits: 4, scheme: 'int' },
      },
      // A model nobody could bill for is not listed at all.
      ...[undefined, 0, -3, 2.5, '2', 1e300, 2, { input: 2 }, { input: 2, output: 0 }, { input: -1, output: 2 }].map(price => ({ model_id: 'm', name: 'unpriced', price }))],
  }));
  // What is left of an entry is of the right type or absent, and an entry is fingerprinted only by a fingerprint that holds up.
  assert.deepEqual(catalog.models, [{
    model_id: '"><img src=x>', name: '', price: PRICE, fingerprint: null, verified: false,
    parameters: null, bits_per_weight: null, quantization: null, format: null, converted_from: null, source_stated: false, repository: null, file_bytes: null, active_bytes: null, context_length: null, declared_name: null, license: null, loaded: null, ollama_tag: null, capabilities: [], downloadable: false,
  }]);
  // The active size is part of the file: a claim of more, or of none, leaves the size of the file.
  const sized = activeBytes => parseMessage(JSON.stringify({ type: 'catalog', models: [{ ...CATALOG_ENTRY, active_bytes: activeBytes }] })).models[0].active_bytes;
  assert.deepEqual([1, CATALOG_ENTRY.file_bytes, CATALOG_ENTRY.file_bytes + 1, undefined, -1, 1.5, '7'].map(sized),
    [1, CATALOG_ENTRY.file_bytes, CATALOG_ENTRY.file_bytes, CATALOG_ENTRY.file_bytes, CATALOG_ENTRY.file_bytes, CATALOG_ENTRY.file_bytes, CATALOG_ENTRY.file_bytes]);
  // Only capabilities this version knows are read from a catalog, each once.
  const claimed = parseMessage(JSON.stringify({ type: 'catalog', models: [{ ...CATALOG_ENTRY, capabilities: ['tools', 'teleport', 'tools', 7, 'chat'] }] }));
  assert.deepEqual(claimed.models[0].capabilities, ['chat', 'tools']);
  // A repository is named, in any case, only beside the revision fingerprint that names it: other words for it are dropped.
  const served = { kind: 'hf-revision', value: `qwen/qwen3-0.6b@${'c'.repeat(40)}` };
  const named = (fingerprint, repository) => parseMessage(JSON.stringify({ type: 'catalog', models: [{ ...CATALOG_ENTRY, fingerprint, repository }] })).models[0].repository;
  assert.deepEqual([named(served, 'Qwen/Qwen3-0.6B'), named(served, 'Qwen/Qwen3-4B'), named(served, 'Qwen/../Qwen3-0.6B'), named(FINGERPRINT, 'Qwen/Qwen3-0.6B'), named(null, 'Qwen/Qwen3-0.6B')],
    ['Qwen/Qwen3-0.6B', null, null, null, null]);

  // A wanted entry keeps only an id of the right shape and what is well formed beside it, once per model.
  const wanted = parseMessage(JSON.stringify({
    type: 'wanted',
    models: [null, 'x', { model_id: 'short' }, { model_id: 'F'.repeat(64) },
      { model_id: 'd'.repeat(64), name: 'x'.repeat(5000), fingerprint: { kind: 'md5', value: 'a' }, ollama_tag: '../../etc:passwd tag', extra: 1 },
      { ...WANTED_ENTRY }, { ...WANTED_ENTRY, name: 'again' }],
  }));
  assert.deepEqual(wanted.models, [{ model_id: 'd'.repeat(64), name: null, fingerprint: null, ollama_tag: null }, { ...WANTED_ENTRY, name: 'again' }]);

  const revision = `org/model@${'c'.repeat(40)}`;
  for (const sound of [FINGERPRINT, { kind: 'sha256-parts', value: FINGERPRINT.value }, { kind: 'hf-revision', value: revision }, { kind: 'hf-revision', value: `gpt2@${'c'.repeat(40)}` }]) {
    assert.deepEqual(normalizeFingerprint({ ...sound, extra: 'dropped' }), sound, JSON.stringify(sound));
  }
  for (const unsound of [
    null, 'sha256', [], {}, { kind: 'sha256' }, { kind: 'md5', value: FINGERPRINT.value }, { kind: 'constructor', value: FINGERPRINT.value },
    { kind: 'sha256', value: FINGERPRINT.value.toUpperCase() }, { kind: 'sha256', value: `${FINGERPRINT.value}0` }, { kind: 'sha256', value: 7 },
    // A repository is named in lowercase, so one revision never has two fingerprints.
    { kind: 'hf-revision', value: revision.replace('org', 'Org') }, { kind: 'hf-revision', value: 'org/model' }, { kind: 'hf-revision', value: `org/model@${'c'.repeat(39)}` },
    { kind: 'hf-revision', value: `../model@${'c'.repeat(40)}/x` }, { kind: 'sha256', value: revision },
  ]) assert.equal(normalizeFingerprint(unsound), null, JSON.stringify(unsound));
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'announce', nickname: 'x'.repeat(99) })).nickname, 'x'.repeat(MAX_NICKNAME_LENGTH));

  // However many addresses a peer passes on, only so many are read, and only whole ones.
  const passedOn = Array.from({ length: 1000 }, (_, i) => ({ peer_id: `p${i}`, address: `a${i}` }));
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'peers', peers: passedOn })).peers, passedOn.slice(0, MAX_EXCHANGED_PEERS));
  const partial = [null, 'x', { peer_id: 'p' }, { address: 'a' }, { peer_id: 'p', address: 7 }, { peer_id: 'p', address: '' }, { peer_id: 'p', address: 'a'.repeat(5000) }];
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'peers', peers: partial })).peers, []);
  assert.equal(parseMessage(JSON.stringify({ type: 'peers', peers: 'everyone' })), null);

  // A reply without a usable count is one nobody is billed for, and one that ended for no reason this version knows simply stopped.
  const unknown = parseMessage(JSON.stringify({ type: 'response', job_id: 'j', usage: { completion_tokens: -3 }, finish_reason: 'content_filter' }));
  assert.deepEqual([unknown.usage, unknown.finish_reason], [{ completion_tokens: 0, prompt_tokens: 0 }, 'stop']);
});

test('every request a node takes fits in one frame, whatever characters its text is in', async () => {
  const [identity] = await newIdentities(1);
  const sign = createSigner(identity.privateKey, newNonce());
  const frameBytes = async request => Buffer.byteLength(JSON.stringify({ type: 'signed', ...(await sign(JSON.stringify({ ...REQUEST, request }))) }));
  const asking = text => ({ ...CHAT_REQUEST, messages: [{ role: 'user', content: text }] });
  // Each is written as more than one byte in a frame, by UTF-8 or by escaping in the message and again in the frame.
  for (const character of ['x', '"', '\\', '\u0001', '漢', '\u{1F642}']) {
    // As much of it as the limit would hold if JSON wrote it as it is.
    const text = character.repeat(Math.floor(MAX_REQUEST_BYTES / (JSON.stringify(character).length - 2)));
    const request = (() => {
      try {
        return inferenceRequest(asking(text));
      } catch (e) {
        if (e instanceof InvalidRequestError) return null;
        throw e;
      }
    })();
    if (request) assert.ok(await frameBytes(request) <= MAX_FRAME_BYTES, `a request in ${JSON.stringify(character)} is ${await frameBytes(request)} bytes as a frame`);
  }
  // Plain text close to the limit is still taken.
  assert.ok(await frameBytes(inferenceRequest(asking('x'.repeat(MAX_REQUEST_BYTES - 1024)))) <= MAX_FRAME_BYTES);
});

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
  assert.deepEqual(routePreferences({ provider: null, sidecar: null, models: null }), DEFAULT_ROUTE);
  assert.deepEqual(routePreferences({
    models: ['second', 'third', 'second'],
    provider: {
      sort: { by: 'throughput', partition: 'model' }, order: [b, a, b], only: [a, b], ignore: [], allow_fallbacks: false, require_parameters: true, data_collection: 'allow', zdr: false,
      max_price: { completion: 0.5 }, quantizations: ['fp8', 'int4', 'fp8', 'unknown'],
    },
    sidecar: { min_bits_per_weight: 4.5 },
  }), {
    models: ['second', 'third'], sort: 'throughput', order: [b, a], only: [a, b], ignore: [], allow_fallbacks: false, max_price: { input: null, output: 500_000 }, quantizations: ['fp8', 'int4', 'unknown'], min_bits_per_weight: 4.5,
  });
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
    'sidecar.max_price is not supported': { sidecar: { max_price: { input: 5 } } },
    'sidecar.min_bits_per_weight must be': { sidecar: { min_bits_per_weight: 65 } },
    'sidecar.surprise is not supported': { sidecar: { surprise: true } },
  };
  for (const [reason, body] of Object.entries(refused)) assert.throws(() => routePreferences(body), { constructor: InvalidRequestError, message: new RegExp(reason) }, reason);
  // Only OpenRouter's own levels, as it writes them, in a list.
  for (const quantizations of [['int3'], 'int4', ['INT4'], [['int4']], { 0: 'int4' }, ['mixed']]) {
    assert.throws(() => routePreferences({ provider: { quantizations } }), { constructor: InvalidRequestError, message: /provider.quantizations must be a list of/ }, JSON.stringify(quantizations));
  }
});

// JSON.parse reads nesting of any depth, and JSON.stringify and recursive walks overflow on it.
const nested = depth => JSON.parse(`${'{"a":'.repeat(depth)}1${'}'.repeat(depth)}`);

test('a schema nested too deep to walk is refused as invalid, from a client and from a peer', () => {
  const deep = { ...CHAT_REQUEST, tools: [{ type: 'function', function: { name: 'f', parameters: nested(100_000) } }] };
  assert.throws(() => inferenceRequest(deep), InvalidRequestError);
  assert.equal(parseMessage(JSON.stringify({ ...REQUEST, request: CHAT_REQUEST }).replace('"kind":"chat"', `"kind":"chat","response_format":{"type":"json_schema","json_schema":{"name":"f","schema":${'['.repeat(100_000)}${']'.repeat(100_000)}}}`)), null);
});

// A list is looked up by its text, which is written out one level at a time.
const deepList = (value, depth = 100_000) => JSON.parse(`${'['.repeat(depth)}${JSON.stringify(value)}${']'.repeat(depth)}`);

test('a kind or role given as a list nested too deep to write as text is refused as invalid', () => {
  assert.throws(() => inferenceRequest({ ...CHAT_REQUEST, kind: deepList('chat') }), InvalidRequestError);
  assert.throws(() => inferenceRequest({ ...CHAT_REQUEST, messages: [{ role: deepList('developer'), content: 'Hi' }] }), InvalidRequestError);
});

// A list of one name looks up the same handler as the name, and is not equal to it.
test('a message, frame or fingerprint whose type is a list holding a type is not that type', () => {
  assert.equal(parseMessage(JSON.stringify({ type: ['peers'], peers: [] })), null);
  assert.equal(parseFrame(JSON.stringify({ type: ['hello'], public_key: 'QUJD', nonce: 'bm9uY2U=' })), null);
  assert.equal(normalizeFingerprint({ kind: ['sha256'], value: 'ab'.repeat(32) }), null);
});

test('frames are either a hello or a signed envelope, nothing else', () => {
  const hello = { type: 'hello', public_key: `${'A'.repeat(87)}=`, nonce: 'bm9uY2U=' };
  const signed = { type: 'signed', payload: '{"type":"choke"}', seq: 1, signature: 'c2ln' };
  assert.deepEqual(parseFrame(JSON.stringify(hello)), hello);
  assert.deepEqual(parseFrame(JSON.stringify(signed)), signed);
  for (const bad of [
    { type: 'announce' }, { type: 'hello', public_key: hello.public_key }, { type: 'hello', public_key: 'QUJD', nonce: 'bm9uY2U=' },
    { type: 'hello', public_key: 7, nonce: 'n' },
    { ...signed, seq: 0 }, { ...signed, seq: 1.5 }, { ...signed, payload: {} }, { ...signed, signature: '' },
  ]) assert.equal(parseFrame(JSON.stringify(bad)), null, JSON.stringify(bad));
});
