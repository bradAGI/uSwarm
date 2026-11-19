import { test } from 'node:test';
import assert from 'node:assert/strict';

import { esc } from '../../lib/html.js';
import { billedTokens, interruptedTokens, textTokenBound } from '../../lib/credits.js';
import { DEMAND_DECAY, DEMAND_RISE, defaultPrice, parametersInName, postedPrice, steppedMultiplier } from '../../lib/pricing.js';
import { MAX_EXCHANGED_PEERS, MAX_FRAGMENT_LENGTH, UNMETERED_REFUSAL, chatMessages, parseFrame, parseMessage } from '../../lib/protocol.js';
import { NO_OBSERVATIONS, afterFailure, afterSuccess, inCooldown, rankProviders, successRate, tokensPerSecond } from '../../lib/provider-score.js';
import { sseEvents } from '../../lib/sse.js';
import { createSigner, createVerifier, generateKeyPair, identityFrom, importPeerKey, newNonce } from '../../lib/identity.js';

test('esc leaves no character that can break out of text or a quoted attribute', () => {
  for (const hostile of ['"><img src=x onerror=alert(1)>', "' onmouseover='x", '&lt;', '<script>', null, undefined, 42]) {
    assert.doesNotMatch(esc(hostile).replace(/&(amp|lt|gt|quot|#39);/g, ''), /[&<>"']/);
  }
});

// A fixed seed keeps a failure reproducible.
function generator(seed) {
  let state = seed;
  return () => (state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32;
}

const NAMED_SIZES = [
  ['qwen2.5:0.5b', 0.5e9],
  ['qwen2.5:1.5b', 1.5e9],
  ['llama3.1:70b', 70e9],
  ['deepseek-r1:8b', 8e9],
  ['gemma3:270m', 270e6],
  ['mlx-community/SmolLM-135M-Instruct-4bit', 135e6],
  ['Qwen/Qwen2.5-1.5B-Instruct', 1.5e9],
  ['Qwen/Qwen2.5-7B-Instruct-AWQ', 7e9],
  ['meta-llama/Llama-3.3-70B-Instruct', 70e9],
  ['mistralai/Mistral-7B-Instruct-v0.3', 7e9],
  ['mistralai/Mixtral-8x7B-Instruct-v0.1', 56e9],
  ['/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf', 3e9],
  ['google/gemma-3-270m-it', 270e6],
  ['HuggingFaceTB/SmolLM2-360M-Instruct', 360e6],
  // A bit width, a context length and a version are not parameter counts.
  ['mlx-community/Phi-3-mini-4k-instruct-8bit', 0],
  ['tests/fixtures/stories260K.gguf', 0],
  ['gpt-4o', 0],
  ['nomic-embed-text-v1.5', 0],
  ['', 0],
];

test('a model name gives up its parameter count, and nothing that only looks like one', () => {
  for (const [name, parameters] of NAMED_SIZES) assert.equal(parametersInName(name), parameters, name);
});

test('the default price follows engine metadata, then the name, then the file size, else 1', () => {
  const price = (name, parameters = 0, size_bytes = 0) => defaultPrice({ name, parameters, size_bytes });
  assert.equal(price('qwen2.5:0.5b'), 1);
  assert.equal(price('Qwen/Qwen2.5-1.5B-Instruct'), 2);
  assert.equal(price('llama3.1:70b'), 70);
  assert.equal(price('model.gguf', 7.2e9), 8, 'metadata alone');
  assert.equal(price('llama3.1:70b', 8e9, 1e12), 8, 'metadata before the name');
  assert.equal(price('llama3.1:70b', 0, 1e12), 70, 'the name before the file size');
  assert.equal(price('model.gguf', 0, 4.5e9), 5, 'the file size as a last resort');
  assert.equal(price('model.gguf'), 1);
});

test('a default price is a positive integer that never falls as the parameter count grows', () => {
  const random = generator(3);
  const counts = Array.from({ length: 2000 }, () => Math.floor(10 ** (random() * 13))).sort((a, b) => a - b);
  let previous = 1;
  for (const parameters of [0, ...counts]) {
    const price = defaultPrice({ name: '', parameters, size_bytes: 0 });
    assert.ok(Number.isInteger(price) && price >= previous, `${parameters} parameters cost ${price} after ${previous}`);
    assert.equal(defaultPrice({ name: '', parameters: 0, size_bytes: parameters }), price, 'a size is priced like a parameter count');
    previous = price;
  }
});

test('demand moves a price only between its floor and ceiling, up when busy and back down when served', () => {
  const random = generator(4);
  for (let run = 0; run < 200; run++) {
    const floor = 0.5 + random() * 3;
    const ceiling = floor + random() * 4;
    const model = { name: '', parameters: Math.floor(10 ** (random() * 12)), size_bytes: 0 };
    let multiplier = floor;
    for (let step = 0; step < 60; step++) {
      const busy = random() < 0.5;
      const next = steppedMultiplier(multiplier, busy, floor, ceiling);
      assert.ok(next >= floor && next <= ceiling);
      const [before, after] = [postedPrice(model, multiplier), postedPrice(model, next)];
      assert.ok(Number.isInteger(after) && after >= 1);
      assert.ok(busy ? next >= multiplier && after >= before : next <= multiplier && after <= before);
      multiplier = next;
    }
    // Enough refusals reach the ceiling, and enough served requests come all the way back.
    for (let i = 0; i < (ceiling - floor) / DEMAND_RISE + 1; i++) multiplier = steppedMultiplier(multiplier, true, floor, ceiling);
    assert.equal(multiplier, ceiling);
    for (let i = 0; i < (ceiling - floor) / DEMAND_DECAY + 1; i++) multiplier = steppedMultiplier(multiplier, false, floor, ceiling);
    assert.equal(multiplier, floor);
  }
  // Bounds that moved since the last request pull the multiplier back inside them.
  assert.equal(steppedMultiplier(4, false, 1, 2), 2);
  assert.equal(steppedMultiplier(1, true, 3, 4), 3);
  assert.equal(postedPrice({ name: 'llama3.1:70b', parameters: 0, size_bytes: 0 }, 1.5), 105);
});

// A provider as the ranking sees it; `history` lists outcomes, oldest first.
function provider(overrides = {}, history = []) {
  let observations = NO_OBSERVATIONS;
  let now = 0;
  for (const outcome of history) {
    now += 1000;
    observations = outcome === 'fail' ? afterFailure(observations, now) : afterSuccess(observations, outcome.tokens, outcome.ms);
  }
  return { price: 1, balance: 0, observations, ...overrides };
}
const ok = { tokens: 20, ms: 1000 };
const LONG_AFTER = 1e12;

test('what a node saw of a peer gives its success rate, its speed and its cooldown', () => {
  assert.equal(successRate(NO_OBSERVATIONS), null);
  assert.equal(tokensPerSecond(NO_OBSERVATIONS), null);
  assert.equal(inCooldown(NO_OBSERVATIONS, 0), false);

  const mixed = provider({}, [ok, 'fail', { tokens: 60, ms: 1000 }, ok]).observations;
  assert.equal(successRate(mixed), 0.75);
  assert.equal(tokensPerSecond(mixed), 100 / 3);
  assert.equal(tokensPerSecond(provider({}, ['fail']).observations), null);
  assert.equal(tokensPerSecond(afterSuccess(NO_OBSERVATIONS, 5, 0)), null, 'an instant reply measures nothing');

  // Each failure in a row keeps the peer back for longer, up to a limit; one success clears it.
  let failing = NO_OBSERVATIONS;
  let previousWait = 0;
  for (let i = 0; i < 40; i++) {
    failing = afterFailure(failing, 1000);
    assert.ok(inCooldown(failing, 1000));
    const wait = failing.cooldownUntil - 1000;
    assert.ok(wait >= previousWait && wait <= 3_600_000, `a wait of ${wait} ms after ${i + 1} failures`);
    previousWait = wait;
  }
  const firstWait = afterFailure(NO_OBSERVATIONS, 1000).cooldownUntil - 1000;
  assert.ok(previousWait > firstWait);
  assert.equal(inCooldown(failing, LONG_AFTER), false);
  const cleared = afterSuccess(failing, 20, 1000);
  assert.equal(inCooldown(cleared, 1000), false);
  assert.equal(afterFailure(cleared, 1000).cooldownUntil - 1000, firstWait);

  // Only recent requests count.
  const recovered = provider({}, [...Array(50).fill('fail'), ...Array(50).fill(ok)]).observations;
  assert.equal(successRate(recovered), 1);
});

test('providers are ranked by what was observed of them, their price and their standing', () => {
  const first = (a, b, now = LONG_AFTER) => {
    assert.equal(rankProviders([a, b], now)[0], a);
    assert.equal(rankProviders([b, a], now)[0], a);
  };
  first(provider({ price: 1 }), provider({ price: 2 }));
  first(provider({ balance: -100 }), provider({ balance: 0 }));
  first(provider({ balance: 0 }), provider({ balance: 100 }));
  first(provider({}, [ok, ok, ok]), provider());
  first(provider(), provider({}, ['fail', 'fail', 'fail']));
  first(provider({}, [ok, ok, 'fail', ok]), provider({}, [ok, 'fail', 'fail', ok]));
  first(provider({}, [{ tokens: 80, ms: 1000 }]), provider({}, [{ tokens: 8, ms: 1000 }]));
  // A cheap, fast peer that owes us still waits its turn while it is cooling down.
  const cooling = provider({ price: 1, balance: -1e6 }, [...Array(10).fill({ tokens: 500, ms: 1000 }), 'fail']);
  first(provider({ price: 4, balance: 1e6 }, ['fail', ok]), cooling, cooling.observations.cooldownUntil - 1);
  assert.deepEqual(rankProviders([], 0), []);
});

test('ranking keeps every provider, puts none that is cooling down ahead of one that is not, and prefers the cheaper and the one that owes us', () => {
  const random = generator(5);
  const outcomes = [ok, 'fail', { tokens: 200, ms: 1000 }, { tokens: 0, ms: 1000 }];
  const now = 60_000;
  for (let run = 0; run < 500; run++) {
    const candidates = Array.from({ length: 1 + Math.floor(random() * 6) }, () => provider(
      { price: 1 + Math.floor(random() * 8), balance: Math.floor((random() - 0.5) * 8000) },
      Array.from({ length: Math.floor(random() * 30) }, () => outcomes[Math.floor(random() * outcomes.length)])));
    const ranked = rankProviders(candidates, now);
    assert.equal(ranked.length, candidates.length);
    assert.deepEqual(new Set(ranked), new Set(candidates));
    const cooling = ranked.map(candidate => inCooldown(candidate.observations, now));
    assert.deepEqual(cooling, [...cooling].sort(), 'cooling providers come last');

    const costlier = { ...candidates[0], price: candidates[0].price + 1 };
    const withCostlier = rankProviders([costlier, ...candidates], now);
    assert.ok(withCostlier.indexOf(candidates[0]) < withCostlier.indexOf(costlier));
    const debtor = { ...candidates[0], balance: candidates[0].balance - 500 };
    const withDebtor = rankProviders([...candidates, debtor], now);
    assert.ok(withDebtor.indexOf(debtor) < withDebtor.indexOf(candidates[0]));
  }
});

const TEXT_PIECES = ['the', 'a', 'story', 'Once upon a time', '.', ' ', '\n', '\t', '    ', ' '.repeat(40), '。', '\u{1F642}', 'ß', ' ', '{"k": 1}', '\uD800'];
const sampleText = random =>
  Array.from({ length: Math.floor(random() * 40) }, () => TEXT_PIECES[Math.floor(random() * TEXT_PIECES.length)]).join('');
const whitespaceIn = text => text.length - text.replace(/\s/g, '').length;

test('the tokens a text can hold grow with its visible characters and barely with whitespace', () => {
  const random = generator(1);
  for (let i = 0; i < 2000; i++) {
    const text = sampleText(random);
    const whitespace = whitespaceIn(text);
    const beyondEmpty = textTokenBound(text) - textTokenBound('');
    assert.ok(Number.isInteger(beyondEmpty));
    assert.ok(beyondEmpty >= (text.length - whitespace) / 4, 'every four visible characters count as a token');
    assert.ok(beyondEmpty <= (text.length - whitespace) / 4 + whitespace / 16 + 2, 'nothing else counts for much');
    const padding = Math.floor(random() * 500);
    assert.ok(textTokenBound(text + ' '.repeat(padding)) - textTokenBound(text) <= Math.ceil(padding / 16));
    assert.ok(textTokenBound(text + sampleText(random)) >= textTokenBound(text), 'more text never counts for less');
  }
});

// A reply as it crosses the wire: fragments of any size, each parsed by the asking side.
function overTheWire(text, random) {
  let received = '';
  for (let at = 0; at < text.length;) {
    const piece = text.slice(at, at += 1 + Math.floor(random() * 40));
    received += parseMessage(JSON.stringify({ type: 'fragment', job_id: 'j', text: piece })).text;
  }
  return received;
}

test('the billed count respects all three bounds, is the same on both ends of the wire, and cannot be padded', () => {
  const random = generator(2);
  for (let i = 0; i < 2000; i++) {
    const text = sampleText(random);
    const reported = Math.floor(random() * 300);
    const maxTokens = 1 + Math.floor(random() * 300);
    const billed = billedTokens(text, reported, maxTokens);
    assert.ok(Number.isInteger(billed) && billed >= 0);
    assert.equal(billed, text ? Math.min(reported, maxTokens, textTokenBound(text)) : 0);

    const { usage } = parseMessage(JSON.stringify({ type: 'response', job_id: 'j', usage: { completion_tokens: reported, prompt_tokens: 0 } }));
    assert.equal(billedTokens(overTheWire(text, random), usage.completion_tokens, maxTokens), billed);

    for (const padded of [text + ' '.repeat(5000), '\n'.repeat(5000) + text, text.repeat(50), sampleText(random).repeat(200)]) {
      assert.ok(billedTokens(padded, 1e12, maxTokens) <= maxTokens);
    }
  }
  for (const bogus of [-5, 1.5, NaN, Infinity, '50', null, undefined]) assert.equal(billedTokens('x'.repeat(4000), bogus, 256), 0);
});

test('a reply that stopped early is billed for its text alone, the same on both ends, and never more than was asked for', () => {
  const random = generator(3);
  for (let i = 0; i < 2000; i++) {
    const text = sampleText(random);
    const maxTokens = 1 + Math.floor(random() * 300);
    const billed = interruptedTokens(text, 'Peer disconnected', maxTokens);
    assert.ok(Number.isInteger(billed) && billed >= 0 && billed <= maxTokens);
    assert.equal(billed > 0, text.length > 0, 'text is billed, and nothing else is');
    assert.equal(interruptedTokens(overTheWire(text, random), 'Peer disconnected', maxTokens), billed);
    assert.ok(interruptedTokens(text + sampleText(random), 'Peer disconnected', maxTokens) >= billed, 'more text never costs less');
    // Stopping a reply early never costs more than letting the engine finish and report the same text.
    assert.ok(billed >= billedTokens(text, Math.floor(random() * 300), maxTokens) || text === '');
    assert.equal(interruptedTokens(text, UNMETERED_REFUSAL, maxTokens), 0, 'a reply nobody could meter is free');
  }
});

// A byte stream that hands out `text` in pieces of random size, as a network would.
function inPieces(text, random) {
  const bytes = new TextEncoder().encode(text);
  let at = 0;
  return new ReadableStream({
    pull(controller) {
      if (at >= bytes.length) return controller.close();
      controller.enqueue(bytes.slice(at, at += 1 + Math.floor(random() * 12)));
    },
  });
}

test('server-sent events are read the same however the bytes are split', async () => {
  const random = generator(4);
  const events = [{ text: 'Once' }, { text: ' upon — a\ntime 🙂' }, { choices: [], usage: { completion_tokens: 3 } }];
  const stream = [': keep-alive', '', ...events.flatMap(event => [`data: ${JSON.stringify(event)}`, '']), 'data: [DONE]', '', ''];
  for (const newline of ['\n', '\r\n']) {
    for (let i = 0; i < 50; i++) {
      const read = [];
      for await (const event of sseEvents(inPieces(stream.join(newline), random))) read.push(event);
      assert.deepEqual(read, events);
    }
  }
  await assert.rejects(async () => {
    for await (const event of sseEvents(inPieces('data: {"cut', random))) assert.fail(`read ${event}`);
  }, SyntaxError);
});

const CHAT = [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Hello' }];
const VALID_MESSAGES = [
  { type: 'announce', nickname: 'ada' },
  { type: 'announce', nickname: '' },
  { type: 'peers', peers: [{ peer_id: 'b'.repeat(32), address: 'endpointabc' }] },
  { type: 'catalog', models: [{ model_id: 'f'.repeat(40), name: 'qwen2.5:0.5b', size_bytes: 1200, parameters: 494032768, price: 3 }] },
  { type: 'request', job_id: 'job1', model_id: 'f'.repeat(40), messages: CHAT, max_tokens: 64, price: 3 },
  { type: 'fragment', job_id: 'job1', text: 'Hi' },
  { type: 'fragment', job_id: 'job1', text: 'x'.repeat(MAX_FRAGMENT_LENGTH) },
  { type: 'cancel', job_id: 'job1' },
  { type: 'response', job_id: 'job1', usage: { completion_tokens: 2, prompt_tokens: 1 } },
  { type: 'response', job_id: 'job1', error: 'Model not served here' },
  { type: 'leaderboard', entries: [{ peer_id: 'b'.repeat(32), served_to_me: 10 }], my_total_served: 5 },
];

test('every well-formed protocol message survives parsing unchanged', () => {
  for (const message of VALID_MESSAGES) {
    assert.deepEqual(parseMessage(JSON.stringify(message)), message);
  }
});

test('malformed or hostile protocol messages are rejected or stripped to safe types', () => {
  const rejected = [
    'not json', 'null', '[]', '42', '{}',
    { type: 'constructor' }, { type: 'toString' }, { type: 'unknown' }, { type: 'hello' },
    { type: 'catalog', models: 'all of them' },
    { type: 'request', job_id: 'j', model_id: 'm', messages: 'hi', max_tokens: 5, price: 1 },
    { type: 'request', job_id: 'j', model_id: 'm', messages: [], max_tokens: 5, price: 1 },
    { type: 'request', job_id: 'j', model_id: 'm', messages: [{ role: 'root', content: 'hi' }], max_tokens: 5, price: 1 },
    { type: 'request', job_id: 'j', model_id: 'm', messages: [{ role: 'user', content: ['hi'] }], max_tokens: 5, price: 1 },
    { type: 'request', job_id: 'j', model_id: 'm', messages: CHAT, max_tokens: -1, price: 1 },
    { type: 'request', job_id: 'j', model_id: 'm', messages: CHAT, max_tokens: 1.5, price: 1 },
    ...[undefined, 0, -1, 1.5, '1', 1e300].map(price => ({ type: 'request', job_id: 'j', model_id: 'm', messages: CHAT, max_tokens: 5, price })),
    { type: 'response', usage: { completion_tokens: 2, prompt_tokens: 1 } },
    { type: 'response', job_id: 'j', error: 7 },
    { type: 'fragment', text: 'no job id' },
    { type: 'fragment', job_id: 'j', text: 7 },
    { type: 'fragment', job_id: 'j', text: '' },
    // Cutting a fragment short would leave the two sides billing different text.
    { type: 'fragment', job_id: 'j', text: 'x'.repeat(MAX_FRAGMENT_LENGTH + 1) },
    { type: 'cancel' },
  ];
  for (const message of rejected) {
    assert.equal(parseMessage(typeof message === 'string' ? message : JSON.stringify(message)), null);
  }

  const catalog = parseMessage(JSON.stringify({
    type: 'catalog',
    models: [null, 'x', { name: 'no id', price: 1 }, { model_id: '"><img src=x>', name: 9, size_bytes: '<b>', parameters: -4, price: 2, extra: 'dropped' },
      // A model nobody could bill for is not listed at all.
      ...[undefined, 0, -3, 2.5, '2', 1e300].map(price => ({ model_id: 'm', name: 'unpriced', price }))],
  }));
  assert.deepEqual(catalog.models, [{ model_id: '"><img src=x>', name: '', size_bytes: 0, parameters: 0, price: 2 }]);
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'announce', nickname: 'x'.repeat(99) })).nickname, 'x'.repeat(24));

  // However many addresses a peer passes on, only so many are read, and only whole ones.
  const passedOn = Array.from({ length: 1000 }, (_, i) => ({ peer_id: `p${i}`, address: `a${i}` }));
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'peers', peers: passedOn })).peers, passedOn.slice(0, MAX_EXCHANGED_PEERS));
  const partial = [null, 'x', { peer_id: 'p' }, { address: 'a' }, { peer_id: 'p', address: 7 }, { peer_id: 'p', address: '' }, { peer_id: 'p', address: 'a'.repeat(5000) }];
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'peers', peers: partial })).peers, []);
  assert.equal(parseMessage(JSON.stringify({ type: 'peers', peers: 'everyone' })), null);

  const board = parseMessage(JSON.stringify({
    type: 'leaderboard', entries: [{ peer_id: 5 }, { peer_id: 'p', served_to_me: -1e30 }], my_total_served: 'lots',
  }));
  assert.deepEqual(board, { type: 'leaderboard', entries: [{ peer_id: 'p', served_to_me: 0 }], my_total_served: 0 });

  // A reply without a usable count is one nobody is billed for.
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'response', job_id: 'j', usage: { completion_tokens: -3 } })).usage, { completion_tokens: 0, prompt_tokens: 0 });

  assert.equal(chatMessages([{ role: 'user', content: 'x', extra: 1 }])[0].extra, undefined);
});

test('frames are either a hello or a signed envelope, nothing else', () => {
  const hello = { type: 'hello', public_key: 'QUJD', nonce: 'bm9uY2U=' };
  const signed = { type: 'signed', payload: '{"type":"choke"}', seq: 1, signature: 'c2ln' };
  assert.deepEqual(parseFrame(JSON.stringify(hello)), hello);
  assert.deepEqual(parseFrame(JSON.stringify(signed)), signed);
  for (const bad of [
    { type: 'announce' }, { type: 'hello', public_key: 'QUJD' }, { type: 'hello', public_key: 7, nonce: 'n' },
    { ...signed, seq: 0 }, { ...signed, seq: 1.5 }, { ...signed, payload: {} }, { ...signed, signature: '' },
  ]) assert.equal(parseFrame(JSON.stringify(bad)), null);
});

async function connect() {
  const [alice, bob] = await Promise.all([generateKeyPair().then(identityFrom), generateKeyPair().then(identityFrom)]);
  const bobNonce = newNonce();
  const aliceAsSeenByBob = await importPeerKey(alice.publicKey);
  return { alice, bob, bobNonce, aliceAsSeenByBob, sign: createSigner(alice.privateKey, bobNonce) };
}

test('a peer id is bound to its key, and signed frames verify only in order on their own connection', async () => {
  const { alice, bob, bobNonce, aliceAsSeenByBob, sign } = await connect();
  assert.equal(aliceAsSeenByBob.peerId, alice.peerId);
  assert.notEqual(alice.peerId, bob.peerId);
  assert.match(alice.peerId, /^[0-9a-f]{32}$/);

  const verify = createVerifier(aliceAsSeenByBob.key, bobNonce);
  const first = await sign('one');
  const second = await sign('two');
  assert.equal(await verify(first), 'one');
  assert.equal(await verify(first), null, 'replay on the same connection');
  assert.equal(await verify(second), 'two');

  const otherConnection = createVerifier(aliceAsSeenByBob.key, newNonce());
  assert.equal(await otherConnection(first), null, 'replay on another connection');
});

test('tampered or forged frames do not verify', async () => {
  const { bob, bobNonce, aliceAsSeenByBob, sign } = await connect();
  const frame = await sign('{"type":"request"}');
  const fresh = () => createVerifier(aliceAsSeenByBob.key, bobNonce);

  assert.equal(await fresh()({ ...frame, payload: '{"type":"choke"}' }), null);
  assert.equal(await fresh()({ ...frame, seq: frame.seq + 1 }), null);
  assert.equal(await fresh()({ ...frame, signature: 'not base64 !!' }), null);
  const forged = await createSigner(bob.privateKey, bobNonce)('{"type":"request"}');
  assert.equal(await fresh()(forged), null, 'signed by a different key');
  assert.equal(await fresh()(frame), '{"type":"request"}');

  for (const junk of ['', 'AAAA', 'not base64 !!']) assert.equal(await importPeerKey(junk), null);
});
