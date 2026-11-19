import { test } from 'node:test';
import assert from 'node:assert/strict';

import { esc } from '../../lib/html.js';
import { billedTokens, creditsPerToken, textTokenBound, weightTokens } from '../../lib/credits.js';
import { chatMessages, parseFrame, parseMessage } from '../../lib/protocol.js';
import { createSigner, createVerifier, generateKeyPair, identityFrom, importPeerKey, newNonce } from '../../lib/identity.js';

test('esc leaves no character that can break out of text or a quoted attribute', () => {
  for (const hostile of ['"><img src=x onerror=alert(1)>', "' onmouseover='x", '&lt;', '<script>', null, undefined, 42]) {
    assert.doesNotMatch(esc(hostile).replace(/&(amp|lt|gt|quot|#39);/g, ''), /[&<>"']/);
  }
});

test('credit weighting is the per-token rate times the token count, never below 1 per token', () => {
  for (const size of [0, undefined, 1, 4e8, 1.4e9, 1.5e9, 7.2e9, 4e10]) {
    const rate = creditsPerToken(size);
    assert.ok(Number.isInteger(rate) && rate >= 1);
    for (const tokens of [0, 1, 17, 4096]) assert.equal(weightTokens(tokens, size), tokens * rate);
  }
});

// A fixed seed keeps a failure reproducible.
function generator(seed) {
  let state = seed;
  return () => (state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32;
}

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

test('the billed count respects all three bounds, is the same on both ends of the wire, and cannot be padded', () => {
  const random = generator(2);
  for (let i = 0; i < 2000; i++) {
    const text = sampleText(random);
    const reported = Math.floor(random() * 300);
    const maxTokens = 1 + Math.floor(random() * 300);
    const billed = billedTokens(text, reported, maxTokens);
    assert.ok(Number.isInteger(billed) && billed >= 0);
    assert.equal(billed, Math.min(reported, maxTokens, textTokenBound(text)));

    const received = parseMessage(JSON.stringify({
      type: 'response', job_id: 'j', output_text: text, usage: { completion_tokens: reported, prompt_tokens: 0 },
    }));
    assert.equal(billedTokens(received.output_text, received.usage.completion_tokens, maxTokens), billed);

    for (const padded of [text + ' '.repeat(5000), '\n'.repeat(5000) + text, text.repeat(50), sampleText(random).repeat(200)]) {
      assert.ok(billedTokens(padded, 1e12, maxTokens) <= maxTokens);
    }
  }
  for (const bogus of [-5, 1.5, NaN, Infinity, '50', null, undefined]) assert.equal(billedTokens('x'.repeat(4000), bogus, 256), 0);
});

const CHAT = [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Hello' }];
const VALID_MESSAGES = [
  { type: 'announce', nickname: 'ada' },
  { type: 'announce', nickname: '' },
  { type: 'catalog', models: [{ model_id: 'f'.repeat(40), name: 'qwen2.5:0.5b', size_bytes: 1200 }] },
  { type: 'request', job_id: 'job1', model_id: 'f'.repeat(40), messages: CHAT, max_tokens: 64 },
  { type: 'response', job_id: 'job1', output_text: 'Hi', usage: { completion_tokens: 2, prompt_tokens: 1 } },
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
    { type: 'request', job_id: 'j', model_id: 'm', messages: 'hi', max_tokens: 5 },
    { type: 'request', job_id: 'j', model_id: 'm', messages: [], max_tokens: 5 },
    { type: 'request', job_id: 'j', model_id: 'm', messages: [{ role: 'root', content: 'hi' }], max_tokens: 5 },
    { type: 'request', job_id: 'j', model_id: 'm', messages: [{ role: 'user', content: ['hi'] }], max_tokens: 5 },
    { type: 'request', job_id: 'j', model_id: 'm', messages: CHAT, max_tokens: -1 },
    { type: 'request', job_id: 'j', model_id: 'm', messages: CHAT, max_tokens: 1.5 },
    { type: 'response', output_text: 'no job id' },
    { type: 'response', job_id: 'j', output_text: 7 },
  ];
  for (const message of rejected) {
    assert.equal(parseMessage(typeof message === 'string' ? message : JSON.stringify(message)), null);
  }

  const catalog = parseMessage(JSON.stringify({
    type: 'catalog',
    models: [null, 'x', { name: 'no id' }, { model_id: '"><img src=x>', name: 9, size_bytes: '<b>', extra: 'dropped' }],
  }));
  assert.deepEqual(catalog.models, [{ model_id: '"><img src=x>', name: '', size_bytes: 0 }]);
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'announce', nickname: 'x'.repeat(99) })).nickname, 'x'.repeat(24));

  const board = parseMessage(JSON.stringify({
    type: 'leaderboard', entries: [{ peer_id: 5 }, { peer_id: 'p', served_to_me: -1e30 }], my_total_served: 'lots',
  }));
  assert.deepEqual(board, { type: 'leaderboard', entries: [{ peer_id: 'p', served_to_me: 0 }], my_total_served: 0 });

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
