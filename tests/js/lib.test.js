import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash, randomBytes } from 'node:crypto';

import { esc } from '../../lib/html.js';
import { billableTokens, creditsPerToken, weightTokens } from '../../lib/credits.js';
import { InferenceQueue, PRIORITY } from '../../lib/infer-queue.js';
import { sha1Hex, streamingSha1 } from '../../lib/sha1.js';
import { parseMessage } from '../../lib/protocol.js';

const tick = () => new Promise(resolve => setImmediate(resolve));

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

test('a provider cannot be credited for more tokens than were requested', () => {
  assert.equal(billableTokens(100, 256), 100);
  assert.equal(billableTokens(1e12, 256), 256);
  for (const bogus of [-5, 1.5, NaN, Infinity, '50', null, undefined]) assert.equal(billableTokens(bogus, 256), 0);
});

test('the queue never runs two inference jobs at once', async () => {
  const queue = new InferenceQueue();
  let running = 0;
  let maxRunning = 0;
  const job = async () => {
    maxRunning = Math.max(maxRunning, ++running);
    await tick();
    await tick();
    running--;
  };
  await Promise.all(Array.from({ length: 25 }, (_, i) => queue.run(i % 3, job)));
  assert.equal(maxRunning, 1);
});

test('queued jobs run by priority, then in arrival order', async () => {
  const queue = new InferenceQueue();
  const order = [];
  const job = label => async () => { await tick(); order.push(label); };
  await Promise.all([
    queue.run(PRIORITY.CHOKED, job('running')),
    queue.run(PRIORITY.CHOKED, job('choked-1')),
    queue.run(PRIORITY.UNCHOKED, job('unchoked')),
    queue.run(PRIORITY.CHOKED, job('choked-2')),
    queue.run(PRIORITY.LOCAL, job('local')),
  ]);
  assert.deepEqual(order, ['running', 'local', 'unchoked', 'choked-1', 'choked-2']);
});

test('a failing job rejects its caller and does not stall the queue', async () => {
  const queue = new InferenceQueue();
  const failed = queue.run(PRIORITY.LOCAL, () => { throw new Error('boom'); });
  const next = queue.run(PRIORITY.LOCAL, async () => 'ok');
  await assert.rejects(failed, /boom/);
  assert.equal(await next, 'ok');
});

test('streaming SHA-1 matches the reference digest across padding and chunk boundaries', async () => {
  const sizes = [0, 1, 55, 56, 57, 63, 64, 65, 119, 120, 121, 127, 128, 129, 1000, 65536, 65537, 300000];
  for (const size of sizes) {
    const bytes = randomBytes(size);
    const expected = createHash('sha1').update(bytes).digest('hex');
    // Uneven parts make the stream deliver chunks that are not block-aligned.
    const blob = new Blob([bytes.subarray(0, 7), bytes.subarray(7, 100), bytes.subarray(100)]);
    assert.equal(await streamingSha1(blob), expected, `streaming, size ${size}`);
    assert.equal(await sha1Hex(blob), expected, `web crypto, size ${size}`);
  }
});

const VALID_MESSAGES = [
  { type: 'announce', peer_id: 'a1b2c3d4e5f60718', nickname: 'ada', can_infer: true, model_id: 'f'.repeat(40) },
  { type: 'announce_ack', peer_id: 'a1b2c3d4e5f60718', nickname: '', can_infer: false, model_id: null },
  { type: 'catalog_request' },
  { type: 'catalog', nickname: 'ada', models: [{ model_id: 'f'.repeat(40), name: 'tiny.gguf', size_bytes: 1200, source_url: 'https://example.com/tiny.gguf', can_infer: true, license: 'mit' }] },
  { type: 'request', job_id: 'job1', model_id: 'f'.repeat(40), prompt: 'Hello', max_tokens: 64 },
  { type: 'response', job_id: 'job1', output_text: 'Hi', usage_est: { completion_tokens: 2, prompt_tokens: 1 } },
  { type: 'response', job_id: 'job1', error: 'Model not loaded' },
  { type: 'ack', model_id: 'f'.repeat(40), completion_tokens: 2 },
  { type: 'interested' }, { type: 'not_interested' }, { type: 'choke' }, { type: 'unchoke' },
  { type: 'leaderboard', nickname: 'ada', entries: [{ peer_id: 'b'.repeat(16), served_to_me: 10, nickname: 'bob' }], my_total_served: 5 },
];

test('every well-formed protocol message survives parsing unchanged', () => {
  for (const message of VALID_MESSAGES) {
    assert.deepEqual(parseMessage(JSON.stringify(message)), message);
  }
});

test('malformed or hostile protocol messages are rejected or stripped to safe types', () => {
  const rejected = [
    'not json', 'null', '[]', '42', '{}',
    { type: 'constructor' }, { type: 'toString' }, { type: 'unknown' },
    { type: 'announce' }, { type: 'announce', peer_id: 12345 }, { type: 'announce', peer_id: 'x'.repeat(65) },
    { type: 'catalog', models: 'all of them' },
    { type: 'request', job_id: 'j', model_id: 'm', prompt: { toString: 1 }, max_tokens: 5 },
    { type: 'request', job_id: 'j', model_id: 'm', prompt: 'hi', max_tokens: -1 },
    { type: 'request', job_id: 'j', model_id: 'm', prompt: 'hi', max_tokens: 1.5 },
    { type: 'request', job_id: 'j', model_id: 'm', prompt: '', max_tokens: 5 },
    { type: 'response', output_text: 'no job id' },
    { type: 'response', job_id: 'j', output_text: 7 },
  ];
  for (const message of rejected) {
    assert.equal(parseMessage(typeof message === 'string' ? message : JSON.stringify(message)), null);
  }

  const catalog = parseMessage(JSON.stringify({
    type: 'catalog',
    models: [
      null, 'x', { name: 'no id' },
      { model_id: '"><img src=x>', name: 9, size_bytes: '<b>', source_url: 'javascript:alert(1)', can_infer: 'yes', license: {} },
    ],
  }));
  assert.deepEqual(catalog.models, [
    { model_id: '"><img src=x>', name: '', size_bytes: 0, source_url: null, can_infer: false, license: 'unknown' },
  ]);

  const board = parseMessage(JSON.stringify({
    type: 'leaderboard', entries: [{ peer_id: 5 }, { peer_id: 'p', served_to_me: -1e30 }], my_total_served: 'lots',
  }));
  assert.deepEqual(board, { type: 'leaderboard', nickname: '', entries: [{ peer_id: 'p', served_to_me: 0, nickname: '' }], my_total_served: 0 });
});
