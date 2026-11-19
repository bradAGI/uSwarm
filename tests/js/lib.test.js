import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash, randomBytes } from 'node:crypto';
import { readFileSync } from 'node:fs';

import { esc } from '../../lib/html.js';
import { billableTokens, creditsPerToken, weightTokens } from '../../lib/credits.js';
import { InferenceQueue, PRIORITY } from '../../lib/infer-queue.js';
import { sha1Hex, streamingSha1 } from '../../lib/sha1.js';
import { chatMessages, parseFrame, parseMessage } from '../../lib/protocol.js';
import { evictionPlan, freeMemory, memoryBudget, memoryNeeded, rankProviders } from '../../lib/capacity.js';
import { modelPieceLength, mostSharedTorrent } from '../../lib/model-torrent.js';
import { createSigner, createVerifier, generateKeyPair, identityFrom, importPeerKey, newNonce } from '../../lib/identity.js';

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

const CHAT = [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Hello' }];
const VALID_MESSAGES = [
  { type: 'announce', nickname: 'ada', can_infer: true, model_id: 'f'.repeat(40) },
  { type: 'announce', nickname: '', can_infer: false, model_id: null },
  { type: 'catalog', models: [{ model_id: 'f'.repeat(40), name: 'tiny.gguf', size_bytes: 1200, source_url: 'https://example.com/tiny.gguf', can_infer: false, can_load: true, license: 'mit', torrent_id: 'a'.repeat(40) }], free_memory_bytes: 3e9 },
  { type: 'loading', job_id: 'job1' },
  { type: 'request', job_id: 'job1', model_id: 'f'.repeat(40), messages: CHAT, max_tokens: 64 },
  { type: 'response', job_id: 'job1', output_text: 'Hi', usage: { completion_tokens: 2, prompt_tokens: 1 } },
  { type: 'response', job_id: 'job1', error: 'Model not loaded' },
  { type: 'interested' }, { type: 'not_interested' }, { type: 'choke' }, { type: 'unchoke' },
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
    { type: 'loading' },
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
      { model_id: '"><img src=x>', name: 9, size_bytes: '<b>', source_url: 'javascript:alert(1)', can_infer: 'yes', can_load: 1, license: {}, torrent_id: 'magnet:?xt=urn:btih:x' },
    ],
    free_memory_bytes: -5,
  }));
  assert.equal(catalog.free_memory_bytes, 0);
  assert.deepEqual(catalog.models, [
    { model_id: '"><img src=x>', name: '', size_bytes: 0, source_url: null, can_infer: false, can_load: false, license: 'unknown', torrent_id: null },
  ]);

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

test('piece length is a bounded power of two that never shrinks as the file grows', () => {
  let previous = 0;
  for (let size = 1; size < 2 ** 40; size = size * 3 + 1) {
    const piece = modelPieceLength(size);
    assert.equal(Math.log2(piece) % 1, 0, `${piece} is not a power of two`);
    assert.ok(piece >= 256 * 1024 && piece <= 4 * 1024 * 1024, `${piece} is out of bounds`);
    assert.ok(piece >= previous, 'piece length shrank');
    previous = piece;
  }
});

test('the torrent most peers share wins, and the choice does not depend on arrival order', () => {
  const [a, b] = ['a'.repeat(40), 'b'.repeat(40)];
  assert.equal(mostSharedTorrent([b, a, null, a]), a);
  assert.equal(mostSharedTorrent([b, a]), mostSharedTorrent([a, b]));
  assert.equal(mostSharedTorrent([null, undefined]), null);
});

test('every suggested model is a distinct GGUF link that fits a browser tab', async () => {
  const { SUGGESTED_MODELS } = await import('../../lib/suggested-models.js');
  const page = readFileSync(new URL('../../index.html', import.meta.url), 'utf8');
  assert.equal(new Set(SUGGESTED_MODELS.map(m => m.url)).size, SUGGESTED_MODELS.length);
  for (const model of SUGGESTED_MODELS) {
    assert.match(model.url, /^https:\/\/huggingface\.co\/.+\.gguf$/);
    // A WebAssembly tab cannot hold a single file past 2 GB.
    assert.ok(model.size_bytes > 0 && model.size_bytes < 2 ** 31, `${model.name} is ${model.size_bytes} bytes`);
    assert.ok(page.includes(`'${model.license}':`), `${model.license} is not in the app's license table`);
  }
});

test('an eviction plan frees just enough room, oldest idle models first, or reports that nothing would', () => {
  const random = (() => { let seed = 7; return () => (seed = (seed * 48271) % 2147483647) / 2147483647; })();
  for (let round = 0; round < 500; round++) {
    const loaded = Array.from({ length: Math.floor(random() * 6) }, (_, i) => ({
      model_id: `m${i}`, size_bytes: Math.floor(random() * 4e9), lastUsed: Math.floor(random() * 1000), evictable: random() < 0.6,
    }));
    const budget = Math.floor(random() * 12e9);
    const needed = memoryNeeded(Math.floor(random() * 5e9));
    const plan = evictionPlan(needed, budget, loaded);
    const evictable = loaded.filter(m => m.evictable).sort((a, b) => a.lastUsed - b.lastUsed);
    const inUse = kept => kept.reduce((sum, m) => sum + memoryNeeded(m.size_bytes), 0);

    if (plan === null) {
      assert.ok(inUse(loaded.filter(m => !m.evictable)) + needed > budget);
      continue;
    }
    assert.deepEqual(plan, evictable.slice(0, plan.length).map(m => m.model_id));
    assert.ok(inUse(loaded.filter(m => !plan.includes(m.model_id))) + needed <= budget);
    // Dropping the last eviction must leave too little room, or it was not needed.
    if (plan.length) assert.ok(inUse(loaded.filter(m => !plan.slice(0, -1).includes(m.model_id))) + needed > budget);
  }
});

test('the memory budget is the owner\'s figure when set, else a share of the device', () => {
  assert.equal(memoryBudget({ configuredGb: 3, deviceGb: 8 }), 3e9);
  assert.equal(memoryBudget({ configuredGb: 0, deviceGb: 8 }), 4e9);
  assert.ok(memoryBudget({ configuredGb: 0, deviceGb: undefined }) > 0);
  assert.equal(freeMemory(100, [{ size_bytes: 1e6 }]), 0);
  assert.ok(memoryNeeded(1e9) > 1e9);
});

test('providers that already run the model are tried before those that must load it', () => {
  const ranked = rankProviders([
    { id: 'cold-big', warm: false, choked: false, freeBytes: 9e9 },
    { id: 'warm-choked', warm: true, choked: true, freeBytes: 0 },
    { id: 'cold-small', warm: false, choked: false, freeBytes: 1e9 },
    { id: 'warm', warm: true, choked: false, freeBytes: 0 },
    { id: 'cold-choked', warm: false, choked: true, freeBytes: 20e9 },
  ]);
  assert.deepEqual(ranked.map(p => p.id), ['warm', 'warm-choked', 'cold-big', 'cold-small', 'cold-choked']);
});
