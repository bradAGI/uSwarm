// Real nodes, real inference servers, a real tracker: the wiring end to end.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { request as httpRequest } from 'node:http';
import { join } from 'node:path';

import { billedTokens, weightTokens } from '../../lib/credits.js';
import { CREDIT_REFUSAL } from '../../lib/protocol.js';
import { KNOWN_ENGINES, detectEngines } from '../../server/detect.js';
import { modelIdOf } from '../../server/engines.js';
import { MAX_PRIVATE_MODELS } from '../../server/settings.js';
import { CHAT, ENGINES, ON_APPLE_SILICON, ROOT, request, scratchDir, startNode, startTracker, startUntil, stateWhen } from './helpers.js';

const TIMEOUT_MS = 300_000;
// Requests sent at once, enough that some are still being served when others arrive.
const BURST = 8;
const UNUSED_TRACKER = ['ws://127.0.0.1:9'];
const readJson = async path => JSON.parse(await readFile(path, 'utf8'));

for (const [name, startEngine] of Object.entries(ENGINES)) {
  const skip = name === 'mlx' && !ON_APPLE_SILICON && 'MLX runs only on Apple Silicon';
  test(`a node answers a chat from ${name} and lists its model`, { timeout: TIMEOUT_MS, skip }, async t => {
    const engine = await startEngine(t);
    const node = await startNode(t, { engines: [engine.url], trackers: UNUSED_TRACKER });

    // An engine may serve more than the one model (MLX lists everything it has cached).
    const models = await request(node, 'GET', '/v1/models');
    assert.deepEqual(models.body.data.filter(m => m.id === engine.model).map(m => [m.owned_by, m.sidecar.model_id]), [['local', modelIdOf(engine.model)]]);

    for (const model of [engine.model, modelIdOf(engine.model)]) {
      const reply = await request(node, 'POST', '/v1/chat/completions', { ...CHAT, model });
      assert.equal(reply.status, 200, JSON.stringify(reply.body));
      assert.equal(typeof reply.body.choices[0].message.content, 'string');
      assert.ok(reply.body.usage.completion_tokens > 0 && reply.body.usage.completion_tokens <= CHAT.max_tokens);
      assert.equal(reply.body.usage.total_tokens, reply.body.usage.prompt_tokens + reply.body.usage.completion_tokens);
      assert.deepEqual(reply.body.sidecar, { mode: 'local', peer: null });
    }
  });
}

test('a node without the model is answered by a peer, both book the same credits, and the provider\'s limits hold under a burst', { timeout: TIMEOUT_MS }, async t => {
  const [engine, tracker] = await Promise.all([ENGINES['llama-server'](t), startTracker(t)]);
  const providerDir = await scratchDir();
  const provider = await startNode(t, { engines: [engine.url], trackers: [tracker], nickname: 'provider' }, providerDir);
  const consumerDir = await scratchDir();
  const consumer = await startNode(t, { trackers: [tracker] }, consumerDir);
  const modelId = modelIdOf(engine.model);

  const seen = await stateWhen(consumer, state => state.network_models.length > 0 && state.peers[0]?.nickname === 'provider');
  assert.deepEqual(seen.network_models.map(m => [m.model_id, m.name, m.peers]), [[modelId, engine.model, 1]]);
  assert.equal((await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: modelId, mode: 'local' })).status, 404);

  const ask = node => request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: modelId });
  const burst = node => Promise.all(Array.from({ length: BURST }, () => ask(node)));
  const statuses = replies => [...new Set(replies.map(r => r.status))].sort();
  const credits = tokens => weightTokens(tokens, seen.network_models[0].size_bytes);

  const reply = await ask(consumer);
  assert.equal(reply.status, 200, JSON.stringify(reply.body));
  assert.deepEqual(reply.body.sidecar, { mode: 'p2p', peer: provider.sidecar.peerId });

  const earned = await stateWhen(provider, state => state.totals.served > 0);
  const owed = consumer.sidecar.state();
  assert.equal(owed.totals.used, earned.totals.served);
  assert.equal(owed.totals.used, credits(billedTokens(reply.body.choices[0].message.content, reply.body.usage.completion_tokens, CHAT.max_tokens)));
  assert.equal(owed.totals.served, 0);
  assert.deepEqual(await readJson(join(providerDir, 'ledger.json')), { [consumer.sidecar.peerId]: { served: earned.totals.served, used: 0 } });
  assert.deepEqual(await readJson(join(consumerDir, 'ledger.json')), { [provider.sidecar.peerId]: { served: 0, used: owed.totals.used } });

  // The consumer's vouch reaches the provider's leaderboard; the provider's own claim does not count as one.
  const board = await stateWhen(provider, state => state.leaderboard.some(row => row.is_self && row.vouched > 0));
  assert.deepEqual(board.leaderboard.find(row => row.is_self), {
    peer_id: provider.sidecar.peerId, nickname: 'provider', vouched: earned.totals.served, vouchers: 1, self_reported: earned.totals.served, is_self: true,
  });

  // The consumer asks before the provider's new catalog can reach it, so it is the provider's own check that refuses.
  await provider.sidecar.updateSettings({ private_models: [engine.model] });
  await assert.rejects(consumer.sidecar.chat({ model: modelId, messages: CHAT.messages, maxTokens: CHAT.max_tokens, mode: 'auto' }), /Model not served here/);
  await stateWhen(consumer, state => state.network_models.length === 0);
  assert.deepEqual(consumer.sidecar.state().peers.map(peer => peer.models), [[]]);
  assert.equal((await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: modelId })).status, 404);
  assert.equal(consumer.sidecar.state().totals.used, owed.totals.used);
  assert.deepEqual((await readJson(join(providerDir, 'settings.json'))).private_models, [engine.model]);

  // Its owner keeps it, and sharing it again puts it back in front of peers.
  assert.deepEqual(provider.sidecar.state().engines[0].models.map(m => [m.name, m.shared]), [[engine.model, false]]);
  assert.ok((await request(provider, 'GET', '/v1/models')).body.data.some(m => m.id === engine.model && m.owned_by === 'local'));
  assert.deepEqual((await request(provider, 'POST', '/v1/chat/completions', { ...CHAT, model: modelId })).body.sidecar, { mode: 'local', peer: null });
  const shared = await request(provider, 'PUT', '/api/settings', { private_models: [] });
  assert.deepEqual(shared.body.engines[0].models.map(m => m.shared), [true]);
  await stateWhen(consumer, state => state.network_models.some(m => m.model_id === modelId));

  // Serving one peer request at a time, the provider turns the rest of a burst away as busy,
  // while its own user's chats are all answered.
  await request(provider, 'PUT', '/api/settings', { max_concurrent: 1 });
  const [queued, own] = await Promise.all([burst(consumer), burst(provider)]);
  assert.deepEqual(statuses(queued), [200, 503]);
  assert.deepEqual(statuses(own), [200]);

  // With room for one request's worst case but not two, a burst cannot take the consumer past the limit together.
  const usedBefore = consumer.sidecar.state().totals.used;
  const refuse_threshold = -(usedBefore + 2 * credits(CHAT.max_tokens) - 1);
  await request(provider, 'PUT', '/api/settings', { max_concurrent: BURST, refuse_threshold });
  const crowd = await burst(consumer);
  assert.deepEqual(statuses(crowd), [200, 502]);
  for (const refused of crowd.filter(r => r.status === 502)) assert.ok(refused.body.error.message.includes(CREDIT_REFUSAL));
  const { used } = consumer.sidecar.state().totals;
  assert.ok(used > usedBefore && -used >= refuse_threshold, `${used} credits used against a limit of ${refuse_threshold}`);

  // Refused requests are booked by neither side: once the consumer's last vouch arrives, the ledgers still mirror each other.
  await stateWhen(provider, state => state.leaderboard.find(row => row.is_self).vouched === used);
  assert.deepEqual(await readJson(join(providerDir, 'ledger.json')), { [consumer.sidecar.peerId]: { served: used, used: 0 } });
  assert.deepEqual(await readJson(join(consumerDir, 'ledger.json')), { [provider.sidecar.peerId]: { served: 0, used } });
});

test('options given on the command line are saved as settings', { timeout: TIMEOUT_MS }, async t => {
  const dataDir = await scratchDir();
  const options = ['--port', '0', '--data-dir', dataDir, '--trackers', UNUSED_TRACKER[0], '--max-tokens', '64', '--max-concurrent', '3'];
  await startUntil(t, process.execPath, [join(ROOT, 'server/node.js'), ...options], 'stdout', '"ready"');
  const { max_tokens, max_concurrent } = await readJson(join(dataDir, 'settings.json'));
  assert.deepEqual({ max_tokens, max_concurrent }, { max_tokens: 64, max_concurrent: 3 });
});

test('settings apply at once, survive a restart, and bad ones change nothing', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const dataDir = await scratchDir();
  const node = await startNode(t, { trackers: UNUSED_TRACKER }, dataDir);
  assert.equal((await request(node, 'POST', '/v1/chat/completions', CHAT)).status, 400);

  const saved = await request(node, 'PUT', '/api/settings', { engines: [engine.url], nickname: 'ada', private_models: [engine.model] });
  assert.equal(saved.status, 200);
  assert.deepEqual(saved.body.engines.map(e => [e.url, e.error, e.models.map(m => m.name)]), [[engine.url, null, [engine.model]]]);
  assert.equal((await request(node, 'POST', '/v1/chat/completions', CHAT)).status, 200);

  const stored = await readFile(join(dataDir, 'settings.json'), 'utf8');
  for (const bad of [{ refuse_threshold: 5 }, { max_tokens: 0 }, { max_concurrent: 0 }, { max_concurrent: 1.5 }, { engines: ['ftp://x'] }, { trackers: 'ws://x' }, { nickname: 'x'.repeat(25) }, { color: 'red' },
    { private_models: engine.model }, { private_models: [7] }, { private_models: Array(MAX_PRIVATE_MODELS + 1).fill(engine.model) }]) {
    const refused = await request(node, 'PUT', '/api/settings', { nickname: 'changed', ...bad });
    assert.equal(refused.status, 400, JSON.stringify(bad));
    assert.deepEqual(Object.keys(refused.body.error.errors), Object.keys(bad));
  }
  assert.equal(await readFile(join(dataDir, 'settings.json'), 'utf8'), stored);

  const peerId = node.sidecar.peerId;
  await node.close();
  const restarted = await startNode(t, {}, dataDir);
  assert.equal(restarted.sidecar.peerId, peerId);
  assert.equal(restarted.sidecar.state().settings.nickname, 'ada');
  assert.deepEqual(restarted.sidecar.state().engines.map(e => e.models.map(m => m.shared)), [[false]]);
});

test('an engine that cannot be reached is reported, not fatal', { timeout: TIMEOUT_MS }, async t => {
  const node = await startNode(t, { engines: ['http://127.0.0.1:9/v1'], trackers: UNUSED_TRACKER });
  const [engine] = node.sidecar.state().engines;
  assert.match(engine.error, /Could not reach/);
  assert.deepEqual(engine.models, []);
  assert.equal((await request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: 'anything' })).status, 404);
});

test('the local server answers only local, well-formed requests for what it publishes', { timeout: TIMEOUT_MS }, async t => {
  const node = await startNode(t, { trackers: UNUSED_TRACKER });
  const status = async (method, path, body, headers) => (await request(node, method, path, body, headers)).status;

  // fetch will not send a false Host header, so this one request is made by hand.
  const rebound = await new Promise((resolve, reject) => {
    httpRequest(`${node.url}/api/state`, { headers: { Host: 'evil.example' } }, resolve).on('error', reject).end();
  });
  rebound.resume();
  assert.equal(rebound.statusCode, 403);
  assert.equal(await status('POST', '/v1/chat/completions', CHAT, { 'Content-Type': 'text/plain' }), 415);
  assert.equal(await status('PUT', '/api/settings', { nickname: 'x' }, { 'Content-Type': 'text/plain' }), 415);
  for (const hidden of ['/server/node.js', '/package.json', '/lib/protocol.js', '/lib/../package.json', '/%2e%2e/package.json', '/settings.json']) {
    assert.equal(await status('GET', hidden), 404, hidden);
  }
  for (const bad of [{}, { messages: [] }, { messages: [{ role: 'root', content: 'x' }] }, { ...CHAT, max_tokens: -1 }, { ...CHAT, mode: 'fast' }, { ...CHAT, stream: true }, { ...CHAT, model: 7 }]) {
    assert.equal(await status('POST', '/v1/chat/completions', bad), 400, JSON.stringify(bad));
  }
  const page = await fetch(node.url);
  assert.equal(page.status, 200);
  assert.match(page.headers.get('content-type'), /^text\/html/);
});

test('engines running on this machine are found, and other Sidecar nodes are not mistaken for one', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const node = await startNode(t, { engines: [engine.url], trackers: UNUSED_TRACKER });
  const candidates = [
    { name: 'running', url: engine.url },
    { name: 'nothing there', url: 'http://127.0.0.1:9/v1' },
    { name: 'a Sidecar node', url: `${node.url}/v1` },
    { name: 'not an engine', url: node.url },
  ];
  assert.deepEqual(await detectEngines({ candidates }), [{ name: 'running', url: engine.url, models: [engine.model] }]);

  // Every default address is one the settings would accept as an engine.
  for (const { url } of KNOWN_ENGINES) assert.equal(new URL(url).protocol, 'http:');
  assert.equal(new Set(KNOWN_ENGINES.map(known => known.url)).size, KNOWN_ENGINES.length);
});
