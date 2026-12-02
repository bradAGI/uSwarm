import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile, stat, watch, writeFile } from 'node:fs/promises';
import { basename, dirname, join } from 'node:path';

import { NO_OBSERVATIONS, RECENT_REQUESTS, afterFailure, afterSuccess } from '../../lib/provider-score.js';
import { DEMAND_MEMORY_MS, MAX_OBSERVED_PEERS, MAX_PRICED_MODELS, NetworkMemory } from '../../server/network-memory.js';
import { scratchDir } from './helpers.js';

const memoryFile = async () => join(await scratchDir(), 'network-memory.json');
const succeeded = afterSuccess(NO_OBSERVATIONS, 12, 40, 250);

test('what a node learned of peers and of demand is bounded, least recently seen dropped first, and survives a reopen', async () => {
  const path = await memoryFile();
  const memory = await NetworkMemory.open(path);
  assert.equal(memory.observations('peer 0'), NO_OBSERVATIONS);
  assert.equal(memory.multiplier('model 0'), null);

  for (let i = 0; i <= MAX_OBSERVED_PEERS; i++) memory.observe(`peer ${i}`, succeeded);
  for (let i = 0; i <= MAX_PRICED_MODELS; i++) memory.priced(`model ${i}`, 1 + i / MAX_PRICED_MODELS);
  // Seen again: now the most recent, so the next one past the bound pushes out another.
  const failing = afterFailure(succeeded, performance.now());
  memory.observe('peer 1', failing);
  memory.observe('one more peer', succeeded);
  memory.priced('model 1', 3);
  memory.priced('one more model', 2);
  await memory.close();

  const reopened = await NetworkMemory.open(path);
  for (const opened of [memory, reopened]) {
    for (const gone of ['peer 0', 'peer 2']) assert.equal(opened.observations(gone), NO_OBSERVATIONS, gone);
    for (const gone of ['model 0', 'model 2']) assert.equal(opened.multiplier(gone), null, gone);
    assert.deepEqual(opened.observations(`peer ${MAX_OBSERVED_PEERS}`).recent, succeeded.recent);
    assert.deepEqual([opened.multiplier('model 1'), opened.multiplier('one more model')], [3, 2]);
  }
  // A cooldown is counted on this run's clock and lasts minutes, so it ends with the node; the record and the strikes stay.
  assert.deepEqual(reopened.observations('peer 1'), { ...failing, cooldownUntil: 0 });
  assert.ok(failing.cooldownUntil > 0);
  await assert.rejects(stat(`${path}.tmp`), { code: 'ENOENT' });
});

test('a burst of changes is written together, shortly after, without waiting for the node to close', async () => {
  const path = await memoryFile();
  const memory = await NetworkMemory.open(path);
  const written = (async () => {
    for await (const { filename } of watch(dirname(path))) {
      if (filename === basename(path) && await stat(path).then(() => true, () => false)) return;
    }
  })();
  let observations = NO_OBSERVATIONS;
  for (let i = 0; i < RECENT_REQUESTS; i++) memory.observe('peer', observations = afterSuccess(observations, i + 1, 10, i));
  // Nothing is on disk while the burst goes on.
  await assert.rejects(stat(path), { code: 'ENOENT' });
  await written;
  assert.deepEqual((await NetworkMemory.open(path)).observations('peer').recent, observations.recent);
  await memory.close();
});

test('a damaged file or a bad entry costs only what it held, and never stops the node', async () => {
  const path = await memoryFile();
  await writeFile(path, '{"observed": [["peer", {"recent": [');
  const fromTorn = await NetworkMemory.open(path);
  assert.equal(fromTorn.observations('peer'), NO_OBSERVATIONS);

  for (const shape of ['null', '[]', '"text"', '{"observed": {}, "demand": 7}']) {
    await writeFile(path, shape);
    assert.equal((await NetworkMemory.open(path)).multiplier('model'), null, shape);
  }

  const now = Date.now();
  const good = { recent: succeeded.recent, strikes: 0 };
  await writeFile(path, JSON.stringify({
    observed: [
      ['good', good],
      ['no record', null],
      ['bad request', { recent: [{ ok: 'yes', tokens: 1, ms: 1 }], strikes: 0 }],
      ['negative speed', { recent: [{ ok: true, tokens: 1, ms: -5 }], strikes: 0 }],
      ['negative wait', { recent: [{ ok: true, tokens: 1, ms: 5, wait: -1 }], strikes: 0 }],
      // Kept before the wait for a first token was timed: what it holds is still good.
      ['untimed', { recent: [{ ok: true, tokens: 1, ms: 5 }], strikes: 0 }],
      ['too many', { recent: Array.from({ length: RECENT_REQUESTS + 1 }, () => succeeded.recent[0]), strikes: 0 }],
      ['bad strikes', { recent: [], strikes: 1.5 }],
      [7, good],
      'not a pair',
    ],
    demand: [
      ['fresh', { multiplier: 2.5, at: now - 60_000 }],
      // No request has moved it for longer than demand is remembered: whoever queued then has long moved on.
      ['stale', { multiplier: 4, at: now - DEMAND_MEMORY_MS - 1000 }],
      ['zero', { multiplier: 0, at: now }],
      ['undated', { multiplier: 2 }],
      ['future', { multiplier: 2, at: now + DEMAND_MEMORY_MS }],
    ],
  }));
  const partly = await NetworkMemory.open(path);
  assert.deepEqual(partly.observations('good'), { ...good, cooldownUntil: 0 });
  assert.deepEqual(partly.observations('untimed').recent, [{ ok: true, tokens: 1, ms: 5, wait: null }]);
  for (const peer of ['no record', 'bad request', 'negative speed', 'negative wait', 'too many', 'bad strikes', '7']) {
    assert.equal(partly.observations(peer), NO_OBSERVATIONS, peer);
  }
  assert.equal(partly.multiplier('fresh'), 2.5);
  for (const model of ['stale', 'zero', 'undated', 'future']) assert.equal(partly.multiplier(model), null, model);

  // What was dropped is gone from the file at the next write.
  partly.observe('another', succeeded);
  await partly.close();
  const kept = JSON.parse(await readFile(path, 'utf8'));
  assert.deepEqual(kept.observed.map(([peer]) => peer), ['good', 'untimed', 'another']);
  assert.deepEqual(kept.demand.map(([model]) => model), ['fresh']);
});
