import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { NO_OBSERVATIONS, RECENT_REQUESTS, afterFailure, afterSuccess } from '../../../src/shared/economy/provider-score.ts';
import { DEMAND_MEMORY_MS, MAX_OBSERVED_OFFERS, MAX_PRICED_MODELS, NetworkMemory } from '../../../src/server/network/network-memory.ts';
import { scratchDir } from '../../support/helpers.ts';

const memoryFile = async () => join(await scratchDir(), 'network-memory.json');
const succeeded = afterSuccess(NO_OBSERVATIONS, 12, 40, 250);

test('what a node learned of each model a peer serves is kept apart from the peer\'s other models', async () => {
  const path = await memoryFile();
  const memory = await NetworkMemory.open(path);
  const slow = afterSuccess(NO_OBSERVATIONS, 12, 4000, 3000);
  memory.observe('peer', 'big model', slow);
  memory.observe('peer', 'small model', succeeded);
  memory.observe('other peer', 'big model', afterFailure(NO_OBSERVATIONS, performance.now()));
  await memory.close();

  for (const opened of [memory, await NetworkMemory.open(path)]) {
    assert.deepEqual(opened.observations('peer', 'big model').recent, slow.recent);
    assert.deepEqual(opened.observations('peer', 'small model').recent, succeeded.recent);
    // A model never asked of a peer borrows nothing from the peer's other models, nor from other peers' copies of it.
    assert.equal(opened.observations('peer', 'never asked'), NO_OBSERVATIONS);
    assert.equal(opened.observations('other peer', 'small model'), NO_OBSERVATIONS);
    // Everything the peer answered, model by model, for figures about the peer as a whole.
    const byLength = opened.answersOf('peer').map(seen => seen.recent).sort((a, b) => a[0].ms - b[0].ms);
    assert.deepEqual(byLength, [succeeded.recent, slow.recent]);
    assert.deepEqual(opened.answersOf('nobody'), []);
  }
});

test('what a node learned of peers and of demand is bounded, least recently seen dropped first, and survives a reopen', async () => {
  const path = await memoryFile();
  const memory = await NetworkMemory.open(path);
  assert.equal(memory.observations('peer', 'model 0'), NO_OBSERVATIONS);
  assert.equal(memory.multiplier('model 0'), null);

  for (let i = 0; i <= MAX_OBSERVED_OFFERS; i++) memory.observe('peer', `model ${i}`, succeeded);
  for (let i = 0; i <= MAX_PRICED_MODELS; i++) memory.priced(`model ${i}`, 1 + i / MAX_PRICED_MODELS);
  // Seen again: now the most recent, so the next one past the bound pushes out another.
  const failing = afterFailure(succeeded, performance.now());
  memory.observe('peer', 'model 1', failing);
  memory.observe('one more peer', 'model 0', succeeded);
  memory.priced('model 1', 3);
  memory.priced('one more model', 2);
  await memory.close();

  const reopened = await NetworkMemory.open(path);
  for (const opened of [memory, reopened]) {
    for (const gone of ['model 0', 'model 2']) assert.equal(opened.observations('peer', gone), NO_OBSERVATIONS, gone);
    for (const gone of ['model 0', 'model 2']) assert.equal(opened.multiplier(gone), null, gone);
    assert.deepEqual(opened.observations('peer', `model ${MAX_OBSERVED_OFFERS}`).recent, succeeded.recent);
    assert.deepEqual(opened.observations('one more peer', 'model 0').recent, succeeded.recent);
    assert.deepEqual([opened.multiplier('model 1'), opened.multiplier('one more model')], [3, 2]);
  }
  // A cooldown is counted on this run's clock and lasts minutes, so it ends with the node; the record and the strikes stay.
  assert.deepEqual(reopened.observations('peer', 'model 1'), { ...failing, cooldownUntil: 0 });
  assert.ok(failing.cooldownUntil > 0);
  await assert.rejects(stat(`${path}.tmp`), { code: 'ENOENT' });
});

test('a burst of changes is written together, shortly after, without waiting for the node to close', async () => {
  const path = await memoryFile();
  const memory = await NetworkMemory.open(path);
  // Waits for the file by looking for it, which every platform's file system answers the same way
  // (fs.watch reports renames differently from one to another), for at most five seconds.
  const written = (async () => {
    for (const until = Date.now() + 5000; !(await stat(path).then(() => true, () => false));) {
      if (Date.now() > until) throw new Error('the burst was not written within 5 s');
      await new Promise(resolve => setTimeout(resolve, 10));
    }
  })();
  let observations: any = NO_OBSERVATIONS;
  for (let i = 0; i < RECENT_REQUESTS; i++) memory.observe('peer', 'model', observations = afterSuccess(observations, i + 1, 10, i));
  // Nothing is on disk while the burst goes on.
  await assert.rejects(stat(path), { code: 'ENOENT' });
  await written;
  assert.deepEqual((await NetworkMemory.open(path)).observations('peer', 'model').recent, observations.recent);
  await memory.close();
});

test('a damaged file or a bad entry costs only what it held, and never stops the node', async () => {
  const path = await memoryFile();
  await writeFile(path, '{"observed": [["peer", "model", {"recent": [');
  const fromTorn = await NetworkMemory.open(path);
  assert.equal(fromTorn.observations('peer', 'model'), NO_OBSERVATIONS);

  for (const shape of ['null', '[]', '"text"', '{"observed": {}, "demand": 7}']) {
    await writeFile(path, shape);
    assert.equal((await NetworkMemory.open(path)).multiplier('model'), null, shape);
  }

  const now = Date.now();
  const good = { recent: succeeded.recent, strikes: 0 };
  await writeFile(path, JSON.stringify({
    observed: [
      ['good', 'model', good],
      ['no record', 'model', null],
      ['bad request', 'model', { recent: [{ ok: 'yes', tokens: 1, ms: 1, wait: null }], strikes: 0 }],
      ['negative speed', 'model', { recent: [{ ok: true, tokens: 1, ms: -5, wait: null }], strikes: 0 }],
      ['negative wait', 'model', { recent: [{ ok: true, tokens: 1, ms: 5, wait: -1 }], strikes: 0 }],
      ['untimed', 'model', { recent: [{ ok: true, tokens: 1, ms: 5 }], strikes: 0 }],
      ['too many', 'model', { recent: Array.from({ length: RECENT_REQUESTS + 1 }, () => succeeded.recent[0]), strikes: 0 }],
      ['bad strikes', 'model', { recent: [], strikes: 1.5 }],
      ['no model', 7, good],
      [7, 'model', good],
      // A record of a peer's answers to all its models together, which says nothing of any one of them.
      ['per peer', good],
      'not a triple',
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
  assert.deepEqual(partly.observations('good', 'model'), { ...good, cooldownUntil: 0 });
  for (const peer of ['no record', 'bad request', 'negative speed', 'negative wait', 'untimed', 'too many', 'bad strikes', 'no model', '7', 'per peer']) {
    assert.equal(partly.observations(peer, 'model'), NO_OBSERVATIONS, peer);
  }
  assert.equal(partly.multiplier('fresh'), 2.5);
  for (const model of ['stale', 'zero', 'undated', 'future']) assert.equal(partly.multiplier(model), null, model);

  // What was dropped is gone from the file at the next write.
  partly.observe('another', 'model', succeeded);
  await partly.close();
  const kept = JSON.parse(await readFile(path, 'utf8'));
  assert.deepEqual(kept.observed.map(([peer, model]) => [peer, model]), [['good', 'model'], ['another', 'model']]);
  assert.deepEqual(kept.demand.map(([model]) => model), ['fresh']);
});
