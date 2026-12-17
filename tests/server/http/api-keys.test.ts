// The owner's API keys (src/server/http/api-keys.ts): how they are kept, checked and limited, and what is counted against each.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { dayOf } from '../../../src/shared/economy/activity.ts';
import { ApiKeyError, ApiKeys, MAX_KEYS, USAGE_DAYS } from '../../../src/server/http/api-keys.ts';
import { InvalidSettingsError, SettingsStore } from '../../../src/server/config/settings-store.ts';
import { scratchDir } from '../../support/helpers.ts';

const DAY_MS = 86_400_000;
const NOON = Date.parse('2026-12-02T12:00:00Z');
const keysFile = async () => join(await scratchDir(), 'api-keys.json');
const refused = status => e => e instanceof ApiKeyError && e.status === status;

test('a key is shown once and kept only as its hash; it opens the node after a restart until it is revoked, and a revoked or wrong key never does', async () => {
  const path = await keysFile();
  const keys = await ApiKeys.open(path);
  const { id, key } = await keys.create({ name: 'friend' });
  assert.match(key, /^sk-uswarm-[A-Za-z0-9_-]{43}$/);
  const other = await keys.create({ name: 'other' });
  assert.notEqual(other.key, key);

  const file = await readFile(path, 'utf8');
  assert.ok(!file.includes(key) && !file.includes(key.slice('sk-uswarm-'.length)), 'the file never holds the key');
  // Its owner alone may read it: a hash of a key is still what a guess is checked against.
  if (process.platform !== 'win32') assert.equal((await stat(path)).mode & 0o777, 0o600);
  // What the page is shown names the key and never holds it, nor its hash.
  const [listed] = (await keys.list(NOON)).filter(row => row.id === id);
  assert.equal(listed.name, 'friend');
  assert.ok(key.startsWith(listed.prefix.replace('…', '')));
  assert.ok(!JSON.stringify(await keys.list(NOON)).includes(key.slice(-20)));
  assert.ok(!Object.keys(listed).includes('hash'));

  const reopened = await ApiKeys.open(path);
  assert.equal(reopened.authenticate(key).id, id);
  assert.equal(reopened.authenticate(other.key).id, other.id);
  for (const wrong of [undefined, '', 'sk-uswarm-', `${key}x`, key.slice(0, -1), key.toUpperCase()]) {
    assert.throws(() => reopened.authenticate(wrong), refused(401), String(wrong));
  }

  await reopened.revoke(id);
  assert.throws(() => reopened.authenticate(key), refused(401));
  assert.equal(reopened.authenticate(other.key).id, other.id);
  const afterRevoke = await ApiKeys.open(path);
  assert.throws(() => afterRevoke.authenticate(key), refused(401));
  // A revoked key stays listed, with what it used, as revoked.
  assert.equal(afterRevoke.list(NOON).find(row => row.id === id).revoked, true);
  await assert.rejects(afterRevoke.revoke('no such key'), refused(404));
});

test('a key admits as many requests a minute as its limit allows, and says when the next one will be', async () => {
  const keys = await ApiKeys.open(await keysFile());
  const { key } = await keys.create({ name: 'paced', limits: { requests_per_minute: 2 } });
  const held = keys.authenticate(key);
  keys.admit(held, NOON);
  keys.admit(held, NOON + 20_000);
  assert.throws(() => keys.admit(held, NOON + 30_000), (e: any) => refused(429)(e) && e.retryAfter === 30);
  // A refused request takes no place in the minute: the first one's leaving makes room.
  keys.admit(held, NOON + 60_000);
  assert.throws(() => keys.admit(held, NOON + 60_001), (e: any) => refused(429)(e) && e.retryAfter === 20);
  // A key without the limit is never paced.
  const free = keys.authenticate((await keys.create({ name: 'free' })).key);
  for (let i = 0; i < 1000; i++) keys.admit(free, NOON);
});

test('a key\'s tokens a day are counted by UTC day: once they are spent its requests wait for the next day, and a reply is cut to what is left', async () => {
  const keys = await ApiKeys.open(await keysFile());
  const { key, id } = await keys.create({ name: 'daily', limits: { tokens_per_day: 100 } });
  const held = keys.authenticate(key);
  keys.admit(held, NOON);
  assert.equal(keys.replyTokensLeft(held, NOON), 100);
  keys.used(id, { prompt_tokens: 30, completion_tokens: 40, credits: 0 }, NOON);
  assert.equal(keys.replyTokensLeft(held, NOON), 30);
  keys.admit(held, NOON);
  keys.used(id, { prompt_tokens: 10, completion_tokens: 20, credits: 0 }, NOON);
  const midnight = Date.parse('2026-12-03T00:00:00Z');
  for (const asked of [() => keys.admit(held, NOON), () => keys.replyTokensLeft(held, NOON)]) {
    assert.throws(asked, (e: any) => refused(429)(e) && e.retryAfter === (midnight - NOON) / 1000);
  }
  keys.admit(held, midnight);
  assert.equal(keys.replyTokensLeft(held, midnight), 100);
  // Without the limit nothing is cut.
  assert.equal(keys.replyTokensLeft(keys.authenticate((await keys.create({ name: 'free' })).key), NOON), null);
});

test('a key limited to some models is refused every other model, and a request that names none', async () => {
  const keys = await ApiKeys.open(await keysFile());
  const narrow = keys.authenticate((await keys.create({ name: 'narrow', limits: { models: ['qwen3', 'hf:Qwen/Qwen3-0.6B'] } })).key);
  keys.assertModels(narrow, ['qwen3']);
  keys.assertModels(narrow, ['qwen3', 'hf:Qwen/Qwen3-0.6B']);
  for (const asked of [['llama'], ['qwen3', 'llama'], [undefined], ['QWEN3']]) {
    assert.throws(() => keys.assertModels(narrow, asked), refused(403), String(asked));
  }
  const wide = keys.authenticate((await keys.create({ name: 'wide' })).key);
  keys.assertModels(wide, [undefined, 'anything']);
});

test('usage is counted per key and UTC day, kept across a restart, and only for the days kept', async () => {
  const path = await keysFile();
  const keys = await ApiKeys.open(path);
  const counted = await keys.create({ name: 'counted' });
  const { id } = counted;
  const { id: otherId } = await keys.create({ name: 'idle' });
  const held = keys.authenticate(counted.key);
  const long = NOON - (USAGE_DAYS + 1) * DAY_MS;
  for (const at of [long, NOON - 3 * DAY_MS, NOON - 3 * DAY_MS, NOON, NOON]) {
    keys.admit(held, at);
    keys.used(id, { prompt_tokens: 5, completion_tokens: 7, credits: 11 }, at);
  }
  await keys.close();

  const reopened = await ApiKeys.open(path);
  const row = reopened.list(NOON).find(key => key.id === id);
  assert.deepEqual(row.today, { requests: 2, prompt_tokens: 10, completion_tokens: 14, credits: 22 });
  assert.deepEqual(row.last_30_days, { requests: 4, prompt_tokens: 20, completion_tokens: 28, credits: 44 });
  assert.deepEqual(reopened.list(NOON).find(key => key.id === otherId).today, { requests: 0, prompt_tokens: 0, completion_tokens: 0, credits: 0 });
  // A day past those kept is gone from the file.
  assert.ok(!(await readFile(path, 'utf8')).includes(dayOf(long)));
});

test('a key\'s name and limits are checked when it is made, and the keys kept are bounded, the oldest revoked one making room', async () => {
  const keys = await ApiKeys.open(await keysFile());
  for (const bad of [
    { name: '' }, { name: 'x'.repeat(65) }, { name: 7 },
    { name: 'a', limits: { requests_per_minute: 0 } }, { name: 'a', limits: { tokens_per_day: 1.5 } },
    { name: 'a', limits: { max_price_per_million: -1 } }, { name: 'a', limits: { models: [] } },
    { name: 'a', limits: { models: [3] } }, { name: 'a', limits: { burst: 3 } }, { name: 'a', limits: [] },
  ]) {
    await assert.rejects(keys.create(bad as any), refused(400), JSON.stringify(bad));
  }
  const made = [];
  for (let i = 0; i < MAX_KEYS; i++) made.push(await keys.create({ name: `key ${i}` }));
  await assert.rejects(keys.create({ name: 'one too many' }), refused(409));
  await keys.revoke(made[3].id);
  await keys.revoke(made[1].id);
  await keys.create({ name: 'in its place' });
  assert.deepEqual(keys.list(NOON).filter(row => row.revoked).map(row => row.id), [made[3].id]);
  assert.equal(keys.list(NOON).length, MAX_KEYS);
});

test('the address the keyed API listens on is a host this machine has and a port, written out, or nothing', async () => {
  const settings = await SettingsStore.open(join(await scratchDir(), 'settings.json'));
  assert.equal(settings.get('api_listen'), '');
  for (const good of ['127.0.0.1:8090', 'localhost:8090', '[::1]:8090', '192.168.1.20:443', '0.0.0.0:8090', '[::]:8090', '']) {
    await settings.update({ api_listen: good });
    assert.equal(settings.get('api_listen'), good);
  }
  for (const bad of ['8090', ':8090', '127.0.0.1', '127.0.0.1:0', '127.0.0.1:65536', 'example.com:8090', '::1:8090', 'http://127.0.0.1:8090', 7]) {
    await assert.rejects(settings.update({ api_listen: bad }), e => e instanceof InvalidSettingsError && Object.keys(e.errors).join() === 'api_listen', String(bad));
  }
});

test('a key records when it was made and when it last let a request in, kept across a restart, and a key stored before that was recorded reads as never used', async () => {
  const path = await keysFile();
  const keys = await ApiKeys.open(path);
  const made = await keys.create({ name: 'tracked' });
  const before = keys.list(NOON).find(row => row.id === made.id);
  assert.ok(Number.isSafeInteger(before.created_at) && before.created_at > 0);
  assert.equal(before.last_used_at, null);
  const held = keys.authenticate(made.key);
  keys.admit(held, NOON - DAY_MS);
  keys.admitRate(held, NOON);
  await keys.close();
  assert.equal((await ApiKeys.open(path)).list(NOON).find(row => row.id === made.id).last_used_at, NOON);

  // A file written before last use was recorded: its keys still load.
  const stored = JSON.parse(await readFile(path, 'utf8'));
  for (const key of stored.keys) delete key.last_used_at;
  await writeFile(path, JSON.stringify(stored));
  const older = (await ApiKeys.open(path)).list(NOON).find(row => row.id === made.id);
  assert.deepEqual([older.name, older.last_used_at], ['tracked', null]);
});
