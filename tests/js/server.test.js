import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { generateKeyPair, identityFrom } from '../../lib/identity.js';
import { WireSession } from '../../lib/peer-wire.js';
import { loadOrCreateIdentity } from '../../server/identity-store.js';
import { modelIdOf } from '../../server/engines.js';
import { Leaderboard } from '../../server/leaderboard.js';
import { Ledger } from '../../server/ledger.js';
import { MAX_AGE_MS, MAX_REMEMBERED_PEERS, RememberedPeers } from '../../server/remembered-peers.js';
import { InvalidSettings, SettingsStore } from '../../server/settings.js';

const scratchDir = () => mkdtemp(join(tmpdir(), 'sidecar-test-'));
const newIdentity = () => generateKeyPair().then(identityFrom);

// Two sessions joined back to back, as the two ends of one connection.
async function connect(identityA, identityB, tap = frame => frame) {
  const inbox = { a: [], b: [] };
  const ready = { a: Promise.withResolvers(), b: Promise.withResolvers() };
  let a, b;
  a = new WireSession({ identity: identityA, write: frame => b.receive(tap(frame)), onReady: ready.a.resolve, onMessage: m => inbox.a.push(m) });
  b = new WireSession({ identity: identityB, write: frame => a.receive(frame), onReady: ready.b.resolve, onMessage: m => inbox.b.push(m) });
  return { a, b, inbox, ready };
}

test('two sessions learn each other\'s key-derived id and deliver messages in order', async () => {
  const [alice, bob] = await Promise.all([newIdentity(), newIdentity()]);
  const { a, b, inbox, ready } = await connect(alice, bob);
  a.hello();
  b.hello();
  await Promise.all([ready.a.promise, ready.b.promise]);
  assert.equal(a.remotePeerId, bob.peerId);
  assert.equal(b.remotePeerId, alice.peerId);

  a.send({ type: 'announce', nickname: 'a' });
  a.send({ type: 'request', job_id: 'j1', model_id: 'm', messages: [{ role: 'user', content: 'hi' }], max_tokens: 4, price: 1 });
  await a.send({ type: 'catalog', models: [] });
  await b.receive('{}');
  assert.deepEqual(inbox.b.map(m => m.type), ['announce', 'request', 'catalog']);
});

test('nothing is sent or accepted before the hello, and altered frames are dropped', async () => {
  const [alice, bob] = await Promise.all([newIdentity(), newIdentity()]);
  let tamper = false;
  const { a, b, inbox, ready } = await connect(alice, bob, frame =>
    tamper ? frame.replace('mallory', 'trusted') : frame);
  const hi = nickname => ({ type: 'announce', nickname });

  await a.send(hi('early'));
  await b.receive(JSON.stringify({ type: 'signed', payload: JSON.stringify(hi('forged')), seq: 1, signature: 'AAAA' }));
  assert.deepEqual(inbox.b, []);

  a.hello();
  b.hello();
  await Promise.all([ready.a.promise, ready.b.promise]);
  tamper = true;
  await a.send(hi('mallory'));
  await b.receive('{}');
  assert.deepEqual(inbox.b, []);
  tamper = false;
  await a.send(hi('ada'));
  await b.receive('{}');
  assert.deepEqual(inbox.b, [hi('ada')]);
});

test('a session never pairs with its own key', async () => {
  const me = await newIdentity();
  const { a, b } = await connect(me, me);
  a.hello();
  b.hello();
  await a.receive('{}');
  await b.receive('{}');
  assert.equal(a.remotePeerId, null);
  assert.equal(b.remotePeerId, null);
});

test('the node keeps the same peer id across restarts, in a file only its owner can read', async () => {
  const path = join(await scratchDir(), 'identity.json');
  const first = await loadOrCreateIdentity(path);
  const second = await loadOrCreateIdentity(path);
  assert.equal(second.peerId, first.peerId);
  assert.equal(second.publicKey, first.publicKey);
  // Windows has no owner-only mode bits to check.
  if (process.platform !== 'win32') assert.equal((await stat(path)).mode & 0o777, 0o600);
});

test('the ledger survives a restart and a peer\'s balance is what it gave us minus what it took', async () => {
  const path = join(await scratchDir(), 'ledger.json');
  const ledger = await Ledger.open(path);
  assert.equal(ledger.balanceOf('peer-a'), 0);
  ledger.record('peer-a', { served: 10 });
  ledger.record('peer-b', { used: 4 });
  await ledger.record('peer-a', { served: 5, used: 2 });

  const reopened = await Ledger.open(path);
  assert.equal(reopened.balanceOf('peer-a'), -13);
  assert.equal(reopened.balanceOf('peer-b'), 4);
  assert.deepEqual(reopened.totals(), { served: 15, used: 6 });
  assert.deepEqual(JSON.parse(await readFile(path, 'utf8')), { 'peer-a': { served: 15, used: 2 }, 'peer-b': { served: 0, used: 4 } });
});

test('reservations keep a peer at or above the limit however its requests interleave, and are never persisted', async () => {
  const path = join(await scratchDir(), 'ledger.json');
  const ledger = await Ledger.open(path);
  const limit = -100;
  // A fixed seed keeps a failure reproducible.
  let seed = 7;
  const random = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;
  const inFlight = [];
  const held = () => inFlight.reduce((sum, { credits }) => sum + credits, 0);
  let saved;

  for (let step = 0; step < 400; step++) {
    if (random() < 0.6) {
      const credits = 1 + Math.floor(random() * 40);
      const fits = ledger.balanceOf('peer') - held() - credits >= limit;
      const release = ledger.reserve('peer', credits, limit);
      assert.equal(Boolean(release), fits);
      if (release) inFlight.push({ credits, release });
    } else if (inFlight.length) {
      const [{ credits, release }] = inFlight.splice(Math.floor(random() * inFlight.length), 1);
      release();
      // A request costs anything up to what was held for it, and the peer sometimes pays some back.
      saved = ledger.record('peer', { served: Math.floor(random() * (credits + 1)), used: Math.floor(random() * 8) });
    }
    assert.ok(ledger.balanceOf('peer') - held() >= limit);
  }
  assert.ok(inFlight.length > 0 && ledger.account('peer').served > 0, 'the run reserved and booked something');

  // What one peer has in flight is not held against another.
  assert.ok(ledger.reserve('other', -limit, limit));
  for (const { release } of inFlight.splice(0)) release();
  const room = ledger.balanceOf('peer') - limit;
  assert.equal(ledger.reserve('peer', room + 1, limit), null);
  assert.ok(ledger.reserve('peer', room, limit));

  await saved;
  assert.deepEqual(JSON.parse(await readFile(path, 'utf8')), { peer: ledger.account('peer') });
  assert.ok((await Ledger.open(path)).reserve('peer', room, limit), 'a restart holds nothing');
});

test('only credits vouched for by someone else rank a peer, however much it claims', () => {
  const board = new Leaderboard();
  board.record('liar', { entries: [{ peer_id: 'liar', served_to_me: 1e9 }], my_total_served: 1e9 });
  board.record('ann', { entries: [{ peer_id: 'bob', served_to_me: 30 }], my_total_served: 0 });
  board.record('cat', { entries: [{ peer_id: 'bob', served_to_me: 12 }, { peer_id: 'ann', served_to_me: 5 }], my_total_served: 7 });
  // A second report from the same peer replaces its first.
  board.record('ann', { entries: [{ peer_id: 'bob', served_to_me: 40 }], my_total_served: 0 });

  assert.deepEqual(board.rows(), [
    { peer_id: 'bob', vouched: 52, vouchers: 2, self_reported: 0 },
    { peer_id: 'ann', vouched: 5, vouchers: 1, self_reported: 0 },
    { peer_id: 'liar', vouched: 0, vouchers: 0, self_reported: 1e9 },
    { peer_id: 'cat', vouched: 0, vouchers: 0, self_reported: 7 },
  ]);
});

test('stored settings that are no longer valid stop the node instead of being used', async () => {
  const path = join(await scratchDir(), 'settings.json');
  await writeFile(path, JSON.stringify({ refuse_threshold: 10 }));
  await assert.rejects(SettingsStore.open(path), InvalidSettings);
  // A setting this version does not have does not excuse a bad value for one it has.
  await writeFile(path, JSON.stringify({ trackers: [], max_tokens: 0 }));
  await assert.rejects(SettingsStore.open(path), InvalidSettings);
});

test('a settings file from another version opens: settings that do not exist here are dropped, the rest are kept', async () => {
  const path = join(await scratchDir(), 'settings.json');
  await writeFile(path, JSON.stringify({ nickname: 'ada', trackers: ['wss://tracker.example'], max_tokens: 64 }));
  const settings = await SettingsStore.open(path);
  assert.deepEqual(settings.all(), { ...(await SettingsStore.open(join(await scratchDir(), 'settings.json'))).all(), nickname: 'ada', max_tokens: 64 });

  // The next save leaves them out of the file, and the owner still cannot add a setting that does not exist.
  await settings.update({ nickname: 'bob' });
  assert.deepEqual(JSON.parse(await readFile(path, 'utf8')), settings.all());
  await assert.rejects(settings.update({ trackers: [] }), e => e instanceof InvalidSettings && e.errors.trackers === 'Unknown setting');
});

test('price settings are multiples of the default price, and the ceiling never sits below the floor', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const settings = await SettingsStore.open(path);
  const prices = store => ['price_floor', 'price_ceiling', 'max_price'].map(key => store.get(key));
  assert.deepEqual(prices(settings), [1, 4, 4]);

  const refusedFor = key => e => e instanceof InvalidSettings && Object.keys(e.errors).join() === key;
  for (const key of ['price_floor', 'price_ceiling', 'max_price']) {
    for (const bad of [0, -1, '2', null, NaN, Infinity]) await assert.rejects(settings.update({ [key]: bad }), refusedFor(key), `${key}: ${bad}`);
  }
  for (const crossed of [{ price_floor: 5 }, { price_ceiling: 0.5 }, { price_floor: 3, price_ceiling: 2 }]) {
    await assert.rejects(settings.update(crossed), refusedFor('price_ceiling'), JSON.stringify(crossed));
  }
  assert.deepEqual(prices(settings), [1, 4, 4]);

  await settings.update({ price_floor: 1.5, price_ceiling: 6, max_price: 2.5 });
  await settings.update({ price_floor: 6 });
  assert.deepEqual(prices(await SettingsStore.open(path)), [6, 6, 2.5]);

  await writeFile(path, JSON.stringify({ price_ceiling: 0.5 }));
  await assert.rejects(SettingsStore.open(path), InvalidSettings);
});

test('remembered peers are bounded in number and in age, most recently met kept, and survive a reopen', async () => {
  const path = join(await scratchDir(), 'peers.json');
  const remembered = await RememberedPeers.open(path);
  assert.deepEqual(remembered.list(), []);
  const peer = i => ({ address: `address ${i}`, peer_id: `peer ${i}` });
  for (let i = 0; i <= MAX_REMEMBERED_PEERS; i++) remembered.record(`endpoint ${i}`, peer(i));
  // Met again at a new address: one entry for the endpoint, now the most recent.
  await remembered.record('endpoint 1', peer('1 again'));
  const expected = [...Array.from({ length: MAX_REMEMBERED_PEERS - 1 }, (_, i) => peer(i + 2)), peer('1 again')];
  assert.deepEqual(remembered.list(), expected);
  assert.deepEqual((await RememberedPeers.open(path)).list(), expected);
  await assert.rejects(stat(`${path}.tmp`), { code: 'ENOENT' });

  const now = Date.now();
  await writeFile(path, JSON.stringify({ old: { ...peer('old'), seen: now - MAX_AGE_MS - 1000 }, recent: { ...peer('recent'), seen: now - MAX_AGE_MS + 60_000 } }));
  assert.deepEqual((await RememberedPeers.open(path)).list(), [peer('recent')]);
});

test('every model is shared until its owner says otherwise, and the choice is stored', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const settings = await SettingsStore.open(path);
  assert.deepEqual(settings.get('private_models'), []);
  await settings.update({ private_models: ['qwen2.5:0.5b'] });
  assert.deepEqual((await SettingsStore.open(path)).get('private_models'), ['qwen2.5:0.5b']);
  await assert.rejects(settings.update({ private_models: [null] }), InvalidSettings);
});

test('the same model name gives the same id on every node', () => {
  assert.equal(modelIdOf('qwen2.5:0.5b'), modelIdOf('qwen2.5:0.5b'));
  assert.notEqual(modelIdOf('qwen2.5:0.5b'), modelIdOf('qwen2.5:1.5b'));
  assert.match(modelIdOf('x'), /^[0-9a-f]{40}$/);
});
