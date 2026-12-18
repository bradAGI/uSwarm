import { test } from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { mkdir, mkdtemp, readFile, stat, symlink, writeFile } from 'node:fs/promises';
import { createConnection } from 'node:net';
import { tmpdir } from 'node:os';
import { basename, dirname, join, relative, sep } from 'node:path';

import { generateKeyPair, identityFrom } from '../../src/shared/protocol/identity.ts';
import { WireSession } from '../../src/shared/protocol/wire-session.ts';
import { parseMessage as parsePeerMessage } from '../../src/shared/protocol/protocol.ts';
import { InvalidRequestError, MAX_NAME_LENGTH } from '../../src/shared/protocol/inference-request.ts';
import { STATED_QUANTIZATIONS } from '../../src/shared/models/quantization.ts';
import * as anthropic from '../../src/server/http/anthropic-api.ts';
import { MAX_BODY_BYTES } from '../../src/server/http/read-json.ts';
import { loadOrCreateIdentity } from '../../src/server/network/load-or-create-identity.ts';
import { LEDGER_UNIT, Ledger } from '../../src/server/economy/ledger.ts';
import { MAX_AGE_MS, MAX_REMEMBERED_PEERS, RememberedPeers } from '../../src/server/network/remembered-peers.ts';
import { InvalidSettingsError, MAX_SHARED_MODELS, SettingsStore } from '../../src/server/config/settings-store.ts';
import { request, startNode } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';
import { generator } from '../support/receipt-fixtures.ts';
// The parser as these tests probe it: any input, and its fields read back whatever its type,
// so typed loosely on purpose. The node itself works with the typed PeerMessage.
const parseMessage = (json: string): any => parsePeerMessage(json);

const scratchDir = () => mkdtemp(join(tmpdir(), 'uswarm-test-'));
const newIdentity = () => generateKeyPair().then(identityFrom);
// What a peer has given this node less what it has taken.
const balanceOf = (ledger, peerId) => ledger.account(peerId).used - ledger.account(peerId).served;

// Two sessions joined back to back, as the two ends of one connection.
async function connect(identityA, identityB, tap = frame => frame) {
  const inbox = { a: [], b: [] };
  const ready = { a: (Promise as any).withResolvers(), b: (Promise as any).withResolvers() };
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
  // The key itself is kept too: a receipt that names the peer has to carry it.
  assert.deepEqual([a.remotePublicKey, b.remotePublicKey], [bob.publicKey, alice.publicKey]);

  a.send({ type: 'announce', nickname: 'a' });
  a.send({ type: 'request', job_id: 'j1', model_id: 'm', price: { input: 1, output: 4 }, nonce: 'n1', request: { kind: 'chat', messages: [{ role: 'user', content: 'hi' }], max_tokens: 4 } });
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
  assert.equal(balanceOf(ledger, 'peer-a'), 0);
  ledger.record('peer-a', { served: 10 });
  ledger.record('peer-b', { used: 4 });
  await ledger.record('peer-a', { served: 5, used: 2 });

  const reopened = await Ledger.open(path);
  assert.equal(balanceOf(reopened, 'peer-a'), -13);
  assert.equal(balanceOf(reopened, 'peer-b'), 4);
  assert.deepEqual(reopened.totals(), { served: 15, used: 6 });
  const saved = JSON.parse(await readFile(path, 'utf8'));
  assert.equal(saved.unit, LEDGER_UNIT);
  assert.deepEqual(saved.accounts, { 'peer-a': { served: 15, used: 2 }, 'peer-b': { served: 0, used: 4 } });
  assert.equal(typeof saved.trust_served_at?.['peer-a'], 'number');
  // What was served of models that may be sold is kept apart, and is in the file only once there is some.
  await reopened.record('peer-a', { served: 7, payable: 7 });
  assert.deepEqual((await Ledger.open(path)).account('peer-a'), { served: 22, used: 2, payable: 7 });
  assert.deepEqual((await Ledger.open(path)).account('peer-b'), { served: 0, used: 4, payable: 0 });
});

test('a ledger that is closed has written every booking made before, so a node that exits next loses none', async () => {
  const path = join(await scratchDir(), 'ledger.json');
  const ledger = await Ledger.open(path);
  ledger.record('peer-a', { served: 3 });
  ledger.record('peer-a', { used: 1 });
  await ledger.close();
  assert.deepEqual(JSON.parse(await readFile(path, 'utf8')).accounts, { 'peer-a': { served: 3, used: 1 } });
});

test('a ledger kept in credits of another size is dropped, not read as credits of this size', async () => {
  const path = join(await scratchDir(), 'ledger.json');
  // As a node wrote it while a credit was a fiftieth of the size it is now.
  await writeFile(path, JSON.stringify({ 'peer-a': { served: 4_684_000, used: 2 } }));
  const ledger = await Ledger.open(path);
  assert.deepEqual(ledger.accounts(), []);
  // The file says so at once, so the next start does not drop it again.
  assert.deepEqual(JSON.parse(await readFile(path, 'utf8')), { unit: LEDGER_UNIT, accounts: {} });
  // Anything else that is not a ledger is damage, and stops the node.
  await writeFile(path, JSON.stringify({ unit: 'credit', accounts: {} }));
  await assert.rejects(Ledger.open(path));
});

test('reservations keep a peer within its line however its requests interleave, and are never persisted', async () => {
  const path = join(await scratchDir(), 'ledger.json');
  const ledger = await Ledger.open(path);
  const limit = -100;
  // How far the peer may still go, by the booked figures alone.
  const line = () => balanceOf(ledger, 'peer') - limit;
  // A fixed seed keeps a failure reproducible.
  let seed = 7;
  const random = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;
  const inFlight = [];
  const held = () => inFlight.reduce((sum, { credits }) => sum + credits, 0);
  let saved;

  for (let step = 0; step < 400; step++) {
    if (random() < 0.6) {
      const credits = 1 + Math.floor(random() * 40);
      const fits = held() + credits <= line();
      const release = ledger.reserve('peer', credits, line());
      assert.equal(Boolean(release), fits);
      if (release) inFlight.push({ credits, release });
    } else if (inFlight.length) {
      const [{ credits, release }] = inFlight.splice(Math.floor(random() * inFlight.length), 1);
      release();
      // A request costs anything up to what was held for it, and the peer sometimes pays some back.
      saved = ledger.record('peer', { served: Math.floor(random() * (credits + 1)), used: Math.floor(random() * 8) });
    }
    assert.ok(held() <= line(), `step ${step}: ${held()} held against a line of ${line()}`);
  }
  assert.ok(inFlight.length > 0 && ledger.account('peer').served > 0, 'the run reserved and booked something');

  // What one peer has in flight is not held against another.
  assert.ok(ledger.reserve('other', -limit, -limit));
  for (const { release } of inFlight.splice(0)) release();
  const room = line();
  assert.equal(ledger.reserve('peer', room + 1, room), null);
  assert.ok(ledger.reserve('peer', room, room));

  await saved;
  const reopened = await Ledger.open(path);
  assert.deepEqual(reopened.account('peer'), ledger.account('peer'));
  assert.ok(reopened.reserve('peer', room, room), 'a restart holds nothing');
});

test('stored settings that are no longer valid stop the node instead of being used', async () => {
  const path = join(await scratchDir(), 'settings.json');
  await writeFile(path, JSON.stringify({ newcomer_credit: -10 }));
  await assert.rejects(SettingsStore.open(path), InvalidSettingsError);
  // A setting this version does not have does not excuse a bad value for one it has.
  await writeFile(path, JSON.stringify({ trackers: [], max_tokens: 0 }));
  await assert.rejects(SettingsStore.open(path), InvalidSettingsError);
});

test('amounts stored in a credit of another size are not read as credits of this size', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const defaults = (await SettingsStore.open(join(await scratchDir(), 'settings.json'))).all();
  // What nodes wrote while a cap counted credits per token, and while a credit was worth a
  // fiftieth of what it is now and payments named a price for 1,000 credits. Read as
  // credits of this size, each would be off by a factor nobody chose.
  const stored = {
    max_price_credits: 256, refuse_threshold: -2048, unconfirmed_credit_cap: 2048, newcomer_budget: 16_384, max_price_per_million: 256_000_000,
    model_prices: { 'a-model': { input: 1_171_000, output: 4_684_000 } }, payment_price: 1000, payment_max_price: 2000,
  };
  await writeFile(path, JSON.stringify(stored));
  assert.deepEqual((await SettingsStore.open(path)).all(), defaults);
});

test('a settings file from another version opens: settings that do not exist here are dropped, the rest are kept', async () => {
  const path = join(await scratchDir(), 'settings.json');
  await writeFile(path, JSON.stringify({ nickname: 'ada', trackers: ['wss://tracker.example'], max_tokens: 64 }));
  const settings = await SettingsStore.open(path);
  assert.deepEqual(settings.all(), { ...(await SettingsStore.open(join(await scratchDir(), 'settings.json'))).all(), nickname: 'ada', max_tokens: 64 });

  // The next save leaves them out of the file, and the owner still cannot add a setting that does not exist.
  await settings.update({ nickname: 'bob' });
  assert.deepEqual(JSON.parse(await readFile(path, 'utf8')), settings.all());
  await assert.rejects(settings.update({ trackers: [] }), e => e instanceof InvalidSettingsError && e.errors.trackers === 'Unknown setting');
});

test('price settings are multiples of a model\'s base price, and the ceiling never sits below the floor', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const settings = await SettingsStore.open(path);
  const prices = store => ['price_floor', 'price_ceiling', 'max_price'].map(key => store.get(key));
  assert.deepEqual(prices(settings), [1, 4, 4]);

  const refusedFor = key => e => e instanceof InvalidSettingsError && Object.keys(e.errors).join() === key;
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
  await assert.rejects(SettingsStore.open(path), InvalidSettingsError);
});

test('an engine\'s key belongs to that engine: a change names only the keys it sets or clears, and a removed engine takes its key along', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const settings = await SettingsStore.open(path);
  const [a, b] = ['https://a.example/v1', 'http://127.0.0.1:9/v1'];
  assert.deepEqual(settings.get('engine_keys'), {});
  const refused = patch => assert.rejects(settings.update(patch), e => e instanceof InvalidSettingsError && Object.keys(e.errors).join() === 'engine_keys', JSON.stringify(patch));

  await settings.update({ engines: [a, b], engine_keys: { [a]: 'key-a' } });
  // The page never sees the keys it holds, so a change that sets one leaves the others as they were.
  await settings.update({ engine_keys: { [b]: 'key-b' } });
  assert.deepEqual(settings.get('engine_keys'), { [a]: 'key-a', [b]: 'key-b' });
  await settings.update({ engine_keys: { [b]: '' } });
  assert.deepEqual(settings.get('engine_keys'), { [a]: 'key-a' });

  // A key for an engine the node does not use, or one no HTTP header could carry, is refused.
  for (const bad of [{ 'https://c.example/v1': 'key-c' }, { [a]: 'two words' }, { [a]: 'line\nbreak' }, { [a]: 7 }, { 'not a url': 'k' }, [], null, { [a]: 'x'.repeat(4097) }]) {
    await refused({ engine_keys: bad });
  }
  assert.deepEqual((await SettingsStore.open(path)).get('engine_keys'), { [a]: 'key-a' });

  // Taking the engine off the list forgets its key, so adding the address back later sends nothing.
  await settings.update({ engines: [b] });
  assert.deepEqual((await SettingsStore.open(path)).get('engine_keys'), {});
  // Keys are stored readable by their owner only. Windows has no owner-only mode bits to check.
  await settings.update({ engine_keys: { [b]: 'key-b' } });
  if (process.platform !== 'win32') assert.equal((await stat(path)).mode & 0o777, 0o600);
});

test('an engine\'s folders belong to that engine: a mapping names only engines in use, and a removed engine takes its folders along', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const settings = await SettingsStore.open(path);
  const [a, b] = ['http://127.0.0.1:8000/v1', 'http://127.0.0.1:9/v1'];
  assert.deepEqual(settings.get('engine_paths'), {});
  // A folder on this machine, written as this platform writes one.
  const here = (path: string) => (process.platform === 'win32' ? `C:${path.replaceAll('/', '\\')}` : path);
  const folders = { [a]: { '/models': here('/data/models/rad') } };
  await settings.update({ engines: [a, b], engine_paths: folders });
  assert.deepEqual((await SettingsStore.open(path)).get('engine_paths'), folders);
  for (const bad of [{ 'http://127.0.0.1:7/v1': { '/models': here('/data') } }, { [a]: { '/models': 'relative' } }, { [a]: { '/models/../etc': here('/data') } }, []]) {
    await assert.rejects(settings.update({ engine_paths: bad }), e => e instanceof InvalidSettingsError && Object.keys(e.errors).join() === 'engine_paths', JSON.stringify(bad));
  }
  assert.deepEqual(settings.get('engine_paths'), folders);
  await settings.update({ engines: [b] });
  assert.deepEqual((await SettingsStore.open(path)).get('engine_paths'), {});
});

test('an owner\'s price for a model is whole numbers of credits per million tokens read and written, either or both, by the model\'s name', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const settings = await SettingsStore.open(path);
  assert.deepEqual(settings.get('model_base_prices'), {});
  const prices = { 'big-remote-model': { input: 17_500_000, output: 70_000_000 }, 'qwen2.5:0.5b': { output: 1 }, 'reads-a-lot': { input: 300 } };
  await settings.update({ model_base_prices: prices });
  assert.deepEqual((await SettingsStore.open(path)).get('model_base_prices'), prices);
  const price = { input: 1, output: 4 };
  const tooMany = Object.fromEntries(Array.from({ length: MAX_SHARED_MODELS + 1 }, (_, i) => [`m${i}`, price]));
  const badPrices = [70, {}, [], null, '2', { input: 0, output: 4 }, { input: 1.5 }, { output: '2' }, { output: null }, { output: Number.MAX_SAFE_INTEGER + 1 }, { ...price, cached: 1 }];
  for (const bad of [...badPrices.map(m => ({ m })), [], null, tooMany, { ['x'.repeat(257)]: price }]) {
    await assert.rejects(settings.update({ model_base_prices: bad }), e => e instanceof InvalidSettingsError && Object.keys(e.errors).join() === 'model_base_prices');
  }
  await settings.update({ model_base_prices: {} });
  assert.deepEqual((await SettingsStore.open(path)).get('model_base_prices'), {});
});

test('an owner\'s statement of a model\'s size is a whole number of bytes, by the model\'s name', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const settings = await SettingsStore.open(path);
  assert.deepEqual(settings.get('model_sizes'), {});
  await settings.update({ model_sizes: { 'remote-model': 66e9 } });
  assert.deepEqual((await SettingsStore.open(path)).get('model_sizes'), { 'remote-model': 66e9 });
  const tooMany = Object.fromEntries(Array.from({ length: MAX_SHARED_MODELS + 1 }, (_, i) => [`m${i}`, 1e9]));
  for (const bad of [{ m: 0 }, { m: 1.5 }, { m: '66e9' }, { m: null }, { m: Number.MAX_SAFE_INTEGER + 1 }, [], null, tooMany, { ['x'.repeat(257)]: 1e9 }]) {
    await assert.rejects(settings.update({ model_sizes: bad }), e => e instanceof InvalidSettingsError && Object.keys(e.errors).join() === 'model_sizes');
  }
});

test('an owner\'s statement of where a model\'s weights came from is a Hugging Face repository id, by the model\'s name, and every one taken crosses the wire as written', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const settings = await SettingsStore.open(path);
  assert.deepEqual(settings.get('model_sources'), {});
  await settings.update({ model_sources: { flashnext: 'Qwen/Qwen3-0.6B' } });
  assert.deepEqual((await SettingsStore.open(path)).get('model_sources'), { flashnext: 'Qwen/Qwen3-0.6B' });
  const tooMany = Object.fromEntries(Array.from({ length: MAX_SHARED_MODELS + 1 }, (_, i) => [`m${i}`, 'org/model']));
  const badRepos = ['', 'https://huggingface.co/Qwen/Qwen3-0.6B', 'a/b/c', '../etc', 'org/..', '-org/model', 'org/model-', 'org model', `org/${'x'.repeat(MAX_NAME_LENGTH)}`, 7, null];
  for (const bad of [...badRepos.map(repo => ({ m: repo })), [], null, tooMany]) {
    await assert.rejects(settings.update({ model_sources: bad }), e => e instanceof InvalidSettingsError && Object.keys(e.errors).join() === 'model_sources', JSON.stringify(bad)?.slice(0, 80));
  }
  // Whatever an owner may state, a peer reads back unchanged.
  const random = generator(11);
  const characters = 'aZ09_.-/';
  const pick = () => characters[Math.floor(random() * characters.length)];
  let taken = 0;
  for (let run = 0; run < 2000; run++) {
    const repo = Array.from({ length: 1 + Math.floor(random() * 12) }, pick).join('');
    try {
      await settings.update({ model_sources: { m: repo } });
    } catch (e) {
      if (!(e instanceof InvalidSettingsError)) throw e;
      continue;
    }
    taken++;
    const entry = { model_id: 'm', name: 'm', price: { input: 1, output: 4 }, converted_from: repo };
    assert.equal(parseMessage(JSON.stringify({ type: 'catalog', models: [entry] })).models[0].converted_from, repo, repo);
  }
  // Most random strings are refused; enough must be taken that the round trip was really tried.
  const ENOUGH_TAKEN = 100;
  assert.ok(taken > ENOUGH_TAKEN, `only ${taken} of the random repositories were taken`);
});

test('an owner\'s statement of how a model is quantized is one of a fixed list of labels, by the model\'s name', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const settings = await SettingsStore.open(path);
  assert.deepEqual(settings.get('model_quantizations'), {});
  const every = Object.fromEntries(STATED_QUANTIZATIONS.map((label, i) => [`m${i}`, label]));
  await settings.update({ model_quantizations: every });
  assert.deepEqual((await SettingsStore.open(path)).get('model_quantizations'), every);
  const tooMany = Object.fromEntries(Array.from({ length: MAX_SHARED_MODELS + 1 }, (_, i) => [`m${i}`, 'Q4_K_M']));
  for (const bad of [...['', 'q4_k_m', '4-bit', 'Q4_K_M ', 'constructor', 4, null, ['Q4_K_M']].map(label => ({ m: label })), [], null, tooMany]) {
    await assert.rejects(settings.update({ model_quantizations: bad }), e => e instanceof InvalidSettingsError && Object.keys(e.errors).join() === 'model_quantizations', JSON.stringify(bad)?.slice(0, 80));
  }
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

test('every model is private until its owner shares it, and the choice is stored', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const settings = await SettingsStore.open(path);
  assert.deepEqual(settings.get('shared_models'), []);
  await settings.update({ shared_models: ['qwen2.5:0.5b'] });
  assert.deepEqual((await SettingsStore.open(path)).get('shared_models'), ['qwen2.5:0.5b']);
  for (const bad of [[null], 'qwen2.5:0.5b', Array(MAX_SHARED_MODELS + 1).fill('m')]) await assert.rejects(settings.update({ shared_models: bad }), InvalidSettingsError);
  // The list a node kept before sharing was chosen per model is no setting any more.
  await assert.rejects(settings.update({ private_models: [] }), InvalidSettingsError);
});

test('a settings file from when every model was shared keeps that meaning once, and is then written in the new form', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const stored = async () => JSON.parse(await readFile(path, 'utf8'));
  await writeFile(path, JSON.stringify({ nickname: 'ada', private_models: ['kept'] }));

  const settings = await SettingsStore.open(path);
  // Nothing is shared before the engines have said what there is to share.
  assert.deepEqual(settings.get('shared_models'), []);
  // A change saved before then does not lose the old list: a node that stopped here would still carry it over.
  await settings.update({ max_tokens: 64 });
  assert.deepEqual([(await stored()).private_models, (await stored()).shared_models], [['kept'], []]);

  await settings.carryOverSharing(['kept', 'shared-before', 'also-shared']);
  assert.deepEqual(settings.get('shared_models'), ['shared-before', 'also-shared']);
  const rewritten = await stored();
  assert.deepEqual([rewritten.shared_models, rewritten.nickname, rewritten.max_tokens], [['shared-before', 'also-shared'], 'ada', 64]);
  assert.ok(!Object.hasOwn(rewritten, 'private_models'));

  // Once only: a model that appears afterwards starts private like any other, in this run and the next.
  await settings.carryOverSharing(['kept', 'shared-before', 'also-shared', 'new-model']);
  const reopened = await SettingsStore.open(path);
  await reopened.carryOverSharing(['new-model']);
  for (const store of [settings, reopened]) assert.deepEqual(store.get('shared_models'), ['shared-before', 'also-shared']);

  // An old list that is not a list of names stops the node, as any bad setting does.
  await writeFile(path, JSON.stringify({ private_models: 'everything' }));
  await assert.rejects(SettingsStore.open(path), InvalidSettingsError);
  // A new file has nothing to carry over.
  const fresh = await SettingsStore.open(join(await scratchDir(), 'settings.json'));
  await fresh.carryOverSharing(['a-model']);
  assert.deepEqual(fresh.get('shared_models'), []);
});

test('a model listed for the first time is shared when its owner asks for new models to be and its license allows it, and never again after that', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const settings = await SettingsStore.open(path);
  const listed = names => names.map(name => ({ name, allowed: !name.startsWith('unknown') }));
  // Off, which it is unless the owner turns it on: what is listed is noted and nothing is shared.
  assert.equal(settings.get('share_new_models'), false);
  assert.deepEqual(await settings.noteListed(listed(['before'])), []);
  await settings.update({ share_new_models: true });
  // What was listed while it was off is not new; of what is, the licenses that allow sharing decide.
  assert.deepEqual(await settings.noteListed(listed(['before', 'fresh', 'fresh', 'unknown-terms'])), ['fresh']);
  assert.deepEqual(settings.get('shared_models'), ['fresh']);
  // Offering a model publicly in spite of its license is the owner's decision alone, never made for them.
  assert.deepEqual(settings.get('public_override'), []);
  // A model its owner took back is not new the next time it is listed, in this run or after a restart.
  await settings.update({ shared_models: [] });
  const reopened = await SettingsStore.open(path);
  for (const store of [settings, reopened]) {
    assert.deepEqual(await store.noteListed(listed(['before', 'fresh', 'unknown-terms'])), []);
    assert.deepEqual(store.get('shared_models'), []);
  }
  // What was listed is no setting: it cannot be set, and is never shown with the settings.
  assert.ok(!Object.hasOwn(reopened.all(), 'listed_models'));
  await assert.rejects(settings.update({ listed_models: [] }), InvalidSettingsError);
  await writeFile(path, JSON.stringify({ listed_models: 'everything' }));
  await assert.rejects(SettingsStore.open(path), InvalidSettingsError);
});

test('an Anthropic tool use whose input nests too deep to write as arguments is refused as invalid', () => {
  const input = JSON.parse(`${'{"a":'.repeat(100_000)}1${'}'.repeat(100_000)}`);
  const body = { max_tokens: 1, messages: [{ role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_1', name: 'f', input }] }] };
  assert.throws(() => anthropic.messages(body), InvalidRequestError);
});

test('an Anthropic field given as a list nested too deep to write as text is refused as invalid', () => {
  const deep = JSON.parse(`${'['.repeat(100_000)}"auto"${']'.repeat(100_000)}`);
  const asking = fields => ({ max_tokens: 1, messages: [{ role: 'user', content: 'Hi' }], ...fields });
  const saying = block => asking({ messages: [{ role: 'user', content: [block] }] });
  const bodies = {
    tool_choice: asking({ tool_choice: { type: deep } }),
    tool: asking({ tools: [{ type: deep, name: 'f' }] }),
    block: saying({ type: deep }),
    media_type: saying({ type: 'image', source: { type: 'base64', media_type: deep, data: 'AAAA' } }),
    data: saying({ type: 'image', source: { type: 'base64', media_type: 'image/png', data: deep } }),
  };
  for (const [field, body] of Object.entries(bodies)) assert.throws(() => anthropic.messages(body), InvalidRequestError, field);
});

// The connection is dropped once the answer is out, so a client that took it as open would send
// its next request on it and have that request reset.
test('a body refused before it was read is answered with word that the connection closes', async t => {
  const node = await startNode(t, { engines: [], nostr_relays: [], dht_bootstrap: [], iroh_relays: [] });
  const socket = createConnection(Number(new URL(node.url).port), '127.0.0.1');
  await once(socket, 'connect');
  socket.write(`POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: ${MAX_BODY_BYTES + 1}\r\n\r\n`);
  // The node reads until the body passes its limit, and answers before the client has sent it all.
  socket.write('x'.repeat(MAX_BODY_BYTES + 1));
  let answer = '';
  socket.setEncoding('utf8');
  for await (const chunk of socket) {
    answer += chunk;
    if (answer.includes('\r\n\r\n')) break;
  }
  socket.destroy();
  const head = answer.split('\r\n\r\n')[0].toLowerCase().split('\r\n');
  assert.match(head[0], / 413 /);
  assert.ok(head.includes('connection: close'), head.join(' | '));
});

test('a body that is not a JSON object is refused as a bad request on every route that reads one', async t => {
  const node = await startNode(t, { engines: [], nostr_relays: [], dht_bootstrap: [], iroh_relays: [] });
  const routes = [
    ['PUT', '/api/settings'], ['POST', '/api/sharing/toggle'], ['POST', '/api/groups'], ['POST', '/api/groups/invite'], ['POST', '/api/groups/remove'], ['POST', '/api/groups/join'],
    ['POST', '/api/groups/leave'], ['PUT', '/api/groups/models'], ['POST', '/api/cluster/pair'],
    ['POST', '/api/starter/pull'], ['POST', '/v1/chat/completions'], ['POST', '/v1/messages'],
  ];
  for (const [method, path] of routes) {
    for (const body of [null, [], 7, 'text']) assert.equal((await request(node, method, path, body)).status, 400, `${method} ${path} ${JSON.stringify(body)}`);
  }
});

test('an unsigned hello alone never authenticates a wire session or impersonates another peer', async () => {
  const [victim, spoofed] = await Promise.all([newIdentity(), newIdentity()]);
  let readyFired = false;
  const session = new WireSession({
    identity: victim,
    write: () => {},
    onReady: () => { readyFired = true; },
    onMessage: () => {},
  });
  session.hello();
  // Replay a real peer's public key in an unsigned hello without ever signing over the local nonce.
  await session.receive(JSON.stringify({ type: 'hello', public_key: spoofed.publicKey, nonce: 'ZmFrZW5vbmNlMTIzNDU2Nzg5MDEyMzQ1Njc4OTAxMjM=' }));
  assert.equal(readyFired, false);
  assert.equal(session.remotePeerId, null);
});

test('a malformed HTTP request URL returns 400 without crashing the node', async t => {
  const node = await startNode(t, { engines: [], nostr_relays: [], dht_bootstrap: [], iroh_relays: [] });
  const socket = createConnection(Number(new URL(node.url).port), '127.0.0.1');
  await once(socket, 'connect');
  socket.write('GET //evil:99999/v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n');
  let answer = '';
  socket.setEncoding('utf8');
  for await (const chunk of socket) answer += chunk;
  assert.match(answer.split('\r\n')[0], / 400 /);
  // The node is still up and answering normal requests.
  assert.equal((await request(node, 'GET', '/v1/models')).status, 200);
});

// What needs no symbolic link runs everywhere, Windows included; the link out of the folder below needs one.
test('POST /api/models/delete removes models strictly inside models_dir and refuses any path that leads outside it', async t => {
  const node = await startNode(t, { engines: [], nostr_relays: [], dht_bootstrap: [], iroh_relays: [] });
  const modelsDir = (await request(node, 'GET', '/api/state')).body.models_dir;
  await mkdir(modelsDir, { recursive: true });

  // 1) Delete a single GGUF file inside models_dir
  const ggufPath = join(modelsDir, 'sample-delete-test.gguf');
  await writeFile(ggufPath, Buffer.from('GGUF_TEST_DELETE'));
  const delFile = await request(node, 'POST', '/api/models/delete', { path: ggufPath });
  assert.equal(delFile.status, 200);
  assert.equal(delFile.body.deleted, 'sample-delete-test.gguf');
  await assert.rejects(() => stat(ggufPath), { code: 'ENOENT' });

  // 2) Delete a snapshot folder inside models_dir
  const snapDir = join(modelsDir, 'sample-snapshot');
  await mkdir(snapDir, { recursive: true });
  await writeFile(join(snapDir, 'config.json'), '{}');
  const delDir = await request(node, 'POST', '/api/models/delete', { path: join(snapDir, 'config.json') });
  assert.equal(delDir.status, 200);
  assert.equal(delDir.body.deleted, 'sample-snapshot');
  await assert.rejects(() => stat(snapDir), { code: 'ENOENT' });

  // 3) Refuse a file outside models_dir, named directly or through `..` from inside it, and the
  // models folder itself; nothing outside is touched.
  const outsideDir = await mkdtemp(join(tmpdir(), 'uswarm-outside-'));
  const outsideFile = join(outsideDir, 'keep-me.txt');
  await writeFile(outsideFile, 'precious');
  const throughParent = join(modelsDir, '..', relative(dirname(modelsDir), outsideFile));
  for (const path of [outsideFile, throughParent, `${modelsDir}${sep}..${sep}..${sep}${basename(outsideDir)}${sep}keep-me.txt`]) {
    const refused = await request(node, 'POST', '/api/models/delete', { path });
    assert.equal(refused.status, 403, `${path}: ${JSON.stringify(refused.body)}`);
  }
  assert.notEqual((await request(node, 'POST', '/api/models/delete', { path: modelsDir })).status, 200, 'the models folder itself is not deleted');
  assert.equal(await readFile(outsideFile, 'utf8'), 'precious');
  await stat(modelsDir);
});

test('POST /api/models/delete refuses a symbolic link inside models_dir that leads outside it', { skip: await absent('symlinks') }, async t => {
  const node = await startNode(t, { engines: [], nostr_relays: [], dht_bootstrap: [], iroh_relays: [] });
  const modelsDir = (await request(node, 'GET', '/api/state')).body.models_dir;
  await mkdir(modelsDir, { recursive: true });
  const outsideDir = await mkdtemp(join(tmpdir(), 'uswarm-outside-'));
  const outsideFile = join(outsideDir, 'keep-me.txt');
  await writeFile(outsideFile, 'precious');
  const escapeLink = join(modelsDir, 'escape-link.gguf');
  await symlink(outsideFile, escapeLink);
  const linkRefused = await request(node, 'POST', '/api/models/delete', { path: escapeLink });
  assert.equal(linkRefused.status, 403);
  assert.equal(await readFile(outsideFile, 'utf8'), 'precious');
});
