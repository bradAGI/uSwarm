// Looking a model's license up on Hugging Face. What the hub says is parsed from its own
// answers, saved under tests/fixtures/hf-model-info, and the asking is done over real
// HTTP against a server on this machine that gives those answers (tests/js/hub-replay.js).
//
// One test asks huggingface.co itself, once, and runs only when asked:
//   SIDECAR_LIVE_HUB=1 node --test tests/js/hf-hub.test.js
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { startSidecar } from '../../server/app.js';
import { HUB_URL, HubCards, MAX_CONCURRENT, RETRY_BASE_MS, RETRY_MAX_MS, cardFromModelInfo } from '../../server/hf-hub.js';
import { findSnapshot, hubCacheDir } from '../../server/hf-snapshot.js';
import { termsOf } from '../../server/license-terms.js';
import { LICENSE_SOURCES } from '../../server/licenses.js';
import { ModelFacts } from '../../server/model-facts.js';
import { InvalidSettings, SettingsStore } from '../../server/settings.js';
import { ENGINES, MLX_MODEL, ON_APPLE_SILICON, freePort, scratchDir, settled, stateWhen } from './helpers.js';
import { HUB_ANSWERS, startHubReplay, targetOf } from './hub-replay.js';

const TIMEOUT_MS = 300_000;
const SHORT_TIMEOUT_MS = 300;
const SECOND_MS = 1000;
const ALONE = { nostr_relays: [], dht_bootstrap: [], iroh_relays: [] };
const QWEN_LICENSE = 'https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE';
// What each saved answer declares, and the terms that follow: the name of a license this node has read, or 'unknown'.
const DECLARED = {
  permissive: { card: { license: 'apache-2.0', license_name: null, license_link: null, base_model: null }, terms: 'Apache-2.0' },
  'conversion-with-license': {
    card: { license: 'apache-2.0', license_name: null, license_link: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE', base_model: 'Qwen/Qwen2.5-0.5B' },
    terms: 'Apache-2.0',
  },
  'conversion-without-license': { card: { license: null, license_name: null, license_link: null, base_model: 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B' }, terms: 'unknown' },
  'named-license': { card: { license: 'other', license_name: 'qwen-research', license_link: QWEN_LICENSE, base_model: 'Qwen/Qwen2.5-3B' }, terms: 'Qwen Research License' },
  // The same repository some commits earlier, when it named its license otherwise.
  'named-license-earlier-revision': { card: { license: 'other', license_name: 'tongyi-qianwen-research', license_link: QWEN_LICENSE, base_model: 'Qwen/Qwen2.5-3B' }, terms: 'unknown' },
  'named-license-relative-link': { card: { license: 'other', license_name: 'deepseek', license_link: 'LICENSE', base_model: null }, terms: 'unknown' },
  other: { card: { license: 'other', license_name: null, license_link: null, base_model: null }, terms: 'unknown' },
  gated: { card: { license: 'gemma', license_name: null, license_link: null, base_model: 'google/gemma-2-2b' }, terms: 'Gemma Terms of Use' },
  'renamed-target': { card: { license: 'apache-2.0', license_name: null, license_link: null, base_model: null }, terms: 'Apache-2.0' },
};
const NOT_A_MODEL = ['renamed', 'missing-repo', 'missing-revision'];
const KNOWN_LICENSES = 5;
// What Node's own HTTP client puts on a request; none of it tells one machine from another.
const GENERIC_HEADERS = ['accept', 'accept-encoding', 'accept-language', 'connection', 'host', 'sec-fetch-mode', 'user-agent'];
const HUB_TOKEN_VARIABLES = ['HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'];

const readJson = async path => JSON.parse(await readFile(path, 'utf8'));
const elapsed = record => Date.parse(record.retry_at) - Date.parse(record.checked_at);

function openCards(t, hub, options) {
  const cards = new HubCards({ baseUrl: hub.url, enabled: () => true, ...options });
  t.after(() => cards.close());
  return cards;
}

// Asks for the card of a saved answer's repository and resolves to what was recorded of it.
async function lookedUp(cards, name) {
  const { repo, revision } = targetOf(HUB_ANSWERS[name]);
  const recorded = once(cards, 'recorded');
  assert.equal(cards.cardOf(repo, revision), null);
  await recorded;
  return cards.records()[`${repo.toLowerCase()}@${revision}`];
}

// A repository in a Hugging Face cache as MLX leaves it: the revision, and no model card.
async function cachedWithoutCard(cacheDir, { repo, revision }) {
  const dir = join(cacheDir, `models--${repo.replaceAll('/', '--')}`);
  await mkdir(join(dir, 'refs'), { recursive: true });
  await mkdir(join(dir, 'snapshots', revision), { recursive: true });
  await writeFile(join(dir, 'refs', 'main'), revision);
  return join(dir, 'snapshots', revision);
}

async function openFacts(t, hub, { path, hubCache, enabled = () => true } = {}) {
  const facts = await ModelFacts.open(path ?? join(await scratchDir(), 'model-facts.json'), { hubCache, lookup: { baseUrl: hub.url, enabled } });
  t.after(() => facts.close());
  return facts;
}

test('the hub\'s answers about real repositories are read for what their cards declare', () => {
  assert.deepEqual(Object.keys(HUB_ANSWERS).sort(), [...Object.keys(DECLARED), ...NOT_A_MODEL].sort());
  for (const [name, { card }] of Object.entries(DECLARED)) assert.deepEqual(cardFromModelInfo(HUB_ANSWERS[name].body), card, name);
  for (const name of NOT_A_MODEL) assert.equal(cardFromModelInfo(HUB_ANSWERS[name].body), null, name);
});

test('an answer is taken only in the shapes a card has, and within bounds', () => {
  const read = cardData => cardFromModelInfo(JSON.stringify({ id: 'someone/model', cardData }));
  const nothing = { license: null, license_name: null, license_link: null, base_model: null };

  assert.deepEqual(read({ license: { id: 'mit' }, license_name: 7, license_link: ['a', 5], base_model: true }), nothing);
  assert.deepEqual(read({ license: 'x'.repeat(10_000), base_model: Array(1000).fill('someone/base') }), nothing);
  assert.deepEqual(read({ license: ['mit', 'apache-2.0'], base_model: ['a/b', 'c/d'] }), { ...nothing, license: ['mit', 'apache-2.0'], base_model: ['a/b', 'c/d'] });
  // A repository with no card at all declares nothing, which is an answer.
  assert.deepEqual(cardFromModelInfo(JSON.stringify({ id: 'someone/model' })), nothing);
  for (const text of ['', 'null', '[]', '"mit"', '{"cardData":{"license":"mit"}}', '<html>']) assert.equal(cardFromModelInfo(text), null, text);
});

test('a model with no card on this device gets the license its repository declares at that revision, with where it was read', async t => {
  const hub = await startHubReplay(t);
  let known = 0;
  for (const [name, { card, terms }] of Object.entries(DECLARED)) {
    const answer = HUB_ANSWERS[name];
    const { repo, revision } = targetOf(answer);
    const hubCache = await scratchDir();
    await cachedWithoutCard(hubCache, { repo, revision });
    const facts = await openFacts(t, hub, { hubCache });

    const learned = once(facts, 'changed');
    const before = await facts.ofCachedRepo(repo);
    assert.deepEqual([before.license, before.license_source, before.license_lookup, before.base_models], [null, null, null, null], name);
    await learned;
    const read = await facts.ofCachedRepo(repo);

    const path = answer.url.slice(HUB_URL.length);
    const bases = card.base_model && [card.base_model];
    if (card.license === null) {
      // Nothing is taken from the model it was made from: that would be a guess about someone else's rights.
      assert.deepEqual([read.license, read.license_source, read.license_lookup, read.base_models], [null, null, null, bases], name);
    } else {
      const link = URL.canParse(card.license_link ?? '') ? card.license_link : null;
      assert.deepEqual(read.license, { id: card.license, name: card.license_name, link }, name);
      assert.deepEqual([read.license_source, read.license_lookup.url, read.base_models], ['hugging-face', hub.url + path, bases], name);
      assert.ok(Date.now() - Date.parse(read.license_lookup.checked_at) < TIMEOUT_MS, name);
    }
    assert.equal(termsOf(read.license).license, terms, name);
    if (terms !== 'unknown') known++;
  }
  assert.equal(known, KNOWN_LICENSES);
});

test('a card on this device is read in place, and nothing is asked about it', async t => {
  const hub = await startHubReplay(t);
  const target = targetOf(HUB_ANSWERS['named-license']);
  const hubCache = await scratchDir();
  const snapshot = await cachedWithoutCard(hubCache, target);
  await writeFile(join(snapshot, 'README.md'), '---\nlicense: mit\nbase_model:\n- someone/base\n- not a repository\n---\n');
  const facts = await openFacts(t, hub, { hubCache });

  const read = await facts.ofCachedRepo(target.repo);
  assert.deepEqual([read.license, read.license_source, read.license_lookup, read.base_models], [{ id: 'mit', name: null, link: null }, 'local-card', null, ['someone/base']]);
  assert.deepEqual(await hub.seen(), []);
});

test('what was looked up is kept in the facts cache and never asked for again', async t => {
  const hub = await startHubReplay(t);
  const answer = HUB_ANSWERS['conversion-with-license'];
  const target = targetOf(answer);
  const hubCache = await scratchDir();
  await cachedWithoutCard(hubCache, target);
  const path = join(await scratchDir(), 'model-facts.json');
  const facts = await openFacts(t, hub, { path, hubCache });
  const learned = once(facts, 'changed');
  await facts.ofCachedRepo(target.repo);
  await learned;
  const first = await facts.ofCachedRepo(target.repo);
  await facts.close();

  const [stored] = Object.values((await readJson(path)).lookups);
  assert.deepEqual([stored.card, stored.revision, stored.url], [DECLARED['conversion-with-license'].card, target.revision, hub.url + answer.url.slice(HUB_URL.length)]);
  assert.equal(stored.checked_at, first.license_lookup.checked_at);

  const again = await openFacts(t, hub, { path, hubCache });
  assert.deepEqual(await again.ofCachedRepo(target.repo), first);
  assert.equal((await hub.seen()).length, 1);
});

test('a lookup sends the repository and its revision, and nothing that tells who asks', async t => {
  const before = HUB_TOKEN_VARIABLES.map(name => process.env[name]);
  for (const name of HUB_TOKEN_VARIABLES) process.env[name] = 'hf_a-token-the-owner-keeps';
  t.after(() => HUB_TOKEN_VARIABLES.forEach((name, i) => (before[i] === undefined ? delete process.env[name] : (process.env[name] = before[i]))));
  const hub = await startHubReplay(t);
  const cards = openCards(t, hub);
  const { repo, revision } = targetOf(HUB_ANSWERS.permissive);

  const record = await lookedUp(cards, 'permissive');
  assert.deepEqual(cards.cardOf(repo, revision), record);
  // The hub takes a name in any case, and so does what is remembered of it.
  assert.deepEqual(cards.cardOf(repo.toUpperCase(), revision), record);

  const [{ path, headers }, ...others] = await hub.seen();
  assert.deepEqual(others, []);
  assert.equal(path, `/api/models/${repo}/revision/${revision}?expand[]=cardData`);
  assert.equal(headers['user-agent'], 'sidecar');
  assert.deepEqual(Object.keys(headers).filter(name => !GENERIC_HEADERS.includes(name)), []);
  assert.ok(!JSON.stringify(headers).includes(process.env.HF_TOKEN));
});

test('with lookups turned off nothing is asked, and turning them on asks', async t => {
  const hub = await startHubReplay(t);
  let enabled = false;
  const cards = openCards(t, hub, { enabled: () => enabled });
  const { repo, revision } = targetOf(HUB_ANSWERS.permissive);

  assert.equal(cards.cardOf(repo, revision), null);
  assert.deepEqual(await hub.seen(), []);
  enabled = true;
  assert.equal((await lookedUp(cards, 'permissive')).card.license, 'apache-2.0');
});

test('lookups are on until the owner turns them off, and the choice is kept', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const store = await SettingsStore.open(path);
  assert.equal(store.get('license_lookup'), true);

  await store.update({ license_lookup: false });
  await assert.rejects(store.update({ license_lookup: 'yes' }), InvalidSettings);
  assert.equal((await SettingsStore.open(path)).get('license_lookup'), false);
});

test('a lookup that fails is recorded with its reason and not repeated until its time has come', async t => {
  const elsewhere = await startHubReplay(t);
  const failures = [
    ['missing-repo', [], /sign-in/],
    ['missing-revision', [], /revision/],
    ['permissive', [{ status: 500, body: 'Internal Error' }], /answered 500/],
    ['permissive', [{ status: 200, body: '<html>a page</html>' }], /not what a model's information looks like/],
    ['permissive', [{ status: 200, body: JSON.stringify({ id: 'a/b', cardData: { tags: Array(100_000).fill('padding') } }) }], /too long/],
    ['permissive', ['hang'], /in time/],
    ['permissive', [{ status: 307, headers: { Location: `${elsewhere.url}/api/models/a/b` } }], /another site/],
    ['permissive', Array(8).fill({ status: 307, headers: { Location: '/api/models/again' } }), /redirect/],
  ];
  for (const [name, script, reason] of failures) {
    const hub = await startHubReplay(t);
    hub.script.push(...script);
    const cards = openCards(t, hub, { timeoutMs: SHORT_TIMEOUT_MS });
    const { repo, revision } = targetOf(HUB_ANSWERS[name]);

    const record = await lookedUp(cards, name);
    assert.match(record.failure, reason);
    assert.deepEqual([record.card, record.attempts, record.revision, elapsed(record)], [undefined, 1, revision, RETRY_BASE_MS], String(reason));
    const asked = (await hub.seen()).length;
    assert.equal(cards.cardOf(repo, revision), null);
    assert.equal((await hub.seen()).length, asked, String(reason));
  }
  assert.deepEqual(await elsewhere.seen(), []);

  const nobody = openCards(t, { url: `http://127.0.0.1:${await freePort()}` });
  assert.match((await lookedUp(nobody, 'permissive')).failure, /reached/);
});

test('a failed lookup is tried again once its time has passed, each time after twice as long', async t => {
  const hub = await startHubReplay(t);
  const { repo, revision } = targetOf(HUB_ANSWERS['missing-repo']);
  const key = `${repo}@${revision}`;
  const failedAt = (attempts, retryAt) => ({ [key]: { failure: 'earlier', url: null, revision, checked_at: new Date(0).toISOString(), attempts, retry_at: new Date(retryAt).toISOString() } });

  const waiting = openCards(t, hub, { records: failedAt(1, Date.now() + RETRY_BASE_MS) });
  assert.equal(waiting.cardOf(repo, revision), null);
  assert.deepEqual(await hub.seen(), []);

  const due = openCards(t, hub, { records: failedAt(1, Date.now() - SECOND_MS) });
  const second = await lookedUp(due, 'missing-repo');
  assert.deepEqual([second.attempts, elapsed(second)], [2, 2 * RETRY_BASE_MS]);

  const worn = openCards(t, hub, { records: failedAt(40, Date.now() - SECOND_MS) });
  assert.equal(elapsed(await lookedUp(worn, 'missing-repo')), RETRY_MAX_MS);
  assert.equal((await hub.seen()).length, 2);
});

test('a rate limit stops every lookup for as long as the hub says, and then they go on', { timeout: TIMEOUT_MS }, async t => {
  const limits = [
    { status: 429, headers: { 'Retry-After': '1' }, body: 'Too Many Requests' },
    { status: 429, headers: { RateLimit: '"api";r=0;t=1', 'RateLimit-Policy': '"fixed window";"api";q=500;w=300' }, body: 'Too Many Requests' },
    // An answer that uses up the last request of the window says when the next window opens.
    { status: 200, headers: { RateLimit: '"api";r=0;t=1' }, body: HUB_ANSWERS.permissive.body },
  ];
  for (const limit of limits) {
    const hub = await startHubReplay(t);
    hub.script.push(limit);
    const cards = openCards(t, hub);
    const first = await lookedUp(cards, 'permissive');
    if (limit.status === 429) assert.match(first.failure, /rate limit/);

    // Another model asked about meanwhile waits as well, and the one refused is asked again by itself.
    const other = targetOf(HUB_ANSWERS.gated);
    cards.cardOf(other.repo, other.revision);
    while (!Object.values(cards.records()).every(record => record.card) || Object.keys(cards.records()).length < 2) await once(cards, 'recorded');

    const [limited, ...later] = await hub.seen();
    assert.equal(later.length, limit.status === 429 ? 2 : 1);
    for (const request of later) assert.ok(request.at - limited.at >= SECOND_MS, `${request.at - limited.at} ms`);
  }
});

test('a repository that was renamed is read where the hub says it now is', async t => {
  const hub = await startHubReplay(t);
  const record = await lookedUp(openCards(t, hub), 'renamed');

  assert.deepEqual(record.card, DECLARED['renamed-target'].card);
  assert.equal(record.url, hub.url + HUB_ANSWERS['renamed-target'].url.slice(HUB_URL.length));
  assert.equal((await hub.seen()).length, 2);
});

test('only a few lookups are under way at once', async t => {
  const hub = await startHubReplay(t);
  const wanted = MAX_CONCURRENT + 3;
  hub.script.push(...Array(wanted).fill('hang'));
  const cards = openCards(t, hub, { timeoutMs: SHORT_TIMEOUT_MS });
  const firstFailure = once(cards, 'recorded');

  for (let i = 0; i < wanted; i++) cards.cardOf(`someone/model-${i}`, 'a'.repeat(40));
  await firstFailure;
  assert.equal(hub.requests.length, MAX_CONCURRENT);
});

test('a node shows the license it looked up for an MLX model, asks nothing while lookups are off, and asks once', { timeout: TIMEOUT_MS, skip: !ON_APPLE_SILICON && 'MLX runs only on Apple Silicon' }, async t => {
  const answer = HUB_ANSWERS.permissive;
  const { repo, revision } = targetOf(answer);
  assert.equal(repo, MLX_MODEL);
  const snapshot = await findSnapshot(hubCacheDir(), MLX_MODEL);
  if (snapshot?.commit !== revision) return t.skip(`the Hugging Face cache does not hold ${MLX_MODEL} at the revision the saved answer is about`);
  if (await readFile(join(snapshot.dir, 'README.md'), 'utf8').catch(e => (e.code === 'ENOENT' ? null : Promise.reject(e))) !== null) return t.skip('the cache holds the model\'s card, so nothing is looked up');
  const hub = await startHubReplay(t);
  const engine = await ENGINES.mlx(t);
  const dataDir = await scratchDir();
  const ofModel = state => state.engines[0].models.find(model => model.name === MLX_MODEL);
  const asksAbout = requests => requests.filter(request => request.path.startsWith(`/api/models/${MLX_MODEL}/`)).length;
  const start = async settings => {
    const node = await startSidecar({ dataDir, port: 0, hubUrl: hub.url, settings });
    t.after(() => node.close());
    return node;
  };

  const node = await start({ ...ALONE, engines: [engine.url], license_lookup: false });
  const unknown = ofModel(await stateWhen(node, settled));
  assert.deepEqual([unknown.license.license, unknown.license.provenance, unknown.sellable], ['unknown', { source: null, url: null, checked_at: null }, false]);
  assert.deepEqual(await hub.seen(), []);

  await node.sidecar.updateSettings({ license_lookup: true });
  const found = ofModel(await stateWhen(node, state => ofModel(state).license.provenance.source !== null));
  assert.deepEqual([found.license.license, found.license.declared, found.shareable, found.sellable], ['Apache-2.0', { id: 'apache-2.0', name: null, link: null }, true, true]);
  assert.equal(found.license.provenance.source, 'hugging-face');
  assert.ok(LICENSE_SOURCES.includes(found.license.provenance.source));
  assert.equal(found.license.provenance.url, hub.url + answer.url.slice(HUB_URL.length));
  assert.ok(Date.now() - Date.parse(found.license.provenance.checked_at) < TIMEOUT_MS);
  assert.equal(asksAbout(await hub.seen()), 1);
  await node.close();

  const again = await start({});
  assert.deepEqual(ofModel(again.sidecar.state()).license, found.license);
  await again.sidecar.refreshEngines();
  assert.equal(asksAbout(await hub.seen()), 1);
});

test('huggingface.co itself answers a lookup as the saved answers say it does', { skip: !process.env.SIDECAR_LIVE_HUB && 'set SIDECAR_LIVE_HUB=1 to ask huggingface.co once' }, async t => {
  const cards = new HubCards({ enabled: () => true });
  t.after(() => cards.close());

  const record = await lookedUp(cards, 'permissive');
  assert.deepEqual([record.card, record.url], [DECLARED.permissive.card, HUB_ANSWERS.permissive.url]);
});
