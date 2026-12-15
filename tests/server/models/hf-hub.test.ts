// Looking a model's license up on Hugging Face. What the hub says is parsed from its own
// answers, saved under tests/fixtures/hf-model-info, and the asking is done over real
// HTTP against a server on this machine that gives those answers (tests/support/hub-replay.ts).
//
// One test asks huggingface.co itself, once, and runs only when asked:
//   SIDECAR_LIVE_HUB=1 node --test tests/server/models/hf-hub.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { copyFile, mkdir, readFile, readdir, symlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { startApp } from '../../../src/server/app.ts';
import { CURRENT_REVISION, HUB_URL, HubCards, MAX_CONCURRENT, RETRY_BASE_MS, RETRY_MAX_MS, cardFromModelInfo } from '../../../src/server/models/hf-hub.ts';
import { MAX_BASE_MODELS, baseModelsOf, findSnapshot, hubCacheDir } from '../../../src/server/models/hf-snapshot.ts';
import { LICENSE_TERMS, termsOf } from '../../../src/server/models/license-terms.ts';
import { licenseOf } from '../../../src/server/models/licenses.ts';
import { ModelFacts } from '../../../src/server/models/model-facts.ts';
import { InvalidSettingsError, SettingsStore } from '../../../src/server/config/settings-store.ts';
import { ENGINES, MLX_MODEL, MODEL, ON_APPLE_SILICON, freePort, scratchDir, settled, startChatlessEngine, startKeyedEngine, stateWhen } from '../../support/helpers.ts';
import { HUB_ANSWERS, startHubReplay, targetOf } from '../../support/hub-replay.ts';

const TIMEOUT_MS = 300_000;
const SHORT_TIMEOUT_MS = 300;
const SECOND_MS = 1000;
const ALONE = { nostr_relays: [], dht_bootstrap: [], iroh_relays: [] };
const QWEN_LICENSE = 'https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE';
// What each saved answer declares, and the terms that follow: the name of a license this node has read, or 'unknown'.
const DECLARED = {
  permissive: { card: { license: 'apache-2.0', license_name: null, license_link: null, base_model: null, base_model_relation: null }, terms: 'Apache-2.0' },
  'conversion-with-license': {
    card: { license: 'apache-2.0', license_name: null, license_link: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE', base_model: 'Qwen/Qwen2.5-0.5B', base_model_relation: null },
    terms: 'Apache-2.0',
  },
  'conversion-without-license': { card: { license: null, license_name: null, license_link: null, base_model: 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', base_model_relation: null }, terms: 'unknown' },
  'named-license': { card: { license: 'other', license_name: 'qwen-research', license_link: QWEN_LICENSE, base_model: 'Qwen/Qwen2.5-3B', base_model_relation: null }, terms: 'Qwen Research License' },
  // The same repository some commits earlier, when it named its license otherwise.
  'named-license-earlier-revision': { card: { license: 'other', license_name: 'tongyi-qianwen-research', license_link: QWEN_LICENSE, base_model: 'Qwen/Qwen2.5-3B', base_model_relation: null }, terms: 'unknown' },
  'named-license-relative-link': { card: { license: 'other', license_name: 'deepseek', license_link: 'LICENSE', base_model: null, base_model_relation: null }, terms: 'unknown' },
  other: { card: { license: 'other', license_name: null, license_link: null, base_model: null, base_model_relation: null }, terms: 'unknown' },
  gated: { card: { license: 'gemma', license_name: null, license_link: null, base_model: 'google/gemma-2-2b', base_model_relation: null }, terms: 'Gemma Terms of Use' },
  'renamed-target': { card: { license: 'apache-2.0', license_name: null, license_link: null, base_model: null, base_model_relation: null }, terms: 'Apache-2.0' },
  // A conversion whose card at this revision declares neither a license nor a base.
  'no-license-stated': { card: { license: null, license_name: null, license_link: null, base_model: null, base_model_relation: null }, terms: 'unknown' },
  // Conversions labeled with a license their base does not declare: real cards, found on the hub on 2026-11-19.
  'relabeled-forbidding': {
    card: { license: 'apache-2.0', license_name: null, license_link: 'https://mistral.ai/licences/MNPL-0.1.md', base_model: 'mistralai/Codestral-22B-v0.1', base_model_relation: null },
    terms: 'Apache-2.0',
  },
  'relabeled-with-conditions': { card: { license: 'apache-2.0', license_name: null, license_link: null, base_model: 'NousResearch/Meta-Llama-3-8B', base_model_relation: null }, terms: 'Apache-2.0' },
};
// The current cards of the bases those conversions name, as a node that holds no revision of them asks for them.
const BASES = {
  'base-agreeing': { card: { license: 'apache-2.0', license_name: null, license_link: 'https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/LICENSE', base_model: null, base_model_relation: null }, terms: 'Apache-2.0' },
  'base-forbidding': { card: { license: 'other', license_name: 'mnpl', license_link: 'https://mistral.ai/licences/MNPL-0.1.md', base_model: null, base_model_relation: null }, terms: 'Mistral Non-Production License' },
  'base-with-conditions': { card: { license: 'other', license_name: 'llama3', license_link: 'LICENSE', base_model: null, base_model_relation: null }, terms: 'Meta Llama 3 Community License' },
};
// The current card of a repository an owner states as the source of weights this node cannot read.
const STATED_SOURCES = {
  'stated-source': { card: { license: 'other', license_name: 'qwen-community-1.0', license_link: 'LICENSE', base_model: null, base_model_relation: null }, terms: 'Qwen Community License 1.0' },
};
const NOT_A_MODEL = ['renamed', 'missing-repo', 'missing-revision'];
const KNOWN_LICENSES = 7;
const NO_CHECK = { status: null, source: null, url: null, checked_at: null, failure: null, retry_at: null, reason: null };
const LOOKING_UP = { ...NO_CHECK, status: 'looking-up', source: 'hugging-face' };
const notLookedUp = reason => ({ ...NO_CHECK, status: 'not-looked-up', reason });
// What Node's own HTTP client puts on a request; none of it tells one machine from another.
const GENERIC_HEADERS = ['accept', 'accept-encoding', 'accept-language', 'connection', 'host', 'sec-fetch-mode', 'user-agent'];
const HUB_TOKEN_VARIABLES = ['HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'];
// What mlx_lm.server looks for in a cached repository before it lists it as a model.
const MLX_LISTED_FILES = ['config.json', 'model.safetensors.index.json', 'tokenizer_config.json'];

const readJson = async path => JSON.parse(await readFile(path, 'utf8'));
const elapsed = record => Date.parse(record.retry_at) - Date.parse(record.checked_at);

function openCards(t, hub, options?) {
  const cards = new HubCards({ baseUrl: hub.url, enabled: () => true, ...options });
  t.after(() => cards.close());
  return cards;
}

// Asks for the card of a saved answer's repository and resolves to what was recorded of it.
async function lookedUp(cards, name) {
  const { repo, revision } = targetOf(HUB_ANSWERS[name]);
  const recorded = once(cards, 'recorded');
  assert.equal(cards.cardOf(repo, revision)?.card, undefined);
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

async function openFacts(t, hub, { path, hubCache, enabled = () => true }: { path?: string; hubCache?: string; enabled?: () => boolean } = {}) {
  const facts = await ModelFacts.open(path ?? join(await scratchDir(), 'model-facts.json'), { hubCache, lookup: { baseUrl: hub.url, enabled } });
  t.after(() => facts.close());
  return facts;
}

const isLookingUp = facts => [facts.license_check, ...(facts.base_licenses ?? []).map(base => base.check)].some(check => check.status === 'looking-up');

// The facts of a cached repository once nothing about its license or its bases' is being looked up.
async function settledFacts(facts, repo) {
  for (;;) {
    const changed = once(facts, 'changed');
    const read = await facts.ofCachedRepo(repo);
    if (!isLookingUp(read)) return read;
    await changed;
  }
}

// The URL a node pointed at `hub` asks for the current card of `repo`.
const currentCardUrl = (hub, repo) => `${hub.url}/api/models/${repo}/revision/${CURRENT_REVISION}?expand[]=cardData`;

test('the hub\'s answers about real repositories are read for what their cards declare', () => {
  assert.deepEqual(Object.keys(HUB_ANSWERS).sort(), [...Object.keys(DECLARED), ...Object.keys(BASES), ...Object.keys(STATED_SOURCES), ...NOT_A_MODEL].sort());
  for (const [name, { card, terms }] of Object.entries({ ...DECLARED, ...BASES, ...STATED_SOURCES })) {
    assert.deepEqual(cardFromModelInfo(HUB_ANSWERS[name].body), card, name);
    assert.equal(termsOf({ id: card.license, name: card.license_name, link: null }).license, terms, name);
  }
  for (const name of NOT_A_MODEL) assert.equal(cardFromModelInfo(HUB_ANSWERS[name].body), null, name);
});

test('an answer is taken only in the shapes a card has, and within bounds', () => {
  const read = cardData => cardFromModelInfo(JSON.stringify({ id: 'someone/model', cardData }));
  const nothing = { license: null, license_name: null, license_link: null, base_model: null, base_model_relation: null };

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
    assert.deepEqual([before.license, before.license_check, before.base_models, before.base_licenses], [null, LOOKING_UP, null, null], name);
    await learned;
    const read = await facts.ofCachedRepo(repo);

    const bases = card.base_model && [card.base_model];
    const checked = { ...NO_CHECK, status: card.license ? 'stated' : 'none-stated', source: 'hugging-face', url: hub.url + answer.url.slice(HUB_URL.length), checked_at: read.license_check.checked_at };
    assert.deepEqual([read.license_check, read.base_models], [checked, bases], name);
    assert.ok(Date.now() - Date.parse(read.license_check.checked_at) < TIMEOUT_MS, name);
    if (card.license === null) {
      // Nothing is taken from the model it was made from, nor asked of it: that would be a guess about someone else's rights.
      assert.deepEqual([read.license, read.base_licenses], [null, null], name);
    } else {
      const link = URL.canParse(card.license_link ?? '') ? card.license_link : null;
      assert.deepEqual(read.license, { id: card.license, name: card.license_name, link }, name);
      // The card's base is asked about next.
      assert.deepEqual(read.base_licenses, bases && bases.map(model => ({ model, license: null, check: LOOKING_UP })), name);
    }
    assert.equal(termsOf(read.license).license, terms, name);
    if (terms !== 'unknown') known++;
  }
  assert.equal(known, KNOWN_LICENSES);
});

test('a card on this device is read in place, and only the base it names is asked about', async t => {
  const hub = await startHubReplay(t);
  const target = targetOf(HUB_ANSWERS['named-license']);
  const hubCache = await scratchDir();
  const snapshot = await cachedWithoutCard(hubCache, target);
  await writeFile(join(snapshot, 'README.md'), '---\nlicense: mit\nbase_model:\n- someone/base\n- not a repository\n---\n');
  const facts = await openFacts(t, hub, { hubCache });

  const read = await facts.ofCachedRepo(target.repo);
  assert.deepEqual([read.license, read.license_check, read.base_models], [{ id: 'mit', name: null, link: null }, { ...NO_CHECK, status: 'stated', source: 'local-card' }, ['someone/base']]);
  // Only the base it names is asked about, to compare.
  assert.deepEqual((await hub.seen()).map(request => request.path), [`/api/models/someone/base/revision/${CURRENT_REVISION}?expand[]=cardData`]);

  // A card here that states no license is an answer too, and nothing more is asked.
  await writeFile(join(snapshot, 'README.md'), '---\nbase_model: someone/other-base\n---\n');
  const silent = await facts.ofCachedRepo(target.repo);
  assert.deepEqual([silent.license, silent.license_check, silent.base_licenses], [null, { ...NO_CHECK, status: 'none-stated', source: 'local-card' }, null]);
  assert.equal((await hub.seen()).length, 1);
});

test('what was looked up is kept in the facts cache and never asked for again', async t => {
  const hub = await startHubReplay(t);
  const answer = HUB_ANSWERS['conversion-with-license'];
  const target = targetOf(answer);
  const hubCache = await scratchDir();
  await cachedWithoutCard(hubCache, target);
  const path = join(await scratchDir(), 'model-facts.json');
  const facts = await openFacts(t, hub, { path, hubCache });
  const first = await settledFacts(facts, target.repo);
  await facts.close();

  const [stored, base]: any[] = Object.values((await readJson(path)).lookups);
  assert.deepEqual([stored.card, stored.revision, stored.url], [DECLARED['conversion-with-license'].card, target.revision, hub.url + answer.url.slice(HUB_URL.length)]);
  assert.equal(stored.checked_at, first.license_check.checked_at);
  assert.deepEqual([base.card, base.revision, base.url], [BASES['base-agreeing'].card, CURRENT_REVISION, currentCardUrl(hub, 'Qwen/Qwen2.5-0.5B')]);

  const again = await openFacts(t, hub, { path, hubCache });
  assert.deepEqual(await again.ofCachedRepo(target.repo), first);
  assert.equal((await hub.seen()).length, 2);
});

test('a conversion\'s license is compared with what the model it names as its base declares', async t => {
  // The conversion, what its base's card makes of the license, and the permissions that follow.
  const cases: any[] = [
    ['conversion-with-license', 'Qwen/Qwen2.5-0.5B', 'agrees', ['allowed', 'allowed'], LICENSE_TERMS['apache-2.0'].conditions],
    ['relabeled-forbidding', 'mistralai/Codestral-22B-v0.1', 'conflicting', ['forbidden', 'forbidden'], [...LICENSE_TERMS['apache-2.0'].conditions, ...LICENSE_TERMS.mnpl.conditions]],
    ['relabeled-with-conditions', 'NousResearch/Meta-Llama-3-8B', 'conflicting', ['allowed', 'allowed'], [...LICENSE_TERMS['apache-2.0'].conditions, ...LICENSE_TERMS.llama3.conditions]],
    // The hub has no card it will give for this base: the conversion's license stands, unconfirmed.
    ['named-license', 'Qwen/Qwen2.5-3B', 'unconfirmed', ['forbidden', 'unknown'], LICENSE_TERMS['qwen-research'].conditions],
  ];
  for (const [name, base, verdict, [paid, sharing], conditions] of cases) {
    const hub = await startHubReplay(t);
    const target = targetOf(HUB_ANSWERS[name]);
    const hubCache = await scratchDir();
    await cachedWithoutCard(hubCache, target);
    const facts = await openFacts(t, hub, { hubCache });

    const read = await settledFacts(facts, target.repo);
    const record = licenseOf({ name: target.repo, facts: read });
    assert.deepEqual([record.license, record.base_check.verdict, record.paid_serving, record.sharing], [DECLARED[name].terms, verdict, paid, sharing], name);
    assert.deepEqual(new Set(record.conditions), new Set(conditions), name);
    const [checked] = record.base_check.bases;
    assert.deepEqual([checked.model, checked.provenance.source, checked.provenance.url], [base, 'hugging-face', currentCardUrl(hub, base)], name);
    if (verdict === 'unconfirmed') {
      assert.equal(checked.provenance.status, 'failed', name);
      assert.match(checked.provenance.failure, /sign-in/, name);
      assert.equal(Date.parse(checked.provenance.retry_at) - Date.parse(checked.provenance.checked_at), RETRY_BASE_MS, name);
    } else {
      assert.equal(checked.provenance.status, 'stated', name);
    }
    // One request for the conversion and one for its base.
    assert.equal((await hub.seen()).length, 2, name);
  }
});

test('a base is read from this device where it can be, and otherwise asked about at the revision held, or at its current card', async t => {
  const hub = await startHubReplay(t);
  const target = targetOf(HUB_ANSWERS['conversion-with-license']);
  const base = 'Qwen/Qwen2.5-0.5B';
  const hubCache = await scratchDir();
  await cachedWithoutCard(hubCache, target);
  const baseSnapshot = await cachedWithoutCard(hubCache, { repo: base, revision: target.revision.replace(/^./, 'b') });
  const facts = await openFacts(t, hub, { hubCache });

  // Held without its card: asked about at the revision held, which the hub here has no card for.
  const pinned = await settledFacts(facts, target.repo);
  assert.equal((await hub.seen()).at(-1).path, `/api/models/${base}/revision/${target.revision.replace(/^./, 'b')}?expand[]=cardData`);
  assert.equal(pinned.base_licenses[0].check.status, 'failed');

  // Held with its card: read here, and nothing more is asked.
  await writeFile(join(baseSnapshot, 'README.md'), '---\nlicense: apache-2.0\n---\n');
  const local = await facts.ofCachedRepo(target.repo);
  assert.deepEqual(local.base_licenses, [{ model: base, license: { id: 'apache-2.0', name: null, link: null }, check: { ...NO_CHECK, status: 'stated', source: 'local-card' } }]);
  assert.equal(licenseOf({ name: target.repo, facts: local }).base_check.verdict, 'agrees');
  assert.equal((await hub.seen()).length, 2);
});

test('a base is asked about only while lookups are on, and only once', async t => {
  const hub = await startHubReplay(t);
  const target = targetOf(HUB_ANSWERS['relabeled-forbidding']);
  const hubCache = await scratchDir();
  await cachedWithoutCard(hubCache, target);
  const path = join(await scratchDir(), 'model-facts.json');
  let enabled = true;
  const facts = await openFacts(t, hub, { path, hubCache, enabled: () => enabled });

  // The conversion's own card is read; then the owner turns lookups off before its base is asked about.
  const learned = once(facts, 'changed');
  await facts.ofCachedRepo(target.repo);
  await learned;
  enabled = false;
  const off = await facts.ofCachedRepo(target.repo);
  assert.deepEqual(off.base_licenses, [{ model: 'mistralai/Codestral-22B-v0.1', license: null, check: notLookedUp('lookup-off') }]);
  const unconfirmed = licenseOf({ name: target.repo, facts: off });
  assert.deepEqual([unconfirmed.base_check.verdict, unconfirmed.sharing], ['unconfirmed', 'allowed']);
  assert.equal((await hub.seen()).length, 1);

  enabled = true;
  const on = await settledFacts(facts, target.repo);
  assert.equal(licenseOf({ name: target.repo, facts: on }).base_check.verdict, 'conflicting');
  await facts.close();

  const again = await openFacts(t, hub, { path, hubCache });
  assert.deepEqual(await again.ofCachedRepo(target.repo), on);
  assert.equal((await hub.seen()).length, 2);
});

test('the bases a card names are read whatever shape the card gives them in, and up to a bound', () => {
  const self = 'someone/conversion';
  assert.deepEqual(baseModelsOf({ base_model: ' Qwen/Qwen2.5-0.5B ' }, self), ['Qwen/Qwen2.5-0.5B']);
  assert.deepEqual(baseModelsOf({
    base_model: ['Qwen/Qwen2.5-0.5B', 'qwen/qwen2.5-0.5b', 'https://huggingface.co/google/gemma-2-2b', 'Someone/Conversion', 'not a repository', '../etc', 'someone/..', 7, null],
  }, self), ['Qwen/Qwen2.5-0.5B', 'google/gemma-2-2b']);
  assert.equal(baseModelsOf({ base_model: [self] }, self), null);
  assert.equal(baseModelsOf({ license: 'mit' }, self), null);
  const many = Array.from({ length: 20 }, (_, i) => `someone/base-${i}`);
  assert.deepEqual(baseModelsOf({ base_model: many }, self), many.slice(0, MAX_BASE_MODELS));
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

test('the source an owner states of weights this node cannot read is asked about at its current card, only while lookups are on, and its license is shown and never taken', { timeout: TIMEOUT_MS }, async t => {
  const hub = await startHubReplay(t);
  const engine = await startKeyedEngine(t, '', 'flashnext');
  const source = targetOf(HUB_ANSWERS['stated-source']).repo;
  const remote = { url: engine.url.replace('127.0.0.1', '0.0.0.0'), stated: { sources: { flashnext: source } } };
  let enabled = false;
  const facts = await openFacts(t, hub, { hubCache: await scratchDir(), enabled: () => enabled });
  const described = async (): Promise<any> => (await facts.describe(remote as any, ['flashnext'])).get('flashnext');

  assert.deepEqual((await described()).source_license.check, notLookedUp('lookup-off'));
  assert.deepEqual(await hub.seen(), []);
  enabled = true;
  const asked = once(facts, 'changed');
  assert.deepEqual((await described()).source_license.check, LOOKING_UP);
  await asked;
  const read = await described();
  assert.deepEqual((await hub.seen()).map(request => request.path), [currentCardUrl(hub, source).slice(hub.url.length)]);
  assert.deepEqual([read.source_license.license?.name, read.source_license.check.status, read.source_license.check.source], ['qwen-community-1.0', 'stated', 'hugging-face']);
  const license = licenseOf({ name: 'flashnext', facts: read });
  assert.deepEqual([license.license, license.sharing, license.stated_source.license, license.stated_source.model], ['unknown', 'unknown', STATED_SOURCES['stated-source'].terms, source]);
});

test('lookups are on until the owner turns them off, and the choice is kept', async () => {
  const path = join(await scratchDir(), 'settings.json');
  const store = await SettingsStore.open(path);
  assert.equal(store.get('license_lookup'), true);

  await store.update({ license_lookup: false });
  await assert.rejects(store.update({ license_lookup: 'yes' }), InvalidSettingsError);
  assert.equal((await SettingsStore.open(path)).get('license_lookup'), false);
});

test('a lookup that fails is recorded with its reason and not repeated until its time has come', async t => {
  const elsewhere = await startHubReplay(t);
  const failures: any[] = [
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
    // Until it is tried again, what is known is the failure.
    assert.deepEqual(cards.cardOf(repo, revision), record);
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
  assert.equal(waiting.cardOf(repo, revision).failure, 'earlier');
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

test('a node\'s state says, for every model, what was checked for its license and what its base declares', { timeout: TIMEOUT_MS, skip: !ON_APPLE_SILICON && 'MLX runs only on Apple Silicon' }, async t => {
  const served = await findSnapshot(hubCacheDir(), MLX_MODEL);
  if (!served) return t.skip(`the Hugging Face cache does not hold ${MLX_MODEL}`);
  // A Hugging Face cache of the test's own. MLX loads the model it serves from there, at the
  // revision the saved answer is about, and lists the other repositories in it beside it:
  // each holds the files mlx_lm.server looks for, and none holds its card.
  const hubCache = await scratchDir();
  const servedTarget = targetOf(HUB_ANSWERS.permissive);
  assert.equal(servedTarget.repo, MLX_MODEL);
  const servedHere = await cachedWithoutCard(hubCache, servedTarget);
  for (const file of await readdir(served.dir)) if (file !== 'README.md') await symlink(join(served.dir, file), join(servedHere, file));
  const listed = ['conversion-with-license', 'no-license-stated', 'relabeled-forbidding', 'relabeled-with-conditions', 'missing-repo'];
  for (const name of listed) {
    const snapshot = await cachedWithoutCard(hubCache, targetOf(HUB_ANSWERS[name]));
    for (const file of MLX_LISTED_FILES) await copyFile(join(served.dir, file), join(snapshot, file));
  }
  const environment = { HF_HUB_CACHE: hubCache, HF_HUB_OFFLINE: '1' };
  const before = Object.fromEntries(Object.keys(environment).map(name => [name, process.env[name]]));
  Object.assign(process.env, environment);
  t.after(() => Object.entries(before).forEach(([name, value]) => (value === undefined ? delete process.env[name] : (process.env[name] = value))));

  const hub = await startHubReplay(t);
  const [mlx, gguf, chatless] = await Promise.all([ENGINES.mlx(t), ENGINES['llama-server'](t, MODEL, { alias: 'stories' } as any), startChatlessEngine(t)]);
  // The same MLX, by a name the node does not take for this machine, as an engine elsewhere on the network would be.
  const remote = mlx.url.replace('127.0.0.1', 'localhost.');
  const dataDir = await scratchDir();
  const start = async settings => {
    const node = await startApp({ dataDir, port: 0, hubUrl: hub.url, settings });
    t.after(() => node.close());
    return node;
  };
  const modelsOf = state => Object.fromEntries(state.engines.flatMap(engine => engine.models.map(model => [engine.url === remote ? `remote ${model.name}` : model.name, model])));
  const repoOf = name => targetOf(HUB_ANSWERS[name]).repo;
  const fromMlx = [MLX_MODEL, ...listed.map(repoOf)];
  const lookedUpUrl = name => hub.url + HUB_ANSWERS[name].url.slice(HUB_URL.length);
  const pending = model => ['looking-up', 'not-looked-up'].includes(model.license.provenance.status)
    || model.license.base_check?.bases.some(base => base.provenance.status === 'looking-up');

  // Off: nothing is asked, and each model says why its license was not looked up.
  const node = await start({ ...ALONE, engines: [mlx.url, remote, gguf.url, chatless.url], license_lookup: false });
  const off = modelsOf(await stateWhen(node, state => settled(state) && fromMlx.every(repo => modelsOf(state)[repo] && modelsOf(state)[`remote ${repo}`])));
  for (const repo of fromMlx) {
    assert.deepEqual([off[repo].license.provenance, off[repo].license.license, off[repo].sellable], [notLookedUp('lookup-off'), 'unknown', false], repo);
    assert.deepEqual(off[`remote ${repo}`].license.provenance, notLookedUp('remote-engine'), repo);
  }
  assert.deepEqual(off[chatless.model].license.provenance, notLookedUp('not-hugging-face'));
  assert.deepEqual(off.stories.license.provenance, { ...NO_CHECK, status: 'none-stated', source: 'model-file' });
  assert.deepEqual(await hub.seen(), []);

  // On: every model's own card is read, then the card of the base it names.
  await node.sidecar.updateSettings({ license_lookup: true });
  const on = modelsOf(await stateWhen(node, state => fromMlx.every(repo => !pending(modelsOf(state)[repo]))));
  const found = (name, status) => ({ ...NO_CHECK, status, source: 'hugging-face', url: lookedUpUrl(name), checked_at: on[repoOf(name)].license.provenance.checked_at });
  const summary = model => [model.license.license, model.license.base_check?.verdict ?? null, model.license.sharing, model.license.paid_serving, model.shareable, model.sellable];

  assert.deepEqual(on[MLX_MODEL].license.provenance, found('permissive', 'stated'));
  assert.deepEqual(summary(on[MLX_MODEL]), ['Apache-2.0', null, 'allowed', 'allowed', true, true]);
  assert.deepEqual(summary(on[repoOf('conversion-with-license')]), ['Apache-2.0', 'agrees', 'allowed', 'allowed', true, true]);
  // Checked, and its page states no license: not the same as never checked, and nothing is allowed by it.
  assert.deepEqual(on[repoOf('no-license-stated')].license.provenance, found('no-license-stated', 'none-stated'));
  assert.deepEqual([...summary(on[repoOf('no-license-stated')]), on[repoOf('no-license-stated')].license.declared], ['unknown', null, 'unknown', 'unknown', true, false, null]);
  // A relabeled conversion: both licenses are shown, each with where it was read, and the stricter applies.
  const forbidding = on[repoOf('relabeled-forbidding')].license;
  assert.deepEqual(summary(on[repoOf('relabeled-forbidding')]), ['Apache-2.0', 'conflicting', 'forbidden', 'forbidden', false, false]);
  assert.deepEqual([forbidding.provenance, forbidding.base_check.bases.map(base => [base.model, base.license, base.provenance.status, base.provenance.url])], [
    found('relabeled-forbidding', 'stated'),
    [['mistralai/Codestral-22B-v0.1', 'Mistral Non-Production License', 'stated', currentCardUrl(hub, 'mistralai/Codestral-22B-v0.1')]],
  ]);
  const withConditions = on[repoOf('relabeled-with-conditions')];
  assert.deepEqual(summary(withConditions), ['Apache-2.0', 'conflicting', 'allowed', 'allowed', true, true]);
  for (const condition of LICENSE_TERMS.llama3.conditions) assert.ok(withConditions.license.conditions.includes(condition), condition);
  // A lookup that failed says why, and when it is tried again.
  const failed = on[repoOf('missing-repo')].license.provenance;
  assert.deepEqual([failed.status, failed.source, failed.url, summary(on[repoOf('missing-repo')])], ['failed', 'hugging-face', lookedUpUrl('missing-repo'), ['unknown', null, 'unknown', 'unknown', true, false]]);
  assert.match(failed.failure, /sign-in/);
  assert.equal(Date.parse(failed.retry_at) - Date.parse(failed.checked_at), RETRY_BASE_MS);
  // Each repository and each base was asked about once.
  const asked = (await hub.seen()).map(request => request.path);
  assert.equal(asked.length, fromMlx.length + 3);
  assert.equal(new Set(asked).size, asked.length);
  await node.close();

  // What was learned is kept, and the owner's own terms still win over a conflict.
  await writeFile(join(dataDir, 'licenses.json'), JSON.stringify({ [repoOf('relabeled-forbidding')]: { license: 'Terms agreed with Mistral AI', sharing: 'allowed', paid_serving: 'allowed' } }));
  const again = await start({});
  const kept = modelsOf(await stateWhen(again, state => settled(state) && fromMlx.every(repo => modelsOf(state)[repo])));
  for (const repo of fromMlx.filter(repo => repo !== repoOf('relabeled-forbidding'))) assert.deepEqual(kept[repo].license, on[repo].license, repo);
  const owned = kept[repoOf('relabeled-forbidding')].license;
  assert.deepEqual([owned.license, owned.sharing, owned.provenance.source, owned.base_check], ['Terms agreed with Mistral AI', 'allowed', 'owner', null]);
  await again.sidecar.refreshEngines();
  assert.equal((await hub.seen()).length, asked.length);
});

test('huggingface.co itself answers a lookup as the saved answers say it does', { skip: !process.env.SIDECAR_LIVE_HUB && 'set SIDECAR_LIVE_HUB=1 to ask huggingface.co once' }, async t => {
  const cards = new HubCards({ enabled: () => true });
  t.after(() => cards.close());

  const record = await lookedUp(cards, 'permissive');
  assert.deepEqual([record.card, record.url], [DECLARED.permissive.card, HUB_ANSWERS.permissive.url]);
});

test('huggingface.co itself confirms a conversion\'s license from its base\'s card', { skip: !process.env.SIDECAR_LIVE_HUB && 'set SIDECAR_LIVE_HUB=1 to ask huggingface.co twice' }, async t => {
  const target = targetOf(HUB_ANSWERS['conversion-with-license']);
  const hubCache = await scratchDir();
  await cachedWithoutCard(hubCache, target);
  const facts = await ModelFacts.open(join(await scratchDir(), 'model-facts.json'), { hubCache, lookup: { enabled: () => true } });
  t.after(() => facts.close());

  const record = licenseOf({ name: target.repo, facts: await settledFacts(facts, target.repo) });
  assert.deepEqual([record.license, record.base_check.verdict], ['Apache-2.0', 'agrees']);
  assert.deepEqual(record.base_check.bases.map(base => [base.model, base.declared.id, base.provenance.url]), [['Qwen/Qwen2.5-0.5B', 'apache-2.0', `${HUB_URL}/api/models/Qwen/Qwen2.5-0.5B/revision/${CURRENT_REVISION}?expand[]=cardData`]]);
});
