// What a model's license allows: read from the license the model declares, and replaced by
// what its owner states. The table of licenses itself is checked in model-facts.test.ts.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { LICENSE_TERMS, PERMISSIONS, termsOf } from '../../../src/server/models/license-terms.ts';
import { CHECK_STATUSES, InvalidLicenseOverridesError, LICENSE_SOURCES, NOT_LOOKED_UP_REASONS, allowsSharing, licenseOf, loadLicenseOverrides, mayShare, maySharePublicly } from '../../../src/server/models/licenses.ts';
import { scratchDir } from '../../support/helpers.ts';

const UNKNOWN = { license: 'unknown', paid_serving: 'unknown', sharing: 'unknown', conditions: [], source_url: null };
const NO_CHECK = { status: null, source: null, url: null, checked_at: null, failure: null, retry_at: null, reason: null };
const check = (status, source, more = {}) => ({ ...NO_CHECK, status, source, ...more });
const LOOKED_UP = { url: 'https://huggingface.co/api/models/someone/model/revision/abc?expand[]=cardData', checked_at: '2026-11-19T00:00:00.000Z' };
const stated = license => (license ? 'stated' : 'none-stated');
// A model whose own file declares `license`, as its facts say it.
const declaring = (license, name = 'any-name-at-all') => ({ name, facts: { license, license_check: check(stated(license), 'model-file'), base_licenses: null } });
const from = source => check('stated', source);
const hub = id => ({ id, name: null, link: null });
// A conversion whose card on Hugging Face declares `license` and names `bases`, each as [model, license, check].
const conversion = (license, bases, name = 'a-conversion') => ({
  name,
  facts: {
    license,
    license_check: check(stated(license), 'hugging-face', LOOKED_UP),
    base_licenses: bases.map(([model, declared, checked = check(stated(declared), 'hugging-face', LOOKED_UP)]) => ({ model, license: declared, check: checked })),
  },
});
const STRICTNESS = ['allowed', 'unknown', 'forbidden'];
const stricter = (a, b) => (STRICTNESS.indexOf(a) > STRICTNESS.indexOf(b) ? a : b);

test('a model is under the license it declares, whatever it is called', () => {
  // A name that reads like one model says nothing: only the declaration counts.
  for (const name of ['qwen2.5:0.5b', 'meta-llama/Llama-3.3-70B-Instruct', 'codestral:latest', 'x']) {
    assert.deepEqual(licenseOf(declaring(null, name)), { ...UNKNOWN, declared: null, provenance: check('none-stated', 'model-file'), base_check: null, stated_source: null }, name);
    const record = licenseOf(declaring(hub('mit'), name));
    assert.deepEqual([record.license, record.paid_serving, record.sharing, record.declared], ['MIT', 'allowed', 'allowed', hub('mit')], name);
  }
  const research = { id: 'other', name: 'mnpl', link: 'https://mistral.ai/licenses/MNPL-0.1.md' };
  assert.deepEqual(licenseOf(declaring(research)), {
    license: LICENSE_TERMS.mnpl.name, paid_serving: 'forbidden', sharing: 'forbidden', conditions: LICENSE_TERMS.mnpl.conditions, source_url: LICENSE_TERMS.mnpl.text_url, declared: research, provenance: from('model-file'), base_check: null, stated_source: null,
  });
});

test('a model under the Qwen Community License is never sold, shared only when its owner asks, and public only on the owner\'s override', () => {
  // As Qwen/Qwen3.8-Flash-Next's card declares it: the hub's `other`, with the name beside it and a link relative to the repository.
  const community = { id: 'other', name: 'qwen-community-1.0', link: null };
  const record = licenseOf(declaring(community));
  assert.deepEqual([record.license, record.paid_serving, record.sharing, record.source_url], [
    LICENSE_TERMS['qwen-community-1.0'].name, 'forbidden', 'unknown', 'https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/LICENSE',
  ]);
  assert.deepEqual([mayShare(record), allowsSharing(record)], [true, false]);
  assert.deepEqual([maySharePublicly(record, false), maySharePublicly(record, true)], [false, true]);
});

test('a model under the Mistral 5 Ecosystem Open-Weight License is never sold, allowed in private groups, and public only on override', () => {
  const mistral5 = { id: 'other', name: 'mistral-5-ecosystem-open-weight-license', link: null };
  const record = licenseOf(declaring(mistral5));
  assert.deepEqual([record.license, record.paid_serving, record.sharing, record.source_url], [
    LICENSE_TERMS['mistral-5-ecosystem-open-weight-license'].name,
    'forbidden',
    'unknown',
    'https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/raw/main/LICENSE.md',
  ]);
  assert.deepEqual([mayShare(record), allowsSharing(record)], [true, false]);
  assert.deepEqual([maySharePublicly(record, false), maySharePublicly(record, true)], [false, true]);
});

test('groups get any model whose license does not forbid sharing; the public network only one whose license allows it, or that its owner overrides, and never one whose license forbids it', () => {
  for (const sharing of PERMISSIONS) {
    for (const paid_serving of PERMISSIONS) {
      for (const overridden of [false, true]) {
        const record = { ...UNKNOWN, license: 'Some-License', sharing, paid_serving };
        const label = JSON.stringify({ sharing, paid_serving, overridden });
        assert.equal(mayShare(record), sharing !== 'forbidden', label);
        assert.equal(maySharePublicly(record, overridden), sharing === 'allowed' || (sharing === 'unknown' && overridden), label);
        // Whatever reaches the public network may also reach a group.
        if (maySharePublicly(record, overridden)) assert.ok(mayShare(record), label);
      }
    }
  }
});

test('every license says where it was read, and one that is undeclared or unread is shared with groups for credit, never publicly unless overridden, and never sold', () => {
  for (const id of Object.keys(LICENSE_TERMS)) {
    const record = licenseOf(declaring(hub(id)));
    assert.deepEqual(Object.keys(record).sort(), [...Object.keys(UNKNOWN), 'declared', 'provenance', 'base_check', 'stated_source'].sort(), id);
    assert.ok(PERMISSIONS.includes(record.paid_serving) && PERMISSIONS.includes(record.sharing), id);
    assert.equal(new URL(record.source_url).protocol, 'https:', id);
    assert.equal(mayShare(record), record.sharing !== 'forbidden', id);
  }
  for (const unread of [null, hub('other'), hub('deepseek'), { id: 'other', name: 'modified-mit', link: null }]) {
    const record = licenseOf(declaring(unread));
    assert.deepEqual([record.license, mayShare(record), maySharePublicly(record, false), record.declared], ['unknown', true, false, unread], JSON.stringify(unread));
  }
});

test('the owner\'s override replaces what the model declares, for exactly the named model', async () => {
  const path = join(await scratchDir(), 'licenses.json');
  assert.deepEqual(await loadLicenseOverrides(path), {});

  await writeFile(path, JSON.stringify({
    'mistral-large:123b': { license: 'Mistral commercial license', paid_serving: 'allowed', sharing: 'allowed', conditions: [], source_url: 'https://example.com/terms' },
    'my-model': { paid_serving: 'allowed', sharing: 'allowed' },
    'qwen2.5:0.5b': { sharing: 'forbidden' },
  }));
  const overrides = await loadLicenseOverrides(path);
  const research = hub('mrl');

  assert.deepEqual(licenseOf(declaring(research, 'mistral-large:123b'), overrides), {
    license: 'Mistral commercial license', paid_serving: 'allowed', sharing: 'allowed', conditions: [], source_url: 'https://example.com/terms', declared: research, provenance: from('owner'), base_check: null, stated_source: null,
  });
  assert.deepEqual(licenseOf(declaring(null, 'my-model'), overrides), { ...UNKNOWN, paid_serving: 'allowed', sharing: 'allowed', declared: null, provenance: from('owner'), base_check: null, stated_source: null });
  // What an override leaves out is unknown: it replaces the declared license's verdict, it does not amend it.
  assert.deepEqual(licenseOf(declaring(hub('apache-2.0'), 'qwen2.5:0.5b'), overrides), { ...UNKNOWN, sharing: 'forbidden', declared: hub('apache-2.0'), provenance: from('owner'), base_check: null, stated_source: null });
  assert.deepEqual(licenseOf(declaring(research, 'mistral-large:latest'), overrides), licenseOf(declaring(research, 'mistral-large:latest')));
  // A name that is a property of every object is not an override.
  assert.equal(licenseOf(declaring(hub('mit'), 'constructor'), overrides).license, 'MIT');
});

test('every license shown says what was checked, and only a license found decides anything', () => {
  const failed = check('failed', 'hugging-face', { ...LOOKED_UP, failure: 'huggingface.co could not be reached', retry_at: '2026-11-19T00:15:00.000Z' });
  const read = ['model-file', 'ollama', 'local-card'];
  const checks = [
    ...read.map(source => check('stated', source)),
    check('stated', 'hugging-face', LOOKED_UP),
    ...read.map(source => check('none-stated', source)),
    check('none-stated', 'hugging-face', LOOKED_UP),
    failed,
    check('looking-up', 'hugging-face'),
    ...NOT_LOOKED_UP_REASONS.map(reason => check('not-looked-up', null, { reason })),
  ];
  const { provenance: ignored, ...declared } = licenseOf(declaring(hub('cc-by-nc-4.0')));

  for (const checked of checks) {
    const label = JSON.stringify(checked);
    const license = checked.status === 'stated' ? hub('cc-by-nc-4.0') : null;
    const model = { name: 'a-model', facts: { license, license_check: checked, base_licenses: null } };
    const { provenance, ...verdict } = licenseOf(model);
    assert.deepEqual(provenance, checked, label);
    assert.ok(CHECK_STATUSES.includes(provenance.status), label);
    // A page that states nothing, a lookup that failed and one never made leave every permission unknown.
    assert.deepEqual(verdict, license ? declared : { ...UNKNOWN, declared: null, base_check: null, stated_source: null }, label);
    // The owner's word outranks any of them, and is then all that is cited.
    assert.deepEqual(licenseOf(model, { 'a-model': { sharing: 'forbidden' } }).provenance, from('owner'), label);
  }
  assert.deepEqual([...read, 'hugging-face', 'owner'], LICENSE_SOURCES);
});

test('a base that permits otherwise makes the license conflicting, and the stricter of the two applies to each permission', () => {
  const unread = ['other', 'deepseek'];
  const ids = [...Object.keys(LICENSE_TERMS), ...unread];
  for (const own of ids) {
    for (const base of ids) {
      const pair = `${own} / ${base}`;
      const record = licenseOf(conversion(hub(own), [['someone/base', hub(base)]]));
      const [mine, theirs] = [termsOf(hub(own)), termsOf(hub(base))];
      for (const permission of ['paid_serving', 'sharing']) assert.equal(record[permission], stricter(mine[permission], theirs[permission]), pair);
      assert.deepEqual(new Set(record.conditions), new Set([...mine.conditions, ...theirs.conditions]), pair);
      assert.equal(record.conditions.length, new Set(record.conditions).size, pair);
      // The license shown is still the one the conversion declares; the base's is shown beside it, with where it was read.
      const [shown] = record.base_check.bases;
      assert.deepEqual([record.license, record.declared, shown.model, shown.declared, shown.license, shown.provenance.source], [mine.license, hub(own), 'someone/base', hub(base), theirs.license, 'hugging-face'], pair);
      if (mine.paid_serving !== theirs.paid_serving || mine.sharing !== theirs.sharing) assert.equal(record.base_check.verdict, 'conflicting', pair);
      if (own === base) assert.equal(record.base_check.verdict, 'agrees', pair);
    }
  }
  // Two names for the same terms agree; the same permissions under other conditions, or two licenses nobody has read, do not.
  const verdict = (own, base) => licenseOf(conversion(hub(own), [['someone/base', hub(base)]])).base_check.verdict;
  assert.deepEqual(
    [verdict('gemma', 'gemma-terms-of-use'), verdict('apache-2.0', 'mit'), verdict('apache-2.0', 'llama3'), verdict('other', 'deepseek')],
    ['agrees', 'agrees', 'conflicting', 'conflicting'],
  );
});

test('every base is checked: one that differs is a conflict, and one that cannot say leaves the license unconfirmed', () => {
  const apache = hub('apache-2.0');
  const verdictOf = bases => licenseOf(conversion(apache, bases)).base_check.verdict;
  assert.equal(verdictOf([['a/one', apache], ['b/two', hub('mit')]]), 'agrees');
  assert.equal(verdictOf([['a/one', apache], ['b/two', hub('mnpl')]]), 'conflicting');
  assert.equal(verdictOf([['a/one', null], ['b/two', hub('mnpl')]]), 'conflicting');

  const failed = check('failed', 'hugging-face', { ...LOOKED_UP, failure: 'no answer came in time', retry_at: '2026-11-19T00:15:00.000Z' });
  for (const silent of [check('none-stated', 'hugging-face', LOOKED_UP), failed, check('not-looked-up', null, { reason: 'lookup-off' })]) {
    const record = licenseOf(conversion(apache, [['a/one', apache], ['b/two', null, silent]]));
    assert.equal(record.base_check.verdict, 'unconfirmed', silent.status);
    // A base that cannot confirm takes nothing away: the conversion's own license stands.
    assert.deepEqual([record.license, record.paid_serving, record.sharing], ['Apache-2.0', 'allowed', 'allowed'], silent.status);
    assert.deepEqual(record.base_check.bases[1].provenance, silent, silent.status);
  }
  // While a base lookup is still in flight, fail closed so restricted base models are not prematurely shared or sold.
  const pending = licenseOf(conversion(apache, [['a/one', apache], ['b/two', null, check('looking-up', 'hugging-face')]]));
  assert.equal(pending.base_check.verdict, 'unconfirmed');
  assert.deepEqual([pending.license, pending.paid_serving, pending.sharing], ['Apache-2.0', 'unknown', 'unknown']);
});

test('a license is never taken from a base when the conversion declares none', () => {
  for (const base of Object.keys(LICENSE_TERMS)) {
    const record = licenseOf(conversion(null, [['someone/base', hub(base)]]));
    assert.deepEqual(record, { ...UNKNOWN, declared: null, provenance: check('none-stated', 'hugging-face', LOOKED_UP), base_check: null, stated_source: null }, base);
  }
});

test('the owner\'s override wins over a conflict with the base', () => {
  const model = conversion(hub('apache-2.0'), [['mistralai/a-model', hub('mnpl')]], 'relabeled');
  const conflicting = licenseOf(model);
  assert.deepEqual([conflicting.sharing, conflicting.paid_serving, conflicting.base_check.verdict], ['forbidden', 'forbidden', 'conflicting']);
  const overridden = licenseOf(model, { relabeled: { sharing: 'allowed', paid_serving: 'allowed' } });
  assert.deepEqual([overridden.sharing, overridden.paid_serving, overridden.provenance, overridden.base_check], ['allowed', 'allowed', from('owner'), null]);
});

test('an overrides file with anything but known fields and values is rejected whole', async () => {
  const path = join(await scratchDir(), 'licenses.json');
  for (const bad of [
    [],
    { m: 'allowed' },
    { m: { paid_serving: 'yes' } },
    { m: { sharing: true } },
    { m: { paid: 'allowed' } },
    { m: { conditions: 'none' } },
    { m: { conditions: [1] } },
    { m: { license: 7 } },
    { m: { source_url: 'somewhere' } },
    { m: { declared: { id: 'mit' } } },
  ]) {
    await writeFile(path, JSON.stringify(bad));
    await assert.rejects(loadLicenseOverrides(path), InvalidLicenseOverridesError, JSON.stringify(bad));
  }
  await writeFile(path, '{');
  await assert.rejects(loadLicenseOverrides(path), InvalidLicenseOverridesError);
});

test('a license that many publishers use links to its official text, not to one model that happens to carry it', () => {
  for (const id of ['apache-2.0', 'mit']) {
    assert.notEqual(new URL(LICENSE_TERMS[id].text_url).hostname, 'huggingface.co', id);
  }
});
