// What a model's license allows: read from the license the model declares, and replaced by
// what its owner states. The table of licenses itself is checked in model-facts.test.js.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { LICENSE_TERMS, PERMISSIONS } from '../../server/license-terms.js';
import { InvalidLicenseOverrides, LICENSE_SOURCES, licenseOf, loadLicenseOverrides, maySell, mayShare } from '../../server/licenses.js';
import { scratchDir } from './helpers.js';

const UNKNOWN = { license: 'unknown', paid_serving: 'unknown', sharing: 'unknown', conditions: [], source_url: null };
// A model whose own file declares `license`, as its facts say it.
const declaring = (license, name = 'any-name-at-all') => ({ name, facts: { license, license_source: license && 'model-file', license_lookup: null } });
const from = source => ({ source, url: null, checked_at: null });
const hub = id => ({ id, name: null, link: null });

test('a model is under the license it declares, whatever it is called', () => {
  // A name that reads like one model says nothing: only the declaration counts.
  for (const name of ['qwen2.5:0.5b', 'meta-llama/Llama-3.3-70B-Instruct', 'codestral:latest', 'x']) {
    assert.deepEqual(licenseOf(declaring(null, name)), { ...UNKNOWN, declared: null, provenance: from(null) }, name);
    const record = licenseOf(declaring(hub('mit'), name));
    assert.deepEqual([record.license, record.paid_serving, record.sharing, record.declared], ['MIT', 'allowed', 'allowed', hub('mit')], name);
  }
  const research = { id: 'other', name: 'mnpl', link: 'https://mistral.ai/licenses/MNPL-0.1.md' };
  assert.deepEqual(licenseOf(declaring(research)), {
    license: LICENSE_TERMS.mnpl.name, paid_serving: 'forbidden', sharing: 'forbidden', conditions: LICENSE_TERMS.mnpl.conditions, source_url: LICENSE_TERMS.mnpl.text_url, declared: research, provenance: from('model-file'),
  });
});

test('every license says where it was read, and one that is undeclared or unread is shared for credit and never sold', () => {
  for (const id of Object.keys(LICENSE_TERMS)) {
    const record = licenseOf(declaring(hub(id)));
    assert.deepEqual(Object.keys(record).sort(), [...Object.keys(UNKNOWN), 'declared', 'provenance'].sort(), id);
    assert.ok(PERMISSIONS.includes(record.paid_serving) && PERMISSIONS.includes(record.sharing), id);
    assert.equal(new URL(record.source_url).protocol, 'https:', id);
    assert.equal(maySell(record), record.paid_serving === 'allowed', id);
    assert.equal(mayShare(record), record.sharing !== 'forbidden', id);
  }
  for (const unread of [null, hub('other'), hub('deepseek'), { id: 'other', name: 'modified-mit', link: null }]) {
    const record = licenseOf(declaring(unread));
    assert.deepEqual([record.license, mayShare(record), maySell(record), record.declared], ['unknown', true, false, unread], JSON.stringify(unread));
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
    license: 'Mistral commercial license', paid_serving: 'allowed', sharing: 'allowed', conditions: [], source_url: 'https://example.com/terms', declared: research, provenance: from('owner'),
  });
  assert.deepEqual(licenseOf(declaring(null, 'my-model'), overrides), { ...UNKNOWN, paid_serving: 'allowed', sharing: 'allowed', declared: null, provenance: from('owner') });
  // What an override leaves out is unknown: it replaces the declared license's verdict, it does not amend it.
  assert.deepEqual(licenseOf(declaring(hub('apache-2.0'), 'qwen2.5:0.5b'), overrides), { ...UNKNOWN, sharing: 'forbidden', declared: hub('apache-2.0'), provenance: from('owner') });
  assert.deepEqual(licenseOf(declaring(research, 'mistral-large:latest'), overrides), licenseOf(declaring(research, 'mistral-large:latest')));
  // A name that is a property of every object is not an override.
  assert.equal(licenseOf(declaring(hub('mit'), 'constructor'), overrides).license, 'MIT');
});

test('every license shown says who it is taken from, and one that was looked up decides as a declared one does', () => {
  const lookup = { url: 'https://huggingface.co/api/models/someone/model/revision/abc?expand[]=cardData', checked_at: '2026-11-19T00:00:00.000Z' };
  const read = { 'model-file': null, ollama: null, 'local-card': null, 'hugging-face': lookup };
  const model = (source, license = hub('cc-by-nc-4.0')) => ({ name: 'a-model', facts: { license, license_source: source, license_lookup: read[source] } });
  const declared = licenseOf(model('model-file'));

  for (const source of Object.keys(read)) {
    const { provenance, ...verdict } = licenseOf(model(source));
    assert.deepEqual(provenance, { ...from(source), ...read[source] }, source);
    const { provenance: ignored, ...sameVerdict } = declared;
    assert.deepEqual(verdict, sameVerdict, source);
    // The owner's word outranks any of them, and is then all that is cited.
    assert.deepEqual(licenseOf(model(source), { 'a-model': { sharing: 'forbidden' } }).provenance, from('owner'), source);
  }
  assert.deepEqual(licenseOf(model(null, null)).provenance, from(null));
  assert.deepEqual([...Object.keys(read), 'owner'], LICENSE_SOURCES);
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
    await assert.rejects(loadLicenseOverrides(path), InvalidLicenseOverrides, JSON.stringify(bad));
  }
  await writeFile(path, '{');
  await assert.rejects(loadLicenseOverrides(path), InvalidLicenseOverrides);
});

test('a license that many publishers use links to its official text, not to one model that happens to carry it', () => {
  for (const id of ['apache-2.0', 'mit']) {
    assert.notEqual(new URL(LICENSE_TERMS[id].text_url).hostname, 'huggingface.co', id);
  }
});
