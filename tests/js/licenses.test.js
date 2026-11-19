// What a model's license allows: read from the license the model declares, and replaced by
// what its owner states. The table of licenses itself is checked in model-facts.test.js.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { LICENSE_TERMS, PERMISSIONS } from '../../server/license-terms.js';
import { InvalidLicenseOverrides, licenseOf, loadLicenseOverrides, maySell, mayShare } from '../../server/licenses.js';
import { scratchDir } from './helpers.js';

const UNKNOWN = { license: 'unknown', paid_serving: 'unknown', sharing: 'unknown', conditions: [], source_url: null };
const declaring = (license, name = 'any-name-at-all') => ({ name, facts: { license } });
const hub = id => ({ id, name: null, link: null });

test('a model is under the license it declares, whatever it is called', () => {
  // A name that reads like one model says nothing: only the declaration counts.
  for (const name of ['qwen2.5:0.5b', 'meta-llama/Llama-3.3-70B-Instruct', 'codestral:latest', 'x']) {
    assert.deepEqual(licenseOf(declaring(null, name)), { ...UNKNOWN, declared: null }, name);
    const record = licenseOf(declaring(hub('mit'), name));
    assert.deepEqual([record.license, record.paid_serving, record.sharing, record.declared], ['MIT', 'allowed', 'allowed', hub('mit')], name);
  }
  const research = { id: 'other', name: 'mnpl', link: 'https://mistral.ai/licenses/MNPL-0.1.md' };
  assert.deepEqual(licenseOf(declaring(research)), {
    license: LICENSE_TERMS.mnpl.name, paid_serving: 'forbidden', sharing: 'forbidden', conditions: LICENSE_TERMS.mnpl.conditions, source_url: LICENSE_TERMS.mnpl.text_url, declared: research,
  });
});

test('every license says where it was read, and one that is undeclared or unread is shared for credit and never sold', () => {
  for (const id of Object.keys(LICENSE_TERMS)) {
    const record = licenseOf(declaring(hub(id)));
    assert.deepEqual(Object.keys(record).sort(), [...Object.keys(UNKNOWN), 'declared'].sort(), id);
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
    license: 'Mistral commercial license', paid_serving: 'allowed', sharing: 'allowed', conditions: [], source_url: 'https://example.com/terms', declared: research,
  });
  assert.deepEqual(licenseOf(declaring(null, 'my-model'), overrides), { ...UNKNOWN, paid_serving: 'allowed', sharing: 'allowed', declared: null });
  // What an override leaves out is unknown: it replaces the declared license's verdict, it does not amend it.
  assert.deepEqual(licenseOf(declaring(hub('apache-2.0'), 'qwen2.5:0.5b'), overrides), { ...UNKNOWN, sharing: 'forbidden', declared: hub('apache-2.0') });
  assert.deepEqual(licenseOf(declaring(research, 'mistral-large:latest'), overrides), licenseOf(declaring(research, 'mistral-large:latest')));
  // A name that is a property of every object is not an override.
  assert.equal(licenseOf(declaring(hub('mit'), 'constructor'), overrides).license, 'MIT');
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
