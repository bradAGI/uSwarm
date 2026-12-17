import { test } from 'node:test';
import assert from 'node:assert/strict';

import { KEPT_SETTINGS, SETTINGS_FILE_FORMAT, SETTINGS_FILE_VERSION, changedValueText, readSettingsFile, resetSettings, settingsChanges, settingsFile } from '../../../src/shared/ui/settings-file.ts';

const CURRENT = { nickname: 'ada', engines: ['http://127.0.0.1:8080'], own_machines: ['a'.repeat(32)], max_tokens: 512, model_base_prices: { b: { output: 2, input: 1 } }, peer_images: false };

test('a file holds every setting but engine keys, Hugging Face tokens and paired machines', () => {
  const file = settingsFile({ ...CURRENT, engine_keys: { 'http://x': 'sk-1' }, hf_token: 'hf_secret' }, Date.UTC(2026, 11, 16));
  assert.equal(file.format, SETTINGS_FILE_FORMAT);
  assert.equal(file.version, SETTINGS_FILE_VERSION);
  assert.equal(file.exported_at, '2026-12-16T00:00:00.000Z');
  assert.deepEqual(Object.keys(file.settings).sort(), ['engines', 'max_tokens', 'model_base_prices', 'nickname', 'peer_images']);
  assert.ok(KEPT_SETTINGS.includes('engine_keys'));
  assert.ok(KEPT_SETTINGS.includes('hf_token'));
});

test('a file read back keeps only settings this node has, names what it leaves out, and refuses what is not a settings file', () => {
  const text = JSON.stringify(settingsFile({ ...CURRENT, nickname: 'bob', engine_keys: { x: 'y' }, not_a_setting: 1 }));
  const { settings, ignored } = readSettingsFile(text, CURRENT);
  assert.equal(settings.nickname, 'bob');
  assert.deepEqual(ignored, ['not_a_setting']);
  // A bare object of settings is read too; what is kept out is named.
  assert.deepEqual(readSettingsFile('{"max_tokens":64,"engine_keys":{},"own_machines":[]}', CURRENT), { settings: { max_tokens: 64 }, ignored: ['engine_keys', 'own_machines'] });
  for (const [bad, reason] of [['not json', /not JSON/], ['[1]', /does not hold settings/], ['{"format":"other"}', /not a µSwarm settings file/], [`{"format":"${SETTINGS_FILE_FORMAT}","version":9,"settings":{}}`, /version 9/], [`{"format":"${SETTINGS_FILE_FORMAT}","version":1,"settings":[]}`, /does not hold settings/]]) {
    assert.throws(() => readSettingsFile(bad as string, CURRENT), reason as RegExp);
  }
});

test('the changes are the settings whose value differs, by name, and object keys in another order are no change', () => {
  const next = { nickname: 'bob', max_tokens: 512, model_base_prices: { b: { input: 1, output: 2 } }, peer_images: true };
  assert.deepEqual(settingsChanges(CURRENT, next), [{ key: 'nickname', from: 'ada', to: 'bob' }, { key: 'peer_images', from: false, to: true }]);
  assert.deepEqual(settingsChanges(CURRENT, {}), []);
});

test('a reset puts back the defaults of the settings this node has, never what is kept out', () => {
  const defaults = { nickname: '', engines: [], own_machines: [], engine_keys: {}, max_tokens: 1024, removed: 1 };
  assert.deepEqual(resetSettings(defaults, CURRENT), { nickname: '', engines: [], max_tokens: 1024 });
  assert.deepEqual(settingsChanges(CURRENT, resetSettings(defaults, CURRENT)).map(change => change.key), ['engines', 'max_tokens', 'nickname']);
});

test('a changed value reads as JSON, cut short when long', () => {
  assert.equal(changedValueText('ada'), '"ada"');
  assert.equal(changedValueText({ b: 1, a: 2 }), '{"a":2,"b":1}');
  assert.equal(changedValueText(undefined), 'null');
  assert.equal(changedValueText('x'.repeat(100), 10), `"${'x'.repeat(8)}…`);
});
