import { test } from 'node:test';
import assert from 'node:assert/strict';

import { MAX_PRESET_NAME, MAX_PRESET_TEXT, MAX_PRESETS, storedPresets, withPreset, withoutPreset } from '../../../src/shared/ui/system-presets.ts';

test('a preset is saved under its name, replacing one of the same name in any case', () => {
  let presets = withPreset([], ' Terse ', 'Be brief.');
  assert.deepEqual(presets, [{ name: 'Terse', text: 'Be brief.' }]);
  presets = withPreset(presets, 'Pirate', 'Talk like a pirate.');
  presets = withPreset(presets, 'terse', 'Be very brief.');
  assert.deepEqual(presets, [{ name: 'terse', text: 'Be very brief.' }, { name: 'Pirate', text: 'Talk like a pirate.' }]);
  assert.deepEqual(withoutPreset(presets, 'Pirate'), [{ name: 'terse', text: 'Be very brief.' }]);
});

test('a preset past its limits is refused', () => {
  assert.equal(withPreset([], '  ', 'x'), null);
  assert.equal(withPreset([], 'x'.repeat(MAX_PRESET_NAME + 1), 'x'), null);
  assert.equal(withPreset([], 'long', 'x'.repeat(MAX_PRESET_TEXT + 1)), null);
  const full = Array.from({ length: MAX_PRESETS }, (_, i) => ({ name: `p${i}`, text: '' }));
  assert.equal(withPreset(full, 'one more', 'x'), null);
  assert.equal(withPreset(full, 'P3', 'x')[3].text, 'x');
});

test('stored presets keep only valid ones, once a name, within the limit', () => {
  assert.deepEqual(storedPresets(null), []);
  assert.deepEqual(storedPresets('x'), []);
  assert.deepEqual(storedPresets([{ name: 'a', text: '1', extra: true }, { name: 'A', text: '2' }, { name: '', text: '3' }, { name: 'b' }, null]), [{ name: 'a', text: '1' }]);
  assert.equal(storedPresets(Array.from({ length: MAX_PRESETS + 5 }, (_, i) => ({ name: `p${i}`, text: '' }))).length, MAX_PRESETS);
});
