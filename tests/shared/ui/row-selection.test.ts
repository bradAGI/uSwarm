// Choosing several rows with clicks, Ctrl clicks and Shift clicks (src/shared/ui/row-selection.ts).
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { clickedSelection, shownSelection } from '../../../src/shared/ui/row-selection.ts';

const ORDER = ['a', 'b', 'c', 'd', 'e'];
const NONE = { keys: [], anchor: null };

test('a click chooses one row, a Ctrl click adds or takes one away', () => {
  const one = clickedSelection(NONE, ORDER, 'b');
  assert.deepEqual(one, { keys: ['b'], anchor: 'b' });
  const two = clickedSelection(one, ORDER, 'd', { toggle: true });
  assert.deepEqual(two, { keys: ['b', 'd'], anchor: 'd' });
  assert.deepEqual(clickedSelection(two, ORDER, 'b', { toggle: true }), { keys: ['d'], anchor: 'b' });
});

test('a Shift click chooses the rows from the last one clicked, in either direction', () => {
  const start = clickedSelection(NONE, ORDER, 'b');
  assert.deepEqual(clickedSelection(start, ORDER, 'd', { range: true }), { keys: ['b', 'c', 'd'], anchor: 'b' });
  assert.deepEqual(clickedSelection({ keys: ['d'], anchor: 'd' }, ORDER, 'a', { range: true }), { keys: ['a', 'b', 'c', 'd'], anchor: 'd' });
  // With Ctrl as well, the range is added to what was chosen.
  assert.deepEqual(clickedSelection({ keys: ['e'], anchor: 'a' }, ORDER, 'b', { range: true, toggle: true }), { keys: ['a', 'b', 'e'], anchor: 'a' });
  // With no row clicked before, Shift chooses the one row.
  assert.deepEqual(clickedSelection(NONE, ORDER, 'c', { range: true }), { keys: ['c'], anchor: 'c' });
});

test('rows no longer shown leave the selection', () => {
  assert.deepEqual(shownSelection({ keys: ['a', 'z'], anchor: 'z' }, ORDER), { keys: ['a'], anchor: null });
});
