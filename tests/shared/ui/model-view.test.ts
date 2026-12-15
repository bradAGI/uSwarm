import { test } from 'node:test';
import assert from 'node:assert/strict';

import { restoredColumns } from '../../../src/shared/ui/model-view.ts';

const COLUMNS = ['name', 'runs', 'format', 'quant', 'size', 'license'];
const DEFAULTS = ['name', 'runs', 'quant', 'license'];

test('a viewer with no stored layout sees the default columns, and every column is known from then on', () => {
  for (const saved of [null, {}, { columns: 'name' }]) assert.deepEqual(restoredColumns(saved, COLUMNS, DEFAULTS), { columns: DEFAULTS, known: COLUMNS });
});

test('a default column added after a layout was stored shows, while the columns its viewer hid stay hidden', () => {
  const saved = { columns: ['name', 'size'], known: ['name', 'runs', 'format', 'size', 'license'] };
  assert.deepEqual(restoredColumns(saved, COLUMNS, DEFAULTS), { columns: ['name', 'size', 'quant'], known: COLUMNS });
});

test('a column added after a layout was stored that is not shown by default stays hidden', () => {
  const saved = { columns: ['name', 'runs', 'quant', 'license'], known: ['name', 'runs', 'quant', 'license'] };
  assert.deepEqual(restoredColumns(saved, COLUMNS, DEFAULTS).columns, ['name', 'runs', 'quant', 'license']);
});

test('a layout stored before layouts recorded their columns gets back the default columns it does not show, and nothing else', () => {
  assert.deepEqual(restoredColumns({ columns: ['name', 'runs', 'size', 'license'] }, COLUMNS, DEFAULTS), { columns: ['name', 'runs', 'size', 'license', 'quant'], known: COLUMNS });
});

test('a column this version does not have is dropped from a layout', () => {
  assert.deepEqual(restoredColumns({ columns: ['name', 'gone', 'runs'], known: [...COLUMNS, 'gone'] }, COLUMNS, DEFAULTS).columns, ['name', 'runs']);
});

test('a layout restored and stored again is restored the same: what the viewer chose holds for good', () => {
  const layouts = [{ columns: ['name'] }, { columns: ['name', 'size'], known: ['name', 'size'] }, { columns: [], known: COLUMNS }, { columns: COLUMNS }];
  for (const saved of layouts) {
    const once = restoredColumns(saved, COLUMNS, DEFAULTS);
    assert.deepEqual(restoredColumns(once, COLUMNS, DEFAULTS), once);
  }
});
