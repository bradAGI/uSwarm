import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/data-table.ts: sortable headers and column widths.
const { dataTable, plainHeaderCells, headerCells, columnsGearCell, columnMenuHtml, sortOrder, clampColumnWidth, keyedColumnWidth, MIN_COLUMN_WIDTH, MAX_COLUMN_WIDTH, COLUMN_STEP } = await pageModule('components/data-table.ts');

test('each header is a sort button, with aria-sort on its cell', () => {
  const columns = [{ key: 'name', label: 'Name' }, { key: 'size', label: '"><img src=x onerror=alert(1)>', head: 'num' }];
  const html = headerCells(columns, { sort: 'size', descending: true });
  assert.match(html, /aria-sort="none"/);
  assert.match(html, /class="num" aria-sort="descending"/);
  assert.doesNotMatch(html, /<img/);
  assert.equal(sortOrder({ sort: 'a', descending: false }, 'a'), 'ascending');
});

test('the columns button is named and draws a line icon, not a glyph', () => {
  const html = columnsGearCell('gear');
  assert.match(html, /aria-label="Choose columns"/);
  assert.match(html, /<svg class="icon"/);
});

test('columns resize from the keyboard within their bounds', () => {
  assert.equal(keyedColumnWidth(100, 'ArrowRight'), 100 + COLUMN_STEP);
  assert.equal(keyedColumnWidth(100, 'ArrowLeft', true), 100 - COLUMN_STEP * 3);
  assert.equal(keyedColumnWidth(100, 'Enter'), null);
  assert.equal(clampColumnWidth(1), MIN_COLUMN_WIDTH);
  assert.equal(clampColumnWidth(10_000), MAX_COLUMN_WIDTH);
});

test('the columns menu is a menu of checkbox items, those always shown fixed, then a reset item', () => {
  const columns = [{ key: 'name', label: 'Name', always: true }, { key: 'size', label: 'Size' }];
  const html = columnMenuHtml(columns, [columns[0]], 'column', 'data-reset-columns');
  assert.equal((html.match(/role="menuitemcheckbox"/g) ?? []).length, 2);
  assert.match(html, / data-column="name" checked disabled/);
  assert.match(html, /role="menuitem" data-reset-columns data-tip="[^"]+">Reset to default columns</);
});

test('a plain table: header labels and titles escaped, then the rows as drawn', () => {
  const head = plainHeaderCells([{ label: 'Model' }, { label: 'In & out', head: 'fit num', title: 'Per "million"' }]);
  assert.equal(head, '<th>Model</th><th class="fit num" data-tip="Per &quot;million&quot;">In &amp; out</th>');
  assert.equal(dataTable({ head, body: '<tr><td>x</td></tr>', className: 'engine-table' }),
    `<table class="engine-table"><thead><tr>${head}</tr></thead><tbody><tr><td>x</td></tr></tbody></table>`);
});
