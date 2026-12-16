import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// A browser's localStorage, in memory: the table sorts are kept there.
const stored = new Map<string, string>();
Object.defineProperty(globalThis, 'localStorage', {
  configurable: true,
  value: { getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => void stored.set(key, String(value)), removeItem: (key: string) => void stored.delete(key) },
});

// components/data-table.ts: sortable headers and column widths.
const {
  dataTable, plainHeaderCells, headerCells, columnsGearCell, columnMenuHtml, sortOrder, sortTip, clampColumnWidth, keyedColumnWidth,
  MIN_COLUMN_WIDTH, MAX_COLUMN_WIDTH, COLUMN_STEP, tableSort, cycleTableSort, sortableHead, sortedRows, sortableTable,
  sortControl, sortPresses,
} = await pageModule('components/data-table.ts');
const { TABLE_SORTS_KEY } = await pageModule('store/storage.ts');
const { ICONS } = await pageModule('components/icon.ts');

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

test('a sortable header names its table, says "Sort by" its column, and draws a line arrow for the direction', () => {
  const columns = [{ key: 'size', label: 'Size', head: 'fit num', title: 'Weights on disk' }, { key: 'name', label: 'Name' }];
  const html = headerCells(columns, { sort: 'size', descending: true }, 'data-table-sort', 'files-table');
  assert.match(html, /<th class="fit num" aria-sort="descending"><button type="button" class="sort" data-table-sort="size" data-sort-table="files-table" data-tip="Sort by Size\. Weights on disk">/);
  assert.match(html, /data-tip="Sort by Name"/);
  assert.ok(html.includes(ICONS.arrowDown), 'descending draws the down arrow');
  assert.ok(html.includes(ICONS.arrowUp), 'an unsorted column keeps an (invisible) arrow, so its label never moves');
  assert.doesNotMatch(html, /[\u25B2\u25BC]/, 'no glyph stands in for the icon');
  assert.ok(headerCells(columns, { sort: 'size', descending: false }).includes(ICONS.arrowUp));
  assert.equal(sortTip({ key: 'rank', label: '#', name: 'Rank' }), 'Sort by Rank');
});

test('an action column stays a plain header, with no button and no aria-sort', () => {
  const html = headerCells([{ key: 'name', label: 'Name' }, { key: 'action', label: 'Action', head: 'fit', plain: true }], { sort: null, descending: false }, 'data-table-sort', 't');
  assert.equal((html.match(/<button/g) ?? []).length, 1);
  assert.match(html, /<th class="fit">Action<\/th>$/);
});

test('a table keeps its sort per viewer: ascending, descending, then natural, stored under sidecar_tables_view', () => {
  stored.clear();
  const columns = [{ key: 'name', label: 'Name', sort: row => row.name }, { key: 'size', label: 'Size', head: 'num', sort: row => row.size }, { key: 'action', label: '', plain: true }];
  const rows = [{ name: 'b', size: 10 }, { name: 'a', size: 300 }, { name: 'c', size: 2 }];
  assert.equal(TABLE_SORTS_KEY, 'sidecar_tables_view');
  assert.deepEqual(tableSort('files-table', columns), { sort: null, descending: false });
  assert.deepEqual(sortedRows('files-table', columns, rows), rows);

  assert.deepEqual(cycleTableSort('files-table', 'size'), { sort: 'size', descending: false });
  assert.deepEqual(sortedRows('files-table', columns, rows).map(row => row.size), [2, 10, 300]);
  assert.deepEqual(JSON.parse(stored.get('sidecar_tables_view')), { 'files-table': { sort: 'size', descending: false } });
  assert.match(sortableHead('files-table', columns), /aria-sort="ascending"><button[^>]*data-table-sort="size"/);

  cycleTableSort('files-table', 'size');
  assert.deepEqual(sortedRows('files-table', columns, rows).map(row => row.size), [300, 10, 2]);
  // Another table's sort is its own.
  cycleTableSort('other-table', 'name');
  assert.deepEqual(tableSort('files-table', columns), { sort: 'size', descending: true });

  cycleTableSort('files-table', 'size');
  assert.deepEqual(tableSort('files-table', columns), { sort: null, descending: false });
  assert.deepEqual(sortedRows('files-table', columns, rows), rows);
  assert.deepEqual(Object.keys(JSON.parse(stored.get('sidecar_tables_view'))), ['other-table']);
});

test('a stored sort naming a column the table no longer sorts by is the natural order', () => {
  cycleTableSort('gone-table', 'action');
  assert.deepEqual(tableSort('gone-table', [{ key: 'action', label: '', plain: true }]), { sort: null, descending: false });
  assert.deepEqual(tableSort('gone-table', [{ key: 'name', label: 'Name', sort: row => row }]), { sort: null, descending: false });
});

test('sortableTable draws the sorted rows under sortable headers, with the id its sort and widths are kept by', () => {
  stored.clear();
  const columns = [{ key: 'peer', label: 'Peer', sort: row => row.peer }, { key: 'action', label: 'Action', plain: true }];
  const draw = () => sortableTable({ id: 'peers-x', className: 'table--stack', columns, rows: [{ peer: 'zed' }, { peer: 'Amy' }], row: row => `<tr><td>${row.peer}</td><td></td></tr>` });
  assert.match(draw(), /^<table id="peers-x" class="table--stack"><thead><tr><th aria-sort="none">/);
  assert.match(draw(), /<td>zed<\/td>.*<td>Amy<\/td>/);
  cycleTableSort('peers-x', 'peer');
  assert.match(draw(), /<td>Amy<\/td>.*<td>zed<\/td>/);
  assert.match(draw(), /aria-sort="ascending"/);
});

test('the narrow sort control: "Sort by" Default order then every sortable column, and a direction button, each with a tooltip', () => {
  const choices = [{ key: 'name', label: 'Name' }, { key: 'size', label: '"><img src=x onerror=alert(1)>' }];
  const natural = sortControl('files-table', choices, { sort: null, descending: false });
  assert.match(natural, /^<div class="table-sort" role="group" aria-label="Sort the list" data-sort-control="files-table"><label class="field table-sort__field"><span>Sort by<\/span><select data-sort-choice="files-table" data-tip="[^"]+">/);
  assert.match(natural, /<option value="" selected>Default order<\/option><option value="name">Name<\/option><option value="size">/);
  assert.doesNotMatch(natural, /<img/);
  assert.match(natural, /<button type="button" class="btn btn-sm table-sort__direction" aria-label="Descending" data-tip="Choose a column to sort by first" data-sort-direction="files-table" disabled aria-pressed="false">/);
  assert.ok(natural.includes(ICONS.arrowUp));

  const ascending = sortControl('files-table', choices, { sort: 'name', descending: false });
  assert.match(ascending, /<option value="">Default order<\/option><option value="name" selected>Name<\/option>/);
  assert.match(ascending, /data-tip="Sort descending instead"[^>]*aria-pressed="false">/);
  assert.doesNotMatch(ascending, / disabled/);

  const descending = sortControl('files-table', choices, { sort: 'name', descending: true });
  assert.match(descending, /data-tip="Sort ascending instead"[^>]*aria-pressed="true">/);
  assert.ok(descending.includes(ICONS.arrowDown));

  // A sort naming a column the control does not list is the natural order.
  assert.equal(sortControl('files-table', choices, { sort: 'gone', descending: true }), natural);
  assert.equal(sortControl('plain-table', [], { sort: null, descending: false }), '', 'no control for a table with no column that sorts');
});

test('the control reaches any sort by pressing the header: a column ascending, the other direction, or the natural order', () => {
  const none = { sort: null, descending: false };
  assert.deepEqual(sortPresses(none, { sort: 'size', descending: false }), ['size']);
  assert.deepEqual(sortPresses(none, { sort: 'size', descending: true }), ['size', 'size']);
  assert.deepEqual(sortPresses({ sort: 'size', descending: false }, { sort: 'size', descending: true }), ['size']);
  assert.deepEqual(sortPresses({ sort: 'size', descending: true }, { sort: 'size', descending: false }), ['size', 'size']);
  assert.deepEqual(sortPresses({ sort: 'size', descending: true }, { sort: 'name', descending: false }), ['name']);
  assert.deepEqual(sortPresses({ sort: 'size', descending: false }, none), ['size', 'size']);
  assert.deepEqual(sortPresses({ sort: 'size', descending: true }, none), ['size']);
  assert.deepEqual(sortPresses(none, none), []);
  assert.deepEqual(sortPresses({ sort: 'name', descending: false }, { sort: 'name', descending: false }), []);
});

test('a header button names its column for the control where its label is a sign', () => {
  assert.match(headerCells([{ key: 'rank', label: '#', name: 'Rank' }], { sort: null, descending: false }, 'data-table-sort', 'board'), /data-sort-table="board" data-sort-name="Rank"/);
  assert.doesNotMatch(headerCells([{ key: 'name', label: 'Name' }], { sort: null, descending: false }), /data-sort-name/);
});
