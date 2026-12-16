import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  DISCOVER_COLUMNS, FILES_COLUMNS, LEADERBOARD_COLUMNS, WANTED_COLUMNS,
  compareValues, isEmptyValue, nextSort, numberSort, rankSort, restoredSort, sortColumn, sortedBy, textSort, timeSort,
} from '../../../src/shared/ui/table-sort.ts';

test('sortedBy keeps null/undefined values last in both ascending and descending orders', () => {
  const rows = [
    { repo: 'swarm/only', downloads: null, likes: null },
    { repo: 'org/alpha', downloads: 500, likes: 10 },
    { repo: 'org/beta', downloads: 2000, likes: 40 },
    { repo: 'org/gamma', downloads: 100, likes: 5 },
  ];
  const dlCol = DISCOVER_COLUMNS.find(c => c.key === 'downloads');

  const desc = sortedBy(rows, dlCol, true).map(r => r.repo);
  assert.deepEqual(desc, ['org/beta', 'org/alpha', 'org/gamma', 'swarm/only']);

  const asc = sortedBy(rows, dlCol, false).map(r => r.repo);
  assert.deepEqual(asc, ['org/gamma', 'org/alpha', 'org/beta', 'swarm/only']);
});

test('Discover Source sorts Swarm P2P copies first, most peers first, then Hugging Face repositories, gated ones last', () => {
  const rows = [
    { repo: 'hf/a', swarm_downloadable: false, gated: false, swarm_peers: 0 },
    { repo: 'hf/gated', swarm_downloadable: false, gated: true, swarm_peers: 0 },
    { repo: 'swarm/one', swarm_downloadable: true, gated: false, swarm_peers: 1 },
    { repo: 'swarm/five', swarm_downloadable: true, gated: false, swarm_peers: 5 },
  ];
  const srcCol = DISCOVER_COLUMNS.find(c => c.key === 'source');
  assert.deepEqual(
    sortedBy(rows, srcCol, false).map(r => r.repo),
    ['swarm/five', 'swarm/one', 'hf/a', 'hf/gated'],
  );
  assert.deepEqual(
    sortedBy(rows, srcCol, true).map(r => r.repo),
    ['hf/gated', 'hf/a', 'swarm/one', 'swarm/five'],
  );
});

test('every header cycles the same way: ascending, descending, then the natural order', () => {
  let view = { sort: null, descending: false };
  view = nextSort(view, 'downloads');
  assert.deepEqual(view, { sort: 'downloads', descending: false });
  view = nextSort(view, 'downloads');
  assert.deepEqual(view, { sort: 'downloads', descending: true });
  view = nextSort(view, 'downloads');
  assert.deepEqual(view, { sort: null, descending: false });

  // Another column starts again at ascending, whatever the last one was doing.
  view = nextSort({ sort: 'downloads', descending: true }, 'name');
  assert.deepEqual(view, { sort: 'name', descending: false });
  assert.deepEqual(nextSort(null, 'name'), { sort: 'name', descending: false });
});

test('Files sort by size, Wanted by how many want it, the Leaderboard by peer name, and numbers in names in numeric order', () => {
  const files = [
    { name: 'b.gguf', size: 100 },
    { name: 'a.gguf', size: 500 },
    { name: 'c.gguf', size: 250 },
  ];
  const sizeCol = FILES_COLUMNS.find(c => c.key === 'size');
  assert.deepEqual(sortedBy(files, sizeCol, true).map(f => f.name), ['a.gguf', 'c.gguf', 'b.gguf']);

  const wanted = [
    { name: 'b', peers: 1, asked_here: false, requests: 2, last_asked: 100, served_by: 0 },
    { name: 'a', peers: 1, asked_here: true, requests: 5, last_asked: 200, served_by: 1 },
  ];
  const wantedCol = WANTED_COLUMNS.find(c => c.key === 'wanted_by');
  assert.deepEqual(sortedBy(wanted, wantedCol, true).map(w => w.name), ['a', 'b']);

  const lb = [
    { rank: 1, label: 'Zed', reached: 500, served: 100, used: 20 },
    { rank: 2, label: 'Amy', reached: 200, served: 900, used: 10 },
  ];
  const peerCol = LEADERBOARD_COLUMNS.find(c => c.key === 'peer');
  assert.deepEqual(sortedBy(lb, peerCol, false).map(r => r.label), ['Amy', 'Zed']);
  assert.equal(compareValues('file2', 'file10') < 0, true);
});

test('Discover Seeds and Leechers columns sort as numbers with nulls last', () => {
  const rows = [
    { repo: 'org/none', seeders: null, leechers: null },
    { repo: 'org/low', seeders: 2, leechers: 5 },
    { repo: 'org/high', seeders: 14, leechers: 1 },
    { repo: 'org/zero', seeders: 0, leechers: 0 },
  ];
  const seedCol = DISCOVER_COLUMNS.find(c => c.key === 'seeders');
  const leechCol = DISCOVER_COLUMNS.find(c => c.key === 'leechers');
  assert.deepEqual(sortedBy(rows, seedCol, true).map(r => r.repo), ['org/high', 'org/low', 'org/zero', 'org/none']);
  assert.deepEqual(sortedBy(rows, leechCol, true).map(r => r.repo), ['org/low', 'org/high', 'org/zero', 'org/none']);
});

test('numbers sort as numbers, never by their formatted text', () => {
  const column = { key: 'size', sort: row => numberSort(row.bytes) };
  const rows = [{ id: 'a', bytes: 9e9 }, { id: 'b', bytes: 120e6 }, { id: 'c', bytes: '1000' }, { id: 'd', bytes: 2 }];
  // As text "9e9" < "120..." would be wrong; as numbers the order is by size.
  assert.deepEqual(sortedBy(rows, column).map(row => row.id), ['d', 'c', 'b', 'a']);
  assert.deepEqual(sortedBy(rows, column, true).map(row => row.id), ['a', 'b', 'c', 'd']);
  assert.equal(numberSort('12.5'), 12.5);
  assert.equal(numberSort(10n), 10n);
  for (const empty of [null, undefined, '', 'n/a', Number.NaN, Infinity, true]) assert.equal(numberSort(empty), null, String(empty));
  // Credits in base units can pass a float's exact range: BigInt compares exactly.
  assert.ok(compareValues(9007199254740993n, 9007199254740992n) > 0);
});

test('text sorts case-insensitively and naturally, trimmed, an empty text being empty', () => {
  const column = { key: 'name', sort: row => textSort(row.name) };
  const rows = [{ name: 'model-10' }, { name: 'Model-9' }, { name: '  alpha' }, { name: '' }, { name: 'BETA' }, { name: null }];
  assert.deepEqual(sortedBy(rows, column).map(row => row.name), ['  alpha', 'BETA', 'Model-9', 'model-10', '', null]);
  assert.deepEqual(sortedBy(rows, column, true).map(row => row.name), ['model-10', 'Model-9', 'BETA', '  alpha', '', null]);
  assert.equal(textSort('  '), null);
  assert.equal(textSort(42), '42');
});

test('dates and times sort by their moment, not their text', () => {
  const column = { key: 'when', sort: row => timeSort(row.when) };
  const rows = [
    { id: 'march', when: '2026-03-02T10:00:00Z' },
    { id: 'none', when: null },
    { id: 'december', when: Date.parse('2026-12-01T00:00:00Z') },
    { id: 'january', when: new Date('2026-01-15T00:00:00Z') },
    { id: 'bad', when: 'yesterday-ish' },
  ];
  assert.deepEqual(sortedBy(rows, column).map(row => row.id), ['january', 'march', 'december', 'none', 'bad']);
  assert.deepEqual(sortedBy(rows, column, true).map(row => row.id), ['december', 'march', 'january', 'none', 'bad']);
  assert.equal(timeSort('2026-12-15'), Date.parse('2026-12-15'));
});

test('a status column sorts by its meaning, unknown states after known ones and empty last', () => {
  const order = rankSort(['Running', 'starting', 'ready']);
  const column = { key: 'status', sort: row => order(row.status) };
  const rows = [{ status: 'ready' }, { status: 'mystery' }, { status: '' }, { status: 'RUNNING' }, { status: 'starting' }];
  assert.deepEqual(sortedBy(rows, column).map(row => row.status), ['RUNNING', 'starting', 'ready', 'mystery', '']);
  assert.deepEqual(sortedBy(rows, column, true).map(row => row.status), ['mystery', 'ready', 'starting', 'RUNNING', '']);
});

test('empty values stay last in both directions, and ties keep the natural order', () => {
  assert.equal(isEmptyValue(''), true);
  assert.equal(isEmptyValue('   '), true);
  assert.equal(isEmptyValue(0), false);
  assert.equal(isEmptyValue(false), false);
  const column = { key: 'n', sort: row => row.n };
  const rows = [{ id: 1, n: 5 }, { id: 2, n: null }, { id: 3, n: 5 }, { id: 4, n: 1 }, { id: 5, n: undefined }];
  assert.deepEqual(sortedBy(rows, column).map(row => row.id), [4, 1, 3, 2, 5]);
  assert.deepEqual(sortedBy(rows, column, true).map(row => row.id), [1, 3, 4, 2, 5]);
});

test('with no sort, or a column that does not sort, the rows keep their natural order', () => {
  const rows = [{ id: 'b' }, { id: 'a' }];
  assert.deepEqual(sortedBy(rows, undefined), rows);
  assert.deepEqual(sortedBy(rows, { key: 'action', plain: true }), rows);
  assert.notEqual(sortedBy(rows, undefined), rows, 'a copy, never the array itself');
  assert.deepEqual(sortedBy(null, undefined), []);
});

test('a stored sort is kept only while it names a column that sorts', () => {
  const columns = [{ key: 'name', sort: row => row.name }, { key: 'action', plain: true }];
  assert.deepEqual(restoredSort({ sort: 'name', descending: true }, columns), { sort: 'name', descending: true });
  assert.deepEqual(restoredSort({ sort: 'name', descending: 'yes' }, columns), { sort: 'name', descending: false });
  assert.deepEqual(restoredSort({ sort: 'action', descending: true }, columns), { sort: null, descending: false });
  assert.deepEqual(restoredSort({ sort: 'gone', descending: true }, columns), { sort: null, descending: false });
  assert.deepEqual(restoredSort(null, columns), { sort: null, descending: false });
  assert.deepEqual(restoredSort('junk', columns), { sort: null, descending: false });
  assert.equal(sortColumn(columns, { sort: 'name' }), columns[0]);
  assert.equal(sortColumn(columns, { sort: 'action' }), undefined);
});
