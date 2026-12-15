import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  DISCOVER_COLUMNS, DISCOVER_DESCENDING_FIRST,
  FILES_COLUMNS, FILES_DESCENDING_FIRST,
  LEADERBOARD_COLUMNS, WANTED_COLUMNS,
  compareValues, nextSort, sortedBy,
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

test('nextSort uses descending-first for numeric metrics and toggles ascending/descending on repeat clicks', () => {
  let view = { sort: null, descending: false };
  view = nextSort(view, 'downloads', DISCOVER_DESCENDING_FIRST);
  assert.deepEqual(view, { sort: 'downloads', descending: true });

  view = nextSort(view, 'downloads', DISCOVER_DESCENDING_FIRST);
  assert.deepEqual(view, { sort: 'downloads', descending: false });

  view = nextSort(view, 'downloads', DISCOVER_DESCENDING_FIRST);
  assert.deepEqual(view, { sort: 'downloads', descending: true });

  // Switching to a text column starts ascending, then toggles descending.
  view = nextSort(view, 'name', DISCOVER_DESCENDING_FIRST);
  assert.deepEqual(view, { sort: 'name', descending: false });

  view = nextSort(view, 'name', DISCOVER_DESCENDING_FIRST);
  assert.deepEqual(view, { sort: 'name', descending: true });
});

test('Files sort by size, Wanted by how many want it, the Leaderboard by peer name, and numbers in names in numeric order', () => {
  const files = [
    { name: 'b.gguf', size: 100 },
    { name: 'a.gguf', size: 500 },
    { name: 'c.gguf', size: 250 },
  ];
  const sizeCol = FILES_COLUMNS.find(c => c.key === 'size');
  assert.deepEqual(sortedBy(files, sizeCol, true).map(f => f.name), ['a.gguf', 'c.gguf', 'b.gguf']);
  assert.equal(FILES_DESCENDING_FIRST.has('size'), true);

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

test('Discover Seeds and Leechers columns sort descending-first with nulls last', () => {
  assert.equal(DISCOVER_DESCENDING_FIRST.has('seeders'), true);
  assert.equal(DISCOVER_DESCENDING_FIRST.has('leechers'), true);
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
