// Pure table sorting helpers shared across Discover, Wanted, Leaderboard, Activity, and Files tables.

const isEmpty = value => value === null || value === undefined || (typeof value === 'number' && Number.isNaN(value));

export function compareValues(a, b) {
  if (a === b) return 0;
  if (Array.isArray(a) && Array.isArray(b)) {
    const len = Math.min(a.length, b.length);
    for (let i = 0; i < len; i++) {
      const diff = compareValues(a[i], b[i]);
      if (diff !== 0) return diff;
    }
    return a.length - b.length;
  }
  if (typeof a === 'number' && typeof b === 'number') return a - b;
  if (typeof a === 'boolean' && typeof b === 'boolean') return Number(a) - Number(b);
  return String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: 'base' });
}

// Stable sort that always keeps null/undefined values at the bottom in both directions.
export function sortedBy(rows, column, descending = false) {
  if (!column || !Array.isArray(rows) || rows.length <= 1) return Array.isArray(rows) ? [...rows] : [];
  const dir = descending ? -1 : 1;
  return rows
    .map((row, index) => ({ row, index, value: column.sort(row) }))
    .sort((left, right) => {
      const leftEmpty = isEmpty(left.value);
      const rightEmpty = isEmpty(right.value);
      if (leftEmpty && rightEmpty) return left.index - right.index;
      if (leftEmpty) return 1;
      if (rightEmpty) return -1;
      const diff = compareValues(left.value, right.value);
      return diff !== 0 ? diff * dir : left.index - right.index;
    })
    .map(entry => entry.row);
}

// Advances sort state when a column header is clicked:
// first click uses natural direction (descending for numeric metrics, ascending for text),
// second click reverses direction. When `allowReset` is true, a third click returns to default order.
export function nextSort(view, key, descendingFirst = new Set(), allowReset = false) {
  const firstDesc = descendingFirst.has(key);
  if (view.sort !== key) return { sort: key, descending: firstDesc };
  if (view.descending === firstDesc) return { sort: key, descending: !firstDesc };
  if (allowReset) return { sort: null, descending: false };
  return { sort: key, descending: firstDesc };
}

export const FORMAT_LABELS = {
  gguf: 'GGUF',
  mlx: 'MLX',
  safetensors: 'Safetensors',
  lora: 'LoRA',
  rad: 'RAD',
  other: 'Other',
};

export const DISCOVER_COLUMNS = [
  { key: 'name', label: 'Model', sort: item => (item.repo ?? item.name ?? '').toLowerCase() },
  {
    key: 'source',
    label: 'Source',
    head: 'fit',
    sort: item => [item.swarm_downloadable ? 0 : item.pirateface ? 1 : item.gated ? 3 : 2, -(item.seeders ?? item.swarm_peers ?? 0)],
  },
  { key: 'format', label: 'Format', head: 'fit', sort: item => FORMAT_LABELS[item.format] ?? item.format ?? '' },
  { key: 'seeders', label: 'Seeds', head: 'fit num', title: 'Live BitTorrent seeders + connected µSwarm peers', sort: item => item.seeders ?? null },
  { key: 'leechers', label: 'Leechers', head: 'fit num', title: 'Live BitTorrent peers currently downloading', sort: item => item.leechers ?? null },
  { key: 'license', label: 'License', head: 'fit wide', sort: item => item.license || null },
  { key: 'downloads', label: 'Downloads', head: 'fit num wide', sort: item => item.downloads ?? null },
  { key: 'likes', label: 'Likes', head: 'fit num wide', sort: item => item.likes ?? null },
];
export const DISCOVER_DESCENDING_FIRST = new Set(['seeders', 'leechers', 'downloads', 'likes']);

export const FILES_COLUMNS = [
  { key: 'name', label: 'File', sort: file => file.name },
  { key: 'size', label: 'Size', head: 'fit num', sort: file => file.size ?? null },
];
export const FILES_DESCENDING_FIRST = new Set(['size']);

export const WANTED_COLUMNS = [
  { key: 'name', label: 'Model', title: 'What those who want it call it', sort: m => (m.name ?? m.model_id ?? '').toLowerCase() },
  { key: 'wanted_by', label: 'Wanted by', head: 'fit num', title: 'Distinct peers that asked your node for it or say they want it', sort: m => (m.peers ?? 0) + (m.asked_here ? 1 : 0) },
  { key: 'requests', label: 'Asked here', head: 'fit num wide', title: 'Requests for it that reached your node', sort: m => m.requests ?? 0 },
  { key: 'last_asked', label: 'Last asked', head: 'fit wide', sort: m => m.last_asked ?? 0 },
  { key: 'served_by', label: 'Served by', head: 'fit num wide', title: 'Peers that serve it now', sort: m => m.served_by ?? 0 },
];
export const WANTED_DESCENDING_FIRST = new Set(['wanted_by', 'requests', 'last_asked', 'served_by']);

export const LEADERBOARD_COLUMNS = [
  { key: 'rank', label: '#', head: 'fit num', sort: row => row.rank },
  { key: 'peer', label: 'Peer', sort: row => row.label.toLowerCase() },
  { key: 'reached', label: 'Reached you (ratio)', head: 'fit num', title: 'Service that reached you directly or through peers you used, in ratio units', sort: row => row.reached },
  { key: 'served', label: 'Shared (ratio)', head: 'fit num', title: 'Total ratio units shared with peers', sort: row => row.served },
  { key: 'used', label: 'Used (ratio)', head: 'fit num', title: 'Total ratio units used from peers', sort: row => row.used },
];
export const LEADERBOARD_DESCENDING_FIRST = new Set(['reached', 'served', 'used']);

export const ACTIVITY_COLUMNS = [
  { key: 'label', label: 'Item', sort: row => row.label.toLowerCase() },
  { key: 'served', label: 'Shared (ratio)', head: 'fit num', sort: row => row.served },
  { key: 'used', label: 'Used (ratio)', head: 'fit num', sort: row => row.used },
  { key: 'received', label: 'Received (USDC)', head: 'fit num wide', sort: row => row.received ?? 0 },
  { key: 'paid', label: 'Paid (USDC)', head: 'fit num wide', sort: row => row.paid ?? 0 },
];
export const ACTIVITY_DESCENDING_FIRST = new Set(['served', 'used', 'received', 'paid']);
