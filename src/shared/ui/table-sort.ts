// How the page's tables sort, as pure rules every table shares (src/page/components/data-table.ts
// draws the headers): one comparator, `compareValues`; one stable sort that keeps empty values last
// in both directions, `sortedBy`; one cycle of a header's presses, `nextSort`; and what a column
// sorts by, from the value its cell shows (`textSort`, `numberSort`, `timeSort`, `rankSort`).
// A column is `{ key, label, sort: row => value }`; one without `sort` (marked `plain`) does not sort.

// Nothing to sort by: null, undefined, NaN, or text that is empty once trimmed.
export const isEmptyValue = value => value === null || value === undefined
  || (typeof value === 'number' && Number.isNaN(value))
  || (typeof value === 'string' && value.trim() === '');

// Numbers as numbers, booleans false first, arrays item by item, and anything else as text
// compared case-insensitively and naturally ("file2" before "file10").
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
  if (typeof a === 'bigint' && typeof b === 'bigint') return a < b ? -1 : a > b ? 1 : 0;
  if (typeof a === 'boolean' && typeof b === 'boolean') return Number(a) - Number(b);
  return String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: 'base' });
}

// The rows in the column's order, stable, with empty values last whichever the direction. With no
// column (or one that does not sort) the rows keep the order they came in: the table's natural order.
export function sortedBy(rows, column, descending = false) {
  if (!Array.isArray(rows)) return [];
  if (typeof column?.sort !== 'function' || rows.length <= 1) return [...rows];
  const dir = descending ? -1 : 1;
  return rows
    .map((row, index) => ({ row, index, value: column.sort(row) }))
    .sort((left, right) => {
      const leftEmpty = isEmptyValue(left.value);
      const rightEmpty = isEmptyValue(right.value);
      if (leftEmpty && rightEmpty) return left.index - right.index;
      if (leftEmpty) return 1;
      if (rightEmpty) return -1;
      const diff = compareValues(left.value, right.value);
      return diff !== 0 ? diff * dir : left.index - right.index;
    })
    .map(entry => entry.row);
}

// A press on a column's header: a new column sorts ascending, a second press descending, and a
// third returns the table to its natural order. Every table in the page cycles the same way.
export function nextSort(view, key) {
  if (view?.sort !== key) return { sort: key, descending: false };
  if (!view.descending) return { sort: key, descending: true };
  return { sort: null, descending: false };
}

// The column a view sorts by among `columns`, or undefined when it names none that sorts.
export const sortColumn = (columns, view) =>
  view?.sort ? columns.find(column => column.key === view.sort && typeof column.sort === 'function' && !column.plain) : undefined;

// A stored sort, kept only when it names a column of `columns` that sorts; else the natural order.
export function restoredSort(saved, columns) {
  return sortColumn(columns, saved) ? { sort: saved.sort, descending: saved.descending === true } : { sort: null, descending: false };
}

// What a column sorts by, from the raw value behind its cell (never the formatted text):
// text, trimmed (an empty text is empty);
export const textSort = value => (value === null || value === undefined ? null : String(value).trim() || null);
// a number, sizes, counts, credits in base units and speeds alike (anything else is empty);
export function numberSort(value) {
  if (typeof value === 'bigint') return value;
  if (value === null || value === undefined || value === '' || typeof value === 'boolean') return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}
// a moment, by its time: milliseconds, or a date in text (`2026-12-15`, ISO, or what Date reads);
export function timeSort(value) {
  if (value instanceof Date) return numberSort(value.getTime());
  if (typeof value === 'number') return numberSort(value);
  if (typeof value !== 'string' || !value.trim()) return null;
  const time = Date.parse(value);
  return Number.isFinite(time) ? time : null;
}
// a state, by its place in `order` (first sorts first), case-insensitively; one not in the order
// after every one that is, and none empty.
export function rankSort(order) {
  const places = new Map(order.map((state, index) => [String(state).toLowerCase(), index]));
  return value => {
    if (isEmptyValue(value)) return null;
    return places.get(String(value).toLowerCase()) ?? order.length;
  };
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
    sort: item => [item.swarm_downloadable ? 0 : item.gated ? 2 : 1, -(item.swarm_peers ?? 0)],
  },
  { key: 'format', label: 'Format', head: 'fit', sort: item => FORMAT_LABELS[item.format] ?? item.format ?? '' },
  { key: 'peers', label: 'Peers', head: 'fit num', title: 'Connected µSwarm peers seeding this model', sort: item => (item.swarm_downloadable ? (item.swarm_peers ?? 1) : null) },
  { key: 'license', label: 'License', head: 'fit wide', sort: item => item.license || null },
  { key: 'downloads', label: 'Downloads', head: 'fit num wide', sort: item => item.downloads ?? null },
  { key: 'likes', label: 'Likes', head: 'fit num wide', sort: item => item.likes ?? null },
];

export const FILES_COLUMNS = [
  { key: 'name', label: 'File', sort: file => file.name },
  { key: 'size', label: 'Size', head: 'fit num', sort: file => file.size ?? null },
];

export const WANTED_COLUMNS = [
  { key: 'name', label: 'Model', title: 'What those who want it call it', sort: m => (m.name ?? m.model_id ?? '').toLowerCase() },
  { key: 'wanted_by', label: 'Wanted by', head: 'fit num', title: 'Distinct peers that asked your node for it or say they want it', sort: m => (m.peers ?? 0) + (m.asked_here ? 1 : 0) },
  { key: 'requests', label: 'Asked here', head: 'fit num wide', title: 'Requests for it that reached your node', sort: m => m.requests ?? 0 },
  { key: 'last_asked', label: 'Last asked', head: 'fit wide', sort: m => timeSort(m.last_asked) },
  { key: 'served_by', label: 'Served by', head: 'fit num wide', title: 'Peers that serve it now', sort: m => m.served_by ?? 0 },
];

export const LEADERBOARD_COLUMNS = [
  { key: 'rank', label: '#', name: 'Rank', head: 'fit num', sort: row => row.rank },
  { key: 'peer', label: 'Peer', sort: row => row.label.toLowerCase() },
  { key: 'reached', label: 'Reached you (points)', head: 'fit num', title: 'Service that reached you directly or through peers you used, in Swarm Points', sort: row => row.reached },
  { key: 'served', label: 'Shared (points)', head: 'fit num', title: 'Total Swarm Points shared with peers', sort: row => row.served },
  { key: 'used', label: 'Used (points)', head: 'fit num', title: 'Total Swarm Points used from peers', sort: row => row.used },
];

export const ACTIVITY_COLUMNS = [
  { key: 'label', label: 'Item', sort: row => row.label.toLowerCase() },
  { key: 'served', label: 'Shared (points)', head: 'fit num', sort: row => row.served },
  { key: 'used', label: 'Used (points)', head: 'fit num', sort: row => row.used },
  { key: 'prompt_tokens', label: 'Read (tokens)', head: 'fit num wide', title: 'Tokens read by these requests, both ways together', sort: row => row.prompt_tokens ?? 0 },
  { key: 'reply_tokens', label: 'Written (tokens)', head: 'fit num wide', title: 'Tokens written by these requests, both ways together', sort: row => row.reply_tokens ?? 0 },
];

// The Activity view's log of requests, one per receipt this node is a party to.
export const ACTIVITY_REQUEST_COLUMNS = [
  { key: 'time', label: 'Time', head: 'fit', sort: row => row.time },
  { key: 'peer', label: 'Peer', sort: row => row.peerLabel.toLowerCase() },
  { key: 'model', label: 'Model', sort: row => row.modelLabel.toLowerCase() },
  { key: 'direction', label: 'Direction', head: 'fit', title: 'Served: you answered the peer. Used: the peer answered you', sort: row => row.direction },
  { key: 'prompt_tokens', label: 'Read', head: 'fit num', title: 'Tokens read', sort: row => row.prompt_tokens },
  { key: 'reply_tokens', label: 'Written', head: 'fit num', title: 'Tokens written', sort: row => row.reply_tokens },
  { key: 'credits', label: 'Points', head: 'fit num', title: 'Swarm Points the request cost', sort: row => row.credits },
];
