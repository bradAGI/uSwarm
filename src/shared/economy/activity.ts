// What this node shared and used, worked out from the receipts it is a party to (credits served
// and used). Pure, so the node, the page and the tests all add up the same way. Days are UTC dates.

// The periods the page offers, in days, and the one it opens on.
export const ACTIVITY_PERIODS = [7, 30, 90];
export const DEFAULT_PERIOD = 30;
const DAY_MS = 24 * 60 * 60 * 1000;

export const dayOf = ms => new Date(ms).toISOString().slice(0, 10);

// The first moment of the period of `days` days that ends on the day of `now`.
export const periodStart = (days, now) => Date.parse(dayOf(now - (days - 1) * DAY_MS));

const emptyTotals = () => ({ served: 0, used: 0 });

function add(totals, { served, used }) {
  totals.served += served;
  totals.used += used;
}

// One row per day, peer and model, from `since` (milliseconds) on, ordered by day, then peer,
// then model: { day, peer_id, model_id, served, used }. Receipts are those `selfId` is a party to.
export function activityRows({ selfId, receipts, since }) {
  const rows = new Map();
  const rowOf = (time, peerId, modelId) => {
    const key = [dayOf(time), peerId, modelId].join(' ');
    if (!rows.has(key)) rows.set(key, { day: dayOf(time), peer_id: peerId, model_id: modelId, ...emptyTotals() });
    return rows.get(key);
  };
  for (const receipt of receipts) {
    if (receipt.timestamp < since) continue;
    const provided = receipt.provider === selfId;
    const row = rowOf(receipt.timestamp, provided ? receipt.consumer : receipt.provider, receipt.model_id);
    row[provided ? 'served' : 'used'] += receipt.credits;
  }
  const order = row => [row.day, row.peer_id, row.model_id].join(' ');
  return [...rows.values()].sort((a, b) => (order(a) < order(b) ? -1 : 1));
}

// The rows of the `days` days that end on the day of `now`, added up: `totals`, `by_day` (every
// day of the period, empty ones too, oldest first), `by_model` and `by_peer` (each busiest first).
export function summarize(rows, days, now) {
  const totals = emptyTotals();
  const byDay = new Map(Array.from({ length: days }, (_, i) => [dayOf(now - (days - 1 - i) * DAY_MS), emptyTotals()]));
  const byModel = new Map();
  const byPeer = new Map();
  const into = (groups, key) => {
    if (!groups.has(key)) groups.set(key, emptyTotals());
    return groups.get(key);
  };
  // A receipt may be dated a little ahead of this clock, into a day the period does not hold yet.
  for (const row of rows.filter(({ day }) => byDay.has(day))) {
    add(totals, row);
    add(byDay.get(row.day), row);
    if (row.model_id) add(into(byModel, row.model_id), row);
    add(into(byPeer, row.peer_id), row);
  }
  const busiest = (groups, key) => [...groups].map(([id, sums]) => ({ [key]: id, ...sums }))
    .sort((a, b) => b.served + b.used - (a.served + a.used) || (a[key] < b[key] ? -1 : 1));
  return {
    totals,
    by_day: [...byDay].map(([day, sums]) => ({ day, ...sums })),
    by_model: busiest(byModel, 'model_id'),
    by_peer: busiest(byPeer, 'peer_id'),
  };
}
