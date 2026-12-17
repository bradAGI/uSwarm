// What this node shared and used, worked out from the receipts it is a party to (credits served
// and used). Pure, so the node, the page and the tests all add up the same way. Days are UTC dates.

// The periods the page offers, in days, and the one it opens on.
export const ACTIVITY_PERIODS = [7, 30, 90];
export const DEFAULT_PERIOD = 30;
const DAY_MS = 24 * 60 * 60 * 1000;

export const dayOf = ms => new Date(ms).toISOString().slice(0, 10);

// The first moment of the period of `days` days that ends on the day of `now`.
export const periodStart = (days, now) => Date.parse(dayOf(now - (days - 1) * DAY_MS));

// Swarm Points served and used, and the tokens read (`prompt_tokens`) and written
// (`reply_tokens`) of those requests, both ways together.
const emptyTotals = () => ({ served: 0, used: 0, prompt_tokens: 0, reply_tokens: 0 });

function add(totals, { served, used, prompt_tokens = 0, reply_tokens = 0 }) {
  totals.served += served;
  totals.used += used;
  totals.prompt_tokens += prompt_tokens;
  totals.reply_tokens += reply_tokens;
}

// One row per day, peer and model, from `since` (milliseconds) on, ordered by day, then peer,
// then model: { day, peer_id, model_id, served, used, prompt_tokens, reply_tokens }. Receipts are
// those `selfId` is a party to.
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
    row.prompt_tokens += receipt.prompt_tokens ?? 0;
    row.reply_tokens += receipt.completion_tokens ?? 0;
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

// The rows of one peer, of one model, or of both; an empty or missing choice keeps every row.
// What the Activity view's peer and model choices narrow its chart, totals and tables to.
export function filteredRows(rows, { peer = '', model = '' } = {}) {
  return rows.filter(row => (!peer || row.peer_id === peer) && (!model || row.model_id === model));
}

// The peers and the models the rows of the period name, each once, in the order first seen: what
// the Activity view offers to narrow by.
export function rowChoices(rows, days, now) {
  const from = dayOf(periodStart(days, now));
  const inPeriod = rows.filter(row => row.day >= from && row.day <= dayOf(now));
  return {
    peers: [...new Set(inPeriod.map(row => row.peer_id))],
    models: [...new Set(inPeriod.map(row => row.model_id).filter(Boolean))],
  };
}

// The running balance over the days given (oldest first), in base units: each day's points
// shared less those used, added to every day before it. The Activity chart's balance line.
export function balanceLine(byDay) {
  let balance = 0;
  return byDay.map(({ day, served, used }) => {
    balance += served - used;
    return { day, balance };
  });
}

// The most requests the log of requests answers with at once: a busy node's 90 days hold far more.
export const MAX_REQUEST_ROWS = 500;

// This node's own requests from `since` on, one per receipt, newest first, at most `limit`:
// { time, peer_id, model_id, direction ('served' or 'used'), prompt_tokens, reply_tokens,
// credits, input_price, output_price }. `total` is how many there were in all.
export function requestLog({ selfId, receipts, since, limit = MAX_REQUEST_ROWS }) {
  const rows = receipts.filter(receipt => receipt.timestamp >= since && (receipt.provider === selfId || receipt.consumer === selfId))
    .map(receipt => {
      const served = receipt.provider === selfId;
      return {
        time: receipt.timestamp,
        peer_id: served ? receipt.consumer : receipt.provider,
        model_id: receipt.model_id,
        direction: served ? 'served' : 'used',
        prompt_tokens: receipt.prompt_tokens ?? 0,
        reply_tokens: receipt.completion_tokens ?? 0,
        credits: receipt.credits,
        input_price: receipt.input_price ?? 0,
        output_price: receipt.output_price ?? 0,
      };
    })
    .sort((a, b) => b.time - a.time);
  return { requests: rows.slice(0, Math.max(0, limit)), total: rows.length };
}
