// Activity: the Swarm Points the node earned and spent, added up in the page from the rows the node keeps (src/shared/economy/activity.ts),
// narrowed to a peer or a model, and the log of its own requests, asked of the node (GET /api/activity/requests).
import { ACTIVITY_PERIODS, DEFAULT_PERIOD, balanceLine, filteredRows, rowChoices, summarize } from '../../shared/economy/activity.ts';
import { activityExportUrl, fetchActivityRequests } from '../../node-api/client.ts';
import { formatCredits } from '../../shared/economy/money.ts';
import { modelName } from '../../shared/models/model-name.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { ACTIVITY_COLUMNS, ACTIVITY_REQUEST_COLUMNS, sortedBy } from '../../shared/ui/table-sort.ts';
import { creditsText, peerName, plural } from '../../lib/format.ts';
import { allModels } from '../../store/selectors.ts';
import { getState } from '../../store/store.ts';
import { wireTablistKeys } from '../../components/tabs.ts';
import { button } from '../../components/button.ts';
import { barChart } from '../../components/chart.ts';
import { $, part } from '../../components/dom.ts';
import { selectInput } from '../../components/form-field.ts';
import { sortableHead, sortedRows, wireTableSorts } from '../../components/data-table.ts';
import { nameText } from '../models/model-table.ts';
import { openModelInLibrary, openPeerInPeers } from '../shell/sidebar.ts';

let activityDays = DEFAULT_PERIOD;
let activityGroup = 'model';
// The peer and the model the view is narrowed to; empty for every one.
let activityPeer = '';
let activityModel = '';
// The log of requests as last asked of the node, for the period and the receipts held then.
let requestLog = null;
let requestLogKey = '';
let requestLogError = '';

const CHART_HEIGHT = 100;

// A model as the page names it, with its exact id on hover; one no longer listed by the name it
// was asked for, else by the start of its id. HTML: names go through esc.
// The name modelLabel shows, as text: what a column of models sorts by.
export function modelLabelText(modelId) {
  const known = allModels().find(model => model.model_id === modelId);
  if (known) return modelName(known).full;
  return getState().node.wanted.find(model => model.model_id === modelId)?.name ?? modelId ?? '';
}

export function modelLabel(modelId) {
  const known = allModels().find(model => model.model_id === modelId);
  const shortId = modelId ? modelId.slice(0, 8) : '';
  if (known) return `<span title="${esc(`${nameText(known)}. Model ID ${modelId}`)}">${esc(modelName(known).full)}</span> <span class="mono muted text-11">${esc(shortId)}</span>`;
  const wanted = getState().node.wanted.find(model => model.model_id === modelId);
  if (wanted?.name) return `<span title="${esc(modelId)}">${esc(wanted.name)}</span> <span class="mono muted text-11">${esc(shortId)}</span>`;
  return `<span class="mono muted" title="Historical model ID: ${esc(modelId)}">${esc(modelId.slice(0, 12))}…</span>`;
}
const peerLabel = peerId => peerName(getState().node.peers.find(peer => peer.peer_id === peerId) ?? { nickname: '', peer_id: peerId });
const isConnected = peerId => getState().node.peers.some(peer => peer.peer_id === peerId);
const isListed = modelId => allModels().some(model => model.model_id === modelId);

// A peer's or a model's label as a button that opens it in Peers or the Library, where it can be
// opened; else the label alone. HTML: the label is already escaped.
function peerOpener(peerId) {
  const label = esc(peerLabel(peerId));
  return isConnected(peerId) ? button({ kind: 'bare', className: 'activity-open', tip: 'Open this peer in Peers', html: label, data: { openPeer: peerId } }) : label;
}
function modelOpener(modelId) {
  const label = modelLabel(modelId);
  return isListed(modelId) ? button({ kind: 'bare', className: 'activity-open', tip: 'Open this model in the Library', html: label, data: { openModel: modelId } }) : label;
}

// Swarm Points shared and used per day as two thin lines over a dashed grid (uTorrent's rate graph),
// with the running balance (shared less used, from the start of the period) as a dashed third,
// the scale on the left and the legend above. The scale spans the busiest day and the balance, so
// a quiet period still shows its shape; each day can be pointed at for its figures.
function activityChart(days) {
  const balances = balanceLine(days).map(point => point.balance);
  const busiest = Math.max(...days.map(day => Math.max(day.served, day.used)));
  if (!busiest) {
    return `<p class="hint">No peer activity between ${esc(days[0].day)} and ${esc(days.at(-1).day)} (UTC). Swarm Points shared and used will appear here.</p>`;
  }
  const highest = Math.max(busiest, ...balances);
  const lowest = Math.min(0, ...balances);
  const span = highest - lowest;
  const y = value => CHART_HEIGHT - 2 - ((value - lowest) / span) * (CHART_HEIGHT - 4);
  // A period of one day still draws a line, across that day.
  const xs = days.length === 1 ? [0, 1] : days.map((_, i) => i + 0.5);
  const line = values => xs.map((x, i) => `${x},${y(values[Math.min(i, values.length - 1)])}`).join(' ');
  const levels = [highest, (highest + lowest) / 2, lowest];
  const grid = [...levels, ...(lowest < 0 ? [0] : [])].map(level => `<line class="grid${level === 0 && lowest < 0 ? ' grid--zero' : ''}" x1="0" x2="${days.length}" y1="${y(level)}" y2="${y(level)}"/>`).join('');
  const hits = days.map((day, i) => `<rect class="hit" x="${i}" y="0" width="1" height="${CHART_HEIGHT}"><title>${esc(day.day)}: ${esc(creditsText(day.served))} shared · ${esc(creditsText(day.used))} used · balance ${esc(formatCredits(balances[i]))}</title></rect>`).join('');
  return `<div class="chart-legend"><span class="key served">Shared</span><span class="key used">Used</span><span class="key key--line balance">Balance</span><span class="muted">points per day; balance is shared less used since the period began</span><span class="spacer"></span><span>${esc(days[0].day)} to ${esc(days.at(-1).day)} (UTC)</span></div>
    <div class="chart__plot">
      <div class="chart__axis" aria-hidden="true">${levels.map(level => `<span>${esc(formatCredits(level))}</span>`).join('')}</div>
      <svg viewBox="0 0 ${days.length} ${CHART_HEIGHT}" preserveAspectRatio="none" role="img" aria-label="${esc(`Swarm Points shared and used per day, and the running balance; the busiest day was ${formatCredits(busiest)}, the balance at the end ${formatCredits(balances.at(-1))}`)}">${grid}<polyline class="served" points="${line(days.map(day => day.served))}"/><polyline class="used" points="${line(days.map(day => day.used))}"/><polyline class="balance" points="${line(balances)}"/>${hits}</svg>
    </div>`;
}

const ACTIVITY_GROUPS = {
  model: { title: 'Model', rows: summary => summary.by_model, label: row => modelOpener(row.model_id), text: row => modelLabelText(row.model_id) },
  peer: { title: 'Peer', rows: summary => summary.by_peer, label: row => peerOpener(row.peer_id), text: row => peerLabel(row.peer_id) },
  day: { title: 'Day (UTC)', rows: summary => summary.by_day.filter(day => day.served || day.used).reverse(), label: row => esc(row.day), text: row => row.day },
};

const tokens = count => (count ?? 0).toLocaleString();

// The peer and model choices over the tables: every peer and model of the period, and the one
// chosen even when it has nothing in this period, so a choice never disappears under the owner.
function renderFilters(rows) {
  const { peers, models } = rowChoices(rows, activityDays, Date.now());
  if (activityPeer && !peers.includes(activityPeer)) peers.push(activityPeer);
  if (activityModel && !models.includes(activityModel)) models.push(activityModel);
  const byLabel = (ids, label) => ids.map(id => ({ id, label: label(id) })).sort((a, b) => a.label.localeCompare(b.label));
  const peerSelect = selectInput({ id: 'activity-peer', ariaLabel: 'Show one peer', options: [{ value: '', label: 'Every peer' }, ...byLabel(peers, peerLabel).map(({ id, label }) => ({ value: id, label, selected: id === activityPeer }))] });
  const modelSelect = selectInput({ id: 'activity-model', ariaLabel: 'Show one model', options: [{ value: '', label: 'Every model' }, ...byLabel(models, modelLabelText).map(({ id, label }) => ({ value: id, label, selected: id === activityModel }))] });
  const clear = activityPeer || activityModel ? button({ tip: 'Show every peer and model again', label: 'Clear', small: true, data: { activityClear: true } }) : '';
  part('activity-filters').html = `${peerSelect}${modelSelect}${clear}`;
}

// The log of requests: asked of the node when the period or the receipts held change.
async function loadRequests() {
  const key = `${activityDays} ${getState().node.receipts_held}`;
  if (requestLogKey === key) return;
  requestLogKey = key;
  requestLogError = '';
  try {
    requestLog = await fetchActivityRequests(activityDays);
  } catch (err) {
    requestLog = null;
    requestLogError = err.message;
  }
  if (requestLogKey === key && activityGroup === 'requests') renderActivity();
}

function requestTable() {
  if (requestLogError) return { html: '', note: `The requests could not be read: ${requestLogError}` };
  if (!requestLog || requestLog.days !== activityDays) return { html: '', note: 'Reading the requests…' };
  const rows = requestLog.requests
    .filter(row => (!activityPeer || row.peer_id === activityPeer) && (!activityModel || row.model_id === activityModel))
    .map(row => ({ ...row, peerLabel: peerLabel(row.peer_id), modelLabel: modelLabelText(row.model_id) }));
  const sorted: typeof rows = sortedRows('activity-requests', ACTIVITY_REQUEST_COLUMNS, rows);
  const html = sorted.length
    ? `<thead><tr>${sortableHead('activity-requests', ACTIVITY_REQUEST_COLUMNS)}</tr></thead>
      <tbody>${sorted.map(row => `<tr><td class="fit mono" title="${esc(new Date(row.time).toISOString())}">${esc(new Date(row.time).toLocaleString())}</td><td>${peerOpener(row.peer_id)}</td><td>${modelOpener(row.model_id)}</td><td class="fit">${esc(row.direction === 'served' ? 'Served' : 'Used')}</td><td class="fit num" data-label="Read">${esc(tokens(row.prompt_tokens))}</td><td class="fit num" data-label="Written">${esc(tokens(row.reply_tokens))}</td><td class="fit num" data-label="Points">${esc(formatCredits(row.credits))}</td></tr>`).join('')}</tbody>`
    : '';
  const shown = requestLog.truncated ? `Showing the newest ${requestLog.requests.length} of ${requestLog.total} requests of the last ${activityDays} days; the CSV export adds up every one.` : '';
  return { html, note: sorted.length ? shown : `No requests ${activityPeer || activityModel ? 'match' : 'in the last ' + plural(activityDays, 'day')}.` };
}

export function renderActivity() {
  if (getState().currentView !== 'credits') return;
  const { activity } = getState().node;
  const narrowed = filteredRows(activity.rows, { peer: activityPeer, model: activityModel });
  const summary = summarize(narrowed, activityDays, Date.now());
  const { totals } = summary;
  part('activity-periods').html = ACTIVITY_PERIODS.map(days => button({ tip: `Show the last ${days} days`, label: `${days} days`, kind: 'bare', pressed: days === activityDays, data: { days } })).join('');
  renderFilters(activity.rows);
  $<HTMLAnchorElement>('activity-export').href = activityExportUrl(activityDays);
  const tiles = [
    ['served', formatCredits(totals.served), 'Shared with peers'],
    ['used', formatCredits(totals.used), 'Used from peers'],
  ];
  part('activity-totals').html = tiles.map(([key, value, label]) => `<div class="tile" data-total="${esc(key)}"><strong>${esc(value)}</strong><span>${esc(label)}</span></div>`).join('');
  // The same totals beside the ratio and balance, for a design that lays the four in one row (Studio; Classic hides them).
  part('credits-kpi-totals').html = tiles.map(([key, value, label]) => `<div class="kpi" data-total="${esc(key)}"><small>${esc(label)}</small><strong>${esc(value)}</strong></div>`).join('');
  const hasAnyActivity = summarize(activity.rows, activityDays, Date.now()).by_day.some(day => day.served || day.used);
  $('activity-chart').hidden = !hasAnyActivity;
  $('activity-tabs').hidden = !hasAnyActivity;
  $('activity-filters').hidden = !hasAnyActivity;
  // Classic draws the lines; Studio the bars of the same figures, with the balance as a line (components/chart.ts).
  if (hasAnyActivity) {
    part('activity-chart').html = activityChart(summary.by_day) + barChart({
      label: `Swarm Points shared and used per day, and the running balance, ${summary.by_day[0].day} to ${summary.by_day.at(-1).day} (UTC)`,
      series: [{ key: 'served', label: 'Shared' }, { key: 'used', label: 'Used' }],
      points: summary.by_day.map(day => ({ label: day.day, values: { served: day.served, used: day.used } })),
      line: { key: 'balance', label: 'Balance', values: balanceLine(summary.by_day).map(point => point.balance) },
      format: creditsText,
    });
  }
  for (const tab of $('activity-tabs').children as HTMLCollectionOf<HTMLElement>) {
    const selected = tab.dataset.group === activityGroup;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  let note = '';
  // On a phone each request is a card (table--stack), its figures named (styles/views/activity.css).
  $('activity-table').classList.toggle('table--stack', activityGroup === 'requests');
  if (activityGroup === 'requests') {
    loadRequests();
    const table = requestTable();
    part('activity-table').html = table.html;
    note = table.note;
  } else {
    const group = ACTIVITY_GROUPS[activityGroup];
    const rawRows = group.rows(summary).map(row => ({ ...row, label: group.text(row) }));
    const cols = ACTIVITY_COLUMNS.map(c => (c.key === 'label' ? { ...c, label: group.title } : c));
    // The natural order: most shared first, then the order the viewer chose.
    const rows = sortedRows('activity-table', cols, sortedBy(rawRows, cols.find(c => c.key === 'served'), true));
    part('activity-table').html = rows.length
      ? `<thead><tr>${sortableHead('activity-table', cols)}</tr></thead>
        <tbody>${rows.map(row => `<tr><td>${group.label(row)}</td><td class="fit num">${esc(formatCredits(row.served))}</td><td class="fit num">${esc(formatCredits(row.used))}</td><td class="fit num wide">${esc(tokens(row.prompt_tokens))}</td><td class="fit num wide">${esc(tokens(row.reply_tokens))}</td></tr>`).join('')}</tbody>`
      : '';
    if (!rows.length) note = activityPeer || activityModel ? 'Nothing matches this peer and model in this period.' : `Nothing shared or used in the last ${activityDays} days.`;
  }
  const { ledger, receipted } = activity;
  const unreceipted = { served: ledger.served - receipted.served, used: ledger.used - receipted.used };
  $('activity-note').textContent = [
    note,
    'Swarm Points are counted from the receipts both sides signed. Swarm Points are non-monetary ratio units only.',
    unreceipted.served || unreceipted.used
      ? `Your ledger also holds ${formatCredits(unreceipted.served)} shared and ${formatCredits(unreceipted.used)} used that are on no receipt held here: a peer left it unsigned, or it is older than the receipts kept.`
      : '',
  ].filter(Boolean).join(' ');
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountActivity() {
  wireTableSorts($('view-credits'), () => renderActivity());

  $('activity-periods').addEventListener('click', e => {
    const days = Number((e.target as HTMLElement).closest<HTMLElement>('[data-days]')?.dataset.days);
    if (!days) return;
    activityDays = days;
    renderActivity();
  });
  $('activity-filters').addEventListener('change', e => {
    const field = e.target as HTMLSelectElement;
    if (field.id === 'activity-peer') activityPeer = field.value;
    if (field.id === 'activity-model') activityModel = field.value;
    renderActivity();
    $(field.id)?.focus();
  });
  $('activity-filters').addEventListener('click', e => {
    if (!(e.target as HTMLElement).closest('[data-activity-clear]')) return;
    activityPeer = '';
    activityModel = '';
    renderActivity();
    $('activity-peer')?.focus();
  });
  $('activity-table').addEventListener('click', e => {
    const opener = (e.target as HTMLElement).closest<HTMLElement>('[data-open-peer], [data-open-model]');
    if (opener?.dataset.openPeer) openPeerInPeers(opener.dataset.openPeer);
    else if (opener?.dataset.openModel) openModelInLibrary(opener.dataset.openModel);
  });
  $('activity-tabs').addEventListener('click', e => {
    activityGroup = (e.target as HTMLElement).closest<HTMLElement>('[data-group]')?.dataset.group ?? activityGroup;
    renderActivity();
  });
  wireTablistKeys($('activity-tabs'), tab => {
    activityGroup = tab.dataset.group;
    renderActivity();
  });
}
