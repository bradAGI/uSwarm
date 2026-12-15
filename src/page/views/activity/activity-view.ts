// Activity: what the node earned and spent, added up in the page from the rows the node keeps (src/shared/economy/activity.ts).
import { ACTIVITY_PERIODS, DEFAULT_PERIOD, summarize } from '../../shared/economy/activity.ts';
import { activityExportUrl } from '../../node-api/client.ts';
import { formatCredits } from '../../shared/economy/money.ts';
import { modelName } from '../../shared/models/model-name.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { ACTIVITY_COLUMNS, sortedBy } from '../../shared/ui/table-sort.ts';
import { creditsText, peerName, usd } from '../../lib/format.ts';
import { allModels } from '../../store/selectors.ts';
import { getState } from '../../store/store.ts';
import { wireTablistKeys } from '../../components/tabs.ts';
import { button } from '../../components/button.ts';
import { $, part } from '../../components/dom.ts';
import { sortableHead, sortedRows, wireTableSorts } from '../../components/data-table.ts';
import { nameText } from '../models/model-table.ts';

let activityDays = DEFAULT_PERIOD;
let activityGroup = 'model';

const CHART_HEIGHT = 100;

const hasMoney = sums => sums.received_usd !== '0' || sums.paid_usd !== '0';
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

// Credits shared and used per day as two thin lines over a dashed grid (uTorrent's rate graph),
// with the scale on the left and the legend above. The scale is the busiest day, so a quiet
// period still shows its shape; each day can be pointed at for its figures.
function activityChart(days) {
  const busiest = Math.max(...days.map(day => Math.max(day.served, day.used)));
  if (!busiest) {
    return `<p class="hint">No peer activity between ${esc(days[0].day)} and ${esc(days.at(-1).day)} (UTC). Credits served and used will appear here.</p>`;
  }
  const y = value => CHART_HEIGHT - 2 - (value / busiest) * (CHART_HEIGHT - 4);
  // A period of one day still draws a line, across that day.
  const points = key => (days.length === 1 ? [0, 1] : days.map((_, i) => i + 0.5)).map((x, i) => `${x},${y(days[Math.min(i, days.length - 1)][key])}`).join(' ');
  const grid = [0, 0.5, 1].map(share => `<line class="grid" x1="0" x2="${days.length}" y1="${y(busiest * share)}" y2="${y(busiest * share)}"/>`).join('');
  const hits = days.map((day, i) => `<rect class="hit" x="${i}" y="0" width="1" height="${CHART_HEIGHT}"><title>${esc(day.day)}: ${esc(creditsText(day.served))} shared · ${esc(creditsText(day.used))} used</title></rect>`).join('');
  return `<div class="chart-legend"><span class="key served">Shared</span><span class="key used">Used</span><span class="muted">credits per day</span><span class="spacer"></span><span>${esc(days[0].day)} to ${esc(days.at(-1).day)} (UTC)</span></div>
    <div class="chart__plot">
      <div class="chart__axis" aria-hidden="true"><span>${esc(formatCredits(busiest))}</span><span>${esc(formatCredits(busiest / 2))}</span><span>0</span></div>
      <svg viewBox="0 0 ${days.length} ${CHART_HEIGHT}" preserveAspectRatio="none" role="img" aria-label="${esc(`Credits shared and used per day; the busiest day was ${formatCredits(busiest)}`)}">${grid}<polyline class="served" points="${points('served')}"/><polyline class="used" points="${points('used')}"/>${hits}</svg>
    </div>`;
}

const ACTIVITY_GROUPS = {
  model: { title: 'Model', rows: summary => summary.by_model, label: row => modelLabel(row.model_id), money: false },
  peer: { title: 'Peer', rows: summary => summary.by_peer, label: row => esc(peerLabel(row.peer_id)), money: true },
  day: { title: 'Day (UTC)', rows: summary => summary.by_day.filter(day => day.served || day.used || hasMoney(day)).reverse(), label: row => row.day, money: true },
};

export function renderActivity() {
  if (getState().currentView !== 'credits') return;
  const { activity, payments } = getState().node;
  const summary = summarize(activity.rows, activityDays, Date.now());
  const { totals } = summary;
  // Money appears where payments are on or money has moved: otherwise it is a column of zeros.
  const money = payments.accepting || payments.paying || activity.rows.some(hasMoney);
  part('activity-periods').html = ACTIVITY_PERIODS.map(days => button({ tip: `Show the last ${days} days`, label: `${days} days`, kind: 'bare', pressed: days === activityDays, data: { days } })).join('');
  $<HTMLAnchorElement>('activity-export').href = activityExportUrl(activityDays);
  const tiles = [
    ['served', formatCredits(totals.served), 'Shared with peers'],
    ['used', formatCredits(totals.used), 'Used from peers'],
    ...(money ? [['received_usd', usd(totals.received_usd), 'USDC received'], ['paid_usd', usd(totals.paid_usd), 'USDC paid']] : []),
  ];
  part('activity-totals').html = tiles.map(([key, value, label]) => `<div class="tile" data-total="${key}"><strong>${value}</strong><span>${label}</span></div>`).join('');
  const hasAnyActivity = summary.by_day.some(day => day.served || day.used || hasMoney(day));
  $('activity-chart').hidden = !hasAnyActivity;
  $('activity-tabs').hidden = !hasAnyActivity;
  if (hasAnyActivity) part('activity-chart').html = activityChart(summary.by_day);
  for (const tab of $('activity-tabs').children as HTMLCollectionOf<HTMLElement>) {
    const selected = tab.dataset.group === activityGroup;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  const group = ACTIVITY_GROUPS[activityGroup];
  const withMoney = money && group.money;
  const rawRows = group.rows(summary).map(row => ({
    ...row,
    label: activityGroup === 'model' ? (allModels().find(m => m.model_id === row.model_id)?.name ?? row.model_id) : activityGroup === 'peer' ? peerLabel(row.peer_id) : row.day,
    received: withMoney ? Number(row.received_usd ?? 0) : 0,
    paid: withMoney ? Number(row.paid_usd ?? 0) : 0,
  }));
  const cols = ACTIVITY_COLUMNS
    .filter(c => withMoney || (c.key !== 'received' && c.key !== 'paid'))
    .map(c => (c.key === 'label' ? { ...c, label: group.title } : c));
  // The natural order: most shared first, then the order the viewer chose.
  const rows = sortedRows('activity-table', cols, sortedBy(rawRows, cols.find(c => c.key === 'served'), true));
  part('activity-table').html = rows.length
    ? `<thead><tr>${sortableHead('activity-table', cols)}</tr></thead>
      <tbody>${rows.map(row => `<tr><td>${group.label(row)}</td><td class="fit num">${formatCredits(row.served)}</td><td class="fit num">${formatCredits(row.used)}</td>${withMoney ? `<td class="fit num">${usd(row.received_usd)}</td><td class="fit num">${usd(row.paid_usd)}</td>` : ''}</tr>`).join('')}</tbody>`
    : '';
  const { ledger, receipted } = activity;
  const unreceipted = { served: ledger.served - receipted.served, used: ledger.used - receipted.used };
  $('activity-note').textContent = [
    rows.length ? '' : `Nothing shared or used in the last ${activityDays} days.`,
    money ? 'Credit is counted from signed receipts; optional USDC settlements appear once confirmed.' : 'Credit is counted from the receipts both sides signed.',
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
  $('activity-tabs').addEventListener('click', e => {
    activityGroup = (e.target as HTMLElement).closest<HTMLElement>('[data-group]')?.dataset.group ?? activityGroup;
    renderActivity();
  });
  wireTablistKeys($('activity-tabs'), tab => {
    activityGroup = tab.dataset.group;
    renderActivity();
  });
}
