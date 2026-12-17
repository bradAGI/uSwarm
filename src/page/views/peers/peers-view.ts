// Peers and leaderboard.
import { formatCredits } from '../../shared/economy/money.ts';
import { modelName } from '../../shared/models/model-name.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { restoredColumns } from '../../shared/ui/model-view.ts';
import { LEADERBOARD_COLUMNS, nextSort, numberSort, rankSort, sortedBy, textSort, timeSort } from '../../shared/ui/table-sort.ts';
import { creditsText, fmtRelativeTime, peerName, plural } from '../../lib/format.ts';
import { PEER_VIEW_KEY, storage } from '../../store/storage.ts';
import { allModels } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { modelLabel, modelLabelText } from '../activity/activity-view.ts';
import { renderGpuPool } from '../gpu-pool/gpu-pool-view.ts';
import { tag } from '../../components/badge.ts';
import { copyButton, copyIconButton, copyText, wireCopyButtons } from '../../components/copy-button.ts';
import { stateChip } from '../../components/state-chip.ts';
import { wireTablistKeys } from '../../components/tabs.ts';
import { icon } from '../../components/icon.ts';
import { $, part } from '../../components/dom.ts';
import { openContextMenu, wireMenuKeys } from '../../components/context-menu.ts';
import { alertContent, alertMessage, showAlertStrip } from '../../components/alert-strip.ts';
import { button } from '../../components/button.ts';
import { emptyState } from '../../components/empty-state.ts';
import { progressBar } from '../../components/download-strip.ts';
import { columnMenuHtml, columnsGearCell, headerCells, sortableHead, sortableTable, sortedRows, wireTableSorts } from '../../components/data-table.ts';
import { checkedText, checksSort, facts, offerChecks, quantText } from '../models/model-facts.ts';
import { closeAllMenus, nameHtml, nameText } from '../models/model-table.ts';
import { chatWith } from '../models/models-view.ts';
import { showSettingsSection } from '../settings/settings-form.ts';
import { addPeer, setPeerBlocked } from '../../store/actions/peers.ts';
import { knownFromText, refusedText } from '../../lib/peer-notes.ts';
import { openDialog } from '../../components/dialog.ts';
import { qrFigure } from '../../components/qr-figure.ts';
import { textInput } from '../../components/form-field.ts';
import { showStatus, statusLine } from '../../components/toast.ts';
import { confirmDialog } from '../../components/confirm-dialog.ts';
import { peersPaneControl, switchView } from '../shell/sidebar.ts';

// Both are null until this node has asked the peer for something.
export const fmtRate = rate => (rate === null ? '—' : `${Math.round(rate * 100)}%`);
export const fmtSpeed = speed => (speed === null ? '—' : `${speed.toFixed(speed < 10 ? 1 : 0)} tok/s`);
// A wait, in seconds, or in milliseconds where a tenth of a second would read as nothing.
export const fmtSeconds = ms => (ms === null ? '—' : ms < 100 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);
// A standing is a balance: the sign says which way it leans.
export const fmtSigned = units => `${units > 0 ? '+' : ''}${formatCredits(units)}`;
// Where the address came from that led to the connection; `inbound` is a peer that connected to this node.
const FOUND_BY = { remembered: 'Memory', exchange: 'A peer', nostr: 'Nostr', dht: 'DHT', inbound: 'It found you', manual: 'You added it' };


// How traffic with a peer goes now: straight to its address, or through a relay, named by its host.
// Relay hosts are written fully qualified, with a trailing dot nobody reads.
export function connectionCell(connection) {
  if (!connection) return '<td class="fit wide muted" title="No path to this peer is in use at the moment">—</td>';
  if (connection.kind === 'direct') return `<td class="fit wide" data-connection="direct" title="${esc(connection.address)}">${stateChip('Direct', 'ok')}</td>`;
  const host = URL.canParse(connection.relay) ? new URL(connection.relay).hostname.replace(/\.$/, '') : String(connection.relay ?? '');
  return `<td class="fit wide" data-connection="relayed" title="Through the relay at ${esc(connection.relay)}. Your traffic is encrypted end to end: the relay sees only that your node and this peer talk, never what they say.">${stateChip(`Relayed · ${host}`, 'peer')}</td>`;
}


// Tags beside a peer's name: the groups it is in with you, and any model it failed spot checks for.
function peerTags(peer) {
  const names = new Map(getState().node.groups.map(group => [group.group_id, group.name]));
  const groups = peer.groups.map(groupId => tag(names.get(groupId) ?? 'Group', { title: 'In this group with you' })).join('');
  const failed = peer.spot_checks.filter(check => check.failed);
  const titles = failed.map(check => checkedText(check)).join('; ');
  return groups + (failed.length ? tag('Failed checks', { tone: 'err', title: `${titles}. Not asked for that model until it answers like it again.` }) : '');
}

// The network models a peer serves.
const servedBy = peer => getState().node.network_models.filter(model => model.offers.some(offer => offer.peer_id === peer.peer_id));
// The models a peer serves that this device holds too: they are listed as this device's, not as
// network models, so they are found by the names the peer offers.
const heldAlsoBy = peer => {
  const offered = new Set(peer.models ?? []);
  return allModels().filter(model => model.local && offered.has(model.name));
};
// Everything a peer offers: network models, and those this device holds too.
const offeredCount = peer => servedBy(peer).length + heldAlsoBy(peer).length;

function peerTransferTag(peer) {
  const active = (getState().node?.transfers ?? []).filter(item => item.peer_id === peer.peer_id);
  if (!active.length) return '';
  const serving = active.some(item => item.direction === 'serving');
  const asking = active.some(item => item.direction === 'asking');
  const label = [serving && 'serving', asking && 'asking'].filter(Boolean).join(' · ');
  return ` ${tag(label, { tone: 'live' })}`;
}

function peerHardwareText(peer) {
  const gp = peer?.gpu_pool;
  if (!gp) return '';
  let label = String(gp.label || '').trim();
  const cudaMatch = /^NVIDIA CUDA \((.+)\)$/i.exec(label);
  if (cudaMatch) label = cudaMatch[1].trim();
  const vramGb = gp.vram_mb > 0 ? Math.round(gp.vram_mb / 1024) : 0;
  if (label && vramGb > 0) return `${label} · ${vramGb} GB`;
  return label || (vramGb > 0 ? `${vramGb} GB GPU` : '');
}

// Connections sort straight ones first.
const CONNECTION_ORDER = rankSort(['direct', 'relayed']);

const PEER_COLUMNS = [
  {
    key: 'peer', label: 'Peer', always: true, sort: peer => peerName(peer),
    cell: peer => `<td class="name" title="${esc(`${peerName(peer)} · ${peer.peer_id}`)}">${esc(peerName(peer))}${peerTags(peer)}${peerTransferTag(peer)}</td>`,
  },
  {
    key: 'hardware', label: 'Hardware', head: 'fit', title: 'GPU hardware and VRAM advertised by this peer',
    sort: peer => numberSort(peer.gpu_pool?.vram_mb),
    cell: peer => {
      const hw = peerHardwareText(peer);
      if (!hw) return '<td class="fit muted">—</td>';
      const status = peer.gpu_pool?.busy ? ' · busy' : '';
      return `<td class="fit" title="${esc(peer.gpu_pool?.label || hw)}">${esc(hw)}${status ? `<span class="muted">${status}</span>` : ''}</td>`;
    },
  },
  {
    key: 'models', label: 'Models', head: 'wide', sort: offeredCount,
    cell: peer => {
      const list = [...servedBy(peer), ...heldAlsoBy(peer)];
      const preview = list.length > 2 ? `${list.slice(0, 2).map(m => modelName(m).title).join(', ')}, +${list.length - 2} more` : list.map(m => modelName(m).full).join(', ');
      return `<td class="wide" title="${esc(list.map(nameText).join('; '))}">${esc(preview || '—')}</td>`;
    },
  },
  { key: 'served', label: 'Served', head: 'fit num', title: 'Swarm Points for the work you did for this peer', sort: peer => peer.served, cell: peer => `<td class="fit num">${esc(formatCredits(peer.served))}</td>` },
  { key: 'used', label: 'Used', head: 'fit num', title: 'Swarm Points for the work this peer did for you', sort: peer => peer.used, cell: peer => `<td class="fit num">${esc(formatCredits(peer.used))}</td>` },
  {
    key: 'ratio', label: 'Share served', head: 'fit wide', sort: peer => (peer.served + peer.used ? peer.served / (peer.served + peer.used) : null),
    cell: peer => {
      const exchanged = peer.served + peer.used;
      if (!exchanged) return '<td class="fit wide muted">—</td>';
      return `<td class="fit wide">${progressBar({ value: (peer.served / exchanged) * 100, name: 'Share served' })}</td>`;
    },
  },
  {
    key: 'standing', label: 'Standing', head: 'fit num', title: 'Swarm Points it earned by serving you, or a peer that served you, less what you served it', sort: peer => peer.standing,
    cell: peer => {
      const unsigned = peer.unsigned_receipts ? ` data-tone="err" title="${esc(plural(peer.unsigned_receipts, 'receipt'))} in a row left unsigned"` : '';
      return `<td class="fit num"><span class="standing"${unsigned}>${esc(fmtSigned(peer.standing))}</span></td>`;
    },
  },
  { key: 'credit', label: 'Points left', head: 'fit num wide', title: 'Swarm Points your node would extend it right now', sort: peer => peer.credit, cell: peer => `<td class="fit num wide">${esc(formatCredits(peer.credit))}</td>` },
  { key: 'success', label: 'Success', head: 'fit num wide', title: 'Share of your recent requests this peer answered', sort: peer => numberSort(peer.success_rate), cell: peer => `<td class="fit num wide">${esc(fmtRate(peer.success_rate))}</td>` },
  { key: 'speed', label: 'Speed', head: 'fit num wide', title: 'Tokens per second over its recent answers', sort: peer => numberSort(peer.tokens_per_second), cell: peer => `<td class="fit num wide">${esc(fmtSpeed(peer.tokens_per_second))}</td>` },
  { key: 'latency', label: 'First token', head: 'fit num wide', title: 'The middle of its recent waits for a first token, from your request', sort: peer => numberSort(peer.first_token_ms), cell: peer => `<td class="fit num wide">${esc(fmtSeconds(peer.first_token_ms))}</td>` },
  { key: 'found_by', label: 'Found by', head: 'fit wide', title: 'How your node came to be connected to this peer', sort: peer => textSort(FOUND_BY[peer.found_by] ?? peer.found_by), cell: peer => `<td class="fit wide">${esc(FOUND_BY[peer.found_by] ?? peer.found_by ?? '—')}</td>` },
  { key: 'connection', label: 'Connection', head: 'fit wide', title: 'Whether your traffic with this peer goes straight to it or through a relay', sort: peer => CONNECTION_ORDER(peer.connection?.kind), cell: peer => connectionCell(peer.connection) },
];

const DEFAULT_PEER_COLUMNS = ['peer', 'hardware', 'models', 'served', 'used', 'ratio', 'standing', 'speed', 'connection'];

function storedPeerView() {
  const saved = storage.read(PEER_VIEW_KEY, null);
  const keys = PEER_COLUMNS.map(column => column.key);
  const view = { ...restoredColumns(saved, keys, DEFAULT_PEER_COLUMNS), sort: keys.includes(saved?.sort) ? saved.sort : null, descending: saved?.descending === true };
  storage.write(PEER_VIEW_KEY, view);
  return view;
}
let peerView = storedPeerView();
let selectedPeerId = '';
let peerTab = 'general';

function changePeerView(change) {
  peerView = { ...peerView, ...change };
  storage.write(PEER_VIEW_KEY, peerView);
  renderPeers();
}

const shownPeerColumns = () => PEER_COLUMNS.filter(column => column.always || peerView.columns.includes(column.key));

function sortedPeers(peers) {
  const column = PEER_COLUMNS.find(candidate => candidate.key === peerView.sort);
  return sortedBy(peers, column, peerView.descending);
}

function renderPeerColumns() {
  part('peers-columns').html = headerCells(shownPeerColumns(), peerView, 'data-peer-sort') + columnsGearCell('peers-col-gear', 'Choose peer columns', 'peer-column-menu');
}

let peerColumnMenuOpener = '';
// The opener when the gear opened the menu: the keyboard goes back to the gear.
const PEER_GEAR = '\u0000gear';

function showPeerColumnMenu(x, y, column = '') {
  closeAllMenus();
  peerColumnMenuOpener = column;
  openContextMenu($('peer-column-menu'), columnMenuHtml(PEER_COLUMNS, shownPeerColumns(), 'peer-column', 'data-reset-peer-columns'), x, y);
  $('peers-col-gear')?.setAttribute('aria-expanded', 'true');
}

export function hidePeerColumnMenu(restoreFocus = false) {
  if ($('peer-column-menu').hidden) return;
  $('peer-column-menu').hidden = true;
  $('peers-col-gear')?.setAttribute('aria-expanded', 'false');
  if (restoreFocus && peerColumnMenuOpener === PEER_GEAR) $('peers-col-gear')?.focus();
  else if (restoreFocus) ($('peers-head').querySelector<HTMLElement>(`[data-peer-sort="${peerColumnMenuOpener}"]`) ?? $('peers-head').querySelector<HTMLElement>('[data-peer-sort]'))?.focus();
}

const selectedPeer = () => getState().node?.peers.find(peer => peer.peer_id === selectedPeerId) ?? null;
// Selects a peer for the next draw of Peers, from elsewhere on the page (Activity's rows).
export function selectPeer(peerId: string) {
  selectedPeerId = peerId;
}
const NO_PEER_SELECTION = emptyState('Select a peer to inspect its models, connection, spot checks and exchanges.');

const PEER_TABS = {
  general() {
    const peer = selectedPeer();
    if (!peer) return NO_PEER_SELECTION;
    const names = new Map(getState().node.groups.map(group => [group.group_id, group.name]));
    const groups = peer.groups.map(id => names.get(id) ?? id).join(', ') || 'Public network only';
    const conn = !peer.connection ? 'No active path'
      : peer.connection.kind === 'direct' ? `<span title="${esc(`Direct (${peer.connection.address})`)}">Direct (${esc(peer.connection.address)})</span>`
        : `Relayed via ${esc(peer.connection.relay)}`;
    const isPaired = (getState().node.settings.own_machines ?? []).includes(peer.peer_id);
    const poolAction = isPaired
      ? `${stateChip('Paired', 'ok')} ${button({ tip: 'Open the GPU Pool view', label: 'Open GPU Pool →', kind: 'inline', data: { poolOpen: true } })}`
      : button({ tip: 'Pool your GPUs with this peer to run bigger models', label: 'Pool GPUs with this peer', small: true, kind: 'primary', data: { poolPeer: peer.peer_id } });
    return facts([
      ['Peer', `${esc(peerName(peer))}`],
      ['Peer ID', `<span class="mono">${esc(peer.peer_id)}</span> ${copyButton(peer.peer_id, { kind: 'inline' })}`],
      ['Hardware', esc(peerHardwareText(peer) || 'Not advertising GPU')],
      ['Connection', conn],
      ['GPU Pool', poolAction],
      ['Found by', esc(FOUND_BY[peer.found_by] ?? peer.found_by)],
      ['Groups', esc(groups)],
      ['Block', button({ tip: 'Turn this peer away: it is let go now, never served or asked, and refused when it comes back', label: 'Block this peer', small: true, kind: 'danger', data: { peerBlock: peer.peer_id } })],
      ['Served / Used', `${formatCredits(peer.served)} served · ${formatCredits(peer.used)} used (points)`],
      ['Standing', `${fmtSigned(peer.standing)} points`],
      ['Priority left here', formatCredits(peer.credit)],
      ['Priority available there', peer.credit_to_spend !== null ? formatCredits(peer.credit_to_spend) : 'Not reported yet'],
      ['Performance', peer.success_rate === null && peer.tokens_per_second === null && peer.first_token_ms === null
        ? 'No requests answered yet'
        : `Success ${fmtRate(peer.success_rate)} · Speed ${fmtSpeed(peer.tokens_per_second)} · First token ${fmtSeconds(peer.first_token_ms)}`],
      ...(peer.unsigned_receipts ? [['Unsigned receipts', `<span class="steep">${plural(peer.unsigned_receipts, 'receipt')} in a row left unsigned</span>`]] : []),
    ]);
  },
  models() {
    const peer = selectedPeer();
    if (!peer) return NO_PEER_SELECTION;
    const models = servedBy(peer);
    const held = heldAlsoBy(peer);
    if (!models.length && !held.length) return emptyState('This peer is not offering any models right now.');
    const rows = [
      ...models.map(model => ({ model, offer: model.offers.find(o => o.peer_id === peer.peer_id) })),
      ...held.map(model => ({ model, offer: null })),
    ];
    const columns = [
      { key: 'model', label: 'Model', sort: row => textSort(nameText(row.model)) },
      { key: 'quant', label: 'Quant', head: 'fit', sort: row => textSort(quantText(row.model)) },
      { key: 'input', label: 'Input / M', head: 'fit num', sort: row => numberSort(row.offer?.price.input) },
      { key: 'output', label: 'Output / M', head: 'fit num', sort: row => numberSort(row.offer?.price.output) },
      { key: 'speed', label: 'Speed', head: 'fit num wide', sort: row => numberSort(row.offer?.tokens_per_second) },
      { key: 'first_token', label: 'First token', head: 'fit num wide', sort: row => numberSort(row.offer?.first_token_ms) },
      { key: 'checks', label: 'Spot checks', head: 'fit wide', sort: row => checksSort(row.offer?.checks) },
      { key: 'action', label: '', head: 'fit', plain: true },
    ];
    return sortableTable({ id: 'peer-models-table', columns, rows, row: ({ model, offer }) => {
      if (!offer) {
        return `<tr>
        <td title="${esc(nameText(model))}">${nameHtml(model)} ${tag('you have this')}</td>
        <td class="fit">${esc(quantText(model)) || '—'}</td>
        <td class="fit num muted">—</td><td class="fit num muted">—</td><td class="fit num wide muted">—</td><td class="fit num wide muted">—</td>
        <td class="fit wide muted">Answered here first</td><td class="fit"></td>
      </tr>`;
      }
      const capabilities: any = model.capabilities;
      const canChat = Array.isArray(capabilities) ? capabilities.includes('chat') : capabilities?.chat !== false;
      return `<tr>
        <td title="${esc(nameText(model))}">${nameHtml(model)}</td>
        <td class="fit">${esc(quantText(model)) || '—'}</td>
        <td class="fit num">${formatCredits(offer.price.input)}</td>
        <td class="fit num">${formatCredits(offer.price.output)}</td>
        <td class="fit num wide">${fmtSpeed(offer.tokens_per_second)}</td>
        <td class="fit num wide">${fmtSeconds(offer.first_token_ms)}</td>
        <td class="fit wide">${offer.checks ? offerChecks(offer) : '<span class="muted">not checked</span>'}</td>
        <td class="fit">${canChat ? button({ tip: 'Open a chat with this model, answered by this peer', label: 'Chat', html: icon('chat'), small: true, data: { peerChat: model.model_id } }) : ''}</td>
      </tr>`;
    } });
  },
  checks() {
    const peer = selectedPeer();
    if (!peer) return NO_PEER_SELECTION;
    if (!peer.spot_checks.length) return emptyState('No spot checks recorded for this peer yet.');
    const columns = [
      { key: 'model', label: 'Model', sort: check => textSort(modelLabelText(check.model_id)) },
      { key: 'result', label: 'Result', head: 'fit', sort: check => (check.failed ? 0 : 1) },
      { key: 'agreed', label: 'Agreed / Probes', head: 'fit num', sort: check => [numberSort(check.agreed) ?? -1, numberSort(check.probes) ?? -1] },
      { key: 'spent', label: 'Spent', head: 'fit num', sort: check => numberSort(check.spent) },
    ];
    return sortableTable({ id: 'peer-checks-table', columns, rows: peer.spot_checks, row: check => `<tr>
      <td>${modelLabel(check.model_id)}</td>
      <td class="fit">${stateChip(check.failed ? 'Failed (skipped)' : 'Passed', check.failed ? 'err' : 'ok')}</td>
      <td class="fit num">${esc(check.agreed)} / ${esc(check.probes)}</td>
      <td class="fit num">${esc(creditsText(check.spent))}</td>
    </tr>` });
  },
  exchanges() {
    const peer = selectedPeer();
    if (!peer) return NO_PEER_SELECTION;
    const rows = (getState().node.activity?.rows ?? []).filter(row => row.peer_id === peer.peer_id).slice().reverse();
    if (!rows.length) return emptyState('No receipted exchanges with this peer in the last 90 days.');
    const columns = [
      { key: 'day', label: 'Day (UTC)', head: 'fit', sort: row => timeSort(row.day) },
      { key: 'model', label: 'Model', sort: row => textSort(modelLabelText(row.model_id)) },
      { key: 'served', label: 'Served', head: 'fit num', sort: row => numberSort(row.served) },
      { key: 'used', label: 'Used', head: 'fit num', sort: row => numberSort(row.used) },
    ];
    return sortableTable({ id: 'peer-exchanges-table', columns, rows, row: row => `<tr>
      <td class="fit">${esc(row.day)}</td>
      <td>${modelLabel(row.model_id)}</td>
      <td class="fit num">${formatCredits(row.served)}</td>
      <td class="fit num">${formatCredits(row.used)}</td>
    </tr>` });
  },
};

function renderPeerSelection() {
  for (const row of $('peers-tbody').children as HTMLCollectionOf<HTMLElement>) row.setAttribute('aria-selected', String(row.dataset.peerId === selectedPeerId));
  const peer = selectedPeer();
  const offered = peer ? offeredCount(peer) : 0;
  $('peer-models-tab').textContent = peer ? `Models offered (${offered})` : 'Models offered';
  for (const tab of $('peer-tabs').querySelectorAll<HTMLElement>('[role="tab"]')) {
    const selected = tab.dataset.tab === peerTab;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  part('peer-pane').html = PEER_TABS[peerTab]();
  // The selected peer's ID to copy, from the inspector's Details bar (Studio; Classic hides it).
  const shown = selectedPeer();
  part('peer-inspector-head').html = shown ? copyIconButton(shown.peer_id, 'Copy the peer ID', { className: 'inspector-head__copy', tip: 'Copy this peer\'s ID' }) : '';
}

export function renderPeers() {
  const q = getState().peersQuery.trim().toLowerCase();
  const filtered = q ? getState().node.peers.filter(peer => [
    peerName(peer),
    peer.peer_id,
    peerHardwareText(peer),
    servedBy(peer).map(nameText).join(' '),
    peer.connection?.kind ?? '',
    peer.connection?.relay ?? '',
  ].join(' ').toLowerCase().includes(q)) : getState().node.peers;
  const rows = sortedPeers(filtered);
  if (!rows.some(peer => peer.peer_id === selectedPeerId)) selectedPeerId = rows[0]?.peer_id ?? '';
  renderPeerColumns();
  const columns = shownPeerColumns();
  part('peers-tbody').html = rows.map(peer => `<tr data-peer-id="${esc(peer.peer_id)}">${columns.map(col => col.cell(peer)).join('')}<td class="col-gear"></td></tr>`).join('');
  $('peers-empty').hidden = rows.length > 0;
  $('peers-empty').textContent = getState().node.peers.length ? 'No peers match this filter.' : 'No peers yet. They appear here as your node finds them.';
  const refused = refusedText(getState().node.refused_peers ?? 0, Boolean(getState().node.settings.public_network), (getState().node.settings.blocked_peers ?? []).length);
  $('peers-refused-note').hidden = !refused;
  $('peers-refused-note').textContent = refused;
  renderPeerSelection();
}

// Peers met before and not connected now, and every blocked peer, so that one can be unblocked here too.
function seenRows() {
  const node = getState().node;
  const blocked: string[] = node.settings.blocked_peers ?? [];
  const seen = (node.seen_peers ?? []).map(peer => ({ ...peer, blocked: blocked.includes(peer.peer_id) }));
  const listed = new Set(seen.map(peer => peer.peer_id));
  const onlyBlocked = blocked.filter(id => !listed.has(id) && !node.peers.some(peer => peer.peer_id === id))
    .map(peer_id => ({ peer_id, nickname: '', last_seen: null, remembered: false, on_leaderboard: false, blocked: true }));
  return [...seen, ...onlyBlocked];
}

const SEEN_COLUMNS = [
  { key: 'peer', label: 'Peer', sort: peer => textSort(peerName(peer)) },
  { key: 'last_seen', label: 'Last seen', head: 'fit', title: 'When your node was last connected to it; only remembered peers record it', sort: peer => numberSort(peer.last_seen) },
  { key: 'known', label: 'Known from', head: 'fit wide', sort: peer => textSort(knownFromText(peer)) },
  { key: 'status', label: 'Status', head: 'fit', sort: peer => (peer.blocked ? 0 : 1) },
  { key: 'action', label: '', head: 'fit', plain: true },
];

export function renderSeenPeers() {
  if (!getState().node) return;
  const q = getState().peersQuery.trim().toLowerCase();
  const rows = seenRows().filter(peer => !q || `${peerName(peer)} ${peer.peer_id}`.toLowerCase().includes(q));
  part('peers-seen').html = rows.length
    ? sortableTable({ id: 'peers-seen-table', columns: SEEN_COLUMNS, rows, row: peer => `<tr data-seen-peer="${esc(peer.peer_id)}">
      <td class="name" title="${esc(peer.peer_id)}">${esc(peerName(peer))} ${copyIconButton(peer.peer_id, 'Copy the peer ID', { tip: 'Copy this peer\'s ID' })}</td>
      <td class="fit" title="${esc(peer.last_seen ? new Date(peer.last_seen).toLocaleString() : 'Not recorded')}">${esc(peer.last_seen ? fmtRelativeTime(peer.last_seen) : '—')}</td>
      <td class="fit wide">${esc(knownFromText(peer))}</td>
      <td class="fit">${peer.blocked ? stateChip('Blocked', 'err') : stateChip('Away', '')}</td>
      <td class="fit">${peer.blocked
        ? button({ tip: 'Let this peer in again', label: 'Unblock', small: true, data: { peerUnblock: peer.peer_id } })
        : button({ tip: 'Turn this peer away whenever it comes back', label: 'Block', small: true, data: { peerBlock: peer.peer_id } })}</td>
    </tr>` })
    : emptyState(q ? 'No peers seen before match this filter.' : 'No peers seen before. Peers you connect to are remembered here once they go away.', { block: true });
}

// Settings › Privacy: every blocked peer, by name where one is known, each with Unblock.
export function renderBlockedPeers() {
  const node = getState().node;
  if (!node) return;
  const blocked: string[] = node.settings.blocked_peers ?? [];
  const names = new Map<string, string>((node.seen_peers ?? []).map(peer => [peer.peer_id, peer.nickname]));
  part('blocked-peers-list').html = blocked.length
    ? `<ul class="blocked-peers">${blocked.map(peerId => `<li class="blocked-peers__item">
        <span class="blocked-peers__name" title="${esc(peerId)}">${esc(peerName({ nickname: names.get(peerId) ?? '', peer_id: peerId }))}</span>
        ${button({ tip: 'Let this peer in again', label: 'Unblock', small: true, data: { peerUnblock: peerId } })}
      </li>`).join('')}</ul>`
    : '<p class="muted">No peer is blocked.</p>';
}

async function blockPeer(peerId: string, block: boolean) {
  if (block && !await confirmDialog({
    title: 'Block this peer?',
    message: 'Your node lets it go now, never serves or asks it, never tells other peers of it, and refuses it each time it comes back. Unblock it in Peers › Seen before, or Settings › Privacy.',
    confirmLabel: 'Block peer',
    danger: true,
  })) return;
  try {
    await setPeerBlocked(peerId, block);
  } catch (err) {
    showAlertStrip($('peers-alert'), alertContent([alertMessage(`Could not save: ${err.message}`)]));
  }
  renderPeers();
  renderSeenPeers();
}

// The Add peer dialog: this node's own address to hand on (as text and as a QR code), and a field
// for the address another owner sent.
function openAddPeer() {
  const own = getState().node?.swarm_address ?? '';
  const modal = openDialog({
    title: 'Add a peer by its address',
    titleTag: 'h3',
    body: `<form class="add-peer" novalidate>
      <p class="add-peer__hint">Paste the address the other owner copied from <strong>My address</strong> in this dialog on their node. A peer ID alone is not an address.</p>
      <label class="add-peer__label" for="add-peer-address">Peer's address</label>
      ${textInput({ id: 'add-peer-address', code: true, placeholder: 'endpoint…', ariaLabel: "Peer's address", className: 'add-peer__input' })}
      ${statusLine({ id: 'peers-add-status', tone: '' })}
      <div class="modal-actions">${button({ tip: 'Close this', label: 'Close', data: { close: true } })}${button({ tip: 'Dial this address and wait for the peer to answer', label: 'Add peer', kind: 'primary', type: 'submit' })}</div>
      <h4 class="add-peer__mine">My address</h4>
      ${own
        ? `<p class="add-peer__hint">Send this to a peer's owner so they can add you. It holds this node's addresses on your networks and its relay.</p>
          ${qrFigure({ text: own, label: 'QR code of your address', className: 'qr-figure--small' })}
          <code class="add-peer__own">${esc(own)}</code>
          <div class="add-peer__copy">${button({ tip: 'Copy your address to send it', label: 'Copy my address', small: true, data: { action: 'copyOwn' } })}</div>`
        : '<p class="add-peer__hint">Your node has not joined the swarm yet.</p>'}
    </form>`,
    actions: { copyOwn: control => copyText(control, own) },
    onSubmit: async form => {
      const input = form.querySelector<HTMLInputElement>('#add-peer-address');
      const status = $('peers-add-status');
      const address = input.value.trim();
      if (!address) return showStatus(status, 'Paste the peer\'s address first', 'err');
      showStatus(status, 'Dialing… this can take up to 15 seconds', '');
      try {
        const { connected, peer_id: peerId } = await addPeer({ address });
        if (connected) {
          showStatus(status, `Connected to ${peerId.slice(0, 16)}`, 'ok');
          input.value = '';
          selectedPeerId = peerId;
        } else {
          showStatus(status, 'No answer yet. Your node keeps trying; the peer appears in the list if it answers and is admitted.', 'err');
        }
      } catch (err) {
        showStatus(status, err.message, 'err');
      }
    },
  });
  modal.querySelector<HTMLElement>('#add-peer-address')?.focus();
}

// How often the content check refused a peer, by what refused it. Counts only: the node keeps no flagged text to show.
const REFUSAL_CAUSES = {
  csam: 'by the built-in filter',
  blocked_term: 'by your blocked terms',
  moderation_model: 'by the safety model',
  moderation_failed: 'because the safety model gave no verdict',
};

export function renderModeration() {
  const { error, refusals } = getState().node.moderation;
  const counted = Object.entries(refusals as Record<string, number>).filter(([, count]) => count > 0);
  const total = counted.reduce((sum, [, count]) => sum + count, 0);
  const tally = total
    ? `Content check: ${plural(total, 'peer request')} refused since the node started (${counted.map(([category, count]) => `${count} ${REFUSAL_CAUSES[category]}`).join(', ')}).`
    : '';
  showAlertStrip($('peers-alert'), error
    ? alertContent([alertMessage(`Serving paused by content check: ${error}`)], button({ tip: 'Open the Privacy settings to see what the content check needs', label: 'Fix in Sharing settings', small: true, data: { fixModeration: true } }))
    : '');
  $('moderation-note').hidden = !tally;
  part('moderation-note').html = tally;
}

export function renderLeaderboard() {
  const ranked = getState().node.leaderboard.map((row, i) => ({
    ...row,
    rank: i + 1,
    label: peerName(row),
    reached: row.backed,
    used: row.consumed,
  }));
  const q = getState().peersQuery.trim().toLowerCase();
  const filtered = q
    ? ranked.filter(row => row.label.toLowerCase().includes(q) || String(row.peer_id ?? '').toLowerCase().includes(q))
    : ranked;
  // The filter applies first; then the viewer's sort, else the natural order, by rank.
  const sorted = sortedRows<any>('leaderboard-table', LEADERBOARD_COLUMNS, filtered);
  part('leaderboard-columns').html = sortableHead('leaderboard-table', LEADERBOARD_COLUMNS);
  part('leaderboard-tbody').html = sorted.length
    ? sorted.map(row => `<tr${row.is_self ? ' data-self' : ''}>
      <td class="fit num">${esc(row.rank)}</td>
      <td>${esc(row.label)}${row.is_self ? tag('you') : ''}</td>
      <td class="fit num">${esc(formatCredits(row.reached))}</td>
      <td class="fit num wide muted">${esc(formatCredits(row.served))}</td>
      <td class="fit num wide muted">${esc(formatCredits(row.used))}</td>
    </tr>`).join('')
    : `<tr><td colspan="5" class="muted leaderboard-empty">${q ? 'No peers match your filter.' : 'No leaderboard entries yet.'}</td></tr>`;
  $('leaderboard-note').textContent = getState().node.leaderboard.length <= 1
    ? 'No peer has served you yet. Peers appear here once a request of yours is answered.'
    : `Ranked in Swarm Points by service that reached you (includes peers seen earlier, even if currently offline), from your ledger and ${plural(getState().node.receipts_held, 'signed receipt')}.`;
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountPeers() {
  wireCopyButtons($('peer-inspector-head'));
  $('peers-head').addEventListener('click', e => {
    if ((e.target as HTMLElement).closest<HTMLElement>('#peers-col-gear')) {
      const { right, bottom } = (e.target as HTMLElement).closest<HTMLElement>('#peers-col-gear').getBoundingClientRect();
      return showPeerColumnMenu(right - 180, bottom + 2, PEER_GEAR);
    }
    const key = (e.target as HTMLElement).closest<HTMLElement>('[data-peer-sort]')?.dataset.peerSort;
    if (!key) return;
    changePeerView(nextSort(peerView, key));
  });
  $('peers-head').addEventListener('contextmenu', e => {
    e.preventDefault();
    showPeerColumnMenu(e.clientX, e.clientY, (e.target as HTMLElement).closest<HTMLElement>('[data-peer-sort]')?.dataset.peerSort ?? '');
  });
  $('peers-head').addEventListener('keydown', e => {
    if (e.key !== 'ContextMenu' && !(e.shiftKey && e.key === 'F10')) return;
    e.preventDefault();
    const { left, bottom } = (e.target as HTMLElement).getBoundingClientRect();
    showPeerColumnMenu(left, bottom, (e.target as HTMLElement).dataset.peerSort ?? '');
  });
  wireMenuKeys($('peer-column-menu'));
  $('peer-column-menu').addEventListener('change', e => {
    const key = (e.target as HTMLInputElement).dataset.peerColumn;
    if (!key) return;
    changePeerView({ columns: (e.target as HTMLInputElement).checked ? [...peerView.columns, key] : peerView.columns.filter(shown => shown !== key) });
  });
  $('peer-column-menu').addEventListener('click', e => {
    if ((e.target as HTMLElement).closest<HTMLElement>('[data-reset-peer-columns]')) {
      changePeerView({ columns: [...DEFAULT_PEER_COLUMNS], sort: null, descending: false });
      hidePeerColumnMenu(true);
    }
  });

  $('peers-tbody').addEventListener('click', e => {
    selectedPeerId = (e.target as HTMLElement).closest<HTMLElement>('tr[data-peer-id]')?.dataset.peerId ?? '';
    renderPeerSelection();
  });
  $('peers-tbody').addEventListener('keydown', e => {
    const rows = [...$('peers-tbody').querySelectorAll<HTMLTableRowElement>('tr[data-peer-id]')];
    if (!rows.length || (e.key !== 'ArrowDown' && e.key !== 'ArrowUp')) return;
    e.preventDefault();
    const at = rows.findIndex(r => r.dataset.peerId === selectedPeerId);
    const next = rows[e.key === 'ArrowDown' ? Math.min(rows.length - 1, at + 1) : Math.max(0, at === -1 ? 0 : at - 1)];
    selectedPeerId = next.dataset.peerId;
    renderPeerSelection();
    next.scrollIntoView({ block: 'nearest' });
  });
  $('peer-tabs').addEventListener('click', e => {
    const tab = (e.target as HTMLElement).closest<HTMLElement>('[data-tab]');
    if (!tab) return;
    peerTab = tab.dataset.tab;
    peersPaneControl.expand();
    renderPeerSelection();
  });
  wireTablistKeys($('peer-tabs'), tab => {
    peerTab = tab.dataset.tab;
    peersPaneControl.expand();
    renderPeerSelection();
  });
  $('peers-tb-add').addEventListener('click', openAddPeer);
  $('blocked-peers-list').addEventListener('click', e => {
    const control = (e.target as HTMLElement).closest<HTMLElement>('[data-peer-unblock]');
    if (control) blockPeer(control.dataset.peerUnblock, false).then(renderBlockedPeers);
  });
  wireCopyButtons($('peers-seen'));
  $('peers-seen').addEventListener('click', e => {
    const control = (e.target as HTMLElement).closest<HTMLElement>('[data-peer-block], [data-peer-unblock]');
    if (control) blockPeer(control.dataset.peerBlock ?? control.dataset.peerUnblock, Boolean(control.dataset.peerBlock));
  });
  $('peer-pane').addEventListener('click', e => {
    const copy = (e.target as HTMLElement).closest<HTMLElement>('[data-copy]');
    if (copy) return copyText(copy, copy.dataset.copy);
    const block = (e.target as HTMLElement).closest<HTMLElement>('[data-peer-block]');
    if (block) return blockPeer(block.dataset.peerBlock, true);
    const chat = (e.target as HTMLElement).closest<HTMLElement>('[data-peer-chat]');
    if (chat) return chatWith(chat.dataset.peerChat);
    const poolPeer = (e.target as HTMLElement).closest<HTMLElement>('[data-pool-peer]');
    if (poolPeer) {
      update({ pairDrawerOpen: true });
      switchView('pool');
      renderGpuPool();
      const sel = $<HTMLSelectElement>('cluster-pair-peer');
      if (sel) sel.value = poolPeer.dataset.poolPeer;
      $('cluster-pair-code')?.focus();
      return;
    }
    if ((e.target as HTMLElement).closest<HTMLElement>('[data-pool-open]')) {
      switchView('pool');
    }
  });

  $('peers-alert').addEventListener('click', e => {
    if (!(e.target as HTMLElement).closest<HTMLElement>('[data-fix-moderation]')) return;
    switchView('settings');
    showSettingsSection('sharing');
    $('s-moderation_model').focus();
  });

  // The leaderboard and the detail pane's tables; the list of peers has its own sort (above).
  wireTableSorts($('view-peers'), table => (table === 'leaderboard-table' ? renderLeaderboard() : renderPeerSelection()));
}
