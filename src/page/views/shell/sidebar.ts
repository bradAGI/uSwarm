// The sidebar's navigation, switching between views, the tabs of Peers, the toolbar search,
// and the resizable panes of Models, Discover and Peers.
import { formatCredits } from '../../shared/economy/money.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { plural } from '../../lib/format.ts';
import { copiesOf, modelRows, rowKey } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { DISCOVER_PANE_KEY, MODELS_PANE_KEY, PANEL_WIDTH_KEY, PEERS_PANE_KEY, SIDEBAR_KEY, storage } from '../../store/storage.ts';
import { currentDesign, onDesignChange } from './design.ts';
import { renderActivity } from '../activity/activity-view.ts';
import { renderSetup } from '../chat/messages.ts';
import { renderModelPicker } from '../chat/model-picker.ts';
import { refreshLocalModels } from '../gpu-pool/pool-models.ts';
import { renderGpuPool } from '../gpu-pool/gpu-pool-view.ts';
import { button } from '../../components/button.ts';
import { wireEdgeSplitter, wirePaneSplitter } from '../../components/splitter.ts';
import { wireTablistKeys } from '../../components/tabs.ts';
import { $, part } from '../../components/dom.ts';
import { icon } from '../../components/icon.ts';
import type { IconName } from '../../components/icon.ts';
import { loadDiscover, renderDiscover } from '../discover/discover-list.ts';
import { isActiveDownload } from '../models/model-pane.ts';
import { renderModels } from '../models/models-view.ts';
import { loadStarter, needsStarter } from '../models/starter.ts';
import { changeExploreFilters } from '../models/network-filters.ts';
import { renderBlockedPeers, renderLeaderboard, renderModeration, renderPeers, renderSeenPeers, selectPeer } from '../peers/peers-view.ts';
import { renderApiKeys } from '../settings/api-keys.ts';
import { renderDesktopSettings } from '../settings/desktop.ts';
import { renderEngineChoices, renderEngineFolders, renderManagedEngine, renderPrivacyUi, scanEngines } from '../settings/engines.ts';
import { fillSettings } from '../settings/settings-form.ts';
import { applySettingsSearch } from '../settings/settings-search.ts';
import { renderGroups } from '../groups/groups-view.ts';

// Model filters are views of the same list; each sidebar entry names its view and, for models, its filter.
export const MODEL_FILTERS = {
  all: () => true,
  local: row => Boolean(row.local && !row.pool_only),
  network: row => Boolean(!row.local && !row.pool_only),
  split: row => Boolean(row.is_split || row.pool_only || row.cluster?.mode === 'pipeline'),
  attention: row => !row.pool_only && copiesOf(row).some(model => getState().attention.models.has(model.model_id)),
};
// Not a view of the models served: models asked for that nobody serves, listed on their own.
const WANTED = 'wanted';
export const attentionTotal = () => getState().attention.count + (getState().node?.moderation.error ? 1 : 0);
// `brief` is a model filter's label in the Models view's own strip.
const NAV_ICONS: Record<string, IconName> = { chat: 'chat', all: 'library', local: 'device', network: 'network', discover: 'search', swarms: 'swarms', pool: 'pool', peers: 'peers', credits: 'activity', settings: 'settings' };
// Settings also carries Studio's cog, which only Studio shows (Classic keeps its own icon).
const navIconSvg = (key: string) => icon(NAV_ICONS[key] ?? 'library', { className: key === 'settings' ? 'nav-ico nav-ico--classic' : 'nav-ico' })
  + (key === 'settings' ? icon('cog', { className: 'nav-ico nav-ico--studio' }) : '');

function poolNavStatus() {
  const p = getState().node?.pipeline;
  if (p?.status === 'running') {
    const gpus = p.stages?.length ? new Set(p.stages.map(s => s.peer_id).filter(Boolean)).size || 1 : 1;
    return `${gpus} ${gpus === 1 ? 'GPU' : 'GPUs'} · Live`;
  }
  if (p?.status === 'starting' || p?.env?.status === 'installing') return 'Starting';
  if (p?.status === 'waiting') return 'Waiting';
  if (p?.helping?.length) return 'Helping';
  const onlineIds = new Set();
  for (const m of getState().node?.cluster?.machines ?? []) if (m.connected) onlineIds.add(m.peer_id);
  for (const peer of getState().node?.peers ?? []) if (peer.gpu_pool) onlineIds.add(peer.peer_id);
  if (onlineIds.size) {
    const total = getState().node?.settings?.pipeline_all_cloud ? onlineIds.size : onlineIds.size + 1;
    return `${total} ${total === 1 ? 'GPU' : 'GPUs'}`;
  }
  return getState().node?.settings?.pipeline_public_helper
    ? 'Public'
    : (getState().node?.settings?.pipeline_helper || getState().node?.settings?.pipeline_own_helper)
      ? 'Ready'
      : '';
}

const NAV = [
  { view: 'chat', icon: 'chat', label: 'Chat', tip: 'Talk to a model, here or on a peer' },
  { heading: 'Models' },
  { view: 'models', filter: 'all', icon: 'all', label: 'Library', tip: 'Every model you can use, here and on the network', brief: 'All', count: () => modelRows().length, badgeAlert: attentionTotal },
  { view: 'models', filter: 'local', icon: 'local', label: 'On this device', tip: 'The models this device serves', brief: 'On this device', sub: true, count: () => modelRows().filter(MODEL_FILTERS.local).length },
  { view: 'models', filter: 'network', icon: 'network', label: 'On the network', tip: 'The models peers serve', brief: 'On the network', sub: true, count: () => modelRows().filter(MODEL_FILTERS.network).length },
  { view: 'models', filter: 'split', icon: 'pool', label: 'Split across GPUs', tip: 'Models split across multiple GPUs in your pool', brief: 'Split across GPUs', sub: true, count: () => modelRows().filter(MODEL_FILTERS.split).length },
  { view: 'discover', icon: 'discover', label: 'Get Models', tip: 'Find and download models', status: () => { const n = (getState().node?.downloads ?? []).filter(isActiveDownload).length; return n ? `${n} active` : ''; } },
  { heading: 'Network' },
  { view: 'pool', icon: 'pool', label: 'GPU Pool', tip: 'Available GPUs, lending, shard cache, and cluster tuning', status: poolNavStatus },
  { view: 'swarms', icon: 'swarms', label: 'Friends & Devices', tip: 'Your private groups and paired devices', count: () => (getState().node.settings.public_network ? 1 : 0) + (getState().node.groups?.length ?? 0) },
  { view: 'peers', icon: 'peers', label: 'Peers', tip: 'The nodes you are connected to, and how they rank', count: () => getState().node.peers.length },
  { view: 'credits', icon: 'credits', label: 'Activity', tip: 'What you shared and used, by model, peer and day' },
  { divider: true },
  { view: 'settings', icon: 'settings', label: 'Settings', tip: 'How this node runs, shares and connects' },
];
const CLASSIC_NAV = [
  { view: 'chat', icon: 'chat', label: 'Chat', tip: 'Talk to a model, here or on a peer' },
  { view: 'models', filter: 'all', icon: 'all', label: 'Models', tip: 'Every model you can use, here, on the network, or split across GPUs', count: () => modelRows().length, badgeAlert: attentionTotal },
  { view: 'discover', icon: 'discover', label: 'Get Models', tip: 'Find and download models from Hugging Face or peers', status: () => { const n = (getState().node?.downloads ?? []).filter(isActiveDownload).length; return n ? `${n} active` : ''; } },
  { view: 'pool', icon: 'pool', label: 'GPU Pool', tip: 'Your GPUs, per-GPU controls, paired devices, and active splits', status: poolNavStatus },
  { view: 'swarms', icon: 'swarms', label: 'Network', tip: 'Friends, Public Swarm, connected peers, and activity', count: () => getState().node.peers.length },
  { view: 'settings', icon: 'settings', label: 'Settings', tip: 'How this node runs, shares and connects' },
];
const activeNav = () => (currentDesign() === 'studio' ? NAV : CLASSIC_NAV);
let peersTopTab = 'list';
const PEERS_TAB_NAMES = { list: 'Connected peers', leaderboard: 'Leaderboard', seen: 'Seen before' };

// The views Ctrl/Cmd+1 to 9 switch to (views/shell/shortcuts.ts), in the sidebar's order: each
// top-level entry, not the filters under Library.
export const shortcutViews = () => activeNav().filter(item => item.view && !('sub' in item && item.sub)).slice(0, 9).map(item => ({ view: item.view, filter: 'filter' in item ? item.filter : undefined, label: item.label }));

// The name of each view, for the page's one h1 (read by assistive technology) and the window title.
const VIEW_TITLES = { chat: 'Chat', models: 'Models', discover: 'Get Models', pool: 'GPU Pool', swarms: 'Friends & Devices', peers: 'Peers', credits: 'Activity', settings: 'Settings' };

export function renderNav() {
  const items = activeNav();
  const classic = currentDesign() !== 'studio';
  const curView = getState().currentView;
  part('nav').html = items.map((item, index) => {
    if (item.heading) return `<h3>${esc(item.heading)}</h3>`;
    if (item.divider) return '<div class="nav-divider" aria-hidden="true"></div>';
    const current = classic
      ? (item.view === curView || (item.view === 'swarms' && (curView === 'peers' || curView === 'credits')))
      : (item.view === curView && (item.filter ?? getState().modelFilter) === getState().modelFilter);
    const n = getState().node && item.count ? item.count() : null;
    const statusText = getState().node && item.status ? item.status() : '';
    const count = n !== null ? `<span class="count">${esc(n)}</span>`
      : statusText ? `<span class="count status">${esc(statusText)}</span>` : '';
    const alertN = getState().node && item.badgeAlert ? item.badgeAlert() : 0;
    const alertBadge = alertN > 0 ? `<span class="nav-alert" title="${esc(plural(alertN, 'item'))} need attention">${esc(alertN)}</span>` : '';
    const label = `<span class="nav-label">${esc(item.label)}</span>`;
    return button({
      kind: 'bare',
      tip: item.tip,
      className: item.sub ? 'sub' : '',
      html: `${navIconSvg(item.icon)}${label}${count}${alertBadge}`,
      data: { nav: index, view: item.view, filter: item.filter || null, tipTitle: item.label },
      attributes: { 'aria-current': current ? 'page' : 'false' },
    });
  }).join('');
  renderViewHeader();
}

// The part of a view its name is followed by in Studio's header line ("Library / All models").
const MODEL_FILTER_NAMES = { all: 'All models', local: 'On this device', network: 'On the network', split: 'Split across GPUs', attention: 'Needs attention' };
function viewCrumb() {
  const view = getState().currentView;
  if (view === 'models') return MODEL_FILTER_NAMES[getState().modelFilter] ?? '';
  if (view === 'peers') return PEERS_TAB_NAMES[peersTopTab] ?? 'Connected peers';
  if (view === 'settings') return $('settings-tabs').querySelector('[aria-selected="true"]')?.textContent.trim() ?? '';
  return '';
}

// A list's foot: the filter key and what the list holds, as counts (Studio draws it).
const FILTER_KEY = '<kbd class="list-foot__key">/</kbd> filter';
function listFoot(id: string, counts: string[]) {
  part(id).html = `<span>${FILTER_KEY}</span><span class="list-foot__counts">${esc(counts.filter(Boolean).join(' · '))}</span>`;
}
function renderListFeet() {
  const node = getState().node;
  if (!node) return;
  const rows = modelRows();
  const splits = rows.filter(MODEL_FILTERS.split).length;
  listFoot('models-foot', [plural(rows.length, 'model'), `${rows.filter(MODEL_FILTERS.local).length} on this device`, `${rows.filter(MODEL_FILTERS.network).length} on the network`, splits ? `${splits} split` : '']);
  const direct = node.peers.filter(peer => peer.connection?.kind === 'direct').length;
  const relayed = node.peers.filter(peer => peer.connection && peer.connection.kind !== 'direct').length;
  listFoot('peers-foot', [plural(node.peers.length, 'peer'), direct ? `${direct} direct` : '', relayed ? `${relayed} relayed` : '']);
  listFoot('swarms-foot', [plural((node.groups?.length ?? 0) + 2, 'group'), plural(node.cluster?.machines?.length ?? 0, 'paired device')]);
  listFoot('discover-foot', [$('discover-count')?.textContent ?? '']);
}

// The count beside the view's name, from its sidebar entry, the part of the view shown, the app's
// version beside the word mark and the lists' feet (Studio draws them), and the view's name on the
// page's body, which Studio's section list heads with.
export function renderViewHeader() {
  const shown = activeNav().find(item => item.view && item.view === getState().currentView && (currentDesign() !== 'studio' || (item.filter ?? getState().modelFilter) === getState().modelFilter));
  const count = shown?.count && getState().node ? shown.count() : null;
  $('view-count').textContent = count === null ? '' : String(count);
  $('view-count').hidden = count === null;
  const crumb = viewCrumb();
  $('view-crumb').textContent = crumb;
  $('view-crumb').hidden = !crumb;
  document.body.dataset.viewName = VIEW_TITLES[getState().currentView] ?? '';
  const version = getState().node?.shell?.version ?? getState().node?.version ?? '';
  $('brand-version').textContent = version ? `µSwarm v${version}` : '';
  renderListFeet();
}

function showPeersTopTab(tab) {
  peersTopTab = Object.hasOwn(PEERS_TAB_NAMES, tab) ? tab : 'list';
  for (const btn of $('peers-top-tabs').querySelectorAll<HTMLElement>('[data-peers-view]')) {
    const active = btn.dataset.peersView === peersTopTab;
    btn.setAttribute('aria-selected', String(active));
    btn.tabIndex = active ? 0 : -1;
  }
  $('peers-list-panel').hidden = peersTopTab !== 'list';
  $('peers-leaderboard-panel').hidden = peersTopTab !== 'leaderboard';
  $('peers-seen-panel').hidden = peersTopTab !== 'seen';
  if (getState().currentView === 'peers') syncSearchInput();
  renderViewHeader();
  if (getState().node && peersTopTab === 'leaderboard') renderLeaderboard();
  if (getState().node && peersTopTab === 'seen') renderSeenPeers();
}

export function renderCreditsKpi() {
  if (!getState().node) return;
  const told = getState().node.peers.filter(peer => typeof peer.credit_to_spend === 'number' && Number.isFinite(peer.credit_to_spend));
  const spendable = told.reduce((sum, peer) => sum + peer.credit_to_spend, 0);
  const { served, used } = getState().node.totals;
  $('credits-kpi-ratio').textContent = used > 0 ? `${(served / used).toFixed(2)}×` : (served > 0 ? '∞' : '1.00×');
  $('credits-kpi-spend').textContent = told.length ? formatCredits(spendable) : '—';
}

function syncSearchInput() {
  const input = $('list-search') as HTMLInputElement;
  if (getState().currentView === 'models') {
    input.value = getState().modelFilter === 'network' ? getState().exploreFilters.query : getState().modelsQuery;
    input.placeholder = getState().modelFilter === 'network' ? 'Search network (/)' : 'Filter models… (/)';
  } else if (getState().currentView === 'peers') {
    input.value = getState().peersQuery;
    input.placeholder = peersTopTab === 'leaderboard' ? 'Filter leaderboard (/)' : peersTopTab === 'seen' ? 'Filter peers seen before (/)' : 'Filter peers (/)';
  } else if (getState().currentView === 'swarms') {
    input.value = getState().swarmsQuery;
    input.placeholder = 'Filter groups… (/)';
  }
}

export function switchView(view, filter = getState().modelFilter) {
  // Backwards-compatible aliases for merged views
  if (view === 'activity') view = 'credits';
  else if (view === 'leaderboard') { view = 'peers'; showPeersTopTab('leaderboard'); }
  if (view === 'models' && filter === WANTED) {
    update({ discoverWantedMode: true });
    view = 'discover';
  }
  update({ currentView: view });
  update({ modelFilter: filter === WANTED ? 'all' : filter });
  for (const id of ['swarms-status', 'pool-status']) {
    const el = $(id);
    if (el) { el.textContent = ''; el.className = 'status-msg'; }
  }
  for (const el of document.querySelectorAll<HTMLElement>('.view')) el.hidden = el.id !== `view-${view}`;
  for (const el of document.querySelectorAll<HTMLElement>('#toolbar [data-views]')) el.hidden = !el.dataset.views.split(' ').includes(view);
  const netStrip = $('classic-network-strip');
  if (netStrip) netStrip.hidden = !['swarms', 'peers', 'credits'].includes(view);
  for (const tab of $('classic-network-tabs')?.querySelectorAll<HTMLElement>('[data-net-view]') ?? []) {
    const active = tab.dataset.netView === view;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
  }
  syncSearchInput();
  renderNav();
  $('view-title').textContent = VIEW_TITLES[view] ?? 'µSwarm';
  document.title = `${VIEW_TITLES[view] ?? ''}${VIEW_TITLES[view] ? ' · ' : ''}µSwarm`;
  closeNavDrawer();
  if (!getState().node) return;
  if (view === 'chat') {
    renderModelPicker();
    renderSetup();
  }
  if (view === 'swarms') {
    renderGroups();
  }
  if (view === 'pool') {
    renderGpuPool();
    refreshLocalModels();
  }
  if (view === 'settings') {
    renderManagedEngine();
    renderEngineChoices();
    renderEngineFolders();
    renderDesktopSettings();
    renderApiKeys();
    fillSettings();
    renderPrivacyUi();
    renderBlockedPeers();
    scanEngines();
    applySettingsSearch();
  }
  if (view === 'credits') {
    renderCreditsKpi();
    renderActivity();
  }
  if (view === 'peers') {
    renderPeers();
    renderModeration();
    if (peersTopTab === 'leaderboard') renderLeaderboard();
    if (peersTopTab === 'seen') renderSeenPeers();
  }
  if (view === 'models') {
    renderModels();
    refreshLocalModels();
    if (needsStarter() && !getState().pulling) loadStarter();
  }
  if (view === 'discover') {
    renderDiscover();
    if (!getState().discoverLoaded && !getState().discoverLoading) loadDiscover();
  }
}

// Opens Peers on its list with `peerId` selected, and its filter cleared so that the peer shows.
export function openPeerInPeers(peerId: string) {
  update({ peersQuery: '' });
  selectPeer(peerId);
  showPeersTopTab('list');
  switchView('peers');
  $('peers-tbody').querySelector<HTMLElement>(`tr[data-peer-id="${CSS.escape(peerId)}"]`)?.scrollIntoView({ block: 'nearest' });
}

// Opens the Library with the row that holds the exact model `modelId` selected, its filter cleared.
// Returns whether the Library lists it.
export function openModelInLibrary(modelId: string) {
  update({ modelsQuery: '' });
  const row = modelRows().find(candidate => copiesOf(candidate).some(copy => copy.model_id === modelId));
  if (!row) return false;
  update({ selectedKey: rowKey(row) });
  switchView('models', 'all');
  $('models-tbody').querySelector<HTMLElement>(`tr[data-key="${CSS.escape(rowKey(row))}"]`)?.scrollIntoView({ block: 'nearest' });
  return true;
}

export const modelsPaneControl = wirePaneSplitter('models-splitter', 'models-pane', 'models-pane-toggle', MODELS_PANE_KEY);
export const discoverPaneControl = wirePaneSplitter('discover-splitter', 'discover-pane', 'discover-pane-toggle', DISCOVER_PANE_KEY);
export const peersPaneControl = wirePaneSplitter('peers-splitter', 'peers-pane', 'peers-pane-toggle', PEERS_PANE_KEY);

// Under 768 pixels the sidebar is a drawer over the page, opened from the toolbar's menu button.
const NARROW = matchMedia('(max-width: 767px)');
function setNavDrawer(open: boolean) {
  document.body.classList.toggle('nav-open', open);
  $('nav-toggle').setAttribute('aria-expanded', String(open));
  if (open) $('nav').querySelector<HTMLElement>('[aria-current="page"]')?.focus();
}
export function closeNavDrawer() {
  if (!document.body.classList.contains('nav-open')) return;
  setNavDrawer(false);
  if (NARROW.matches) $('nav-toggle').focus();
}

// Wires this view's controls; app.ts calls it once, in page order.
// Studio's sidebar: labelled, or narrowed to its icon rail by the button at its foot. The root's
// data-sidebar says which (boot.ts sets it before the first paint); only Studio's stylesheets read
// it, and the button exists for Studio only (hidden, so out of reach, in Classic).
const WIDE_SIDEBAR = matchMedia('(min-width: 1280px)');
const sidebarChoice = () => {
  const kept = storage.read(SIDEBAR_KEY, null, null);
  return kept === 'collapsed' || kept === 'expanded' ? kept : null;
};
function renderSidebarCollapse() {
  const collapsed = document.documentElement.dataset.sidebar === 'collapsed';
  const toggle = $('sidebar-collapse');
  toggle.hidden = currentDesign() !== 'studio';
  $('panel-splitter').hidden = currentDesign() !== 'studio';
  toggle.setAttribute('aria-expanded', String(!collapsed));
  const words = collapsed ? 'Expand sidebar' : 'Collapse sidebar';
  toggle.setAttribute('aria-label', words);
  toggle.dataset.tip = words;
  part('sidebar-collapse').html = icon(collapsed ? 'chevronRight' : 'chevronLeft');
}
// Studio's view panel is as wide as its owner drags its edge: between its narrowest and its widest,
// and never so wide that the view beside it falls under its own narrowest (styles/design/studio-shell.css).
const PANEL_MIN = 184;
const PANEL_MAX = 360;
const PANEL_DEFAULT = 212;
const PANEL_DEFAULT_NARROW = 184;
const RAIL = 60;
const VIEW_MIN = 420;
function panelRoom() {
  const pane = document.querySelector<HTMLElement>('#main > .view:not([hidden]) .pane:not([data-collapsed="true"])');
  return Math.min(PANEL_MAX, innerWidth - RAIL - (pane?.offsetWidth ?? 0) - VIEW_MIN);
}

function mountSidebarCollapse() {
  const panel = wireEdgeSplitter({
    handle: $('panel-splitter'),
    target: document.documentElement,
    property: '--studio-panel-width',
    storageKey: PANEL_WIDTH_KEY,
    min: PANEL_MIN,
    max: panelRoom,
    defaultWidth: () => (WIDE_SIDEBAR.matches ? PANEL_DEFAULT : PANEL_DEFAULT_NARROW),
    onFold: () => $('sidebar-collapse').click(),
  });
  addEventListener('resize', () => panel.refresh());
  $('sidebar-collapse').addEventListener('click', () => {
    const next = document.documentElement.dataset.sidebar === 'collapsed' ? 'expanded' : 'collapsed';
    document.documentElement.dataset.sidebar = next;
    storage.write(SIDEBAR_KEY, next);
    renderSidebarCollapse();
  });
  // Without a choice of the owner's, the sidebar follows the window: labelled from 1280 px.
  WIDE_SIDEBAR.addEventListener('change', () => {
    if (sidebarChoice()) return;
    document.documentElement.dataset.sidebar = WIDE_SIDEBAR.matches ? 'expanded' : 'collapsed';
    renderSidebarCollapse();
  });
  onDesignChange(() => {
    renderSidebarCollapse();
    renderNav();
  });
  renderSidebarCollapse();
}

export function mountSidebar() {
  mountSidebarCollapse();
  $('nav-toggle').addEventListener('click', () => {
    if (NARROW.matches) setNavDrawer(!document.body.classList.contains('nav-open'));
  });
  $('nav-scrim').addEventListener('click', closeNavDrawer);
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && document.body.classList.contains('nav-open')) closeNavDrawer();
  });
  NARROW.addEventListener('change', () => setNavDrawer(false));
  $('nav').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const item = activeNav()[e.target.closest<HTMLElement>('[data-nav]')?.dataset.nav];
    if (!item) return;
    if (item.view === 'discover') update({ discoverWantedMode: false });
    switchView(item.view, item.filter);
  });
  $('classic-network-tabs')?.addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const tab = e.target.closest<HTMLElement>('[data-net-view]');
    if (tab?.dataset.netView) switchView(tab.dataset.netView);
  });
  if ($('classic-network-tabs')) wireTablistKeys($('classic-network-tabs'), tab => tab.dataset.netView && switchView(tab.dataset.netView));
  $('peers-top-tabs').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const tab = e.target.closest<HTMLElement>('[data-peers-view]');
    if (tab) showPeersTopTab(tab.dataset.peersView);
  });
  wireTablistKeys($('peers-top-tabs'), tab => showPeersTopTab(tab.dataset.peersView));

  $('list-search').addEventListener('input', (e: Event & { target: HTMLInputElement }) => {
    const value = e.target.value;
    if (getState().currentView === 'models') {
      if (getState().modelFilter === 'network') changeExploreFilters({ query: value });
      else {
        update({ modelsQuery: value });
        renderModels();
      }
    } else if (getState().currentView === 'peers') {
      update({ peersQuery: value });
      renderPeers();
      if (peersTopTab === 'leaderboard') renderLeaderboard();
      if (peersTopTab === 'seen') renderSeenPeers();
    } else if (getState().currentView === 'swarms') {
      update({ swarmsQuery: value });
      renderGroups();
    }
  });
}
