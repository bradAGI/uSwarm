// The sidebar's navigation, switching between views, the tabs of Peers and Credits, the toolbar search,
// and the resizable panes of Models, Discover and Peers.
import { formatCredits } from '../../shared/economy/money.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { plural } from '../../lib/format.ts';
import { copiesOf, modelRows } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { DISCOVER_PANE_KEY, MODELS_PANE_KEY, PEERS_PANE_KEY } from '../../store/storage.ts';
import { renderActivity } from '../activity/activity-view.ts';
import { renderSetup } from '../chat/messages.ts';
import { renderModelPicker } from '../chat/model-picker.ts';
import { refreshLocalModels } from '../gpu-pool/pool-models.ts';
import { renderGpuPool } from '../gpu-pool/gpu-pool-view.ts';
import { wirePaneSplitter } from '../../components/splitter.ts';
import { wireTablistKeys } from '../../components/tabs.ts';
import { $, part } from '../../components/dom.ts';
import { loadDiscover, openDiscover, renderDiscover } from '../discover/discover-list.ts';
import { isActiveDownload } from '../models/model-pane.ts';
import { renderModels } from '../models/models-view.ts';
import { loadStarter, needsStarter } from '../models/starter.ts';
import { changeExploreFilters } from '../models/network-filters.ts';
import { renderLeaderboard, renderModeration, renderPeers } from '../peers/peers-view.ts';
import { renderApiKeys } from '../settings/api-keys.ts';
import { renderDesktopSettings } from '../settings/desktop.ts';
import { renderEngineChoices, renderEngineFolders, renderManagedEngine, renderPrivacyUi, scanEngines } from '../settings/engines.ts';
import { refreshWallet, renderPayments } from '../settings/payments.ts';
import { fillSettings } from '../settings/settings-form.ts';
import { renderGroups } from '../groups/groups-view.ts';

// Model filters are views of the same list; each sidebar entry names its view and, for models, its filter.
export const MODEL_FILTERS = { all: () => true, local: row => row.local, network: row => !row.local, attention: row => copiesOf(row).some(model => getState().attention.models.has(model.model_id)) };
// Not a view of the models served: models asked for that nobody serves, listed on their own.
const WANTED = 'wanted';
export const attentionTotal = () => getState().attention.count + (getState().node?.moderation.error ? 1 : 0);
// `short` is the label where the sidebar is a row of tabs, and `brief` a model filter's in the Models view's own strip there.
const NAV_ICONS = {
  chat: '<path d="M2.5 3.5h11v7.5h-6l-3 2.5v-2.5h-2z"/>',
  all: '<rect x="2.5" y="2.5" width="11" height="11" rx="1"/><path d="M5 6h6M5 9.5h6"/>',
  local: '<path d="M3 10.5v2h10v-2M8 2.5v7M5.5 6.5L8 9l2.5-2.5"/>',
  network: '<circle cx="8" cy="8" r="5.5"/><path d="M2.5 8h11M8 2.5a8 8 0 0 1 0 11M8 2.5a8 8 0 0 0 0 11"/>',
  discover: '<circle cx="7" cy="7" r="4.5"/><path d="M10.5 10.5l3 3"/>',
  swarms: '<circle cx="8" cy="3.8" r="1.8"/><circle cx="3.8" cy="11.8" r="1.8"/><circle cx="12.2" cy="11.8" r="1.8"/><path d="M7.1 5.4L4.7 10.2M8.9 5.4l2.4 4.8M5.6 11.8h4.8"/>',
  pool: '<rect x="2" y="3.5" width="4.5" height="9" rx="1"/><rect x="9.5" y="3.5" width="4.5" height="9" rx="1"/><path d="M6.5 8h3"/>',
  peers: '<circle cx="5.5" cy="5.5" r="2.2"/><circle cx="11" cy="6.5" r="1.8"/><path d="M2 13a3.5 3.5 0 0 1 7 0M9 13a2.7 2.7 0 0 1 5 0"/>',
  credits: '<path d="M2 9.5h2.5l2-5 3 7 2-3.5H14"/>',
  settings: '<circle cx="8" cy="8" r="2.2"/><path d="M8 2v2M8 12v2M2 8h2M12 8h2M3.8 3.8l1.4 1.4M10.8 10.8l1.4 1.4M12.2 3.8l-1.4 1.4M5.2 10.8l-1.4 1.4"/>',
};
const navIconSvg = key => `<svg class="nav-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${NAV_ICONS[key] ?? ''}</svg>`;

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
  return getState().node?.settings?.pipeline_public_helper ? 'Public' : getState().node?.settings?.pipeline_helper ? 'Ready' : '';
}

function creditsNavStatus() {
  if (!getState().node) return '';
  const told = getState().node.peers.filter(peer => typeof peer.credit_to_spend === 'number' && Number.isFinite(peer.credit_to_spend));
  if (told.length) return formatCredits(told.reduce((sum, peer) => sum + peer.credit_to_spend, 0));
  return getState().node.payments.accepting || getState().node.payments.paying ? 'USDC' : '';
}

const NAV = [
  { view: 'chat', icon: 'chat', label: 'Chat' },
  { heading: 'Models' },
  { view: 'models', filter: 'all', icon: 'all', label: 'Library', short: 'Library', brief: 'All', count: () => modelRows().length, badgeAlert: attentionTotal },
  { view: 'models', filter: 'local', icon: 'local', label: 'On this device', brief: 'On this device', sub: true, count: () => modelRows().filter(MODEL_FILTERS.local).length },
  { view: 'models', filter: 'network', icon: 'network', label: 'On the network', brief: 'On the network', sub: true, count: () => modelRows().filter(MODEL_FILTERS.network).length },
  { view: 'discover', icon: 'discover', label: 'Get Models', short: 'Get Models', status: () => { const n = (getState().node?.downloads ?? []).filter(isActiveDownload).length; return n ? `${n} ↓` : ''; } },
  { heading: 'Swarms' },
  { view: 'pool', icon: 'pool', label: 'GPU Pool', short: 'Pool', status: poolNavStatus },
  { view: 'swarms', icon: 'swarms', label: 'Friends & Devices', short: 'Swarms', count: () => (getState().node.settings.public_network ? 1 : 0) + (getState().node.groups?.length ?? 0) },
  { view: 'peers', icon: 'peers', label: 'Peers', short: 'Peers', count: () => getState().node.peers.length },
  { view: 'credits', icon: 'credits', label: 'Activity', short: 'Activity' },
  { divider: true },
  { view: 'settings', icon: 'settings', label: 'Settings', short: 'Settings' },
];
let peersTopTab = 'list';

export function renderNav() {
  part('nav').html = NAV.map((item, index) => {
    if (item.heading) return `<h3>${esc(item.heading)}</h3>`;
    if (item.divider) return '<div class="nav-divider" aria-hidden="true"></div>';
    const current = item.view === getState().currentView && (item.filter ?? getState().modelFilter) === getState().modelFilter;
    const n = getState().node && item.count ? item.count() : null;
    const statusText = getState().node && item.status ? item.status() : '';
    const count = n !== null ? `<span class="count">${esc(n)}</span>`
      : statusText ? `<span class="count status">${esc(statusText)}</span>` : '';
    const alertN = getState().node && item.badgeAlert ? item.badgeAlert() : 0;
    const alertBadge = alertN > 0 ? `<span class="nav-alert" title="${esc(plural(alertN, 'item'))} need attention">${esc(alertN)}</span>` : '';
    const label = item.short ? `<span class="nav-label"><span class="long">${esc(item.label)}</span><span class="short">${esc(item.short)}</span></span>` : `<span class="nav-label">${esc(item.label)}</span>`;
    const attrs = `data-view="${esc(item.view)}"${item.filter ? ` data-filter="${esc(item.filter)}"` : ''}`;
    return `<button data-nav="${esc(index)}" ${attrs} class="${item.sub ? 'sub' : ''}" aria-current="${current ? 'page' : 'false'}">${navIconSvg(item.icon)}${label}${count}${alertBadge}</button>`;
  }).join('');
}

function showPeersTopTab(tab) {
  peersTopTab = tab === 'leaderboard' ? 'leaderboard' : 'list';
  for (const btn of $('peers-top-tabs').querySelectorAll<HTMLElement>('[data-peers-view]')) {
    const active = btn.dataset.peersView === peersTopTab;
    btn.setAttribute('aria-selected', String(active));
    btn.tabIndex = active ? 0 : -1;
  }
  $('peers-list-panel').hidden = peersTopTab !== 'list';
  $('peers-leaderboard-panel').hidden = peersTopTab !== 'leaderboard';
  if (getState().currentView === 'peers') syncSearchInput();
  if (getState().node && peersTopTab === 'leaderboard') renderLeaderboard();
}

export function showCreditsTab(tab) {
  update({ creditsTab: tab === 'wallet' ? 'wallet' : 'activity' });
  for (const btn of $('credits-tabs').querySelectorAll<HTMLElement>('[data-credits-tab]')) {
    const active = btn.dataset.creditsTab === getState().creditsTab;
    btn.setAttribute('aria-selected', String(active));
    btn.tabIndex = active ? 0 : -1;
  }
  $('credits-activity-panel').hidden = getState().creditsTab !== 'activity';
  $('credits-wallet-panel').hidden = getState().creditsTab !== 'wallet';
  if (getState().node && getState().creditsTab === 'wallet') {
    renderPayments();
    refreshWallet();
  } else if (getState().node) {
    renderActivity();
  }
}

export function renderCreditsKpi() {
  if (!getState().node) return;
  const told = getState().node.peers.filter(peer => typeof peer.credit_to_spend === 'number' && Number.isFinite(peer.credit_to_spend));
  const spendable = told.reduce((sum, peer) => sum + peer.credit_to_spend, 0);
  const { served, used } = getState().node.totals;
  $('credits-kpi-ratio').textContent = used > 0 ? `${(served / used).toFixed(2)}×` : (served > 0 ? '∞' : '1.00×');
  $('credits-kpi-spend').textContent = told.length ? formatCredits(spendable) : '—';
  $('credits-kpi-earned').textContent = formatCredits(served);
  $('credits-kpi-spent').textContent = formatCredits(used);
  const walletTab = $('credits-wallet-tab');
  if (walletTab) {
    const showWallet = Boolean(getState().node.payments.accepting || getState().node.payments.paying || getState().creditsTab === 'wallet');
    walletTab.hidden = !showWallet;
  }
}

function syncSearchInput() {
  const input = $('list-search') as HTMLInputElement;
  if (getState().currentView === 'models') {
    input.value = getState().modelFilter === 'network' ? getState().exploreFilters.query : getState().modelsQuery;
    input.placeholder = getState().modelFilter === 'network' ? 'Search network models… (/)' : 'Filter library… (/)';
  } else if (getState().currentView === 'peers') {
    input.value = getState().peersQuery;
    input.placeholder = peersTopTab === 'leaderboard' ? 'Filter leaderboard… (/)' : 'Filter peers or models… (/)';
  } else if (getState().currentView === 'swarms') {
    input.value = getState().swarmsQuery;
    input.placeholder = 'Filter swarms… (/)';
  }
}

export function switchView(view, filter = getState().modelFilter) {
  // Backwards-compatible aliases for merged views
  if (view === 'activity') { view = 'credits'; showCreditsTab('activity'); }
  else if (view === 'wallet') { view = 'credits'; showCreditsTab('wallet'); }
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
  syncSearchInput();
  renderNav();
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
    scanEngines();
  }
  if (view === 'credits') {
    renderCreditsKpi();
    if (getState().creditsTab === 'wallet') { renderPayments(); refreshWallet(); }
    else renderActivity();
  }
  if (view === 'peers') {
    renderPeers();
    renderModeration();
    if (peersTopTab === 'leaderboard') renderLeaderboard();
  }
  if (view === 'models') {
    renderModels();
    if (needsStarter() && !getState().pulling) loadStarter();
  }
  if (view === 'discover') {
    renderDiscover();
    if (!getState().discoverLoaded && !getState().discoverLoading) loadDiscover();
  }
}

export const modelsPaneControl = wirePaneSplitter('models-splitter', 'models-pane', 'models-pane-toggle', MODELS_PANE_KEY);
export const discoverPaneControl = wirePaneSplitter('discover-splitter', 'discover-pane', 'discover-pane-toggle', DISCOVER_PANE_KEY);
export const peersPaneControl = wirePaneSplitter('peers-splitter', 'peers-pane', 'peers-pane-toggle', PEERS_PANE_KEY);

// Wires this view's controls; app.ts calls it once, in page order.
export function mountSidebar() {
  $('nav').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const item = NAV[e.target.closest<HTMLElement>('[data-nav]')?.dataset.nav];
    if (!item) return;
    if (item.view === 'discover') update({ discoverWantedMode: false });
    switchView(item.view, item.filter);
  });
  $('peers-top-tabs').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const tab = e.target.closest<HTMLElement>('[data-peers-view]');
    if (tab) showPeersTopTab(tab.dataset.peersView);
  });
  wireTablistKeys($('peers-top-tabs'), tab => showPeersTopTab(tab.dataset.peersView));
  $('credits-tabs').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const tab = e.target.closest<HTMLElement>('[data-credits-tab]');
    if (tab) showCreditsTab(tab.dataset.creditsTab);
  });
  wireTablistKeys($('credits-tabs'), tab => showCreditsTab(tab.dataset.creditsTab));
  $('models-get-btn').addEventListener('click', () => {
    update({ discoverWantedMode: false });
    openDiscover();
  });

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
    } else if (getState().currentView === 'swarms') {
      update({ swarmsQuery: value });
      renderGroups();
    }
  });
}
