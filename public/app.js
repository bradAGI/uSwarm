// The page is a view of the local Sidecar node: it draws the state the node
// pushes and sends chats and settings back. All inference and peer traffic
// happen in the node.
import { ACTIVITY_PERIODS, DEFAULT_PERIOD, summarize } from './lib/economy/activity.js';
import { conversationModel, conversationTitle, newConversation, requestMessages, requestRouting, restoreConversations, trimConversations } from './lib/ui/conversations.js';
import { DEFAULT_FILTERS, EXPLORE_SORTS, OTHER_LEVEL, SIZE_BUCKETS, apiKindOf, apiSnippet, catalogCapabilities, catalogEntries, catalogQuantizations, filteredCatalog, highestOutputPrice, sortedCatalog } from './lib/ui/explore.js';
import { esc } from './lib/ui/html.js';
import { isListingId, meetsBits } from './lib/models/listings.js';
import { markdownBlocks } from './lib/ui/markdown.js';
import { engineHost, needsAttention, servesNothing, shareChoice, shareState } from './lib/models/model-status.js';
import { modelName, titleOf } from './lib/models/model-name.js';
import { restoredColumns } from './lib/ui/model-view.js';
import { CREDIT_DECIMALS, TOKEN_DECIMALS, UNITS_PER_CREDIT, compactCredits, formatCredits, formatTokenAmount, fromBaseUnits, toBaseUnits, typedCount, typedCredits } from './lib/economy/money.js';
import { STATED_QUANTIZATIONS, UNKNOWN_LEVEL } from './lib/models/quantization.js';
import { sseEvents } from './lib/protocol/sse.js';
import {
  ACTIVITY_COLUMNS, ACTIVITY_DESCENDING_FIRST,
  DISCOVER_COLUMNS, DISCOVER_DESCENDING_FIRST,
  FILES_COLUMNS, FILES_DESCENDING_FIRST, FORMAT_LABELS,
  LEADERBOARD_COLUMNS, LEADERBOARD_DESCENDING_FIRST,
  WANTED_COLUMNS, WANTED_DESCENDING_FIRST,
  nextSort, sortedBy,
} from './lib/ui/table-sort.js';

function headerCells(columns, view, attr = 'data-sort') {
  return columns.map(column => {
    const order = view.sort !== column.key ? 'none' : view.descending ? 'descending' : 'ascending';
    return `<th class="${column.head ?? ''}" aria-sort="${order}"${column.title ? ` title="${esc(column.title)}"` : ''}><button type="button" class="sort" ${attr}="${esc(column.key)}">${esc(column.label)}</button></th>`;
  }).join('');
}

function fmtRelativeTime(timestamp) {
  if (!timestamp) return '—';
  const diffSec = Math.max(0, Math.round((Date.now() - timestamp) / 1000));
  if (diffSec < 60) return 'just now';
  const mins = Math.round(diffSec / 60);
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.round(mins / 60);
  if (hrs < 48) return `${hrs}h ago`;
  const days = Math.round(hrs / 24);
  return `${days}d ago`;
}

const $ = id => document.getElementById(id);

// The node pushes its state often, and most pushes leave most of the page as it was. A part
// is rebuilt only when what it shows has changed: rebuilding it anyway would replace the
// element under the pointer in the middle of a click.
const drawnParts = new Map();
const part = id => ({
  set html(value) {
    if (drawnParts.get(id) === value) return;
    drawnParts.set(id, value);
    $(id).innerHTML = value;
  },
});
const plural = (count, noun) => `${count} ${noun}${count === 1 ? '' : 's'}`;
const peerName = ({ nickname, peer_id }) => (nickname ? `${nickname} (${peer_id.slice(0, 8)})` : peer_id.slice(0, 16));
// Base units of credit as the credits a person reads, with their unit ("1 credit", "0.2 credits").
const creditsText = units => `${formatCredits(units)} credit${Math.round(units) === UNITS_PER_CREDIT ? '' : 's'}`;
// The base units of credits as typed ("2,000", "0.2" or "1.5k"). Text that is no amount of credits
// is sent as typed, for the node to refuse.
const creditsTyped = text => typedCredits(text) ?? text;
// A price, `{ input, output }` in base units of credit per million tokens, as credits: what reading and what writing cost.
const priceText = ({ input, output }) => `${formatCredits(input)} in · ${formatCredits(output)} out`;

const SIZE_UNITS = ['B', 'KB', 'MB', 'GB', 'TB'];
// Empty when the engine did not report a size.
function fmtSize(bytes) {
  if (!bytes) return '';
  const unit = Math.min(SIZE_UNITS.length - 1, Math.floor(Math.log10(bytes) / 3));
  return `${(bytes / 10 ** (3 * unit)).toFixed(unit ? 1 : 0)} ${SIZE_UNITS[unit]}`;
}

const storage = {
  read(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw === null ? fallback : JSON.parse(raw);
    } catch (e) {
      console.warn(`[storage] could not read ${key}:`, e);
      return fallback;
    }
  },
  write(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch (e) {
      console.warn(`[storage] could not write ${key}:`, e);
    }
  },
};

async function api(method, path, body) {
  const response = await fetch(path, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : {},
    body: body && JSON.stringify(body),
  });
  let result = null;
  try {
    result = await response.json();
  } catch {
    if (!response.ok) throw new Error(`Request failed (${response.status})`);
    return null;
  }
  if (!response.ok) throw Object.assign(new Error(result?.error?.message ?? `Request failed (${response.status})`), { errors: result?.error?.errors });
  return result;
}

// ============================================================
// State pushed by the node
// ============================================================
let state = null;

// Where a model runs, as { tone, text }: here, or at peers.
// The machine one of your models runs on: this one, or the host of an engine on another machine
// of yours, which this node only passes requests to.
const placeOf = model => engineHost(model.source) ?? 'this device';

// Where a model runs: on peers, on this machine, or on another machine one of its engines is on.
// Whether it can serve is the Sharing column's to say.
function runsOn(model) {
  if (model.seeded_only) return { tone: model.seeding ? 'ok' : '', text: 'On disk' };
  if (model.swarm_only) return { tone: 'peer', text: `Swarm (${plural(model.seeders, 'seeder')})` };
  if (!model.local) return { tone: 'peer', text: plural(model.peers, 'peer') };
  return { tone: 'ok', text: capitalized(placeOf(model)) };
}

// What needs the owner's attention, worked out once for each state the node pushes (lib/model-status.js).
let attention = needsAttention([]);
let cachedModels = [];
let cachedRows = [];
// Quick-filter query typed in the toolbar, kept per view (`models` or `peers`).
let modelsQuery = '';
let peersQuery = '';
let swarmsQuery = '';

// One row per exact model, local ones first. Cached per state push so repeated reads stay cheap.
function allModels() {
  return cachedModels;
}

function buildAllModels() {
  const byId = new Map();
  for (const engine of state.engines) {
    for (const model of engine.models) {
      if (!byId.has(model.model_id)) byId.set(model.model_id, { ...model.facts, ...model, local: true, source: engine.url, cluster: engine.cluster });
    }
  }
  for (const model of state.seeded_models ?? []) {
    if (!byId.has(model.model_id)) {
      byId.set(model.model_id, {
        ...model.facts, ...model, local: true, seeded_only: true, source: 'models_dir',
        peers: 0, loaded: null, price: { input: 0, output: 0 },
      });
    }
  }
  for (const model of state.network_models) byId.set(model.model_id, { ...model, local: false, source: plural(model.peers, 'peer') });
  for (const model of state.swarm_models ?? []) {
    if (!byId.has(model.model_id)) {
      byId.set(model.model_id, {
        ...model, local: false, swarm_only: true, source: 'swarm',
        peers: model.seeders, offers: [], capabilities: [], loaded: null, price: { input: 0, output: 0 },
      });
    }
  }
  return [...byId.values()];
}

// The models a chat can be had with.
const chatModels = () => allModels().filter(model => (Array.isArray(model.capabilities) ? model.capabilities.includes('chat') : model.capabilities?.chat !== false));

// The rows of the Models list, from the node's listings (lib/listings.js). Cached per state push.
function modelRows() {
  return cachedRows;
}

function buildModelRows() {
  const byId = new Map(allModels().map(model => [model.model_id, model]));
  const rowsOf = (listings, local) => listings.map(listing => {
    const copies = listing.copies.map(copy => byId.get(copy.model_id));
    const shared = { price_range: listing.price_range, best_tokens_per_second: local ? null : listing.best_tokens_per_second };
    return copies.length > 1
      ? { key: `${local ? 'local' : 'network'} ${listing.listing_id}`, listing, copies, local, ...shared }
      : { ...copies[0], ...shared };
  });
  const seededRows = (state.seeded_models ?? []).map(m => byId.get(m.model_id)).filter(Boolean);
  const swarmRows = (state.swarm_models ?? []).map(m => byId.get(m.model_id)).filter(m => m?.swarm_only);
  return [...rowsOf(state.local_listings, true), ...seededRows, ...rowsOf(state.network_listings, false), ...swarmRows];
}

const rowKey = row => row.key ?? row.model_id;
const copiesOf = row => row.copies ?? [row];

// What a row's "Chat with model" talks to: any copy of a listing of several, else the exact model.
const chatTargetOf = row => (row.listing ? row.listing.listing_id : row.model_id);

// The listings of several copies a chat can be had with, by the copies that chat, here and on
// the network together: `{ model_id, name, listing: true, local, copies, providers }`, where
// `model_id` is the listing's id and `local` says a copy here answers first.
function chatListings() {
  const chatting = new Map(chatModels().map(model => [model.model_id, model]));
  const byId = new Map();
  for (const listing of [...state.local_listings, ...state.network_listings]) {
    const target = byId.get(listing.listing_id) ?? { model_id: listing.listing_id, name: listing.name, listing: true, local: false, copies: [], providers: 0 };
    const copies = listing.copies.map(copy => chatting.get(copy.model_id)).filter(Boolean);
    target.copies.push(...copies);
    target.local ||= copies.some(copy => copy.local);
    target.providers += listing.providers ?? 0;
    byId.set(listing.listing_id, target);
  }
  return [...byId.values()].filter(target => target.copies.length > 1);
}

// Everything a chat can talk to: exact models first, so that a conversation with none chosen gets one.
const chatTargets = () => [...chatModels(), ...chatListings()];

function applyState(next) {
  const first = state === null;
  state = next;
  cachedModels = buildAllModels();
  cachedRows = buildModelRows();
  attention = needsAttention(state.engines);
  catalog = catalogEntries(state.network_listings, state.network_models);
  renderNav();
  renderStatusBar();
  renderSharingControl();
  const appVer = state.shell?.version || state.version;
  if (appVer && $('welcome-version')) $('welcome-version').textContent = `Version ${appVer}`;
  handlePendingLink();
  if (pendingChatPoolRepo && state?.pipeline?.status === 'running') {
    const target = findPooledChatModel(pendingChatPoolRepo);
    if (target) {
      pendingChatPoolRepo = '';
      selectChatModel(target.model_id);
      if (currentView === 'chat') $('chat-prompt')?.focus();
    }
  }
  if (currentView === 'chat') {
    renderModelPicker();
    renderSetup();
  } else if (currentView === 'models') {
    renderModels();
  } else if (currentView === 'discover') {
    renderDiscover();
  } else if (currentView === 'swarms') {
    renderGroups();
  } else if (currentView === 'pool') {
    renderCluster();
  } else if (currentView === 'peers') {
    renderPeers();
    renderModeration();
    renderLeaderboard();
  } else if (currentView === 'credits') {
    renderCreditsKpi();
    renderActivity();
    renderPayments();
  } else if (currentView === 'settings') {
    renderManagedEngine();
    renderEngineChoices();
    renderEngineFolders();
    renderDesktopSettings();
    renderApiKeys();
    renderPrivacyUi();
  }
  renderPaymentsStatus();
  if (!$('welcome-screen').hidden && welcomeStep === 3) renderWelcomeEngine();
  if (first && !$('welcome-screen').hidden && welcomeStep === 4) fillWelcomeToggles();
  if (first) {
    renderModelPicker();
    renderManagedEngine();
    renderDesktopSettings();
    fillSettings();
    renderPrivacyUi();
    fillPayments();
    renderPayments();
    $('loading-overlay').remove();
  }
}

const events = new EventSource('/api/events');
events.onmessage = e => applyState(JSON.parse(e.data));
// The browser reconnects on its own; until then the status bar says the node is gone.
events.onerror = () => {
  $('peer-count').textContent = 'Node not running';
  $('peer-count').dataset.state = 'offline';
};

const SHARING_LABELS = {
  active: 'Sharing',
  paused: 'Sharing paused',
  waiting_for_idle: 'Sharing once you are away',
  waiting_for_power: 'Sharing once on AC power',
};

function renderSharingControl() {
  const button = $('toggle-sharing');
  const label = $('toggle-sharing-label');
  if (state.moderation.error) {
    button.className = 'btn btn-warn';
    button.firstChild.textContent = '⚠ ';
    label.textContent = 'Serving halted';
    button.setAttribute('aria-label', 'Serving halted — open sharing settings');
    button.title = state.moderation.error;
    return;
  }
  button.className = 'btn';
  const { status, override } = state.sharing;
  if (override === 'paused') {
    button.firstChild.textContent = '▶ ';
    label.textContent = 'Resume sharing';
    button.setAttribute('aria-label', 'Resume sharing');
    button.title = 'Resume serving peers';
  } else if (override === 'active') {
    button.firstChild.textContent = '⏸ ';
    label.textContent = 'Follow rules';
    button.setAttribute('aria-label', 'Follow sharing rules');
    button.title = 'Follow the sharing rules again';
  } else if (status === 'active') {
    button.firstChild.textContent = '⏸ ';
    label.textContent = 'Pause sharing';
    button.setAttribute('aria-label', 'Pause sharing');
    button.title = 'Pause serving peers (your own chats keep working)';
  } else {
    button.firstChild.textContent = '▶ ';
    label.textContent = 'Share now';
    button.setAttribute('aria-label', 'Share now');
    button.title = 'Serve peers now, overriding the sharing rules';
  }
}

async function toggleSharingAction() {
  if (!state) return;
  if (state.moderation.error) {
    switchView('settings');
    showSettingsSection('sharing');
    $('s-moderation_model').focus();
    return;
  }
  const button = $('toggle-sharing');
  button.disabled = true;
  try {
    applyState(await api('POST', '/api/sharing/toggle', {}));
  } catch (err) {
    console.error('[sharing] could not toggle sharing:', err.message);
  } finally {
    button.disabled = false;
  }
}

$('toggle-sharing').addEventListener('click', toggleSharingAction);

function renderStatusBar() {
  const count = state.peers.length;
  $('peer-count').textContent = plural(count, 'peer');
  $('peer-count').dataset.state = count ? 'ok' : 'idle';
  const transfers = state.transfers ?? [];
  const serving = transfers.filter(item => item.direction === 'serving');
  const asking = transfers.filter(item => item.direction === 'asking');
  const rateText = list => {
    const rate = list.reduce((sum, item) => sum + (item.tokens_per_second ?? 0), 0);
    return rate ? ` · ${rate} tok/s` : '';
  };
  const activeDownloads = (state.downloads ?? []).filter(d => d.status === 'downloading' || d.status === 'verifying');
  const dlRate = activeDownloads.reduce((sum, d) => sum + (d.bytes_per_second ?? 0), 0);
  const liveParts = [
    serving.length && `↑ ${serving.length} serving${rateText(serving)}`,
    asking.length && `↓ ${asking.length} asking${rateText(asking)}`,
    activeDownloads.length && `↓ ${plural(activeDownloads.length, 'file')}${dlRate ? ` · ${fmtSize(dlRate)}/s` : ''}`,
  ].filter(Boolean);
  $('live-transfers').hidden = !liveParts.length;
  $('live-transfers').textContent = liveParts.join(' · ');
  // Swarm Ratio status bar pill (full breakdown in hover tooltip & Activity).
  const told = state.peers.filter(peer => typeof peer.credit_to_spend === 'number' && Number.isFinite(peer.credit_to_spend));
  const spendable = told.reduce((sum, peer) => sum + peer.credit_to_spend, 0);
  const { served, used } = state.totals;
  const sharedCount = state.engines.flatMap(e => e.models).filter(m => m.shared).length;
  const btSeeds = state.pirateface?.seeding_count ?? 0;
  const lendingGpu = Boolean(state.settings?.pipeline_helper);
  const isContributing = sharedCount > 0 || btSeeds > 0 || lendingGpu;
  const newcomerGrace = used < 50_000;
  const ratioTag = used > 0
    ? (isContributing && served < used ? `Ratio ${(served / used).toFixed(2)}× · Seeding` : `Ratio ${(served / used).toFixed(2)}×`)
    : (served > 0 ? 'Ratio ∞' : 'Ratio 1.00×');
  $('ratio').textContent = ratioTag;
  $('ratio').dataset.spent = formatCredits(used);
  if (told.length) $('ratio').dataset.spendable = spendable;
  else delete $('ratio').dataset.spendable;
  $('ratio').title = `Swarm ratio — shared ${formatCredits(served)} · used ${formatCredits(used)}`
    + (told.length ? ` · priority balance ${formatCredits(spendable)}` : '')
    + '. Sharing models or lending your GPU always works at any ratio and unchokes you across the public swarm; idle peers are free for newcomers. Click to open Activity.';
  $('ratio').dataset.state = (used === 0 || served >= used || isContributing || newcomerGrace) ? 'ok' : 'low';
  if (state.moderation.error) {
    $('sharing-state').textContent = 'Sharing halted';
    $('sharing-state').dataset.state = 'halted';
    $('sharing-state').title = `${state.moderation.error}. Click to fix in Network & sharing settings.`;
  } else {
    const btTag = btSeeds > 0 ? ` · ${btSeeds} seeded` : '';
    $('sharing-state').textContent = state.sharing.status === 'active'
      ? (sharedCount || btSeeds ? `${sharedCount ? `Seeding ${sharedCount}` : 'Seeding'}${btTag}` : 'Nothing shared yet')
      : SHARING_LABELS[state.sharing.status];
    $('sharing-state').dataset.state = state.sharing.status;
    $('sharing-state').title = 'Sharing and seeding status. Click to open Network & sharing settings (use Pause sharing in the toolbar to pause).';
  }
  const reachable = state.engines.filter(engine => !engine.error).length;
  const managed = state.managed_engine;
  $('engine-count').textContent = managed?.status === 'running'
    ? 'Engine: Ready'
    : managed?.status === 'installing'
      ? `Installing engine${typeof managed.progress === 'number' ? ` ${managed.progress}%` : '…'}`
      : managed?.installed && reachable === 0
        ? 'Engine: Ready'
        : `Engines ${reachable}/${state.engines.length}`;
  $('engine-count').title = managed?.installed && reachable === 0
    ? 'llama-server is installed and ready — download or start a model to serve it. Click to open Engines settings.'
    : 'Connected inference engines. Click to open Engines settings.';
  $('privacy-state').hidden = !state.settings.privacy_relay_only;
  const selfLabel = state.settings.nickname
    ? peerName({ nickname: state.settings.nickname, peer_id: state.peer_id })
    : `You: ${state.peer_id.slice(0, 8)}`;
  if (!$('self-id').dataset.copying) $('self-id').textContent = `${selfLabel} ⧉`;
}

// Clickable status bar actions.
$('peer-count').addEventListener('click', () => switchView('peers'));
$('privacy-state').addEventListener('click', () => {
  switchView('settings');
  showSettingsSection('sharing');
});
$('live-transfers').addEventListener('click', () => {
  discoverTab = 'transfers';
  switchView('discover');
  discoverPaneControl.expand();
  renderDiscoverDetail();
});
$('ratio').addEventListener('click', () => {
  showCreditsTab('activity');
  switchView('credits');
});
$('sharing-state').addEventListener('click', () => {
  switchView('settings');
  showSettingsSection('sharing');
});
$('payments-state').addEventListener('click', () => {
  const walletTab = $('credits-wallet-tab');
  if (walletTab) walletTab.hidden = false;
  showCreditsTab('wallet');
  switchView('credits');
});
$('open-optional-usdc')?.addEventListener('click', () => {
  const walletTab = $('credits-wallet-tab');
  if (walletTab) walletTab.hidden = false;
  showCreditsTab('wallet');
  switchView('credits');
});
$('engine-count').addEventListener('click', () => {
  switchView('settings');
  showSettingsSection('engines');
});
$('update-status').addEventListener('click', async () => {
  const upd = state?.shell?.updates;
  if (!upd) return;
  if (upd.status === 'ready') {
    await triggerInstallUpdate();
    return;
  }
  switchView('settings');
  showSettingsSection('general');
});
$('self-id').addEventListener('click', e => state && copyText(e.currentTarget, state.peer_id));

// ============================================================
// Sidebar
// ============================================================
// Model filters are views of the same list; each sidebar entry names its view and, for models, its filter.
const MODEL_FILTERS = { all: () => true, local: row => row.local, network: row => !row.local, attention: row => copiesOf(row).some(model => attention.models.has(model.model_id)) };
// Not a view of the models served: models asked for that nobody serves, listed on their own.
const WANTED = 'wanted';
const attentionTotal = () => attention.count + (state?.moderation.error ? 1 : 0);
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
  const p = state?.pipeline;
  if (p?.status === 'running') {
    const gpus = p.stages?.length ? new Set(p.stages.map(s => s.peer_id).filter(Boolean)).size || 1 : 1;
    return `${gpus} ${gpus === 1 ? 'GPU' : 'GPUs'} · Live`;
  }
  if (p?.status === 'starting' || p?.env?.status === 'installing') return 'Starting';
  if (p?.status === 'waiting') return 'Waiting';
  if (p?.helping?.length) return 'Helping';
  const onlineIds = new Set();
  for (const m of state?.cluster?.machines ?? []) if (m.connected) onlineIds.add(m.peer_id);
  for (const peer of state?.peers ?? []) if (peer.gpu_pool) onlineIds.add(peer.peer_id);
  if (onlineIds.size) {
    const total = state?.settings?.pipeline_all_cloud ? onlineIds.size : onlineIds.size + 1;
    return `${total} ${total === 1 ? 'GPU' : 'GPUs'}`;
  }
  return state?.settings?.pipeline_public_helper ? 'Public' : state?.settings?.pipeline_helper ? 'Ready' : '';
}

function creditsNavStatus() {
  if (!state) return '';
  const told = state.peers.filter(peer => typeof peer.credit_to_spend === 'number' && Number.isFinite(peer.credit_to_spend));
  if (told.length) return formatCredits(told.reduce((sum, peer) => sum + peer.credit_to_spend, 0));
  return state.payments.accepting || state.payments.paying ? 'USDC' : '';
}

const NAV = [
  { view: 'chat', icon: 'chat', label: 'Chat' },
  { heading: 'Models' },
  { view: 'models', filter: 'all', icon: 'all', label: 'Library', short: 'Library', brief: 'All', count: () => modelRows().length, badgeAlert: attentionTotal },
  { view: 'models', filter: 'local', icon: 'local', label: 'On this device', brief: 'On this device', sub: true, count: () => modelRows().filter(MODEL_FILTERS.local).length },
  { view: 'models', filter: 'network', icon: 'network', label: 'On the network', brief: 'On the network', sub: true, count: () => modelRows().filter(MODEL_FILTERS.network).length },
  { view: 'discover', icon: 'discover', label: 'Get Models', short: 'Get Models', status: () => { const n = (state?.downloads ?? []).filter(isActiveDownload).length; return n ? `${n} ↓` : ''; } },
  { heading: 'Swarms' },
  { view: 'pool', icon: 'pool', label: 'GPU Pool', short: 'Pool', status: poolNavStatus },
  { view: 'swarms', icon: 'swarms', label: 'Friends & Devices', short: 'Swarms', count: () => (state.settings.public_network ? 1 : 0) + (state.groups?.length ?? 0) },
  { view: 'peers', icon: 'peers', label: 'Peers', short: 'Peers', count: () => state.peers.length },
  { view: 'credits', icon: 'credits', label: 'Activity', short: 'Activity' },
  { divider: true },
  { view: 'settings', icon: 'settings', label: 'Settings', short: 'Settings' },
];
let currentView = 'chat';
let modelFilter = 'all';
let settingsSection = 'general';
let peersTopTab = 'list';
let creditsTab = 'activity';

function renderNav() {
  part('nav').html = NAV.map((item, index) => {
    if (item.heading) return `<h3>${item.heading}</h3>`;
    if (item.divider) return '<div class="nav-divider" aria-hidden="true"></div>';
    const current = item.view === currentView && (item.filter ?? modelFilter) === modelFilter;
    const n = state && item.count ? item.count() : null;
    const statusText = state && item.status ? item.status() : '';
    const count = n !== null ? `<span class="count">${n}</span>`
      : statusText ? `<span class="count status">${esc(statusText)}</span>` : '';
    const alertN = state && item.badgeAlert ? item.badgeAlert() : 0;
    const alertBadge = alertN > 0 ? `<span class="nav-alert" title="${plural(alertN, 'item')} need attention">${alertN}</span>` : '';
    const label = item.short ? `<span class="nav-label"><span class="long">${item.label}</span><span class="short">${item.short}</span></span>` : `<span class="nav-label">${item.label}</span>`;
    const attrs = `data-view="${item.view}"${item.filter ? ` data-filter="${item.filter}"` : ''}`;
    return `<button data-nav="${index}" ${attrs} class="${item.sub ? 'sub' : ''}" aria-current="${current ? 'page' : 'false'}">${navIconSvg(item.icon)}${label}${count}${alertBadge}</button>`;
  }).join('');
}

function showPeersTopTab(tab) {
  peersTopTab = tab === 'leaderboard' ? 'leaderboard' : 'list';
  for (const btn of $('peers-top-tabs').querySelectorAll('[data-peers-view]')) {
    const active = btn.dataset.peersView === peersTopTab;
    btn.setAttribute('aria-selected', String(active));
    btn.tabIndex = active ? 0 : -1;
  }
  $('peers-list-panel').hidden = peersTopTab !== 'list';
  $('peers-leaderboard-panel').hidden = peersTopTab !== 'leaderboard';
  if (currentView === 'peers') syncSearchInput();
  if (state && peersTopTab === 'leaderboard') renderLeaderboard();
}

function showCreditsTab(tab) {
  creditsTab = tab === 'wallet' ? 'wallet' : 'activity';
  for (const btn of $('credits-tabs').querySelectorAll('[data-credits-tab]')) {
    const active = btn.dataset.creditsTab === creditsTab;
    btn.setAttribute('aria-selected', String(active));
    btn.tabIndex = active ? 0 : -1;
  }
  $('credits-activity-panel').hidden = creditsTab !== 'activity';
  $('credits-wallet-panel').hidden = creditsTab !== 'wallet';
  if (state && creditsTab === 'wallet') {
    renderPayments();
    refreshWallet();
  } else if (state) {
    renderActivity();
  }
}

function renderCreditsKpi() {
  if (!state) return;
  const told = state.peers.filter(peer => typeof peer.credit_to_spend === 'number' && Number.isFinite(peer.credit_to_spend));
  const spendable = told.reduce((sum, peer) => sum + peer.credit_to_spend, 0);
  const { served, used } = state.totals;
  $('credits-kpi-ratio').textContent = used > 0 ? `${(served / used).toFixed(2)}×` : (served > 0 ? '∞' : '1.00×');
  $('credits-kpi-spend').textContent = told.length ? formatCredits(spendable) : '—';
  $('credits-kpi-earned').textContent = formatCredits(served);
  $('credits-kpi-spent').textContent = formatCredits(used);
  const walletTab = $('credits-wallet-tab');
  if (walletTab) {
    const showWallet = Boolean(state.payments.accepting || state.payments.paying || creditsTab === 'wallet');
    walletTab.hidden = !showWallet;
  }
}

function syncSearchInput() {
  const input = $('list-search');
  if (currentView === 'models') {
    input.value = modelFilter === 'network' ? exploreFilters.query : modelsQuery;
    input.placeholder = modelFilter === 'network' ? 'Search network models… (/)' : 'Filter library… (/)';
  } else if (currentView === 'peers') {
    input.value = peersQuery;
    input.placeholder = peersTopTab === 'leaderboard' ? 'Filter leaderboard… (/)' : 'Filter peers or models… (/)';
  } else if (currentView === 'swarms') {
    input.value = swarmsQuery;
    input.placeholder = 'Filter swarms… (/)';
  }
}

function switchView(view, filter = modelFilter) {
  // Backwards-compatible aliases for merged views
  if (view === 'activity') { view = 'credits'; showCreditsTab('activity'); }
  else if (view === 'wallet') { view = 'credits'; showCreditsTab('wallet'); }
  else if (view === 'leaderboard') { view = 'peers'; showPeersTopTab('leaderboard'); }
  if (view === 'models' && filter === WANTED) {
    discoverWantedMode = true;
    view = 'discover';
  }
  currentView = view;
  modelFilter = filter === WANTED ? 'all' : filter;
  for (const id of ['swarms-status', 'pool-status']) {
    const el = $(id);
    if (el) { el.textContent = ''; el.className = 'status-msg'; }
  }
  for (const el of document.querySelectorAll('.view')) el.hidden = el.id !== `view-${view}`;
  for (const el of document.querySelectorAll('#toolbar [data-views]')) el.hidden = !el.dataset.views.split(' ').includes(view);
  syncSearchInput();
  renderNav();
  if (!state) return;
  if (view === 'chat') {
    renderModelPicker();
    renderSetup();
  }
  if (view === 'swarms') {
    renderGroups();
  }
  if (view === 'pool') {
    renderCluster();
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
    if (creditsTab === 'wallet') { renderPayments(); refreshWallet(); }
    else renderActivity();
  }
  if (view === 'peers') {
    renderPeers();
    renderModeration();
    if (peersTopTab === 'leaderboard') renderLeaderboard();
  }
  if (view === 'models') {
    renderModels();
    if (needsStarter() && !pulling) loadStarter();
  }
  if (view === 'discover') {
    renderDiscover();
    if (!discoverLoaded && !discoverLoading) loadDiscover();
  }
}

$('nav').addEventListener('click', e => {
  const item = NAV[e.target.closest('[data-nav]')?.dataset.nav];
  if (!item) return;
  if (item.view === 'discover') discoverWantedMode = false;
  switchView(item.view, item.filter);
});
$('peers-top-tabs').addEventListener('click', e => {
  const tab = e.target.closest('[data-peers-view]');
  if (tab) showPeersTopTab(tab.dataset.peersView);
});
wireTablistKeys($('peers-top-tabs'), tab => showPeersTopTab(tab.dataset.peersView));
$('credits-tabs').addEventListener('click', e => {
  const tab = e.target.closest('[data-credits-tab]');
  if (tab) showCreditsTab(tab.dataset.creditsTab);
});
wireTablistKeys($('credits-tabs'), tab => showCreditsTab(tab.dataset.creditsTab));
$('models-get-btn').addEventListener('click', () => {
  discoverWantedMode = false;
  openDiscover();
});

$('list-search').addEventListener('input', e => {
  const value = e.target.value;
  if (currentView === 'models') {
    if (modelFilter === 'network') changeExploreFilters({ query: value });
    else {
      modelsQuery = value;
      renderModels();
    }
  } else if (currentView === 'peers') {
    peersQuery = value;
    renderPeers();
    if (peersTopTab === 'leaderboard') renderLeaderboard();
  } else if (currentView === 'swarms') {
    swarmsQuery = value;
    renderGroups();
  }
});

// Wire arrow-key navigation onto any horizontal ARIA tablist (`role="tablist"`).
function wireTablistKeys(list, onSelect) {
  list.addEventListener('keydown', e => {
    if (!e.target.matches('[role="tab"]') || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
    e.preventDefault();
    const tabs = [...list.querySelectorAll('[role="tab"]:not([hidden])')];
    const at = tabs.indexOf(e.target);
    const next = { ArrowLeft: tabs.at(at - 1), ArrowRight: tabs[(at + 1) % tabs.length], Home: tabs[0], End: tabs.at(-1) }[e.key];
    if (!next) return;
    onSelect(next);
    next.focus();
  });
}

// Draggable horizontal splitter + collapse toggle for a view's bottom inspector pane.
function wirePaneSplitter(splitterId, paneId, toggleId, storageKey) {
  const splitter = $(splitterId);
  const pane = $(paneId);
  const toggle = $(toggleId);
  const saved = storage.read(storageKey, null);
  let lastHeight = typeof saved?.height === 'number' && saved.height >= 120 ? saved.height : null;
  if (lastHeight) pane.style.height = `${lastHeight}px`;
  const applyCollapsed = collapsed => {
    pane.dataset.collapsed = String(collapsed);
    toggle.textContent = collapsed ? '▴ Show' : '▾ Hide';
    toggle.setAttribute('aria-expanded', String(!collapsed));
    if (!collapsed && lastHeight) pane.style.height = `${lastHeight}px`;
  };
  applyCollapsed(saved?.collapsed === true);
  toggle.addEventListener('click', () => {
    const collapsing = pane.dataset.collapsed !== 'true';
    if (collapsing && pane.offsetHeight >= 120) lastHeight = pane.offsetHeight;
    applyCollapsed(collapsing);
    storage.write(storageKey, { height: lastHeight ?? pane.offsetHeight, collapsed: collapsing });
  });
  splitter.addEventListener('dblclick', () => toggle.click());
  splitter.addEventListener('keydown', e => {
    if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return;
    e.preventDefault();
    const view = pane.parentElement;
    const maxH = Math.max(160, view.clientHeight - 160);
    const base = pane.dataset.collapsed === 'true' ? (lastHeight ?? 180) : pane.offsetHeight;
    const next = Math.max(120, Math.min(maxH, base + (e.key === 'ArrowUp' ? 24 : -24)));
    lastHeight = next;
    applyCollapsed(false);
    pane.style.height = `${next}px`;
    storage.write(storageKey, { height: next, collapsed: false });
  });
  splitter.addEventListener('pointerdown', e => {
    e.preventDefault();
    splitter.setPointerCapture(e.pointerId);
    splitter.dataset.dragging = 'true';
    const view = pane.parentElement;
    const maxH = Math.max(160, view.clientHeight - 160);
    const startY = e.clientY;
    const startH = pane.dataset.collapsed === 'true' ? (lastHeight ?? 180) : pane.offsetHeight;
    applyCollapsed(false);
    const onMove = ev => {
      const next = Math.max(120, Math.min(maxH, startH + (startY - ev.clientY)));
      lastHeight = next;
      pane.style.height = `${next}px`;
    };
    const onUp = () => {
      delete splitter.dataset.dragging;
      splitter.removeEventListener('pointermove', onMove);
      splitter.removeEventListener('pointerup', onUp);
      splitter.removeEventListener('pointercancel', onUp);
      storage.write(storageKey, { height: lastHeight ?? pane.offsetHeight, collapsed: false });
    };
    splitter.addEventListener('pointermove', onMove);
    splitter.addEventListener('pointerup', onUp);
    splitter.addEventListener('pointercancel', onUp);
  });
  return {
    toggle: () => toggle.click(),
    expand: () => {
      if (pane.dataset.collapsed === 'true') toggle.click();
    },
  };
}

const modelsPaneControl = wirePaneSplitter('models-splitter', 'models-pane', 'models-pane-toggle', 'sidecar_models_pane');
const discoverPaneControl = wirePaneSplitter('discover-splitter', 'discover-pane', 'discover-pane-toggle', 'sidecar_discover_pane');
const peersPaneControl = wirePaneSplitter('peers-splitter', 'peers-pane', 'peers-pane-toggle', 'sidecar_peers_pane');

// ============================================================
// Models
// ============================================================
// A device with no model of its own is offered a first one through Ollama. `starter` is
// what the node last said about it, `pulling` the progress of the download this page began.
let starter = null;
let pulling = null;
let starterError = '';
// Whether the model about to be downloaded is to be offered to peers: private, like any model, unless the owner says so.
let shareStarter = false;

const needsStarter = () => (modelFilter === 'all' || modelFilter === 'local') && !allModels().some(MODEL_FILTERS.local);

function starterModels({ models, pull }) {
  const active = pulling ?? pull;
  return `<table><thead><tr><th>Starter model</th><th class="wide fit">From</th><th class="wide fit">License</th><th class="fit num">Size</th><th class="fit"></th></tr></thead><tbody>${models.map(model => {
    const share = Math.min(100, 100 * (active?.completed ?? 0) / model.size_bytes);
    const action = active?.model === model.name
      ? `<span class="bar" data-starter-progress="${active.completed}"><i style="width:${share}%"></i></span><button class="btn" data-starter-cancel>Cancel</button>`
      : `<button class="btn" data-starter-pull="${esc(model.name)}"${active ? ' disabled' : ''}>${model.pulled ? 'Use' : 'Download'}</button>`;
    return `<tr>
        <td title="${esc(model.name)}">${esc(model.name)}</td>
        <td class="wide fit">${esc(model.publisher)}</td>
        <td class="wide fit">${esc(model.license)}</td>
        <td class="fit num">${fmtSize(model.size_bytes)}</td>
        <td class="fit"><span class="starter-action">${action}</span></td>
      </tr>`;
  }).join('')}</tbody></table>`;
}

// Unified engine table used by Settings → Engines.
function engineCatalogHtml({ includeUninstall = false } = {}) {
  const m = state?.managed_engine;
  const engines = state?.engines ?? [];
  const otherInstalled = new Map((starter?.other_engines ?? []).map(e => [e.binary, e]));
  const platform = m?.platform ?? 'darwin';
  const arch = m?.arch ?? 'arm64';
  const availableModels = m?.available_models ?? [];

  const rows = [];

  // 1) Pinned first: Managed llama-server (all platforms, real 1-click install / start / stop).
  if (m) {
    const runningEngine = m.url ? engines.find(e => e.url === m.url && !e.error) : null;
    let statusCell;
    let actionCell;
    const modelsCell = runningEngine ? String(runningEngine.models.length) : '—';
    const addrCell = m.url ? `<span class="mono">${esc(m.url.replace(/^http:\/\//, ''))}</span>` : '<span class="muted">—</span>';

    const uninstallBtn = m.source === 'managed'
      ? ' <button type="button" class="btn btn-sm" data-managed-uninstall title="Stop and delete the µSwarm-installed llama-server binary">Uninstall</button>'
      : '';

    if (m.status === 'installing') {
      const pct = typeof m.progress === 'number' ? m.progress : 0;
      const tone = pct >= 99 ? ' data-tone="warn"' : '';
      const label = pct >= 99 ? 'Verifying…' : `Downloading ${pct}%`;
      statusCell = `<span class="bar"${tone}><i style="width:${pct}%"></i><span>${esc(label)}</span></span>`;
      actionCell = '<button type="button" class="btn btn-sm" data-managed-cancel>Cancel</button>';
    } else if (m.status === 'starting') {
      statusCell = '<span class="state" data-tone="unverified">Starting…</span>';
      actionCell = '<button type="button" class="btn btn-sm btn-warn" data-managed-stop>Stop</button>';
    } else if (m.status === 'running') {
      statusCell = `<span class="state" data-tone="ok">Running${m.model_name ? ` · ${esc(m.model_name)}` : ''}</span>`;
      actionCell = `<button type="button" class="btn btn-sm btn-warn" data-managed-stop>Stop</button>${uninstallBtn}`;
    } else if (m.status === 'error') {
      statusCell = `<span class="state" data-tone="err" title="${esc(m.error ?? 'Error')}">${esc(m.error ?? 'Error')}</span>`;
      actionCell = m.installed
        ? `<button type="button" class="btn btn-sm" data-managed-start="${esc(availableModels[0]?.path ?? '')}"${availableModels.length ? '' : ' disabled title="Download a GGUF model first"'}>Retry</button>${uninstallBtn}`
        : '<button type="button" class="btn btn-sm btn-primary" data-managed-install>Retry</button>';
    } else if (m.installed) {
      const src = m.source === 'managed' && m.version ? `Installed · ${m.version}` : `Installed (${m.source_label ?? 'system'})`;
      statusCell = `<span class="state" data-tone="kept">${esc(src)}</span>`;
      actionCell = `<button type="button" class="btn btn-sm btn-primary" data-managed-start="${esc(availableModels[0]?.path ?? '')}"${availableModels.length ? '' : ' disabled title="Download a GGUF model first"'}>Start</button>${uninstallBtn}`;
    } else {
      statusCell = '<span class="state">Not installed</span>';
      actionCell = '<button type="button" class="btn btn-sm btn-primary" data-managed-install>Install</button>';
    }

    rows.push(`<tr>
      <td><span class="engine-name">llama-server</span> <span class="chip">Managed</span><span class="engine-sub">GGUF</span></td>
      <td class="col-status">${statusCell}</td>
      <td class="col-models num">${modelsCell}</td>
      <td class="col-addr">${addrCell}</td>
      <td class="col-action">${actionCell}</td>
    </tr>`);
  }

  // 2) Open local engines (honest Detect / Running status; no Ollama promotion).
  const externalCatalog = [
    ...(platform === 'darwin' && arch === 'arm64' ? [{ name: 'mlx_lm.server', format: 'MLX / Safetensors', binary: 'mlx_lm.server', port: '8080' }] : []),
    { name: 'LM Studio', format: 'GGUF / MLX', binary: 'lms', port: '1234' },
    ...(platform !== 'win32' ? [{ name: 'vLLM', format: 'Safetensors / FP8', binary: 'vllm', port: '8000' }] : []),
    { name: 'radiance', format: '.rad', binary: 'radiance', port: '8081' },
  ];

  for (const item of externalCatalog) {
    const running = engines.find(e => !e.error && e.url.includes(`:${item.port}`));
    const detected = detectedEngines.find(e => e.url.includes(`:${item.port}`) || e.name.toLowerCase().includes(item.name.toLowerCase()));
    const onDisk = otherInstalled.has(item.binary);
    let statusCell;
    let actionCell;
    let modelsCell = '—';
    let addrCell = '<span class="muted">—</span>';
    if (running) {
      statusCell = '<span class="state" data-tone="ok">Running</span>';
      modelsCell = String(running.models.length);
      addrCell = `<span class="mono">${esc(running.url.replace(/^http:\/\//, ''))}</span>`;
      actionCell = '<span class="muted">Connected</span>';
    } else if (detected) {
      statusCell = '<span class="state" data-tone="ok">Detected</span>';
      modelsCell = String(detected.models.length);
      addrCell = `<span class="mono">${esc(detected.url.replace(/^http:\/\//, ''))}</span>`;
      actionCell = `<button type="button" class="btn btn-sm btn-primary" data-engine-connect="${esc(detected.url)}">Connect</button>`;
    } else if (onDisk) {
      statusCell = '<span class="state" data-tone="kept">Installed</span>';
      actionCell = '<button type="button" class="btn btn-sm" data-engine-detect>Detect</button>';
    } else {
      statusCell = '<span class="state">Not found</span>';
      actionCell = '<button type="button" class="btn btn-sm" data-engine-detect>Detect</button>';
    }
    rows.push(`<tr>
      <td><span class="engine-name">${esc(item.name)}</span><span class="engine-sub">${esc(item.format)}</span></td>
      <td class="col-status">${statusCell}</td>
      <td class="col-models num">${modelsCell}</td>
      <td class="col-addr">${addrCell}</td>
      <td class="col-action">${actionCell}</td>
    </tr>`);
  }

  // 3) Custom OpenAI-compatible server row.
  rows.push(`<tr>
    <td><span class="engine-name">Custom address</span><span class="engine-sub">Any OpenAI-compatible URL</span></td>
    <td class="col-status"><span class="muted">Remote or local</span></td>
    <td class="col-models num">—</td>
    <td class="col-addr"><span class="muted">—</span></td>
    <td class="col-action"><button type="button" class="btn btn-sm" id="starter-add-engine" data-engine-add-open>Add…</button></td>
  </tr>`);

  return `<table class="engine-table">
    <thead><tr><th>Engine</th><th>Status</th><th class="num">Models</th><th>Address</th><th class="col-action">Action</th></tr></thead>
    <tbody>${rows.join('')}</tbody>
  </table>`;
}

function starterPanel() {
  const m = state?.managed_engine;
  const enginesRunning = (state?.engines ?? []).some(e => !e.error);
  const availableModels = m?.available_models ?? [];
  const error = starterError ? `<p class="status-msg err" style="padding:6px 12px">${esc(starterError)}</p>` : '';

  if (m?.installed && !availableModels.length && !enginesRunning) {
    return `<div class="setup-workspace">
      ${error}
      <div class="setup-panel">
        <div class="panel-empty">
          <span><strong>Built-in engine ready</strong> — llama-server is installed on this device. Download a GGUF model to start chatting and seeding.</span>
          <div class="panel-empty-actions">
            <button type="button" class="btn btn-primary" id="starter-pull-hf">↓ Get Models</button>
            <button type="button" class="btn" id="starter-manage-engines">Manage engines…</button>
          </div>
        </div>
      </div>
    </div>`;
  }

  const modelRows = availableModels.length
    ? `<table class="engine-table">
        <thead><tr><th>Model file</th><th class="num fit">Size</th><th class="col-action">Action</th></tr></thead>
        <tbody>${availableModels.map(item => `<tr>
          <td><span class="mono">${esc(item.name)}</span></td>
          <td class="num fit">${fmtSize(item.size_bytes)}</td>
          <td class="col-action"><button type="button" class="btn btn-sm btn-primary" data-managed-start="${esc(item.path)}"${m?.installed ? '' : ' disabled title="Install llama-server first"'}>▶ Run</button> <button type="button" class="btn btn-sm btn-danger" data-delete-model-path="${esc(item.path)}" data-delete-model-label="${esc(item.name)}" data-delete-model-size="${item.size_bytes || 0}" title="Delete model file from disk">Delete</button></td>
        </tr>`).join('')}</tbody>
      </table>`
    : `<div class="panel-empty">
        <span>No model file yet. Download a verified GGUF, MLX, or LoRA model from the swarm or Hugging Face.</span>
        <div class="panel-empty-actions">
          <button type="button" class="btn btn-primary" id="starter-pull-hf">↓ Get Models</button>
          <button type="button" class="btn" id="starter-manage-engines">Manage engines…</button>
        </div>
      </div>`;

  return `<div class="setup-workspace">
    ${error}
    <div class="setup-panel">
      <div class="panel-strip">
        <span class="panel-num" data-done="${enginesRunning || Boolean(m?.installed)}">${enginesRunning || m?.installed ? '✓' : '1'}</span>
        <strong>Models on this device</strong>
        <span class="muted">${m?.installed ? 'llama-server installed' : 'Install or connect an engine in Settings → Engines'}</span>
        <span class="spacer"></span>
        <button type="button" class="btn btn-sm" id="starter-manage-engines">Manage engines…</button>
        ${availableModels.length ? '<button type="button" class="btn btn-sm btn-primary" id="starter-pull-hf">↓ Get Models</button>' : ''}
      </div>
      ${modelRows}
    </div>
  </div>`;
}

async function loadStarter() {
  try {
    starter = await api('GET', '/api/starter');
  } catch (e) {
    starterError = e.message;
  }
  renderModels();
}

// Runs one starter action; what goes wrong is shown in the panel, and the panel is drawn afresh either way.
async function starterAction(action) {
  starterError = '';
  try {
    await action();
  } catch (e) {
    starterError = e.message;
  }
  pulling = null;
  await loadStarter();
}

async function pullStarterModel(model) {
  pulling = { model, completed: 0 };
  renderModels();
  const response = await fetch('/api/starter/pull', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model, share: shareStarter }) });
  if (!response.ok) throw new Error((await response.json()).error.message);
  for await (const event of sseEvents(response.body)) {
    if (event.error) throw new Error(event.error.message);
    if (event.outcome) return;
    pulling = event;
    renderModels();
  }
}

// The selected row of the Models list, by `rowKey`.
let selectedKey = '';
let modelTab = 'general';

// Values are HTML: anything an engine, a peer or a file named goes through esc first.
const facts = pairs => `<dl class="facts">${pairs.map(([term, value]) => `<dt>${term}</dt><dd>${value}</dd>`).join('')}</dl>`;

// What spot checks found of one peer's offer of a model.
function offerChecks({ checks }) {
  if (!checks) return '';
  return checks.failed
    ? ` <span class="steep" title="${esc(checkedText(checks))}">failed spot checks: not asked</span>`
    : ` <span class="muted" title="${esc(checkedText(checks))}">${checks.agreed}/${checks.probes} checks</span>`;
}

// Sizes are stated in gigabytes of 10^9 bytes, a thousand of the megabytes the suggested price counts in.
const BYTES_PER_GB = 1e9;

// A model's size, with, for a mixture of experts, the part of it read for each token.
function sizeText(model) {
  if (!model.file_bytes) return 'Not known';
  // Less than the whole file only for a mixture of experts, which runs a token through a few of them.
  const active = model.active_bytes < model.file_bytes ? `, of which ${fmtSize(model.active_bytes)} is read for each token: the price suggested for it follows from that` : '';
  return `${fmtSize(model.file_bytes)}${model.size_stated ? ', as you stated it' : ''}${active}`;
}

// A local model's size, and for one whose size the node could not read, the owner's statement of it.
function sizeFact(model) {
  if (model.file_bytes && !model.size_stated) return ['Size', sizeText(model)];
  const stated = model.size_stated ? model.file_bytes / BYTES_PER_GB : '';
  const field = `<input type="number" id="model-size" min="0" step="any" value="${stated}" placeholder="GB" aria-label="Size of its weights, in GB">`;
  const note = model.size_stated
    ? 'As you stated it. Peers are told this size, which nothing checks, and the suggested price follows from it.'
    : 'Not known to this node, so the price suggested for it is a gigabyte\'s. State the size of its weights to price it, and to show peers, by that size.';
  return ['Size', `<span class="inline">${field}<button class="btn" data-set-size="${esc(model.name)}">Set</button></span> <span class="muted">${note}</span>`];
}

// The repository a model's weights are a copy of: for a local model the model's own declaration,
// or else the owner's statement of it, which the owner can make, change or take back here.
function sourceFact(model) {
  if (!model.local) return model.converted_from ? [['Converted from', `${hubLink(model.converted_from)}, ${model.source_stated ? 'as its provider\'s owner states it: nothing read from the weights confirms it' : 'as its providers claim'}`]] : [];
  if (model.converted_from && !model.source_stated) return [['Converted from', `${hubLink(model.converted_from)}, as the model declares it`]];
  const field = `<input type="text" id="model-source" value="${esc(model.source_stated ? model.converted_from : '')}" placeholder="org/repository" spellcheck="false" aria-label="Hugging Face repository its weights were converted from">`;
  const note = model.source_stated
    ? 'As you stated it. Peers are told this and nothing verifies it: it puts this model in that repository\'s listing, where it is still billed and spot-checked as itself.'
    : 'Not declared by the model. If you know the Hugging Face repository its weights were converted from, state it to list this model with the other copies of it. Peers are told this and nothing verifies it.';
  return [['Converted from', `<span class="inline">${field}<button class="btn" data-set-source="${esc(model.name)}">Set</button></span> <span class="muted">${note}</span>`]];
}

// Whether the owner can state how a model's weights are quantized: a model of theirs of which none was read.
const quantizationStatable = model => model.local && (!model.quantization || model.quantization_stated);

// The owner's statement of how a local model's weights are quantized, from a fixed list, for a
// model of which none was read, which the owner can make, change or take back here.
function quantizationFact(model) {
  const label = model.quantization?.label;
  const options = ['<option value="">Not stated</option>', ...STATED_QUANTIZATIONS.map(stated => `<option${stated === label ? ' selected' : ''}>${esc(stated)}</option>`)].join('');
  const note = model.quantization_stated
    ? 'As you stated it. Peers are told this and nothing verifies it: requests that name quantization levels choose by it.'
    : 'Not read from the model. If you know how its weights are quantized, state it so that requests that name quantization levels can choose it. Peers are told this and nothing verifies it.';
  return ['Quantization', `<span class="inline"><select id="model-quantization" aria-label="How its weights are quantized">${options}</select><button class="btn" data-set-quantization="${esc(model.name)}">Set</button></span> <span class="muted">${note}</span>`];
}

// The two parts of a price, with what each is called where the owner sets it.
const PRICE_PARTS = [['input', 'Input / M', 'to read'], ['output', 'Output / M', 'to write']];

// The owner's own base price for a local model, in place of the one its size suggests, in
// credits per million tokens.
function ownPriceFact(model) {
  const set = state.settings.model_base_prices[model.name] ?? {};
  const fields = PRICE_PARTS.map(([part, label, verb]) =>
    `<span class="muted">${label}</span> <input type="text" inputmode="decimal" id="model-price-${part}" value="${set[part] === undefined ? '' : formatCredits(set[part])}" placeholder="${formatCredits(model.suggested_price[part])}" aria-label="Your base price ${verb} a million tokens, in credits">`).join(' ');
  return ['Your prices', `<span class="inline">${fields}<button class="btn" data-set-price="${esc(model.name)}">Set</button></span>
    <span class="muted">Credits per million tokens, before demand moves them. Either left empty is the one its size suggests: ${priceText(model.suggested_price)}.</span>`];
}

// What peers typically ask for a model, and whether this node's own price is far above that.
function typicalFact(model) {
  return ['Typical price', model.typical_price === null
    ? `No ${model.local ? 'other ' : ''}peer serves this model`
    : `${priceText(model.typical_price)} per million tokens, the median among the peers that serve it${model.far_above_typical ? '. <span class="steep">Yours is far above it</span>' : ''}`];
}

const PERMISSIONS = { allowed: 'Allowed by the license', forbidden: 'Forbidden by the license', unknown: 'Not known' };
const FORMATS = { gguf: 'GGUF', rad: 'RAD', safetensors: 'Safetensors' };
const TOKENS_PER_K = 1024;
// A context in tokens as models are known by it, "256K" for 262,144.
const contextText = tokens => (tokens % TOKENS_PER_K === 0 ? `${tokens / TOKENS_PER_K}K` : tokens.toLocaleString());
const REVISION_KIND = 'hf-revision';

// How a model's weights are stored, for its details: the file format and the quantization
// together ("RAD · Mixed 4+8-bit"), then the average bits per weight beside them.
function formatFact(model) {
  const stored = [FORMATS[model.format], model.quantization?.label].filter(Boolean).map(esc).join(' · ');
  const whose = model.local ? (model.quantization_stated ? ', the quantization as you stated it' : '') : ', as its providers claim';
  const bits = model.bits_per_weight ? ` <span class="muted">${Number(model.bits_per_weight.toFixed(1))} bits per weight on average</span>` : '';
  return ['Format', stored ? `${stored}${whose}${bits}` : `Not known${bits}`];
}

// The file format where it was read, then the average bits per weight, as "GGUF 4.9-bit".
const formatOf = model => [FORMATS[model.format], model.bits_per_weight && `${Number(model.bits_per_weight.toFixed(1))}-bit`].filter(Boolean).join(' ');
// The quantization's label, where one was read, stated or claimed.
const quantText = model => model.quantization?.label ?? '';

// The license a model declares, by the name it is known under where the terms have been read.
function licenseName(model) {
  if (!model.local) return model.license_terms.license === UNKNOWN_LICENSE ? model.license ?? '' : model.license_terms.license;
  const { license, declared } = model.license;
  return license === 'unknown' ? declared?.name ?? declared?.id ?? '' : license;
}

// Enough of a fingerprint to tell two copies apart at a glance: the start of the hash, or of the revision.
const shortFingerprint = ({ kind, value }) => (kind === REVISION_KIND ? value.slice(0, value.lastIndexOf('@') + 11) : value.slice(0, 12));
const fullFingerprint = ({ kind, value }) => `${kind}:${value}`;

// Whether a model is held in an engine's memory, as { tone, text }: for a network model, how many
// of the peers that serve it say so. Peers that do not say count as neither.
function loadedOf(model) {
  if (model.local) {
    if (model.loaded === null) return { tone: '', text: '—' };
    return model.loaded ? { tone: 'warm', text: 'Warm' } : { tone: 'cold', text: 'Cold' };
  }
  const warm = model.offers.filter(offer => offer.loaded === true).length;
  if (warm) return { tone: 'warm', text: `${warm} of ${model.offers.length} warm` };
  return model.offers.some(offer => offer.loaded === false) ? { tone: 'cold', text: 'Cold' } : { tone: '', text: '—' };
}

const LOADED_NOTES = {
  warm: 'In an engine\'s memory now: it answers without loading first',
  cold: 'Not in memory: the first answer waits while the engine loads it',
  '': 'Not known: its engine does not say',
};

// Whether a model is in memory, for its details: for a network model, what its providers say.
function loadedFact(model) {
  const { tone, text } = loadedOf(model);
  if (model.local) return ['Loaded', tone ? `${text}. ${LOADED_NOTES[tone]}` : LOADED_NOTES[tone]];
  const alone = model.offers.length === 1;
  const warm = model.offers.filter(offer => offer.loaded === true).length;
  if (tone === 'warm') return ['Loaded', `${alone ? 'Its provider says it holds' : `${warm} of its ${model.offers.length} providers say they hold`} it in memory now: ${alone ? 'it answers' : 'those answer'} without loading first`];
  if (tone === 'cold') return ['Loaded', `${alone ? 'Its provider says it is' : 'None of its providers says it is'} in memory: the first answer waits while it loads`];
  return ['Loaded', `Not known: ${alone ? 'its provider does not say' : 'none of its providers says'}`];
}

// What is known of a network model's license: the id its providers name, and what its terms
// allow where this node has read them.
function networkLicenseText(model) {
  if (!model.license) return 'Not known: none of its providers names a license';
  if (model.license_terms.license === UNKNOWN_LICENSE) return `Its providers name <code>${esc(model.license)}</code>, whose terms your node has not read`;
  return licenseFactText(model.license_terms);
}

// The name a model is shown by, for its details, with a source only someone stated marked as theirs.
function nameFact(model) {
  const shown = modelName(model);
  const name = shown.publisher ? `${hubLink(shown.full)}` : esc(shown.full);
  return ['Model', `${name}${shown.stated ? ` <span class="muted">as ${statedBy(model)} stated it: nothing read from the weights confirms it</span>` : ''}`];
}

// The id its engine serves a model as, where the name shown is another: what the API is asked for, beside the model ID.
function servedAsFact(model) {
  const id = modelName(model).served_as;
  return id ? [['Served as', `<span class="mono">${esc(id)}</span> <button class="chat-action" data-copy="${esc(id)}">Copy</button> <span class="muted">${model.local ? 'the id its engine lists it under' : 'the id its providers list it under'}: the API takes it, or the model ID</span>`]] : [];
}

function verifiedCell(model) {
  if (model.verified) return '<span class="verified" title="Known by its exact weights" aria-label="Verified">✓</span>';
  return model.hashing
    ? '<span class="muted" title="Reading the file to work out its fingerprint">…</span>'
    : '<span class="muted" title="Nothing states which weights this is, so it goes by its name" aria-label="Not verified">—</span>';
}

// How a model is known for what it is, as rows for the details pane.
function identityFacts(model) {
  const fingerprint = model.verified
    ? `<span class="mono" title="${esc(fullFingerprint(model.fingerprint))}">${esc(shortFingerprint(model.fingerprint))}…</span> <button class="chat-action" data-copy="${esc(fullFingerprint(model.fingerprint))}">Copy</button>`
    : model.hashing
      ? 'Being read from the file. Until then the model goes by its name.'
      : 'None: nothing states which weights this is, so it goes by its name.';
  return [
    ['Fingerprint', fingerprint],
    ...(model.manifest_digest ? [['Ollama manifest', `<span class="mono">${esc(model.manifest_digest)}</span>`]] : []),
    ['Model ID', `<span class="mono">${esc(model.model_id)}</span>`],
  ];
}

const HUGGING_FACE = 'https://huggingface.co';
const MINUTE_MS = 60_000;
const HOUR_MS = 60 * MINUTE_MS;
const DAY_MS = 24 * HOUR_MS;
// Where a license was looked for, by the source the node gives.
const LICENSE_PLACES = {
  'model-file': 'the model file',
  ollama: 'Ollama',
  'local-card': 'its card on this device',
  'hugging-face': 'its page on Hugging Face',
  owner: 'you, in <code>licenses.json</code>',
};
const NOT_LOOKED_UP = {
  'lookup-off': 'license lookup is off',
  'not-hugging-face': 'it is not a Hugging Face model',
  'remote-engine': 'its engine runs on another machine',
};
// What came of looking for a license, in words, by its status.
const CHECK_WORDS = {
  stated: check => `Stated by ${LICENSE_PLACES[check.source]}${checkedOn(check)}`,
  'none-stated': check => `${capitalized(LICENSE_PLACES[check.source])} states no license${checkedOn(check)}`,
  failed: check => `Looking it up failed: ${esc(check.failure)}; trying again ${inTime(check.retry_at)}`,
  'looking-up': () => 'Being looked up on Hugging Face',
  'not-looked-up': check => `Not looked up: ${NOT_LOOKED_UP[check.reason]}`,
};
const BASE_VERDICTS = {
  agrees: 'Confirmed: the model it was made from declares the same terms',
  conflicting: 'Conflicting: the model it was made from declares a license that permits otherwise, so the stricter of the two applies',
  unconfirmed: 'Not confirmed: the model it was made from could not confirm this license',
};

const capitalized = text => text[0].toUpperCase() + text.slice(1);
const checkedOn = ({ checked_at: at }) => (at ? ` (checked ${esc(new Date(at).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' }))})` : '');
const hubLink = id => `<a href="${HUGGING_FACE}/${esc(id)}" target="_blank" rel="noopener noreferrer">${esc(id)}</a>`;
const declaredName = license => (license.declared ? esc(license.declared.name ?? license.declared.id) : null);
const licenseText = license => (license.license === 'unknown'
  ? `Not known. ${declaredName(license) ? `It declares ${declaredName(license)}, and nobody has read those terms` : 'No license is declared'}`
  : esc(license.license));

// How long until `at`, as "in 15 minutes".
function inTime(at) {
  const wait = Math.max(0, Date.parse(at) - Date.now());
  const [unit, size] = wait >= DAY_MS ? ['day', DAY_MS] : wait >= HOUR_MS ? ['hour', HOUR_MS] : ['minute', MINUTE_MS];
  const count = Math.max(1, Math.round(wait / size));
  return `in ${count} ${unit}${count === 1 ? '' : 's'}`;
}

// A model a conversion was made from, with the license its own card declares and where that was read.
const baseFact = base => [
  'Base model',
  `${hubLink(base.model)}: ${base.declared ? `${licenseText(base)}. ` : ''}${CHECK_WORDS[base.provenance.status](base.provenance)}`,
];

// What is known of a local model's license, as rows for the details pane. When the card it
// came from names the models it was made from, what their cards declare is shown beside it;
// it is never taken for this model's own.
function licenseFacts({ license, sellable, base_models: bases }) {
  const statedSource = license.stated_source ? [[
    'Stated source',
    `${hubLink(license.stated_source.model)}: ${license.stated_source.declared ? `${licenseText(license.stated_source)}. ` : ''}${CHECK_WORDS[license.stated_source.provenance.status](license.stated_source.provenance)}. Not taken as this model's license, since only your word ties these weights to that repository: if they are under its terms, state them in <code>licenses.json</code> in the data directory`,
  ]] : [];
  const source = /^https?:\/\//.test(license.source_url ?? '')
    ? `<a href="${esc(license.source_url)}" target="_blank" rel="noopener noreferrer">${esc(license.source_url)}</a>`
    : esc(license.source_url ?? 'None on record');
  const madeFrom = license.base_check
    ? [['Base model check', BASE_VERDICTS[license.base_check.verdict]], ...license.base_check.bases.map(baseFact)]
    : bases ? [['Made from', `${bases.map(hubLink).join(', ')}. Its license may differ from this model's`]] : [];
  return [
    ['License', licenseText(license)],
    ['Where checked', CHECK_WORDS[license.provenance.status](license.provenance)],
    ...madeFrom,
    ...statedSource,
    ['Sharing', PERMISSIONS[license.sharing]],
    ['Paid serving', `${PERMISSIONS[license.paid_serving]}${sellable ? '' : '. This model will not be sold'}`],
    ['Conditions', license.conditions.map(esc).join('<br>') || 'None on record'],
    ['Terms read from', source],
  ];
}

// What the owner is told about sharing a local model, beside the control that changes it.
function sharingNote(model) {
  if (!model.shareable) {
    return `Its license (${esc(model.license.license)}) does not let you share this model with peers. If you hold other terms, state them in <code>licenses.json</code> in the data directory and start the node again.`;
  }
  if (model.share_requested && servesNothing(model)) return 'This model answered none of a chat, a completion or an embedding, so it is not offered to peers. Keep it private, or share it again from this list later to have it asked once more.';
  if (!model.share_requested) return model.shared ? 'Only the members of the groups you share it with in Settings, Groups, can use this model.' : 'Only you can use this model.';
  const { overridable } = shareState(model);
  if (overridable && !model.public_override) {
    const groups = model.shared ? 'only the members of the groups you share it with in Settings, Groups, can use it' : 'it reaches only your groups, and you share it with none of them yet (Settings, Groups)';
    return `Its license doesn’t clearly allow public sharing, so ${groups}. If you hold terms that allow it, state them in <code>licenses.json</code> in the data directory.`;
  }
  if (model.capabilities === null) return 'Asking the model for one token each way, to see what it can do before peers are offered it.';
  if (!state.settings.public_network) return 'You are out of the public network, so this model reaches only the groups you share it with in Settings, Groups.';
  return model.shared_publicly && overridable
    ? 'Peers on the public network can use this model on your word alone: its license doesn’t clearly allow that, and you are responsible for having the right to share it.'
    : 'Peers can use this model.';
}

// The owner's choice to offer a model publicly although its license doesn't clearly allow that
// (`public_override`): offered only where the license neither allows nor forbids it, and never ticked for them.
function publicOverrideControl(model) {
  if (!model.local || !shareState(model).overridable) return '';
  return `<label class="choice"><input type="checkbox" data-public-override="${esc(model.name)}"${model.public_override ? ' checked' : ''}><span class="choice-main"><strong>Offer it on the public network anyway</strong><span>Its license doesn’t clearly allow sharing it with strangers. Turn this on only if you know you have the right to: you are responsible for it, not µSwarm.</span></span></label>`;
}

// Per-model BitTorrent & P2P file seeding toggle (`unseeded_models` opt-out list).
function torrentSeedingControl(model) {
  if (!model?.local || !model.shareable) return '';
  if (!model.seeded_only && !model.can_seed_files) return '';
  const enabled = !model.seeding_disabled;
  const globalOff = !state.settings.share_model_files || (model.seeded_only && !state.settings.seed_models_dir);
  let detail;
  if (!enabled) {
    detail = 'Torrent & P2P file seeding is paused for this model. Other models keep seeding.';
  } else if (globalOff) {
    detail = 'Enabled for this model, but file seeding is off globally in Settings → Sharing.';
  } else if (model.bt_seed?.active) {
    const speed = model.bt_seed.upload_bps ? ` · ${fmtSize(model.bt_seed.upload_bps)}/s` : '';
    detail = `Actively seeding via BitTorrent (${plural(model.bt_seed.peers, 'peer')}${speed}) and P2P.`;
  } else if (model.seeding_publicly) {
    detail = 'Seeding verified weights to peers over BitTorrent and iroh QUIC.';
  } else if (model.seeding) {
    detail = 'Seeding verified weights to your private swarms.';
  } else {
    detail = 'Enabled for this model. Seeds verified weights over BitTorrent & P2P when permitted by license.';
  }
  return `<label class="choice"><input type="checkbox" data-toggle-seed="${esc(model.name)}"${enabled ? ' checked' : ''}><span class="choice-main"><strong>Seed model files (BitTorrent &amp; P2P)</strong><span>${esc(detail)}</span></span></label>`;
}

async function setModelSeeding(control, model, enable) {
  if (!model) return;
  const keys = new Set([model.name, model.repository, model.converted_from].filter(Boolean).map(v => String(v).toLowerCase()));
  const others = (state.settings.unseeded_models ?? []).filter(v => !keys.has(String(v).toLowerCase()));
  const next = enable ? others : [...others, model.name];
  await saveSharing(control, { unseeded_models: next });
}

const MB_BYTES = 1024 * 1024;
function mbpsInputVal(bps) {
  if (!bps || bps <= 0) return '';
  const mb = bps / MB_BYTES;
  return mb >= 10 ? String(Math.round(mb * 10) / 10) : String(Math.round(mb * 100) / 100);
}
function parseMbpsToBps(raw) {
  const s = String(raw ?? '').trim();
  if (!s) return null;
  const n = Number(s);
  if (!Number.isFinite(n) || n < 0) return Number.NaN;
  if (n === 0) return null;
  return Math.max(1, Math.round(n * MB_BYTES));
}
function fmtCapTag(dlBps, ulBps) {
  const parts = [];
  if (dlBps) parts.push(`↓${mbpsInputVal(dlBps)} MB/s`);
  if (ulBps) parts.push(`↑${mbpsInputVal(ulBps)} MB/s`);
  return parts.join(' · ');
}
function torrentLimitControl(model) {
  if (!model?.local || !model.shareable) return '';
  if (!model.seeded_only && !model.can_seed_files) return '';
  const lim = model.torrent_limit ?? { download_bps: null, upload_bps: null };
  const hasCap = Boolean(lim.download_bps || lim.upload_bps);
  return `<div class="strip" style="flex-wrap:wrap;gap:8px">
    <span class="muted">Torrent speed caps (MB/s):</span>
    <label class="field"><span>↓ Max DL</span><input id="torrent-dl-limit" type="number" step="0.1" min="0" style="width:88px" placeholder="Unlimited" value="${esc(mbpsInputVal(lim.download_bps))}"></label>
    <label class="field"><span>↑ Max UL</span><input id="torrent-ul-limit" type="number" step="0.1" min="0" style="width:88px" placeholder="Unlimited" value="${esc(mbpsInputVal(lim.upload_bps))}"></label>
    <button type="button" class="btn btn-sm" data-set-torrent-limit="${esc(model.name)}">Save caps</button>
    ${hasCap ? `<button type="button" class="btn btn-sm" data-clear-torrent-limit="${esc(model.name)}">Unlimited</button>` : ''}
  </div>`;
}
async function saveTorrentLimit(control, target, { download_bps = null, upload_bps = null } = {}) {
  const model = typeof target === 'string'
    ? (allModels().find(m => m.local && (m.name === target || m.repository === target || m.converted_from === target)) ?? { name: target })
    : target;
  if (!model?.name) return;
  const aliasSet = new Set([model.name, model.repository, model.converted_from].filter(Boolean).map(v => String(v).toLowerCase()));
  const next = {};
  for (const [k, v] of Object.entries(state.settings.torrent_limits ?? {})) {
    if (!aliasSet.has(String(k).toLowerCase())) next[k] = v;
  }
  const entry = {};
  if (download_bps && download_bps > 0) entry.download_bps = Math.round(download_bps);
  if (upload_bps && upload_bps > 0) entry.upload_bps = Math.round(upload_bps);
  if (Object.keys(entry).length) next[model.name] = entry;
  await saveSharing(control, { torrent_limits: next });
}
function promptTorrentLimits(_control, key, curDlBps = null, curUlBps = null) {
  openModal(`
    <h2>Torrent speed limits</h2>
    <p class="muted" style="margin:0 0 12px">Set per-torrent bandwidth caps for <code>${esc(key)}</code>. Leave a field blank or <code>0</code> for unlimited speed.</p>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:14px">
      <label class="field"><span>↓ Max download (MB/s)</span><input id="m-tor-dl" type="number" step="0.1" min="0" placeholder="Unlimited" value="${esc(mbpsInputVal(curDlBps))}"></label>
      <label class="field"><span>↑ Max upload (MB/s)</span><input id="m-tor-ul" type="number" step="0.1" min="0" placeholder="Unlimited" value="${esc(mbpsInputVal(curUlBps))}"></label>
    </div>
    <p id="m-tor-err" class="state" data-tone="err" hidden style="margin:0 0 10px"></p>
    <div class="modal-actions" style="display:flex;gap:8px;justify-content:flex-end">
      <button type="button" class="btn" id="m-tor-cancel">Cancel</button>
      <button type="button" class="btn" id="m-tor-clear">Unlimited</button>
      <button type="button" class="btn btn-primary" id="m-tor-save">Save caps</button>
    </div>
  `, true);
  $('m-tor-dl')?.focus();
  $('m-tor-cancel')?.addEventListener('click', () => closeModal());
  $('m-tor-clear')?.addEventListener('click', async () => {
    await saveTorrentLimit($('m-tor-clear'), key, { download_bps: null, upload_bps: null });
    closeModal();
  });
  $('m-tor-save')?.addEventListener('click', async () => {
    const dlBps = parseMbpsToBps($('m-tor-dl')?.value);
    const ulBps = parseMbpsToBps($('m-tor-ul')?.value);
    if (Number.isNaN(dlBps) || Number.isNaN(ulBps)) {
      const err = $('m-tor-err');
      if (err) { err.textContent = 'Enter a non-negative number in MB/s (or leave blank for Unlimited).'; err.hidden = false; }
      return;
    }
    await saveTorrentLimit($('m-tor-save'), key, { download_bps: dlBps, upload_bps: ulBps });
    closeModal();
  });
}

// Tells the owner of a copy few peers hold that many hold another one of the same name. Nothing is fetched for them.
function copyNote({ better_supported: copy }) {
  if (!copy) return '';
  const where = copy.fetch
    ? `It is the Hugging Face repository <code>${esc(copy.fetch.repo)}</code> at revision <code>${esc(copy.fetch.revision)}</code>.`
    : `Peers call it <code>${esc(copy.name)}</code>, and a file you fetch is that copy if its fingerprint is <code>${esc(fullFingerprint(copy.fingerprint))}</code>.`;
  const basis = copy.basis === 'count' ? ' None of them has served you yet, so this is only what the peers you are connected to say.' : '';
  return `<div class="strip" id="copy-note"><span>${plural(copy.peers, 'peer')} serve${copy.peers === 1 ? 's' : ''} a different copy with the same name. ${where} Peers that hold the same copy can stand in for each other.${basis}</span></div>`;
}

// The row selected in the list: a model, a copy shown under its listing, or a listing of several copies.
const selectedRow = () => modelRows().find(row => rowKey(row) === selectedKey) ?? allModels().find(model => model.model_id === selectedKey);
const NO_SELECTION = '<p class="empty">Select a model to see its details.</p>';

// The least bits per weight chosen for each listing in its Providers tab, by listing id: what
// a chat with the listing then asks for. Kept for this page only.
const leastBits = new Map();

// A copy as the Providers tab names it: its format and precision, its quantization, then its size.
const copyLabel = model => [formatOf(model), quantText(model), fmtSize(model.file_bytes)].filter(Boolean).join(' · ') || model.name;

// Every provider of every copy in `copies` (network models), the copies below the least bits
// per weight chosen for the listing left out. The choice is offered where copies differ in it.
function providersTable(listingId, copies) {
  const levels = [...new Set(copies.map(copy => copy.bits_per_weight).filter(bits => bits !== null && bits !== undefined))].sort((a, b) => a - b);
  const least = leastBits.get(listingId) ?? null;
  const choice = levels.length > 1
    ? `<div class="strip"><label class="field"><span>Minimum quality</span><select id="least-bits" data-listing="${esc(listingId)}" aria-label="Fewest bits per weight a copy may have">
        <option value="">Any copy</option>${levels.map(bits => `<option value="${bits}"${bits === least ? ' selected' : ''}>${Number(bits.toFixed(1))}-bit or more</option>`).join('')}
      </select></label><span class="muted">A chat with this model is answered by a copy at least this precise.</span></div>` : '';
  const offers = copies.filter(copy => meetsBits(copy.bits_per_weight ?? null, least)).flatMap(copy => copy.offers.map(offer => ({ copy, offer })));
  const connections = connectionsKnown();
  return `${choice}<table><thead><tr><th>Provider</th><th>Copy</th><th class="fit num" title="Credits per million tokens read">Input / M</th><th class="fit num" title="Credits per million tokens written">Output / M</th><th class="fit num wide" title="Tokens per second over its recent answers to you">Speed</th><th class="fit num wide" title="The middle of its recent waits for a first token">First token</th><th class="fit num wide" title="Share of your recent requests it answered">Success</th>${connections ? '<th class="fit wide" title="How your node reaches this peer">Connection</th>' : ''}<th class="fit wide" title="How its answers compared with another copy of the model">Spot checks</th></tr></thead><tbody>${offers.map(({ copy, offer }) => {
    const price = part => (offer.far_above_typical ? `<span class="steep" title="Far above what peers typically ask">${formatCredits(offer.price[part])}</span>` : formatCredits(offer.price[part]));
    const peer = state.peers.find(candidate => candidate.peer_id === offer.peer_id);
    return `<tr data-peer-id="${esc(offer.peer_id)}" data-model-id="${esc(offer.model_id)}">
        <td>${esc(peerName(offer))}</td>
        <td title="${esc(copy.name)}">${esc(copyLabel(copy))}</td>
        <td class="fit num">${price('input')}</td>
        <td class="fit num">${price('output')}</td>
        <td class="fit num wide">${fmtSpeed(offer.tokens_per_second)}</td>
        <td class="fit num wide">${fmtSeconds(offer.first_token_ms)}</td>
        <td class="fit num wide">${fmtRate(offer.success_rate)}</td>
        ${connections ? connectionCell(peer?.connection) : ''}
        <td class="fit wide">${offer.checks ? offerChecks(offer) : '<span class="muted">not checked yet</span>'}</td>
      </tr>`;
  }).join('')}</tbody></table>`;
}

// A listing's price as a range: "from" its lowest on the network, where a buyer pays the one it
// is answered by; lowest to highest for this device's own copies, each priced by its owner.
// It is shown where space is tight, so in compact credits ("1.5k").
function rangeText(range, part, local) {
  const { min, max } = range[part];
  if (min === max) return compactCredits(min);
  return local ? `${compactCredits(min)} – ${compactCredits(max)}` : `from ${compactCredits(min)}`;
}

// P2P model file download state for a model id.
const downloadOf = modelId => (state?.downloads ?? []).find(d => d.model_id === modelId) ?? null;
const isActiveDownload = dl => dl && (dl.status === 'downloading' || dl.status === 'verifying');
const downloadablePeersCount = model => (model.offers ?? []).filter(offer => offer.downloadable).length;

function downloadControl(model) {
  const dl = downloadOf(model.model_id);
  if (isActiveDownload(dl)) {
    const pct = dl.total_bytes ? Math.min(100, Math.round(100 * dl.downloaded_bytes / dl.total_bytes)) : 0;
    const via = dl.source === 'huggingface' ? 'HF HTTPS' : plural(dl.peers, 'peer');
    const detail = dl.status === 'verifying'
      ? 'Verifying SHA-256…'
      : `${pct}% · ${fmtSize(dl.downloaded_bytes) || '0 B'} / ${fmtSize(dl.total_bytes) || '…'}${dl.bytes_per_second ? ` · ${fmtSize(dl.bytes_per_second)}/s` : ''} · ${via}`;
    return `<span class="bar download-bar" title="${esc(detail)}"><i style="width:${dl.status === 'verifying' ? 100 : pct}%"></i></span><span class="mono">${esc(detail)}</span><button type="button" class="btn btn-sm" data-download-cancel="${esc(model.model_id)}">Cancel</button>`;
  }
  if (dl?.status === 'completed') {
    const mlxCmd = (dl.kind === 'dir' || (dl.kind === 'parts' && dl.format === 'safetensors')) ? `mlx_lm.server --model ${JSON.stringify(dl.path)}` : null;
    const serveBtn = mlxCmd ? `<button type="button" class="btn btn-sm" data-copy="${esc(mlxCmd)}" title="Copy command to run this folder with mlx_lm.server">Copy MLX cmd</button>` : '';
    return `<span class="state" data-tone="ok">Downloaded &amp; verified</span><code>${esc(dl.path)}</code><button type="button" class="btn btn-sm" data-copy="${esc(dl.path)}">Copy path</button>${serveBtn}<button type="button" class="btn btn-sm" data-download-dismiss="${esc(model.model_id)}">Dismiss</button>`;
  }
  if (dl && (dl.status === 'failed' || dl.status === 'canceled')) {
    const msg = dl.status === 'failed' ? `Download failed: ${esc(dl.error ?? 'transfer error')}` : 'Download canceled';
    const retry = !model.local && model.downloadable ? `<button type="button" class="btn btn-sm" data-download-model="${esc(model.model_id)}">Retry P2P download</button>` : '';
    return `<span class="state" data-tone="${dl.status === 'failed' ? 'err' : ''}">${msg}</span>${retry}<button type="button" class="btn btn-sm" data-download-dismiss="${esc(model.model_id)}">Dismiss</button>`;
  }
  if (!model.local && model.downloadable) {
    const peers = downloadablePeersCount(model);
    const size = model.file_bytes ? ` (${fmtSize(model.file_bytes)})` : '';
    const kindNote = model.fingerprint?.kind === 'hf-revision'
      ? 'MLX / safetensors / LoRA snapshot over iroh QUIC'
      : model.fingerprint?.kind === 'sha256-parts'
        ? (model.format === 'gguf' ? 'Split GGUF shards over iroh QUIC' : 'Local safetensors / LoRA folder over iroh QUIC')
        : 'Direct over iroh QUIC';
    return `<button type="button" class="btn btn-sm btn-primary" data-download-model="${esc(model.model_id)}">↓ Download P2P${esc(size)}</button><span class="muted">${kindNote} from ${plural(peers || 1, 'peer')}, verified by SHA-256.</span>`;
  }
  if (!model.local && (model.fingerprint?.kind === 'hf-revision' || model.repository)) {
    return `<button type="button" class="btn btn-sm" data-download-hf="${esc(model.model_id)}">↓ Pull from HF &amp; seed P2P</button><span class="muted">No peer is sharing this file yet — pull over HTTPS from Hugging Face and seed it to the swarm.</span>`;
  }
  if (!model.local && model.verified) {
    return '<span class="muted">None of its providers currently shares this model for P2P download.</span>';
  }
  return '';
}

// The details of a listing of several copies, for the General tab.
function listingFacts(row) {
  const { listing, copies, local } = row;
  const licenses = [...new Set(copies.map(licenseName))];
  const downloadable = local ? [] : copies.map(copy => ({ copy, html: downloadControl(copy) })).filter(item => item.html);
  const downloadsRow = downloadable.length
    ? [['P2P download', `<div class="download-list">${downloadable.map(({ copy, html }) => `<div class="download-row"><span class="muted">${esc(copyLabel(copy))}</span>${html}</div>`).join('')}</div>`]]
    : [];
  return facts([
    ['Model', listing.base ? `${hubLink(listing.base)}, as its copies declare` : esc(listing.name)],
    ['Copies', `${copies.length}: ${copies.map(copy => esc(`${copy.name} (${copyLabel(copy)})`)).join(', ')}`],
    ...downloadsRow,
    ['Runs on', local ? `${capitalized([...new Set(listing.copies.map(copy => placeOf(allModels().find(model => model.model_id === copy.model_id) ?? {})))].join(', '))}. Share and price each copy from its own row` : `${plural(listing.providers, 'peer')} on the network, by their account of it`],
    ['Prices', ['input', 'output'].map(part => `${rangeText(listing.price_range, part, local)} ${part}`).join(' · ') + ' per million tokens'],
    ...(local ? [] : [['Best speed', `${fmtSpeed(listing.best_tokens_per_second)}${listing.best_tokens_per_second === null ? '. Nobody has answered you yet' : ', the fastest any provider answered you'}`]]),
    ['License', esc(licenses.join(', ')) || 'None declared'],
    ['Ask for it as', `<span class="mono">${esc(listing.listing_id)}</span> <button class="chat-action" data-copy="${esc(listing.listing_id)}">Copy</button>`],
  ]);
}

// Active transfers touching a model row (or any copy of a listing).
function transfersOfRow(row) {
  const ids = new Set(copiesOf(row).map(copy => copy.model_id));
  return (state?.transfers ?? []).filter(transfer => ids.has(transfer.model_id));
}

function downloadsOfRow(row) {
  const ids = new Set(copiesOf(row).map(copy => copy.model_id));
  return (state?.downloads ?? []).filter(dl => ids.has(dl.model_id));
}

function rowTransferTag(row) {
  const tags = [];
  const active = transfersOfRow(row);
  if (active.length) {
    const serving = active.filter(item => item.direction === 'serving');
    const asking = active.filter(item => item.direction === 'asking');
    const rate = active.reduce((sum, item) => sum + (item.tokens_per_second ?? 0), 0);
    const parts = [
      serving.length && `↑ ${serving.length}`,
      asking.length && `↓ ${asking.length}`,
      rate && `${rate} tok/s`,
    ].filter(Boolean);
    tags.push(`<span class="tag" data-tone="live">${parts.join(' · ')}</span>`);
  }
  const dls = downloadsOfRow(row);
  const running = dls.find(isActiveDownload);
  if (running) {
    const pct = running.total_bytes ? Math.min(100, Math.round(100 * running.downloaded_bytes / running.total_bytes)) : 0;
    tags.push(`<span class="tag" data-tone="live">${running.status === 'verifying' ? 'Verifying…' : `↓ ${pct}%`}</span>`);
  } else if (dls.some(d => d.status === 'completed')) {
    tags.push('<span class="tag" data-tone="ok">✓ Saved</span>');
  }
  return tags.length ? ` ${tags.join(' ')}` : '';
}

// Capabilities array of a row (local capabilities object or network array).
function capabilitiesOfRow(row) {
  const caps = new Set();
  for (const copy of copiesOf(row)) {
    if (Array.isArray(copy.capabilities)) for (const c of copy.capabilities) caps.add(c);
    else if (copy.capabilities) for (const [k, v] of Object.entries(copy.capabilities)) if (v) caps.add(k);
  }
  return [...caps];
}

// Route chosen for the API snippet tab, null for balanced.
let apiRoute = null;

function modelApiPanel(row) {
  const target = row.listing ? row.listing.listing_id : row.model_id;
  const caps = capabilitiesOfRow(row);
  const code = apiSnippet({ baseUrl: location.origin, model: target, kind: apiKindOf(caps.length ? caps : ['chat']), sort: row.local ? null : apiRoute });
  const routes = ['<option value="">Balanced</option>', ...state.route_sorts.map(sort => `<option value="${esc(sort)}"${sort === apiRoute ? ' selected' : ''}>${esc(ROUTE_NAMES[sort] ?? sort)}</option>`)].join('');
  return `<div class="strip">
      ${row.local ? '' : `<label class="field"><span>Route</span><select id="model-api-route" aria-label="How the peer that answers is chosen">${routes}</select></label>`}
      <span class="mono muted" title="${esc(target)}">model = "${esc(target)}"</span>
      <span class="spacer"></span>
      <button type="button" class="btn btn-sm" data-copy="${esc(target)}">Copy API ID</button>
      <button type="button" class="btn btn-sm btn-primary" data-copy="${esc(code)}">Copy snippet</button>
    </div>
    <pre class="code" id="model-api-snippet"><code>${esc(code)}</code></pre>
    <p class="hint explore-note">Your node answers on this machine only. <code>model</code> is ${row.listing ? 'the listing, so any of its copies may answer, each billed as itself' : 'this exact model'}${row.local ? '' : '; the route chooses among its providers and never leaves your node'}.</p>`;
}

function transfersPanel(row) {
  const active = row ? transfersOfRow(row) : (state?.transfers ?? []);
  const downloads = state?.downloads ?? [];
  if (!active.length && !downloads.length) {
    return `<p class="empty">${row ? 'No active peer transfers or model downloads right now.' : 'No active peer transfers or model downloads right now.'}</p>`;
  }
  const inferenceTable = active.length ? `<table><thead><tr><th class="fit">Direction</th><th>Peer</th><th>Model</th><th class="fit num">Speed</th><th class="fit">Started</th></tr></thead><tbody>${active.map(item => {
    const dir = item.direction === 'serving' ? '<span class="state" data-tone="ok">↑ Serving</span>' : '<span class="state" data-tone="peer">↓ Asking</span>';
    return `<tr>
      <td class="fit">${dir}</td>
      <td>${esc(peerName(item))}</td>
      <td>${modelLabel(item.model_id)}</td>
      <td class="fit num">${fmtSpeed(item.tokens_per_second)}</td>
      <td class="fit">${esc(new Date(item.started_at).toLocaleTimeString())}</td>
    </tr>`;
  }).join('')}</tbody></table>` : '';
  const downloadsTable = downloads.length ? `<table><thead><tr><th>Model download</th><th class="fit">Source</th><th class="fit">Progress</th><th class="fit num">Speed</th><th class="fit num">Seeds</th><th class="fit num">Leechers</th><th class="fit">Action</th></tr></thead><tbody>${downloads.map(dl => {
    const pct = dl.total_bytes ? Math.min(100, Math.round(100 * dl.downloaded_bytes / dl.total_bytes)) : 0;
    const sourceBadge = dl.source === 'huggingface'
      ? '<span class="tag" title="Verified HTTPS pull from Hugging Face (auto-seeds to P2P swarm)">HF HTTPS</span>'
      : dl.source === 'pirateface'
        ? `<span class="tag" data-tone="ok" title="BitTorrent swarm + direct Hugging Face HTTP web-seed (BEP-19)">${MAGNET_ICO} BT + HF</span>`
        : '<span class="tag" data-tone="peer" title="Direct encrypted P2P transfer over iroh QUIC">iroh QUIC</span>';
    let progress;
    let action;
    const dlKey = dl.repo || dl.name || '';
    const capText = dl.source === 'pirateface' ? fmtCapTag(dl.download_limit_bps, dl.upload_limit_bps) : '';
    const limitBtn = dl.source === 'pirateface' && dlKey
      ? `<button type="button" class="btn btn-sm" data-dl-speed-limit="${esc(dlKey)}" data-dl-cur-dl="${dl.download_limit_bps || ''}" data-dl-cur-ul="${dl.upload_limit_bps || ''}" title="Set per-torrent download &amp; upload speed limits">${capText ? esc(capText) : 'Speed cap'}</button> `
      : '';
    if (isActiveDownload(dl)) {
      const label = dl.status === 'verifying' ? 'Verifying…' : `${pct}%`;
      const tone = dl.status === 'verifying' ? ' data-tone="warn"' : '';
      progress = `<span class="bar"${tone}><i style="width:${dl.status === 'verifying' ? 100 : pct}%"></i><span>${esc(label)}</span></span>`;
      action = `${limitBtn}<button type="button" class="btn btn-sm" data-download-cancel="${esc(dl.model_id)}">Cancel</button>`;
    } else if (dl.status === 'completed') {
      const canLoad = typeof dl.path === 'string' && dl.path.toLowerCase().endsWith('.gguf');
      const unseededList = (state?.settings?.unseeded_models ?? []).map(v => String(v).toLowerCase());
      const dlPaused = Boolean(dlKey && unseededList.includes(dlKey.toLowerCase())) || Boolean(dl.name && unseededList.includes(dl.name.toLowerCase()));
      const globalOff = !state?.settings?.share_model_files;
      const seedLabel = dlPaused ? 'Paused 100%' : globalOff ? 'Saved 100%' : 'Seeding 100%';
      progress = `<span class="bar"${dlPaused ? ' data-tone="warn"' : ''}><i style="width:100%"></i><span>${seedLabel}</span></span>`;
      const loadBtn = canLoad ? `<button type="button" class="btn btn-sm btn-primary" data-managed-start="${esc(dl.path)}">▶ Load</button> ` : '';
      const seedToggleBtn = dlKey ? `<button type="button" class="btn btn-sm" data-dl-toggle-seed="${esc(dlKey)}" data-dl-seed-enable="${dlPaused ? '1' : '0'}" title="${dlPaused ? 'Resume BitTorrent & P2P seeding for this model' : 'Pause BitTorrent & P2P seeding for this model'}">${dlPaused ? 'Resume seed' : 'Pause seed'}</button> ` : '';
      const delBtn = dl.path ? ` <button type="button" class="btn btn-sm btn-danger" data-delete-model-path="${esc(dl.path)}" data-delete-model-id="${esc(dl.model_id)}" data-delete-model-label="${esc(dl.name)}" data-delete-model-size="${dl.total_bytes || 0}" title="Delete model files from disk">Delete</button>` : '';
      action = `${loadBtn}${seedToggleBtn}${limitBtn}<button type="button" class="btn btn-sm" data-copy="${esc(dl.path)}">Copy path</button>${delBtn} <button type="button" class="btn btn-sm" data-download-dismiss="${esc(dl.model_id)}">Dismiss</button>`;
    } else {
      progress = `<span class="state" data-tone="${dl.status === 'failed' ? 'err' : ''}">${dl.status === 'failed' ? esc(dl.error ?? 'Failed') : 'Canceled'}</span>`;
      action = `<button type="button" class="btn btn-sm" data-download-dismiss="${esc(dl.model_id)}">Dismiss</button>`;
    }
    const seedVal = dl.source === 'huggingface'
      ? '<span class="muted">HF</span>'
      : typeof dl.seeders === 'number'
        ? (dl.seeders > 0 ? `<span class="verified">${fmtCompact(dl.seeders)}</span>` : '<span class="muted">0</span>')
        : dl.peers > 0
          ? `<span class="verified">${fmtCompact(dl.peers)}</span>`
          : '<span class="muted">—</span>';
    const leechVal = dl.source === 'pirateface' && typeof dl.leechers === 'number'
      ? (dl.leechers > 0 ? `<span class="mono">${fmtCompact(dl.leechers)}</span>` : '<span class="muted">0</span>')
      : '<span class="muted">—</span>';
    return `<tr>
      <td title="${esc(dl.model_id)}">${esc(dl.name)}</td>
      <td class="fit">${sourceBadge}</td>
      <td class="fit">${progress}</td>
      <td class="fit num">${dl.bytes_per_second ? `${fmtSize(dl.bytes_per_second)}/s` : '—'}</td>
      <td class="fit num">${seedVal}</td>
      <td class="fit num">${leechVal}</td>
      <td class="fit">${action}</td>
    </tr>`;
  }).join('')}</tbody></table>` : '';
  return inferenceTable + downloadsTable;
}

const MODEL_TABS = {
  general() {
    const model = selectedRow();
    if (!model) return NO_SELECTION;
    if (model.listing) return listingFacts(model);
    let sharing = '';
    const deleteBtn = model.deletable
      ? `<button type="button" class="btn btn-sm btn-danger" data-delete-model-id="${esc(model.model_id)}" data-delete-model-path="${esc(model.local_path ?? '')}" data-delete-model-label="${esc(modelName(model).full || model.name)}" data-delete-model-size="${model.file_bytes || 0}" title="Permanently delete this model's files from µSwarm's models folder">Delete files${model.file_bytes ? ` (${esc(fmtSize(model.file_bytes))})` : ''}</button>`
      : '';
    if (model.seeded_only) {
      const seedNote = !model.shareable
        ? `Stored in your models folder. Its license (${esc(model.license.license)}) does not allow sharing.`
        : model.seeding_disabled
          ? 'Stored in your models folder. Torrent & P2P seeding is paused for this model.'
          : !state.settings.share_model_files || !state.settings.seed_models_dir
            ? 'Stored in your models folder. Enable file seeding in Settings → Sharing to seed it to peers.'
            : model.bt_seed?.active
              ? `Seeding via BitTorrent (${plural(model.bt_seed.peers, 'peer')}${model.bt_seed.upload_bps ? ` · ${fmtSize(model.bt_seed.upload_bps)}/s` : ''}) and iroh QUIC.`
              : model.seeding_publicly
                ? 'Seeding directly from your models folder over BitTorrent & iroh QUIC (no inference engine needed).'
                : model.seeding
                  ? 'Seeding from your models folder to your private groups only.'
                  : 'Stored in your models folder, not seeded publicly yet because its license does not clearly allow public sharing.';
      const overrideBox = model.shareable && model.license.sharing === 'unknown'
        ? `<label class="choice"><input type="checkbox" data-public-override="${esc(model.name)}"${model.public_override ? ' checked' : ''}><span class="choice-main"><strong>Seed on the public network anyway</strong><span>Its license doesn’t clearly allow public sharing. Turn this on only if you know you have the right to seed these weights.</span></span></label>`
        : '';
      sharing = `<div class="strip"><span>${seedNote}</span><span class="spacer"></span>${deleteBtn}</div>${torrentSeedingControl(model)}${torrentLimitControl(model)}${overrideBox}`;
    } else if (model.local) {
      // A model its owner shares that cannot be shared leaves nothing to tick in the list: taking the request back is offered here.
      const keep = model.share_requested && shareState(model).box === null
        ? `<button class="btn" data-unshare="${esc(model.name)}">Keep it private</button>` : '';
      sharing = `<div class="strip"><span>${sharingNote(model)}</span>${keep}${deleteBtn ? `<span class="spacer"></span>${deleteBtn}` : ''}</div>${torrentSeedingControl(model)}${torrentLimitControl(model)}${publicOverrideControl(model)}${copyNote(model)}`;
    }
    const dlHtml = !model.local ? downloadControl(model) : '';
    const downloadBanner = dlHtml ? `<div class="strip">${dlHtml}</div>` : '';
    const runsDesc = model.seeded_only
      ? `On disk in ${state.models_dir ?? 'models folder'} (seeded over iroh QUIC without an inference engine)`
      : model.swarm_only
        ? `Discovered on the µSwarm network (${plural(model.seeders, 'seeder')}); clicking Download P2P connects and fetches directly over iroh QUIC`
        : model.local ? `${capitalized(placeOf(model))}, through ${model.source}` : `${model.source} on the network, by their account of it`;
    return sharing + downloadBanner + facts([
      nameFact(model),
      ...servedAsFact(model),
      ...(model.declared_name && model.declared_name !== modelName(model).full ? [['Declared name', esc(model.declared_name)]] : []),
      ...sourceFact(model),
      ['Runs on', esc(runsDesc)],
      ...(model.cluster ? [['Spread across', `This device and ${model.cluster.helpers.map(helper => esc(machineName(helper.peer_id))).join(', ')}, your own machines`]] : []),
      formatFact(model),
      ...(quantizationStatable(model) && !model.seeded_only ? [quantizationFact(model)] : []),
      ['Parameters', model.parameters ? model.parameters.toLocaleString() : 'Not known'],
      ...(model.context_length ? [['Context', `${contextText(model.context_length)} tokens, as trained${model.local ? '' : ', as its providers claim'}`]] : []),
      ['Size', sizeText(model)],
      ['Peers', `${model.peers.toLocaleString()} ${model.swarm_only ? 'seed' : 'serve'}${model.peers === 1 ? 's' : ''} this exact model${model.local ? ' besides you' : ''}`],
      ...(model.seeded_only || model.swarm_only ? [] : [loadedFact(model)]),
      ...(model.local ? licenseFacts(model) : [['License', networkLicenseText(model)]]),
      ...identityFacts(model),
    ]);
  },
  pricing() {
    const model = selectedRow();
    if (!model) return NO_SELECTION;
    if (model.seeded_only || model.swarm_only) return '<p class="empty">P2P model file seeding has no inference price.</p>';
    if (model.listing) {
      const each = model.copies.map(copy => [esc(copy.name), `${priceText(copy.price)} per million tokens${model.local ? '' : ' at the lowest'}${copy.typical_price ? `; typically ${priceText(copy.typical_price)}` : ''}`]);
      return `<p class="empty">${model.local ? 'Each copy has its own price: select its row to set it.' : 'Each copy is priced by its providers.'}</p>${facts(each)}`;
    }
    if (!model.local) return facts([['Lowest price', `${priceText(model.price)} per million tokens`], typicalFact(model)]);
    const steep = model.far_above_typical ? ' <span class="steep">far above typical</span>' : '';
    return facts([
      ownPriceFact(model),
      sizeFact(model),
      ['Asked of peers now', `${priceText(model.price)} per million tokens${steep}`],
      typicalFact(model),
    ]);
  },
  providers() {
    const model = selectedRow();
    if (!model) return NO_SELECTION;
    if (model.local) {
      const own = model.listing ? 'You serve these copies' : `You serve this model${model.peers ? `, and ${plural(model.peers, 'other peer')} serve${model.peers === 1 ? 's' : ''} the same exact model` : ''}`;
      return `<p class="empty">${own}. Peers' offers are listed for the models you do not hold.</p>`;
    }
    return providersTable(model.listing?.listing_id ?? model.model_id, copiesOf(model));
  },
  api() {
    const model = selectedRow();
    if (!model) return NO_SELECTION;
    return modelApiPanel(model);
  },
  transfers() {
    return transfersPanel(selectedRow());
  },
  engines() {
    if (!state.engines.length) return '<p class="empty">No engine is connected. Use Add engine.</p>';
    return `<table><thead><tr><th>Address</th><th class="fit">Status</th><th class="fit num">Models</th><th class="fit"></th></tr></thead><tbody>${state.engines.map(engine => `<tr data-engine="${esc(engine.url)}">
        <td class="mono" title="${esc(engine.error ?? '')}">${esc(engine.url)}</td>
        <td class="fit"><span class="state" data-tone="${engine.error ? 'err' : 'ok'}">${engine.error ? esc(engine.error) : 'Connected'}</span></td>
        <td class="fit num">${engine.models.length}</td>
        <td class="fit"><button class="btn" data-share-all="${esc(engine.url)}"${engine.models.some(model => model.shareable && !model.share_requested) ? '' : ' disabled'}>Share all</button></td>
      </tr>`).join('')}</tbody></table>`;
  },
};

// The control that offers a local model to peers or takes it back: a single 3-way inline switch
// (Off | Swarms | Public) as the one source of truth for per-model sharing.
function shareModeOf(model) {
  const sharing = shareState(model);
  if (sharing.box === null) return null;
  if (model.shared_publicly) return 'public';
  if (model.share_requested || (state?.groups ?? []).some(g => g.shared_models?.includes(model.name))) return 'swarms';
  return 'off';
}

function shareCell(model) {
  if (!model.local) return '<span class="muted">—</span>';
  if (model.seeded_only) {
    if (!model.shareable) return '<span class="state" data-tone="kept">Can’t seed</span>';
    const seedOn = !model.seeding_disabled;
    const globalOff = !state.settings.share_model_files || !state.settings.seed_models_dir;
    const onTitle = globalOff
      ? 'Global file seeding is off in Settings → Sharing'
      : model.bt_seed?.active
        ? `Seeding via BitTorrent (${plural(model.bt_seed.peers, 'peer')}${model.bt_seed.upload_bps ? ` · ${fmtSize(model.bt_seed.upload_bps)}/s` : ''}) & P2P`
        : 'Seed this model over BitTorrent & P2P';
    const onLabel = seedOn && (model.bt_seed?.active || model.seeding_publicly) ? 'Seeding' : 'Seed';
    return `<span class="share-seg" data-seed-model="${esc(model.name)}" role="group" aria-label="Torrent seeding for ${esc(model.name)}">
      <button type="button" data-seed-mode="off" aria-pressed="${!seedOn}" title="Stop seeding this model">Off</button>
      <button type="button" data-seed-mode="on" aria-pressed="${seedOn}" data-tone="${seedOn && !globalOff ? 'ok' : ''}" title="${esc(onTitle)}">${onLabel}</button>
    </span>`;
  }
  const sharing = shareState(model);
  if (sharing.box === null) {
    return `<span class="state" data-tone="${sharing.tone}"${sharing.reason ? ` title="${esc(sharing.reason)}"` : ''}>${sharing.text}</span>`;
  }
  const mode = shareModeOf(model);
  const canSwarms = (state?.groups?.length ?? 0) > 0 || sharing.overridable || mode === 'swarms';
  const swarmsTitle = canSwarms
    ? 'Share only with your private swarms'
    : 'Create a private swarm in Swarms to share privately';
  const pubTitle = sharing.overridable
    ? 'License not declared — click to explicitly allow sharing on the public swarm'
    : 'Share on the public swarm and with your private swarms';
  return `<span class="share-seg" data-share-model="${esc(model.name)}" role="group" aria-label="Sharing for ${esc(model.name)}">
    <button type="button" data-share-mode="off" aria-pressed="${mode === 'off'}">Off</button>
    <button type="button" data-share-mode="swarms" aria-pressed="${mode === 'swarms'}" data-tone="peer" title="${esc(swarmsTitle)}"${canSwarms ? '' : ' disabled'}>Swarms</button>
    <button type="button" data-share-mode="public" aria-pressed="${mode === 'public'}" data-tone="ok" title="${esc(pubTitle)}">Public</button>
  </span>`;
}

// The copies of a listing of this device that could be shared, by their one share state.
const shareableCopies = row => row.copies.filter(copy => shareState(copy).box !== null);

// A listing of this device's copies: one box that shares every copy that can be, or takes them
// all back, marked as mixed while only some are shared. Each copy keeps its own box in its row.
function shareAllCell(row) {
  if (!row.local) return '';
  const copies = shareableCopies(row);
  if (!copies.length) return '<span class="state" data-tone="kept">Can’t share</span>';
  const requested = copies.filter(copy => copy.share_requested).length;
  const text = requested === copies.length ? 'All shared' : requested ? `${requested} of ${copies.length} shared` : 'Private';
  const tone = row.copies.some(copy => copy.shared) ? 'ok' : '';
  return `<label class="share"><input type="checkbox" data-share-group="${esc(row.key)}" aria-label="Share every copy of ${esc(row.listing.name)} with peers"${requested === copies.length ? ' checked' : ''}${requested && requested < copies.length ? ' data-mixed' : ''}><span class="state wide" data-tone="${tone}">${text}</span></label>`;
}

// A listing of several copies is named by the repository they declare, as a model is by lib/model-name.js.
const listingName = name => ({ ...titleOf(name), full: name, stated: false, served_as: null });
// What a row or a chat target is shown as: a listing by its repository, a model by what it is known to be.
const shownName = target => (target.listing ? listingName(target.listing === true ? target.name : target.listing.name) : modelName(target));

// Whose word a source is, where only someone's word ties the weights to it.
const statedBy = target => (target.local ? 'you' : 'its provider\'s owner');

const isFsPath = s => typeof s === 'string' && (s.startsWith('/') || /^[A-Za-z]:[\\/]/.test(s));

// A name as the page shows it: the title, then in gray the publisher in front of it, a source
// only someone stated marked as such, and a clean engine id where that differs (never a raw file path).
function nameHtml(target) {
  const shown = shownName(target);
  const publisher = shown.publisher ? ` <span class="muted">${esc(shown.publisher)}</span>` : '';
  const stated = shown.stated ? ` <span class="muted" title="Named by the source ${statedBy(target)} stated: nothing read from the weights confirms it">(stated)</span>` : '';
  const served = shown.served_as && !isFsPath(shown.served_as) ? ` <span class="muted">· ${esc(shown.served_as)}</span>` : '';
  return `${esc(shown.title)}${publisher}${stated}${served}`;
}

// The same name in plain text, for a tooltip, with the exact id its engine serves it as.
function nameText(target) {
  const shown = shownName(target);
  return `${shown.full}${shown.stated ? ` (stated by ${statedBy(target)})` : ''}${shown.served_as ? `, served as ${shown.served_as}` : ''}`;
}

// The listings of this device's copies that are open, showing a row per copy, by row key.
const openListings = new Set();

// Where a row runs, as { tone, text }: a listing of several copies here or at its providers.
function rowRunsOn(row) {
  if (!row.listing) return runsOn(row);
  if (!row.local) return { tone: 'peer', text: plural(row.listing.providers, 'peer') };
  // Copies of one model can sit on different machines: name each once.
  const places = [...new Set(row.copies.map(copy => runsOn(copy).text))];
  return { tone: 'ok', text: places.join(', ') };
}

// By the name shown, then, for copies that are shown alike, by the id each is served as.
const rowName = row => [shownName(row).title, row.listing ? '' : row.name];

// One part of a row's price: a range across its copies or its providers, or the one price of a
// copy shown under its listing, which carries no range of its own.
const priceRangeOf = row => row.price_range ?? Object.fromEntries(['input', 'output'].map(part => [part, { min: row.price[part], max: row.price[part] }]));

function priceCell(row, part) {
  if (row.seeded_only || row.swarm_only) return `<td class="fit num${part === 'input' ? ' wide' : ''}"><span class="muted">—</span></td>`;
  const range = priceRangeOf(row);
  const text = rangeText(range, part, row.local);
  const title = row.typical_price ? ` title="Peers typically ask ${formatCredits(row.typical_price[part])} credits per million tokens"` : '';
  return `<td class="fit num${part === 'input' ? ' wide' : ''}"${title}>${row.far_above_typical ? `<span class="steep">${text}</span>` : text}</td>`;
}

// What the copies of a listing declare, when they all declare the same; else what each does.
const commonText = (row, read) => [...new Set(copiesOf(row).map(read).filter(Boolean))].join(', ');

// The columns the Models list can show, in their order. `sort` gives what a row is sorted by:
// a number, a text, or a list of them compared in turn. `cell(row, child)` is the whole cell,
// `child` true for a copy shown under its listing. A row is a model or a listing of several copies.
const MODEL_COLUMNS = [
  {
    key: 'name', label: 'Model', always: true, title: 'The model, then its publisher: a listing\'s copies say which repository their weights come from', sort: rowName,
    cell: (row, child) => {
      const open = openListings.has(row.key);
      const toggle = row.listing && row.local
        ? `<button type="button" class="disclosure" data-expand="${esc(row.key)}" aria-expanded="${open}" aria-label="${open ? 'Hide' : 'Show'} the copies of ${esc(row.listing.name)}"></button>` : '';
      const copiesBadge = row.listing && !row.local ? ` <span class="tag">${copiesOf(row).length} copies</span>` : '';
      return `<td class="name${child ? ' copy' : ''}" title="${esc(nameText(row))}">${toggle}${nameHtml(row)}${copiesBadge}${rowTransferTag(row)}</td>`;
    },
  },
  {
    key: 'runs', label: 'Runs on', head: 'fit', sort: row => rowRunsOn(row).text,
    cell: row => `<td class="fit"><span class="state" data-tone="${rowRunsOn(row).tone}">${esc(rowRunsOn(row).text)}</span></td>`,
  },
  {
    key: 'format', label: 'Format', head: 'fit wide', title: 'File format, where known, and bits per weight, read from the model', sort: row => commonText(row, formatOf),
    cell: row => `<td class="fit wide"${row.bits_per_weight ? ` title="${row.bits_per_weight} bits per weight on average"` : ''}>${esc(commonText(row, formatOf)) || '—'}</td>`,
  },
  {
    key: 'quant', label: 'Quant', head: 'fit wide', title: 'How its weights are quantized: read from the model, or as its owner or its providers state it', sort: row => commonText(row, quantText),
    cell: row => `<td class="fit wide"${row.quantization_stated ? ' title="As you stated it"' : ''}>${esc(commonText(row, quantText)) || '—'}</td>`,
  },
  {
    key: 'size', label: 'Size', head: 'fit num wide', sort: row => row.file_bytes ?? 0,
    cell: row => `<td class="fit num wide"${row.local && !row.listing && !row.file_bytes ? ' title="Size not known: the price suggested for it is a gigabyte\'s"' : row.size_stated ? ' title="As you stated it"' : ''}>${fmtSize(row.file_bytes) || '—'}</td>`,
  },
  {
    key: 'verified', label: 'Verified', head: 'fit wide', title: 'Whether the model is known by its exact weights, not only by its name', sort: row => Number(copiesOf(row).every(copy => copy.verified)),
    cell: row => `<td class="fit wide">${verifiedCell(row.listing ? { verified: row.copies.every(copy => copy.verified) } : row)}</td>`,
  },
  {
    key: 'peers', label: 'Providers', head: 'fit num wide', title: 'Peers that serve it: any of a listing\'s copies, or this exact model besides you', sort: row => row.listing?.providers ?? row.peers ?? 0,
    cell: row => `<td class="fit num wide">${(row.listing?.providers ?? row.peers)?.toLocaleString() ?? ''}</td>`,
  },
  {
    key: 'copies', label: 'Copies', head: 'fit num wide', title: 'Files of the same weights, at the precisions they are served in', sort: row => copiesOf(row).length,
    cell: (row, child) => `<td class="fit num wide">${child ? '' : copiesOf(row).length}</td>`,
  },
  {
    key: 'input', label: 'Input / M', head: 'fit num wide', title: 'Ratio weight per million tokens read (used under load)', sort: row => priceRangeOf(row).input.min,
    cell: row => priceCell(row, 'input'),
  },
  {
    key: 'output', label: 'Ratio / M', head: 'fit num', title: 'Ratio weight per million tokens written (used under load)', sort: row => priceRangeOf(row).output.min,
    cell: row => priceCell(row, 'output'),
  },
  {
    key: 'speed', label: 'Best speed', head: 'fit num wide', title: 'The fastest any of its providers answered you, in tokens per second', sort: row => row.best_tokens_per_second ?? -1,
    cell: row => `<td class="fit num wide">${row.local ? '' : fmtSpeed(row.best_tokens_per_second ?? null)}</td>`,
  },
  {
    key: 'loaded', label: 'Status', head: 'fit wide', title: 'Whether the model is ready in memory or waiting to load', sort: row => (row.listing ? '' : loadedOf(row).text),
    cell: row => {
      if (row.listing) return '<td class="fit wide"></td>';
      if (row.local && attention.models.has(row.model_id)) return `<td class="fit wide"><span class="state" data-tone="unverified" title="${esc(attention.models.get(row.model_id))}">Needs check</span></td>`;
      const loaded = loadedOf(row);
      const label = loaded.tone === 'warm' ? (row.local ? 'Ready' : 'Online') : loaded.text;
      return loaded.tone
        ? `<td class="fit wide"><span class="state" data-tone="${loaded.tone === 'warm' ? 'ok' : loaded.tone}" title="${LOADED_NOTES[loaded.tone]}">${esc(label)}</span></td>`
        : `<td class="fit wide muted" title="${LOADED_NOTES['']}">—</td>`;
    },
  },
  {
    key: 'license', label: 'License', head: 'fit wide', title: 'The license the model declares', sort: row => commonText(row, licenseName),
    cell: row => `<td class="fit wide">${esc(commonText(row, licenseName)) || '<span class="muted">unknown</span>'}</td>`,
  },
  {
    key: 'sharing', label: 'Sharing', head: 'fit', title: 'Whether peers may use the model. Models are private until you share them.', sort: row => (!row.local ? '' : row.listing ? (shareableCopies(row).some(copy => copy.share_requested) ? 'Shared' : 'Private') : shareState(row).text),
    cell: row => `<td class="fit">${row.listing ? shareAllCell(row) : shareCell(row)}</td>`,
  },
];

// Which columns this viewer shows and how the list is sorted: kept in this browser only.
const MODEL_VIEW_KEY = 'sidecar_models_view_v2';
const DEFAULT_MODEL_COLUMNS = ['name', 'size', 'runs', 'loaded', 'sharing', 'output'];
const DESCENDING_FIRST_COLUMNS = new Set(['speed', 'peers']);

// A view saved by another version may name columns this one does not have, or lack ones added
// since (lib/model-view.js). It is stored again at once, so that it records the columns known now.
function storedModelView() {
  const saved = storage.read(MODEL_VIEW_KEY, null);
  const keys = MODEL_COLUMNS.map(column => column.key);
  const view = { ...restoredColumns(saved, keys, DEFAULT_MODEL_COLUMNS), sort: keys.includes(saved?.sort) ? saved.sort : null, descending: saved?.descending === true };
  storage.write(MODEL_VIEW_KEY, view);
  return view;
}
let modelView = storedModelView();

function changeModelView(change) {
  modelView = { ...modelView, ...change };
  storage.write(MODEL_VIEW_KEY, modelView);
  renderModels();
}

const shownColumns = () => MODEL_COLUMNS.filter(column => column.always || modelView.columns.includes(column.key));

// Compares two sort values, numbers or texts or lists of them; texts as people read them, "model-9" before "model-10".
function compareValues(a, b) {
  const [left, right] = [[a].flat(), [b].flat()];
  for (const [i, value] of left.entries()) {
    const order = typeof value === 'string' ? value.localeCompare(right[i], undefined, { numeric: true, sensitivity: 'base' }) : value - right[i];
    if (order) return order;
  }
  return 0;
}

function sortedModels(models) {
  const column = MODEL_COLUMNS.find(candidate => candidate.key === modelView.sort);
  if (!column) return models;
  const direction = modelView.descending ? -1 : 1;
  return [...models].sort((a, b) => direction * compareValues(column.sort(a), column.sort(b)));
}

function renderModelColumns() {
  part('models-columns').html = shownColumns().map(column => {
    const order = modelView.sort !== column.key ? 'none' : modelView.descending ? 'descending' : 'ascending';
    return `<th class="${column.head ?? ''}" aria-sort="${order}"${column.title ? ` title="${column.title}"` : ''}><button type="button" class="sort" data-sort="${column.key}">${column.label}</button></th>`;
  }).join('') + '<th class="col-gear"><button type="button" id="models-col-gear" title="Choose columns" aria-label="Choose columns">⚙</button></th>';
}

// The header's menu of columns, opened by a right-click, ⚙ button, or from the keyboard at `x`, `y` in the
// window. The keyboard goes back to the header it came from when the menu closes; that header is
// found again by its column, since choosing columns draws the header afresh.
let columnMenuOpener = '';

function closeAllMenus() {
  showModelMenu(false);
  hideColumnMenu(false);
  hidePeerColumnMenu(false);
  hideRowMenu(false);
  hidePoolRowMenu(false);
  closeFilterPopovers();
}

function showColumnMenu(x, y, column) {
  closeAllMenus();
  columnMenuOpener = column;
  const menu = $('column-menu');
  menu.innerHTML = MODEL_COLUMNS.map(col => `<label><input type="checkbox" data-column="${col.key}"${shownColumns().includes(col) ? ' checked' : ''}${col.always ? ' disabled' : ''}><span>${col.label}</span></label>`).join('')
    + '<div class="ctx-sep"></div><button type="button" class="ctx-item" data-reset-columns>Reset to default columns</button>';
  menu.hidden = false;
  // Kept inside the window, however near its edge the pointer was.
  menu.style.left = `${Math.max(4, Math.min(x, innerWidth - menu.offsetWidth - 4))}px`;
  menu.style.top = `${Math.max(4, Math.min(y, innerHeight - menu.offsetHeight - 4))}px`;
  menu.querySelector('input:not([disabled])').focus();
}

function hideColumnMenu(restoreFocus = false) {
  if ($('column-menu').hidden) return;
  $('column-menu').hidden = true;
  if (restoreFocus) ($('models-head').querySelector(`[data-sort="${columnMenuOpener}"]`) ?? $('models-head').querySelector('[data-sort]'))?.focus();
}

$('models-head').addEventListener('click', e => {
  if (e.target.closest('#models-col-gear')) {
    const { right, bottom } = e.target.closest('#models-col-gear').getBoundingClientRect();
    return showColumnMenu(right - 180, bottom + 2, 'name');
  }
  const key = e.target.closest('[data-sort]')?.dataset.sort;
  if (!key) return;
  const descending = modelView.sort === key ? !modelView.descending : DESCENDING_FIRST_COLUMNS.has(key);
  changeModelView({ sort: key, descending });
});
$('models-head').addEventListener('contextmenu', e => {
  e.preventDefault();
  showColumnMenu(e.clientX, e.clientY, e.target.closest('[data-sort]')?.dataset.sort ?? '');
});
// The keyboard's way to the same menu: the context menu key, or Shift+F10.
$('models-head').addEventListener('keydown', e => {
  if (e.key !== 'ContextMenu' && !(e.shiftKey && e.key === 'F10')) return;
  e.preventDefault();
  const { left, bottom } = e.target.getBoundingClientRect();
  showColumnMenu(left, bottom, e.target.dataset.sort);
});
$('column-menu').addEventListener('change', e => {
  const key = e.target.dataset.column;
  if (!key) return;
  changeModelView({ columns: e.target.checked ? [...modelView.columns, key] : modelView.columns.filter(shown => shown !== key) });
});
$('column-menu').addEventListener('click', e => {
  if (e.target.closest('[data-reset-columns]')) {
    changeModelView({ columns: [...DEFAULT_MODEL_COLUMNS], sort: null, descending: false });
    hideColumnMenu(true);
  }
});

// Whether a row can be chatted with: at least one of its copies supports chat.
function canChatRow(row) {
  if (!row) return false;
  return copiesOf(row).some(copy => (Array.isArray(copy.capabilities) ? copy.capabilities.includes('chat') : copy.capabilities?.chat !== false));
}

// Toggles sharing for a local model or listing row, whether or not the Sharing column is visible.
function toggleRowSharing(row, control = null) {
  if (!row?.local) return false;
  if (row.listing) {
    const shareable = shareableCopies(row);
    if (!shareable.length) return false;
    const names = shareable.map(copy => copy.name);
    const allShared = shareable.every(copy => copy.share_requested);
    const others = state.settings.shared_models.filter(name => !names.includes(name));
    shareModels(control, allShared ? others : [...others, ...names]);
    return true;
  }
  if (shareState(row).box === null) return false;
  const others = state.settings.shared_models.filter(name => name !== row.name);
  shareModels(control, row.share_requested ? others : [...others, row.name]);
  return true;
}

const MAGNET_ICO = '<svg class="bt-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 3v5a4 4 0 0 0 8 0V3M2.5 5.5h3M10.5 5.5h3"/></svg>';
// Right-click context menu on model rows.
function hideRowMenu(restoreFocus = false) {
  if ($('row-menu').hidden) return;
  $('row-menu').hidden = true;
  if (restoreFocus) $('models-tbody').focus();
}

function showRowMenu(x, y, row) {
  if (!row) return;
  closeAllMenus();
  const menu = $('row-menu');
  const target = chatTargetOf(row);
  const chatable = canChatRow(row);
  const canShare = row.local && (row.listing ? shareableCopies(row).length > 0 : shareState(row).box !== null);
  const isShared = row.local && (row.listing ? shareableCopies(row).every(c => c.share_requested) : Boolean(row.share_requested));
  const canSeedToggle = row.local && !row.listing && row.shareable && (row.seeded_only || row.can_seed_files);
  const isSeedEnabled = canSeedToggle && !row.seeding_disabled;
  const hubRepo = row.listing?.base ?? (row.converted_from || row.repository || (row.fingerprint?.kind === REVISION_KIND ? row.fingerprint.value.split('@')[0] : null));
  const canDownload = !row.local && !row.listing && row.downloadable && !isActiveDownload(downloadOf(row.model_id));
  const items = [
    chatable ? `<button type="button" class="ctx-item primary" role="menuitem" data-row-act="chat"><span>▶ Chat with model</span><span class="ctx-kbd">↵</span></button>` : '',
    canDownload ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="download"><span>↓ Download P2P${row.file_bytes ? ` (${esc(fmtSize(row.file_bytes))})` : ''}</span></button>` : '',
    canShare ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="toggle-share"><span>${isShared ? 'Make private' : 'Share with peers'}</span><span class="ctx-kbd">Space</span></button>` : '',
    canSeedToggle ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="toggle-seed"><span>${isSeedEnabled ? 'Pause torrent seeding' : 'Enable torrent seeding'}</span></button>` : '',
    canSeedToggle ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="torrent-limits"><span>Set torrent speed limits…</span></button>` : '',
    (chatable || canShare || canSeedToggle || canDownload) ? '<div class="ctx-sep"></div>' : '',
    `<button type="button" class="ctx-item" role="menuitem" data-row-act="copy-id" data-val="${esc(target)}"><span>Copy API model ID</span></button>`,
    !row.listing && row.verified ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="copy-fp" data-val="${esc(fullFingerprint(row.fingerprint))}"><span>Copy fingerprint</span></button>` : '',
    `<button type="button" class="ctx-item" role="menuitem" data-row-act="api"><span>Show API snippet</span></button>`,
    row.local && !row.listing ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="price"><span>Edit ratio cost…</span></button>` : '',
    !row.local ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="providers"><span>Inspect providers</span></button>` : '',
    hubRepo ? `<div class="ctx-sep"></div><a class="ctx-item" role="menuitem" href="${HUGGING_FACE}/${esc(hubRepo)}" target="_blank" rel="noopener noreferrer" style="text-decoration:none;color:inherit"><span>Open on Hugging Face ↗</span></a>` : '',
    row.local && !row.listing && row.deletable ? `<div class="ctx-sep"></div><button type="button" class="ctx-item danger" role="menuitem" data-row-act="delete"><span>Delete model files…${row.file_bytes ? ` (${esc(fmtSize(row.file_bytes))})` : ''}</span></button>` : '',
  ].filter(Boolean);
  menu.innerHTML = items.join('');
  menu.hidden = false;
  menu.style.left = `${Math.max(4, Math.min(x, innerWidth - menu.offsetWidth - 4))}px`;
  menu.style.top = `${Math.max(4, Math.min(y, innerHeight - menu.offsetHeight - 4))}px`;
  menu.querySelector('[role="menuitem"]')?.focus();
}

$('row-menu').addEventListener('keydown', e => {
  if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) return;
  const items = [...$('row-menu').querySelectorAll('[role="menuitem"]')];
  if (!items.length) return;
  e.preventDefault();
  const at = items.indexOf(document.activeElement);
  const next = {
    ArrowDown: items[(at + 1) % items.length],
    ArrowUp: items.at(at <= 0 ? -1 : at - 1),
    Home: items[0],
    End: items.at(-1),
  }[e.key];
  next?.focus();
});

$('row-menu').addEventListener('click', e => {
  const item = e.target.closest('[data-row-act]');
  if (!item) return hideRowMenu(false);
  const row = selectedRow();
  hideRowMenu(false);
  if (!row) return;
  const act = item.dataset.rowAct;
  if (act === 'chat' && canChatRow(row)) chatWith(chatTargetOf(row));
  else if (act === 'download' && !row.local && !row.listing) {
    modelsPaneControl.expand();
    modelDownloadAction('/api/models/download', row.model_id, null);
  } else if (act === 'copy-id' || act === 'copy-fp') writeClipboard(item.dataset.val).catch(() => {});
  else if (act === 'api') {
    modelTab = 'api';
    modelsPaneControl.expand();
    renderModelSelection();
  } else if (act === 'providers') {
    modelTab = 'providers';
    modelsPaneControl.expand();
    renderModelSelection();
  } else if (act === 'price') {
    modelTab = 'pricing';
    modelsPaneControl.expand();
    renderModelSelection();
    $('model-price-input')?.focus();
  } else if (act === 'toggle-share') {
    const tr = $('models-tbody').querySelector(`tr[data-key="${CSS.escape(rowKey(row))}"]`);
    toggleRowSharing(row, tr?.querySelector('[data-share], [data-share-group]') ?? null);
  } else if (act === 'toggle-seed' && row.local && !row.listing) {
    setModelSeeding(null, row, Boolean(row.seeding_disabled));
  } else if (act === 'torrent-limits' && row.local && !row.listing) {
    modelTab = 'general';
    modelsPaneControl.expand();
    renderModelSelection();
    $('torrent-dl-limit')?.focus();
  } else if (act === 'delete' && row.deletable) {
    deleteLocalModelAction({
      modelId: row.model_id,
      path: row.local_path ?? null,
      label: modelName(row).full || row.name,
      sizeBytes: row.file_bytes || 0,
    });
  }
});

async function deleteLocalModelAction({ modelId = null, path = null, label = 'this model', sizeBytes = 0, button = null } = {}) {
  const sizeNote = sizeBytes ? ` (${fmtSize(sizeBytes)})` : '';
  const runningPath = state?.managed_engine?.status === 'running' ? state.managed_engine.model_path : null;
  const stopping = runningPath && path && (runningPath === path || runningPath.startsWith(`${path}/`) || runningPath.startsWith(`${path}\\`));
  const msg = `${stopping ? 'This model is currently running in the built-in engine. Stopping it and deleting' : 'Permanently delete'} ${label}${sizeNote} from disk?\n\nYou can always download it again later from Get Models.`;
  if (!confirm(msg)) return;
  modelsError = '';
  modelsNotice = '';
  discoverError = '';
  if (button) button.disabled = true;
  try {
    const res = await api('POST', '/api/models/delete', {
      ...(modelId ? { model_id: modelId } : {}),
      ...(path ? { path } : {}),
    });
    if (res.state) applyState(res.state);
    if (modelId && selectedKey && selectedKey.includes(modelId)) selectedKey = '';
    modelsNotice = `Deleted ${res.deleted || label} from disk.`;
    renderModelsAlert();
    renderModels();
    if (currentView === 'discover') renderDiscover();
  } catch (err) {
    modelsError = err.message;
    discoverError = err.message;
    renderModelsAlert();
    if (currentView === 'discover') renderDiscoverAlert();
  } finally {
    if (button) button.disabled = false;
  }
}

document.addEventListener('click', e => {
  const btn = e.target.closest('[data-delete-model-id], [data-delete-model-path]');
  if (!btn) return;
  deleteLocalModelAction({
    modelId: btn.dataset.deleteModelId || null,
    path: btn.dataset.deleteModelPath || null,
    label: btn.dataset.deleteModelLabel || 'this model',
    sizeBytes: Number(btn.dataset.deleteModelSize || 0),
    button: btn,
  });
});

// Library filter bar above the model table (All, On this device, On the network, and Needs attention when > 0).
function renderModelFilters() {
  const attn = attentionTotal();
  const strip = $('model-filters')?.closest('.model-filters');
  if (strip) strip.hidden = attn === 0 && modelFilter !== 'attention';
  const filters = [
    { filter: 'all', label: 'All', count: modelRows().length },
    { filter: 'local', label: 'On this device', count: modelRows().filter(MODEL_FILTERS.local).length },
    { filter: 'network', label: 'On the network', count: modelRows().filter(MODEL_FILTERS.network).length },
  ];
  if (attn > 0 || modelFilter === 'attention') {
    filters.push({ filter: 'attention', label: '⚠ Needs attention', count: attn, alert: true });
  }
  part('model-filters').html = filters.map(item =>
    `<button type="button" data-filter="${item.filter}" aria-pressed="${item.filter === modelFilter}"${item.alert ? ' data-alert="true"' : ''}>${item.label} <span class="muted">${item.count}</span></button>`).join('');
}

$('model-filters').addEventListener('click', e => {
  const filter = e.target.closest('[data-filter]')?.dataset.filter;
  if (filter) switchView('models', filter);
});

// The exact identifier a wanted model can be had by, and how it is fetched: an Ollama tag
// a peer stated, or the Hugging Face repository and revision its fingerprint names.
function wantedSource(model) {
  if (model.ollama_tag) return `ollama pull ${model.ollama_tag}`;
  if (model.fetch) return `${model.fetch.repo}@${model.fetch.revision}`;
  return null;
}

let wantedView = { sort: 'last_asked', descending: true };

function renderWanted() {
  const q = modelsQuery.trim().toLowerCase();
  const filtered = q ? state.wanted.filter(m => (m.name ?? m.model_id).toLowerCase().includes(q) || (wantedSource(m) ?? '').toLowerCase().includes(q)) : state.wanted;
  const list = sortedBy(filtered, WANTED_COLUMNS.find(c => c.key === wantedView.sort), wantedView.descending);
  part('wanted-columns').html = `${headerCells(WANTED_COLUMNS, wantedView, 'data-wanted-sort')}<th title="Where it can be had, as peers state it. Nothing is downloaded for you.">How to get it</th><th class="fit">Action</th>`;
  part('wanted-tbody').html = list.map(model => {
    const source = wantedSource(model);
    const how = source
      ? `<span class="copyable"><code title="${esc(source)}">${esc(source)}</code><button type="button" class="btn btn-sm" data-copy="${esc(source)}">Copy</button></span>`
      : `<span class="muted" title="${model.fingerprint ? esc(fullFingerprint(model.fingerprint)) : 'Asked for by name or id only'}">${model.fingerprint ? `Fingerprint ${esc(shortFingerprint(model.fingerprint))}…` : 'Not known'}</span>`;
    const totalWanted = (model.peers ?? 0) + (model.asked_here ? 1 : 0);
    const wantedBy = `${totalWanted}${model.asked_here ? '<span class="tag">you</span>' : ''}`;
    const repoHint = model.fetch?.repo ?? (typeof model.name === 'string' && /^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(model.name) ? model.name : null);
    const findBtn = `<button type="button" class="btn btn-sm" data-find-dht="${esc(model.model_id)}" title="Query Mainline DHT and Nostr swarm for seeders">Find on DHT</button>`;
    const pullBtn = repoHint
      ? ` <button type="button" class="btn btn-sm" data-pull-hf-repo="${esc(repoHint)}" data-pull-hf-rev="${esc(model.fetch?.revision ?? 'main')}" title="Open in Get Models to pull from the µSwarm network or Hugging Face and seed P2P">Open in Get Models</button>`
      : '';
    const askedExact = model.last_asked ? new Date(model.last_asked).toLocaleString() : '';
    return `<tr data-wanted-id="${esc(model.model_id)}">
      <td class="name" title="${esc(model.model_id)}">${esc(model.name ?? `${model.model_id.slice(0, 12)}…`)}</td>
      <td class="fit num">${wantedBy}</td>
      <td class="fit num wide">${model.requests}</td>
      <td class="fit wide" title="${esc(askedExact)}">${esc(fmtRelativeTime(model.last_asked))}</td>
      <td class="fit num wide">${model.served_by}</td>
      <td>${how}</td>
      <td class="fit">${findBtn}${pullBtn}</td>
    </tr>`;
  }).join('');
  $('wanted-empty').hidden = list.length > 0;
  if (!list.length) {
    $('wanted-empty').innerHTML = q && state.wanted.length
      ? '<p>No wanted models match this filter.</p>'
      : '<p>Nothing is wanted that you do not serve. Models appear here when you or your peers ask for one nobody serves.</p>';
  }
}

$('wanted-head').addEventListener('click', e => {
  const key = e.target.closest('[data-wanted-sort]')?.dataset.wantedSort;
  if (!key) return;
  wantedView = nextSort(wantedView, key, WANTED_DESCENDING_FIRST);
  renderWanted();
});

let modelsNotice = '';

async function findOnDht(query, button = null) {
  const term = (query ?? '').trim();
  if (!term) {
    $('list-search').focus();
    modelsNotice = 'Type a repository name (e.g. Qwen/Qwen3-8B) or 64-character model ID in the search box, then click Find on DHT.';
    renderModelsAlert();
    return;
  }
  modelsError = '';
  modelsNotice = '';
  if (button) button.disabled = true;
  try {
    const res = await api('POST', '/api/models/find', { query: term });
    applyState(res.state);
    const parts = [
      res.dht_queried && 'queried Mainline DHT',
      res.dialed && `dialed ${plural(res.dialed, 'swarm seeder')}`,
    ].filter(Boolean);
    modelsNotice = parts.length
      ? `Swarm lookup for "${term}": ${parts.join(' and ')}. Matching seeders appear here as they connect.`
      : `No DHT bootstrap or matching swarm seeders found for "${term}" yet.`;
    renderModelsAlert();
  } catch (err) {
    modelsError = err.message;
    renderModelsAlert();
  } finally {
    if (button) button.disabled = false;
  }
}

// (DHT lookups in Discover run automatically in the background; Wanted rows keep targeted Find on DHT.)

// ============================================================
// Discover (Swarm P2P + Hugging Face catalog, native split pane — zero popups)
// ============================================================
let discoverItems = [];
let discoverTotal = 0;
let discoverHasMore = false;
let discoverOffset = 0;
let discoverLoadingMore = false;
let discoverQuery = '';
let discoverSource = 'all';
let discoverFormat = 'all';
let discoverSort = 'downloads';
let discoverLoaded = false;
let discoverLoading = false;
let discoverError = '';
let discoverNotice = '';
let discoverSelected = null; // repo string or swarm_model_id
let discoverRevision = 'main';
let discoverTab = 'files';
let discoverWantedMode = false;
const discoverFilesCache = new Map(); // "repo@rev" -> { loading, data, error }
const discoverDhtProbed = new Set(); // avoid redundant background DHT probes per session
let discoverReqSeq = 0;

function probeDhtQuietly(query) {
  if (!query || discoverDhtProbed.has(query.toLowerCase())) return;
  discoverDhtProbed.add(query.toLowerCase());
  api('POST', '/api/models/find', { query }).catch(() => {});
}

function fmtCompact(n) {
  if (n === null || n === undefined) return '—';
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1).replace(/\.0$/, '')}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1).replace(/\.0$/, '')}K`;
  return String(n);
}

function discoverKeyOf(item) {
  if (item.repo) return item.repo.toLowerCase();
  if (item.pirateface?.infohash) return `pf:${item.pirateface.infohash}`;
  return `id:${item.swarm_model_id}`;
}

function discoverDownloadFor(item, fileName = null) {
  const dls = state?.downloads ?? [];
  if (item.pirateface?.infohash) {
    const byHash = dls.find(d => d.model_id === `pf:${item.pirateface.infohash}`);
    if (byHash) return byHash;
  }
  if (fileName && item.repo) {
    const exact = dls.find(d => d.model_id === `hf:${item.repo.toLowerCase()}@${discoverRevision}/${fileName}`
      || d.model_id === `hf:${item.repo.toLowerCase()}@main/${fileName}`);
    if (exact) return exact;
  }
  if (item.swarm_model_id) {
    const byId = dls.find(d => d.model_id === item.swarm_model_id);
    if (byId) return byId;
  }
  if (item.repo) {
    const lower = item.repo.toLowerCase();
    const pfMatch = dls.find(d => d.source === 'pirateface' && d.repo?.toLowerCase() === lower);
    if (pfMatch) return pfMatch;
    const prefix = `hf:${lower}@`;
    const active = dls.find(d => d.model_id.startsWith(prefix) && isActiveDownload(d));
    if (active) return active;
    return dls.find(d => d.model_id.startsWith(prefix)) ?? null;
  }
  return null;
}

const DISCOVER_VIEW_KEY = 'sidecar_discover_view';
let discoverView = (() => {
  const saved = storage.read(DISCOVER_VIEW_KEY, null);
  const valid = DISCOVER_COLUMNS.some(c => c.key === saved?.sort);
  return { sort: valid ? saved.sort : null, descending: saved?.descending === true };
})();
let filesView = { sort: 'name', descending: false };

function sortedDiscoverItems() {
  const column = DISCOVER_COLUMNS.find(c => c.key === discoverView.sort);
  return column ? sortedBy(discoverItems, column, discoverView.descending) : discoverItems;
}

function selectedDiscoverItem() {
  return discoverItems.find(item => discoverKeyOf(item) === discoverSelected) ?? null;
}

async function loadDiscover() {
  const seq = ++discoverReqSeq;
  discoverLoading = true;
  discoverLoadingMore = false;
  discoverOffset = 0;
  discoverHasMore = false;
  discoverError = '';
  renderDiscover();
  try {
    const pageLimit = (discoverSource === 'bt_index' || discoverSource === 'pirateface') ? 100 : 50;
    const serverSort = (discoverView.sort === 'seeders' || discoverView.sort === 'leechers')
      ? discoverView.sort
      : discoverSort;
    const serverDir = (discoverView.sort === 'seeders' || discoverView.sort === 'leechers')
      ? (discoverView.descending ? 'desc' : 'asc')
      : 'desc';
    const qs = new URLSearchParams({
      q: discoverQuery,
      format: discoverFormat,
      source: discoverSource,
      sort: serverSort,
      dir: serverDir,
      limit: String(pageLimit),
      offset: '0',
    });
    const res = await api('GET', `/api/models/discover?${qs.toString()}`);
    if (seq !== discoverReqSeq) return;
    discoverItems = res.items ?? [];
    discoverTotal = res.total ?? discoverItems.length;
    discoverHasMore = Boolean(res.has_more);
    discoverOffset = typeof res.next_offset === 'number' ? res.next_offset : discoverItems.length;
    discoverLoaded = true;
    discoverError = res.hf_error ? `Showing live P2P swarm models only (${res.hf_error})` : '';
    if (discoverSelected && !selectedDiscoverItem()) discoverSelected = null;
    if (!discoverSelected && discoverItems.length) {
      const first = sortedDiscoverItems()[0];
      discoverSelected = discoverKeyOf(first);
      if (first.repo && !first.swarm_downloadable) inspectDiscoverRepo(first.repo, 'main');
    }
    const scroller = $('discover-scroll');
    if (scroller) scroller.scrollTop = 0;
  } catch (err) {
    if (seq !== discoverReqSeq) return;
    discoverError = err.message;
  } finally {
    if (seq === discoverReqSeq) {
      discoverLoading = false;
      renderDiscover();
    }
  }
}

async function loadMoreDiscover() {
  if (discoverLoading || discoverLoadingMore || !discoverHasMore || discoverWantedMode) return;
  const seq = discoverReqSeq;
  discoverLoadingMore = true;
  renderDiscoverMore();
  try {
    const pageLimit = 100;
    const serverSort = (discoverView.sort === 'seeders' || discoverView.sort === 'leechers')
      ? discoverView.sort
      : discoverSort;
    const serverDir = (discoverView.sort === 'seeders' || discoverView.sort === 'leechers')
      ? (discoverView.descending ? 'desc' : 'asc')
      : 'desc';
    const qs = new URLSearchParams({
      q: discoverQuery,
      format: discoverFormat,
      source: discoverSource,
      sort: serverSort,
      dir: serverDir,
      limit: String(pageLimit),
      offset: String(discoverOffset),
    });
    const res = await api('GET', `/api/models/discover?${qs.toString()}`);
    if (seq !== discoverReqSeq) return;
    const seen = new Set(discoverItems.map(discoverKeyOf));
    const incoming = (res.items ?? []).filter(item => !seen.has(discoverKeyOf(item)));
    discoverItems = [...discoverItems, ...incoming];
    discoverTotal = Math.max(res.total ?? 0, discoverItems.length);
    discoverOffset = typeof res.next_offset === 'number' ? res.next_offset : (discoverOffset + (res.items ?? []).length);
    discoverHasMore = Boolean(res.has_more) && (res.items ?? []).length > 0;
  } catch (err) {
    if (seq === discoverReqSeq) discoverError = err.message;
  } finally {
    if (seq === discoverReqSeq) {
      discoverLoadingMore = false;
      renderDiscover();
    }
  }
}

function renderDiscoverMore() {
  const el = $('discover-more');
  if (!el) return;
  if (discoverWantedMode || discoverLoading || !discoverItems.length || !discoverHasMore) {
    el.hidden = true;
    return;
  }
  const remaining = Math.max(0, discoverTotal - discoverItems.length);
  el.hidden = false;
  part('discover-more').html = `<span class="muted">Showing ${discoverItems.length.toLocaleString()} of ${discoverTotal.toLocaleString()} models${remaining ? ` (${remaining.toLocaleString()} more in local BitTorrent index)` : ''}</span>
    <span class="spacer"></span>
    <button type="button" class="btn btn-sm" id="discover-load-more"${discoverLoadingMore ? ' disabled' : ''}>${discoverLoadingMore ? 'Loading more…' : 'Load 100 more'}</button>`;
}

async function inspectDiscoverRepo(repo, revision = 'main', force = false) {
  if (!repo) return;
  const key = `${repo.toLowerCase()}@${revision}`;
  const cached = discoverFilesCache.get(key);
  if (!force && (cached?.loading || cached?.data)) return;
  discoverFilesCache.set(key, { loading: true, data: null, error: null });
  renderDiscoverDetail();
  try {
    const data = await api('GET', `/api/models/hf-files?repo=${encodeURIComponent(repo)}&revision=${encodeURIComponent(revision)}`);
    discoverFilesCache.set(key, { loading: false, data, error: null });
    if (data?.pirateface) {
      const row = discoverItems.find(item => item.repo?.toLowerCase() === repo.toLowerCase());
      if (row) {
        row.pirateface = { ...(row.pirateface ?? {}), ...data.pirateface };
        const btSeeders = typeof row.pirateface.seeders === 'number' ? row.pirateface.seeders : null;
        const btLeechers = typeof row.pirateface.leechers === 'number' ? row.pirateface.leechers : null;
        const swarmPeers = row.swarm_downloadable ? (row.swarm_peers || 0) : 0;
        row.seeders = (btSeeders !== null || swarmPeers > 0) ? (btSeeders ?? 0) + swarmPeers : null;
        row.leechers = btLeechers;
        renderDiscover();
        return;
      }
    }
  } catch (err) {
    discoverFilesCache.set(key, { loading: false, data: null, error: err.message });
  }
  renderDiscoverDetail();
}

async function openDiscover(repo = '', revision = 'main') {
  discoverNotice = '';
  discoverError = '';
  discoverRevision = revision || 'main';
  if (repo) {
    discoverQuery = repo.trim();
    discoverFormat = 'all';
    $('discover-search').value = discoverQuery;
    discoverSelected = discoverQuery.toLowerCase();
    discoverTab = 'files';
  }
  switchView('discover');
  discoverPaneControl.expand();
  await loadDiscover();
  if (repo) {
    const match = discoverItems.find(item => item.repo?.toLowerCase() === repo.trim().toLowerCase());
    if (match) {
      discoverSelected = discoverKeyOf(match);
      inspectDiscoverRepo(match.repo, discoverRevision);
      renderDiscover();
    }
  }
}

async function startDiscoverPull({ repo, revision = 'main', file = null, swarmModelId = null, button = null, autoStart = true, autoShare = false }) {
  discoverError = '';
  discoverNotice = '';
  if (button) button.disabled = true;
  try {
    if (swarmModelId && !file) {
      applyState(await api('POST', '/api/models/download', { model_id: swarmModelId }));
      discoverNotice = `Downloading ${repo ?? swarmModelId.slice(0, 12)} directly from the µSwarm P2P network over encrypted iroh QUIC.`;
    } else {
      const res = await api('POST', '/api/models/pull-hf', { repo, revision, ...(file ? { file } : {}), auto_start: autoStart, auto_share: autoShare });
      applyState(res.state);
      const isGguf = !file || file.toLowerCase().endsWith('.gguf');
      discoverNotice = res.source === 'p2p'
        ? `Downloading ${repo} directly from the µSwarm P2P network over encrypted iroh QUIC${autoStart && isGguf ? ' — will start automatically when done' : ''}.`
        : `Pulling ${file ? `${repo}/${file}` : repo} over verified HTTPS${autoStart && isGguf ? ' — will auto-start llama-server when done' : ''}.`;
    }
    discoverPaneControl.expand();
    renderDiscover();
  } catch (err) {
    if (err.message.includes('pick which') && repo) {
      discoverSelected = repo.toLowerCase();
      discoverTab = 'files';
      discoverPaneControl.expand();
      discoverNotice = err.message;
      inspectDiscoverRepo(repo, revision);
      renderDiscover();
    } else {
      discoverError = err.message;
      renderDiscoverAlert();
    }
  } finally {
    if (button) button.disabled = false;
  }
}

function renderDiscoverAlert() {
  const html = [
    discoverError ? `<span class="state" data-tone="err">${esc(discoverError)}</span>` : '',
    discoverNotice ? `<span class="state" data-tone="peer">${esc(discoverNotice)}</span>` : '',
  ].filter(Boolean).join('');
  const el = $('discover-alert');
  el.className = discoverError ? 'strip strip-alert' : 'strip strip-info';
  el.hidden = !html;
  part('discover-alert').html = html;
}

// Live-syncs newly connected P2P/DHT swarm seeders from SSE `state` into `discoverItems`.
function mergeLiveSwarmIntoDiscover() {
  if (!state) return;
  const swarmByRepo = new Map();
  const swarmById = new Map();
  for (const m of [...(state.network_models ?? []), ...(state.swarm_models ?? [])]) {
    if (!m.downloadable && !m.seeders) continue;
    const peers = Math.max(1, (m.offers ?? []).filter(o => o.downloadable).length || (m.seeders ?? 0) || 1);
    const info = { model_id: m.model_id, peers, file_bytes: m.file_bytes ?? null };
    swarmById.set(m.model_id, info);
    for (const r of [m.repository, m.converted_from, m.name]) {
      if (typeof r === 'string' && r.includes('/')) swarmByRepo.set(r.toLowerCase(), info);
    }
  }
  const localIds = new Set([...allModels().filter(m => m.local).map(m => m.model_id)]);
  const dhtCounts = state.pirateface_counts?.counts ?? {};
  const dhtPending = new Set(state.pirateface_counts?.pending ?? []);
  for (const item of discoverItems) {
    const sw = (item.repo && swarmByRepo.get(item.repo.toLowerCase())) || (item.swarm_model_id && swarmById.get(item.swarm_model_id));
    if (sw) {
      item.swarm_downloadable = true;
      item.swarm_peers = sw.peers;
      item.swarm_model_id = sw.model_id;
      if (sw.file_bytes) item.file_bytes = sw.file_bytes;
    }
    if (item.swarm_model_id && localIds.has(item.swarm_model_id)) item.local = true;
    const hash = item.pirateface?.infohash;
    if (hash) {
      const live = dhtCounts[hash];
      if (Array.isArray(live)) {
        item.pirateface.seeders = live[0];
        item.pirateface.leechers = live[1];
      }
      item.dht_pending = dhtPending.has(hash);
    } else {
      item.dht_pending = false;
    }
    const btSeeders = typeof item.pirateface?.seeders === 'number' ? item.pirateface.seeders : null;
    const btLeechers = typeof item.pirateface?.leechers === 'number' ? item.pirateface.leechers : null;
    const swarmPeers = item.swarm_downloadable ? (item.swarm_peers || 0) : 0;
    item.seeders = (btSeeders !== null || swarmPeers > 0) ? (btSeeders ?? 0) + swarmPeers : null;
    item.leechers = btLeechers;
  }
}

function renderDiscover() {
  mergeLiveSwarmIntoDiscover();
  $('discover-source').value = discoverSource;
  $('discover-format').value = discoverFormat;
  $('discover-sort').value = discoverSort;
  $('discover-sort').parentElement.hidden = discoverWantedMode || discoverSource === 'swarm';
  const wantedN = state?.wanted?.length ?? 0;
  $('discover-wanted-count').textContent = String(wantedN);
  $('discover-wanted-toggle').hidden = wantedN === 0 && !discoverWantedMode;
  $('discover-wanted-toggle').setAttribute('aria-pressed', String(discoverWantedMode));
  $('discover-table').hidden = discoverWantedMode;
  $('wanted-table').hidden = !discoverWantedMode;
  if (discoverWantedMode) {
    $('discover-empty').hidden = true;
    $('discover-more').hidden = true;
    $('discover-count').textContent = plural(wantedN, 'requested model');
    renderDiscoverAlert();
    renderWanted();
    renderDiscoverDetail();
    return;
  }
  $('wanted-empty').hidden = true;
  const pfBtn = $('discover-pf-sync');
  if (pfBtn && state?.pirateface) {
    const pf = state.pirateface;
    pfBtn.disabled = pf.status === 'syncing';
    const pfText = pf.status === 'syncing'
      ? 'Syncing magnets…'
      : pf.count > 0
        ? `${fmtCompact(pf.count)} magnets`
        : 'Sync magnets';
    pfBtn.innerHTML = `${MAGNET_ICO} <span>${esc(pfText)}</span>`;
    pfBtn.title = pf.count > 0
      ? `BitTorrent magnet index (${pf.count.toLocaleString()} magnets · ${(pf.dht_indexed_count || 0).toLocaleString()} P2P DHT swarms indexed · build ${pf.build || 'cached'}). Click to refresh.`
      : (pf.error ? `Last sync error: ${pf.error}. Click to retry.` : 'Sync BitTorrent magnet index over Mainline DHT');
  }
  const rows = sortedDiscoverItems();
  const swarmCount = rows.filter(item => item.swarm_downloadable).length;
  const seededCount = rows.filter(item => (item.seeders ?? 0) > 0 || item.swarm_downloadable).length;
  const pfCount = rows.filter(item => item.pirateface).length;
  const countEl = $('discover-count');
  const countLabel = discoverTotal > rows.length
    ? `Showing ${rows.length.toLocaleString()} of ${fmtCompact(discoverTotal)}`
    : plural(rows.length, 'result');
  const suffix = seededCount ? ` · ${seededCount} with seeders` : '';
  countEl.textContent = discoverLoading ? 'Searching…' : `${countLabel}${suffix}`;
  countEl.title = discoverLoading
    ? ''
    : `Showing ${rows.length.toLocaleString()} of ${discoverTotal.toLocaleString()} models (${pfCount} BitTorrent${swarmCount ? `, ${swarmCount} from µSwarm peers` : ''})`;
  renderDiscoverAlert();
  part('discover-columns').html = `${headerCells(DISCOVER_COLUMNS, discoverView, 'data-discover-sort')}<th class="fit col-action">Action</th>`;

  part('discover-tbody').html = rows.map(item => {
    const key = discoverKeyOf(item);
    const selected = key === discoverSelected;
    const dl = discoverDownloadFor(item);
    const sourceBadge = item.swarm_downloadable
      ? `<span class="state" data-tone="ok" title="Seeded by connected peers">${plural(item.swarm_peers || 1, 'peer')}</span>${item.pirateface ? ` <span class="badge badge-ok" title="Also available via BitTorrent magnet">${MAGNET_ICO}</span>` : ''}`
      : item.pirateface
        ? `<span class="state" data-tone="ok" title="BitTorrent magnet (${esc(item.pirateface.infohash?.slice(0, 12) || '')})">${MAGNET_ICO} BitTorrent</span>`
        : item.gated
          ? '<span class="muted" title="Requires approval on Hugging Face">Gated</span>'
          : '<span class="muted" title="Downloads from Hugging Face and seeds to peers once saved">Hugging Face</span>';
    const formatBadge = `<span class="chip">${esc(FORMAT_LABELS[item.format] ?? item.format ?? 'Other')}</span>`;
    let action;
    if (isActiveDownload(dl)) {
      const pct = dl.total_bytes ? Math.min(100, Math.round(100 * dl.downloaded_bytes / dl.total_bytes)) : 0;
      const lbl = dl.status === 'verifying' ? 'Verifying…' : dl.phase === 'metadata' ? 'Finding peers…' : `${pct}%`;
      action = `<span class="mono">${esc(lbl)}</span> <button type="button" class="btn btn-sm" data-download-cancel="${esc(dl.model_id)}">Cancel</button>`;
    } else if (item.local || dl?.status === 'completed') {
      action = '<span class="state" data-tone="ok">Saved</span>';
    } else if (item.pirateface?.raw_magnet) {
      action = `<button type="button" class="btn btn-sm btn-primary" data-discover-pf-magnet="${esc(item.pirateface.magnet)}">${MAGNET_ICO} Download</button>`;
    } else if (item.swarm_downloadable) {
      action = `<button type="button" class="btn btn-sm btn-primary" data-discover-p2p="${esc(item.swarm_model_id)}" data-discover-repo="${esc(item.repo ?? '')}">↓ Download</button>`;
    } else if (item.gated) {
      action = '<span class="muted">Gated</span>';
    } else if ((discoverSource === 'bt_index' || discoverSource === 'pirateface') && item.repo && item.pirateface) {
      action = `<button type="button" class="btn btn-sm btn-primary" data-discover-pf-repo="${esc(item.repo)}">${MAGNET_ICO} Download</button>`;
    } else if (item.format === 'gguf') {
      action = `<button type="button" class="btn btn-sm" data-discover-inspect="${esc(item.repo)}">Files…</button>`;
    } else if (item.repo) {
      action = `<button type="button" class="btn btn-sm btn-primary" data-discover-pull="${esc(item.repo)}">↓ Download</button>`;
    } else {
      action = '—';
    }
    const btSeeders = typeof item.pirateface?.seeders === 'number' ? item.pirateface.seeders : null;
    const swarmPeers = item.swarm_downloadable ? (item.swarm_peers || 0) : 0;
    const totalSeeds = typeof item.seeders === 'number'
      ? item.seeders
      : (btSeeders !== null || swarmPeers > 0 ? (btSeeders ?? 0) + swarmPeers : null);
    const totalLeechers = typeof item.leechers === 'number'
      ? item.leechers
      : (typeof item.pirateface?.leechers === 'number' ? item.pirateface.leechers : null);
    const seedTitleParts = [];
    if (btSeeders !== null) seedTitleParts.push(`${btSeeders.toLocaleString()} BitTorrent DHT ${btSeeders === 1 ? 'seeder' : 'seeders'} (BEP-33)`);
    if (swarmPeers > 0) seedTitleParts.push(`${swarmPeers.toLocaleString()} µSwarm ${swarmPeers === 1 ? 'peer' : 'peers'}`);
    if (item.pirateface && btSeeders === 0) seedTitleParts.push('Hugging Face HTTP web-seed ready');
    const seedsTitle = seedTitleParts.length
      ? seedTitleParts.join(' + ')
      : item.dht_pending
        ? 'Querying BitTorrent Mainline DHT (BEP-33) for live seeders…'
        : item.pirateface
          ? 'BitTorrent magnet (no DHT seeders replied yet)'
          : 'Not yet seeded on BitTorrent or connected peers';
    const seedsCell = totalSeeds === null
      ? (item.dht_pending ? '<span class="muted">…</span>' : '<span class="muted">—</span>')
      : totalSeeds > 0
        ? `<span class="verified">${fmtCompact(totalSeeds)}</span>`
        : '<span class="muted">0</span>';
    const leechersTitle = totalLeechers === null
      ? (item.dht_pending ? 'Querying BitTorrent Mainline DHT (BEP-33) for live leechers…' : 'No live BitTorrent DHT leecher count')
      : `${totalLeechers.toLocaleString()} BitTorrent DHT ${totalLeechers === 1 ? 'leecher' : 'leechers'} (BEP-33)`;
    const leechersCell = totalLeechers === null
      ? (item.dht_pending ? '<span class="muted">…</span>' : '<span class="muted">—</span>')
      : totalLeechers > 0
        ? `<span class="mono">${fmtCompact(totalLeechers)}</span>`
        : '<span class="muted">0</span>';
    return `<tr data-dkey="${esc(key)}" aria-selected="${selected}">
      <td class="name" title="${esc(item.repo ?? item.name)}">${esc(item.repo ?? item.name)}</td>
      <td class="fit">${sourceBadge}</td>
      <td class="fit">${formatBadge}</td>
      <td class="fit num" title="${esc(seedsTitle)}">${seedsCell}</td>
      <td class="fit num" title="${esc(leechersTitle)}">${leechersCell}</td>
      <td class="fit wide">${esc(item.license ?? '—')}</td>
      <td class="fit num wide">${fmtCompact(item.downloads)}</td>
      <td class="fit num wide">${fmtCompact(item.likes)}</td>
      <td class="fit col-action">${action}</td>
    </tr>`;
  }).join('');

  $('discover-empty').hidden = rows.length > 0;
  if (!rows.length) {
    $('discover-empty').innerHTML = discoverLoading
      ? '<p>Loading available models…</p>'
      : '<p>No models found. Try another search term, change filters, or paste any Hugging Face <code>org/repo</code> id.</p>';
  }
  renderDiscoverMore();
  renderDiscoverDetail();
}

function renderDiscoverDetail() {
  const activeCount = (state?.downloads ?? []).filter(isActiveDownload).length + (state?.transfers ?? []).length;
  $('discover-transfers-tab').textContent = activeCount ? `Downloads (${activeCount})` : 'Downloads';
  for (const tab of $('discover-tabs').querySelectorAll('[data-dtab]')) {
    const active = tab.dataset.dtab === discoverTab;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
  }
  if (discoverTab === 'transfers') {
    part('discover-detail').html = transfersPanel(null);
    return;
  }
  const item = selectedDiscoverItem();
  if (!item) {
    part('discover-detail').html = '<p class="empty">Select a model above to inspect its files and download.</p>';
    return;
  }
  const dl = discoverDownloadFor(item);
  const seedBadge = typeof item.seeders === 'number' || typeof item.leechers === 'number'
    ? `<span class="state" data-tone="${(item.seeders ?? 0) > 0 ? 'ok' : ''}">${plural(item.seeders ?? 0, 'seed')}${typeof item.leechers === 'number' ? ` · ${plural(item.leechers, 'leecher')}` : ''}</span>`
    : '';
  const swarmNote = item.swarm_downloadable
    ? (seedBadge || `<span class="state" data-tone="ok">Available from ${plural(item.swarm_peers || 1, 'peer')}</span>`)
    : (seedBadge || '<span class="muted">Downloads verified files and seeds to peers once saved.</span>');
  const hfLink = item.repo
    ? `<a class="btn btn-sm" href="https://huggingface.co/${encodeURI(item.repo)}" target="_blank" rel="noopener noreferrer">Hugging Face ↗</a>`
    : '';
  const poolBtn = item.repo && item.format !== 'gguf'
    ? `<button type="button" class="btn btn-sm" data-discover-pool="${esc(item.repo)}" title="Run this model across multiple GPUs with shard-only downloads">⚡ Pool GPUs</button>`
    : '';
  const label = item.repo ?? item.name;
  const header = `<div class="strip">
      <strong>${esc(label)}</strong>
      <button type="button" class="btn btn-sm" data-copy="${esc(label)}">Copy</button>
      ${swarmNote}
      <span class="spacer"></span>
      ${poolBtn}
      ${hfLink}
    </div>`;

  let dlStrip = '';
  if (isActiveDownload(dl)) {
    const pct = dl.total_bytes ? Math.min(100, Math.round(100 * dl.downloaded_bytes / dl.total_bytes)) : 0;
    const via = dl.source === 'huggingface' ? 'Hugging Face' : plural(dl.peers, 'peer');
    const detail = dl.status === 'verifying'
      ? 'Verifying files…'
      : `${pct}% · ${fmtSize(dl.downloaded_bytes) || '0 B'} / ${fmtSize(dl.total_bytes) || '…'}${dl.bytes_per_second ? ` · ${fmtSize(dl.bytes_per_second)}/s` : ''} · ${via}`;
    dlStrip = `<div class="strip"><span class="bar download-bar"><i style="width:${dl.status === 'verifying' ? 100 : pct}%"></i></span><span class="mono">${esc(detail)}</span><button type="button" class="btn btn-sm" data-download-cancel="${esc(dl.model_id)}">Cancel</button></div>`;
  } else if (dl?.status === 'completed') {
    const mlxCmd = (dl.kind === 'dir' || (dl.kind === 'parts' && dl.format === 'safetensors')) ? `mlx_lm.server --model ${JSON.stringify(dl.path)}` : null;
    const serveBtn = mlxCmd ? `<button type="button" class="btn btn-sm" data-copy="${esc(mlxCmd)}">Copy MLX cmd</button>` : '';
    dlStrip = `<div class="strip"><span class="state" data-tone="ok">Saved &amp; seeding</span><code>${esc(dl.path)}</code><button type="button" class="btn btn-sm" data-copy="${esc(dl.path)}">Copy path</button>${serveBtn}<button type="button" class="btn btn-sm" data-download-dismiss="${esc(dl.model_id)}">Dismiss</button></div>`;
  }

  const cacheKey = item.repo ? `${item.repo.toLowerCase()}@${discoverRevision}` : null;
  const entry = cacheKey ? discoverFilesCache.get(cacheKey) : null;

  if (item.swarm_downloadable && !entry) {
    const sizeText = item.file_bytes ? fmtSize(item.file_bytes) : 'verified';
    const p2pStrip = !isActiveDownload(dl) && dl?.status !== 'completed'
      ? `<div class="strip">
          <button type="button" class="btn btn-sm btn-primary" data-discover-p2p="${esc(item.swarm_model_id)}" data-discover-repo="${esc(item.repo ?? '')}">↓ Download (${esc(sizeText)}) from ${plural(item.swarm_peers || 1, 'peer')}</button>
          ${item.repo ? `<button type="button" class="btn btn-sm" data-discover-inspect-hf="${esc(item.repo)}">Inspect Hugging Face files</button>` : ''}
        </div>`
      : '';
    const swarmFacts = facts([
      ['Model', esc(label)],
      ['Availability', plural(item.swarm_peers || 1, 'peer')],
      ['Format', esc(FORMAT_LABELS[item.format] ?? item.format ?? '—')],
      ['Size', esc(item.file_bytes ? fmtSize(item.file_bytes) : '—')],
      ['License', esc(item.license ?? 'Not stated')],
      ['Fingerprint', `<span class="mono">${esc(item.swarm_model_id.slice(0, 16))}…</span> <button type="button" class="btn btn-sm" data-copy="${esc(item.swarm_model_id)}">Copy ID</button>`],
    ]);
    part('discover-detail').html = header + dlStrip + p2pStrip + swarmFacts;
    return;
  }

  if (!item.repo) {
    if (item.pirateface?.raw_magnet) {
      const magStrip = !isActiveDownload(dl)
        ? `<div class="strip">
            <button type="button" class="btn btn-sm btn-primary" data-discover-pf-magnet="${esc(item.pirateface.magnet)}">${MAGNET_ICO} Download via BitTorrent</button>
            <button type="button" class="btn btn-sm" data-copy="${esc(item.pirateface.magnet)}">Copy magnet</button>
            <span class="muted">Static model files only (.gguf, .safetensors, .rad, configs) · scripts excluded.</span>
          </div>`
        : '';
      part('discover-detail').html = header + dlStrip + magStrip + facts([
        ['Infohash', `<span class="mono">${esc(item.pirateface.infohash)}</span>`],
        ['Transport', 'BitTorrent DHT + trackers + verified web-seeds'],
      ]);
      return;
    }
    part('discover-detail').html = header + dlStrip;
    return;
  }
  if (!entry || entry.loading) {
    const quickPf = item.pirateface && !isActiveDownload(dl)
      ? `<div class="strip"><button type="button" class="btn btn-sm btn-primary" data-discover-pf-repo="${esc(item.repo)}">${MAGNET_ICO} Download via BitTorrent</button><button type="button" class="btn btn-sm" data-copy="${esc(item.pirateface.magnet)}">Copy magnet</button></div>`
      : '';
    part('discover-detail').html = `${header}${dlStrip}${quickPf}<p class="empty">Loading verified files for ${esc(item.repo)}…</p>`;
    return;
  }
  if (entry.error) {
    const fallbackPf = item.pirateface && !isActiveDownload(dl)
      ? `<div class="strip"><button type="button" class="btn btn-sm btn-primary" data-discover-pf-repo="${esc(item.repo)}">${MAGNET_ICO} Download via BitTorrent</button><span class="muted">Works even when Hugging Face is down (${esc(entry.error)}).</span></div>`
      : item.swarm_downloadable && !isActiveDownload(dl)
        ? `<div class="strip"><button type="button" class="btn btn-sm btn-primary" data-discover-p2p="${esc(item.swarm_model_id)}">↓ Download P2P (${esc(fmtSize(item.file_bytes) || 'verified')})</button><span class="muted">Hugging Face lookup unavailable (${esc(entry.error)}).</span></div>`
        : `<p class="empty"><span class="state" data-tone="err">${esc(entry.error)}</span> <button type="button" class="btn btn-sm" data-discover-retry="${esc(item.repo)}">Retry</button></p>`;
    part('discover-detail').html = header + dlStrip + fallbackPf;
    return;
  }
  const { data } = entry;
  const pfLive = data.pirateface || item.pirateface || null;
  const pfSeedLabel = pfLive && typeof pfLive.seeders === 'number' ? ` (${plural(pfLive.seeders, 'seeder')})` : '';
  const pfActionBtn = pfLive && !isActiveDownload(dl)
    ? `<button type="button" class="btn btn-sm" data-discover-pf-repo="${esc(item.repo)}" title="Download over BitTorrent from P2P seeders + verified web-seed">${MAGNET_ICO} BitTorrent${esc(pfSeedLabel)}</button>`
      + (pfLive.magnet ? ` <button type="button" class="btn btn-sm" data-copy="${esc(pfLive.magnet)}">Copy magnet</button>` : '')
    : '';
  const totalBytes = data.files.reduce((sum, f) => sum + (f.size || 0), 0);
  const ggufs = data.files.filter(f => f.name.toLowerCase().endsWith('.gguf'));
  const rads = data.files.filter(f => f.name.toLowerCase().endsWith('.rad'));
  const multiPick = (data.kind === 'gguf' && ggufs.length > 1) || (data.kind === 'rad' && rads.length > 1);
  const rawRows = multiPick ? (data.kind === 'gguf' ? ggufs : rads) : data.files;
  const rows = sortedBy(rawRows, FILES_COLUMNS.find(c => c.key === filesView.sort), filesView.descending);

  const bundleAction = !multiPick && !item.gated
    ? `<div class="strip">
        <button type="button" class="btn btn-sm btn-primary" data-discover-pull="${esc(item.repo)}" data-discover-rev="${esc(data.commit ?? discoverRevision)}">↓ Download (${esc(fmtSize(totalBytes) || '—')})</button>
        ${pfActionBtn}
        <span class="muted">${plural(data.files.length, 'safe static file')} · verified by SHA-256.</span>
      </div>`
    : multiPick
      ? `<div class="strip"><span class="muted">Pick a quantization file below to download (${plural(rows.length, 'file')} available; verified by official LFS SHA-256).</span><span class="spacer"></span>${pfActionBtn}</div>`
      : '';

  const filesTable = rows.length ? `<table><thead><tr>${headerCells(FILES_COLUMNS, filesView, 'data-files-sort')}<th class="fit wide">SHA-256</th>${multiPick ? '<th class="fit">Action</th>' : ''}</tr></thead><tbody>${rows.map(f => {
    const fileDl = multiPick ? discoverDownloadFor(item, f.name) : null;
    let fileAct = '';
    if (multiPick) {
      const existingLocal = (state?.managed_engine?.available_models ?? []).find(m => m.name === f.name);
      if (isActiveDownload(fileDl)) {
        const pct = fileDl.total_bytes ? Math.min(100, Math.round(100 * fileDl.downloaded_bytes / fileDl.total_bytes)) : 0;
        fileAct = `<td class="fit"><span class="mono">${pct}%</span> <button type="button" class="btn btn-sm" data-download-cancel="${esc(fileDl.model_id)}">Cancel</button></td>`;
      } else if (fileDl?.status === 'completed' || existingLocal) {
        const localPath = fileDl?.path || existingLocal?.path;
        const isGguf = f.name.toLowerCase().endsWith('.gguf');
        const runningThis = isGguf && state?.managed_engine?.status === 'running' && state?.managed_engine?.model_path === localPath;
        const delFileBtn = localPath ? ` <button type="button" class="btn btn-sm btn-danger" data-delete-model-path="${esc(localPath)}" data-delete-model-label="${esc(f.name)}" data-delete-model-size="${f.size || 0}" title="Delete model file from disk">Delete</button>` : '';
        fileAct = isGguf
          ? `<td class="fit">${runningThis ? '<span class="state" data-tone="ok">Running</span>' : `<button type="button" class="btn btn-sm btn-primary" data-discover-run="${esc(localPath)}">▶ Run</button>`}${delFileBtn}</td>`
          : `<td class="fit"><span class="state" data-tone="ok">Saved</span>${delFileBtn}</td>`;
      } else {
        const btnLabel = f.name.toLowerCase().endsWith('.gguf') ? '↓ Download &amp; Run' : '↓ Download';
        fileAct = `<td class="fit"><button type="button" class="btn btn-sm btn-primary" data-discover-pull-file="${esc(f.name)}" data-discover-repo="${esc(item.repo)}" data-discover-rev="${esc(data.commit ?? discoverRevision)}">${btnLabel}</button></td>`;
      }
    }
    const shaCell = f.sha256
      ? `<span class="copyable"><span class="mono muted" title="${esc(f.sha256)}">${esc(`${f.sha256.slice(0, 12)}…`)}</span><button type="button" class="chat-action" data-copy="${esc(f.sha256)}">Copy</button></span>`
      : '<span class="muted">—</span>';
    return `<tr>
      <td title="${esc(f.name)}"><code>${esc(f.name)}</code></td>
      <td class="fit num">${esc(fmtSize(f.size) || '—')}</td>
      <td class="fit wide">${shaCell}</td>
      ${fileAct}
    </tr>`;
  }).join('')}</tbody></table>` : '<p class="empty">No supported static GGUF, RAD, or safetensors files found at the top level of this repository.</p>';

  part('discover-detail').html = header + dlStrip + bundleAction + filesTable;
}

$('discover-head').addEventListener('click', e => {
  const key = e.target.closest('[data-discover-sort]')?.dataset.discoverSort;
  if (!key) return;
  discoverView = nextSort(discoverView, key, DISCOVER_DESCENDING_FIRST);
  storage.write(DISCOVER_VIEW_KEY, discoverView);
  const scroller = $('discover-scroll');
  if (scroller) scroller.scrollTop = 0;
  // Sorting by Seeds or Leechers queries the full 139K index globally on the server.
  if (key === 'seeders' || key === 'leechers') {
    discoverSort = key;
    loadDiscover();
    return;
  }
  renderDiscover();
});
$('discover-source').addEventListener('change', e => {
  discoverWantedMode = false;
  discoverSource = e.target.value;
  discoverSelected = null;
  loadDiscover();
});
$('discover-format').addEventListener('change', e => {
  discoverWantedMode = false;
  discoverFormat = e.target.value;
  discoverSelected = null;
  loadDiscover();
});
$('discover-wanted-toggle').addEventListener('click', () => {
  discoverWantedMode = !discoverWantedMode;
  renderDiscover();
});
$('discover-sort').addEventListener('change', e => {
  discoverSort = e.target.value;
  discoverView = (discoverSort === 'seeders' || discoverSort === 'leechers')
    ? { sort: discoverSort, descending: true }
    : { sort: null, descending: false };
  storage.write(DISCOVER_VIEW_KEY, discoverView);
  loadDiscover();
});
$('discover-go').addEventListener('click', () => {
  discoverQuery = $('discover-search').value.trim();
  discoverRevision = 'main';
  discoverSelected = null;
  loadDiscover();
});
$('discover-search').addEventListener('keydown', e => {
  if (e.key !== 'Enter') return;
  discoverQuery = $('discover-search').value.trim();
  discoverRevision = 'main';
  discoverSelected = null;
  loadDiscover();
});
async function startPirateFaceDownload({ repo = null, magnet = null, filename = null, button = null } = {}) {
  if (button) button.disabled = true;
  discoverError = null;
  try {
    const res = await api('POST', '/api/bt-index/download', { repo, magnet, filename });
    if (res.state) applyState(res.state);
    discoverTab = 'transfers';
    discoverPaneControl.expand();
    discoverNotice = `BitTorrent download started for ${repo || 'magnet link'}.`;
    renderDiscover();
  } catch (err) {
    discoverError = err.message;
    renderDiscoverAlert();
  } finally {
    if (button) button.disabled = false;
  }
}

$('discover-more').addEventListener('click', e => {
  if (e.target.closest('#discover-load-more')) loadMoreDiscover();
});
$('discover-scroll').addEventListener('scroll', e => {
  if (discoverWantedMode || discoverLoading || discoverLoadingMore || !discoverHasMore) return;
  const el = e.currentTarget;
  if (el.scrollTop + el.clientHeight >= el.scrollHeight - 240) loadMoreDiscover();
}, { passive: true });

$('discover-paste-magnet')?.addEventListener('click', () => openPasteMagnetDialog());
$('discover-pf-sync').addEventListener('click', async () => {
  const btn = $('discover-pf-sync');
  btn.disabled = true;
  btn.innerHTML = `${MAGNET_ICO} <span>Syncing magnets…</span>`;
  discoverError = null;
  try {
    const res = await api('POST', '/api/bt-index/sync', { force: true });
    if (res.state) applyState(res.state);
    const n = res.pirateface?.count ?? 0;
    discoverNotice = n > 0
      ? `Synced ${n.toLocaleString()} BitTorrent magnets (build ${res.pirateface.build || 'latest'}).`
      : (res.pirateface?.error ? `BitTorrent index sync failed: ${res.pirateface.error}` : 'BitTorrent magnet index checked.');
    renderDiscoverAlert();
    loadDiscover();
  } catch (err) {
    discoverError = err.message;
    renderDiscoverAlert();
  } finally {
    btn.disabled = false;
  }
});
$('discover-tbody').addEventListener('click', e => {
  const cancel = e.target.closest('[data-download-cancel]');
  if (cancel) return modelDownloadAction('/api/models/download/cancel', cancel.dataset.downloadCancel, cancel);
  const pfMag = e.target.closest('[data-discover-pf-magnet]');
  if (pfMag) return startPirateFaceDownload({ magnet: pfMag.dataset.discoverPfMagnet, button: pfMag });
  const pfRepo = e.target.closest('[data-discover-pf-repo]');
  if (pfRepo) return startPirateFaceDownload({ repo: pfRepo.dataset.discoverPfRepo, button: pfRepo });
  const p2p = e.target.closest('[data-discover-p2p]');
  if (p2p) return startDiscoverPull({ swarmModelId: p2p.dataset.discoverP2p, repo: p2p.dataset.discoverRepo || null, button: p2p });
  const pull = e.target.closest('[data-discover-pull]');
  if (pull) return startDiscoverPull({ repo: pull.dataset.discoverPull, button: pull });
  const inspectBtn = e.target.closest('[data-discover-inspect]');
  if (inspectBtn) {
    discoverSelected = inspectBtn.dataset.discoverInspect.toLowerCase();
    discoverRevision = 'main';
    discoverTab = 'files';
    discoverPaneControl.expand();
    inspectDiscoverRepo(inspectBtn.dataset.discoverInspect, 'main');
    probeDhtQuietly(inspectBtn.dataset.discoverInspect);
    renderDiscover();
    return;
  }
  const tr = e.target.closest('tr[data-dkey]');
  if (!tr) return;
  discoverSelected = tr.dataset.dkey;
  discoverRevision = 'main';
  discoverTab = 'files';
  discoverPaneControl.expand();
  const item = selectedDiscoverItem();
  if (item?.repo && !item.swarm_downloadable) {
    inspectDiscoverRepo(item.repo, 'main');
    probeDhtQuietly(item.repo);
  }
  renderDiscover();
});
$('discover-tbody').addEventListener('keydown', e => {
  const rows = sortedDiscoverItems();
  if (!rows.length) return;
  if (!['ArrowDown', 'ArrowUp', 'Home', 'End', 'Enter'].includes(e.key)) return;
  e.preventDefault();
  const idx = rows.findIndex(item => discoverKeyOf(item) === discoverSelected);
  if (e.key === 'Enter') {
    const item = rows[idx >= 0 ? idx : 0];
    if (!item) return;
    if (item.swarm_downloadable) startDiscoverPull({ swarmModelId: item.swarm_model_id, repo: item.repo });
    else if (item.repo && !item.gated) {
      discoverTab = 'files';
      discoverPaneControl.expand();
      inspectDiscoverRepo(item.repo, 'main');
      renderDiscover();
    }
    return;
  }
  const nextIdx = e.key === 'Home' ? 0
    : e.key === 'End' ? rows.length - 1
      : e.key === 'ArrowDown' ? Math.min(rows.length - 1, idx < 0 ? 0 : idx + 1)
        : Math.max(0, idx < 0 ? 0 : idx - 1);
  const nextItem = rows[nextIdx];
  discoverSelected = discoverKeyOf(nextItem);
  discoverRevision = 'main';
  if (nextItem.repo && !nextItem.swarm_downloadable) inspectDiscoverRepo(nextItem.repo, 'main');
  renderDiscover();
  $('discover-tbody').querySelector(`tr[data-dkey="${CSS.escape(discoverSelected)}"]`)?.scrollIntoView({ block: 'nearest' });
});
$('discover-tabs').addEventListener('click', e => {
  const tab = e.target.closest('[data-dtab]');
  if (!tab) return;
  discoverTab = tab.dataset.dtab;
  discoverPaneControl.expand();
  renderDiscoverDetail();
});
wireTablistKeys($('discover-tabs'), tab => {
  discoverTab = tab.dataset.dtab;
  discoverPaneControl.expand();
  renderDiscoverDetail();
});
$('discover-detail').addEventListener('click', async e => {
  const pfMag = e.target.closest('[data-discover-pf-magnet]');
  if (pfMag) return startPirateFaceDownload({ magnet: pfMag.dataset.discoverPfMagnet, button: pfMag });
  const pfRepo = e.target.closest('[data-discover-pf-repo]');
  if (pfRepo) return startPirateFaceDownload({ repo: pfRepo.dataset.discoverPfRepo, button: pfRepo });
  const poolRepo = e.target.closest('[data-discover-pool]')?.dataset.discoverPool;
  if (poolRepo) {
    addPoolModel(poolRepo, state?.settings?.pipeline_swarm || 'auto');
    await saveCluster({ pipeline_model_dir: poolRepo });
    switchView('pool');
    return;
  }
  const filesSort = e.target.closest('[data-files-sort]');
  if (filesSort) {
    filesView = nextSort(filesView, filesSort.dataset.filesSort, FILES_DESCENDING_FIRST);
    renderDiscoverDetail();
    return;
  }
  const copy = e.target.closest('[data-copy]');
  if (copy) return copyText(copy, copy.dataset.copy);
  const startManaged = e.target.closest('[data-managed-start]');
  if (startManaged) return managedEngineAction('/api/managed-engine/start', { model_path: startManaged.dataset.managedStart }, startManaged);
  const cancel = e.target.closest('[data-download-cancel]');
  if (cancel) return modelDownloadAction('/api/models/download/cancel', cancel.dataset.downloadCancel, cancel);
  const dlLimit = e.target.closest('[data-dl-speed-limit]');
  if (dlLimit) {
    return promptTorrentLimits(
      dlLimit,
      dlLimit.dataset.dlSpeedLimit,
      Number(dlLimit.dataset.dlCurDl) || null,
      Number(dlLimit.dataset.dlCurUl) || null,
    );
  }
  const dlSeed = e.target.closest('[data-dl-toggle-seed]');
  if (dlSeed) {
    const key = dlSeed.dataset.dlToggleSeed;
    const enable = dlSeed.dataset.dlSeedEnable === '1';
    const match = allModels().find(m => m.local && (m.name === key || m.repository === key || m.converted_from === key));
    return setModelSeeding(dlSeed, match ?? { name: key }, enable);
  }
  const dismiss = e.target.closest('[data-download-dismiss]');
  if (dismiss) return modelDownloadAction('/api/models/download/dismiss', dismiss.dataset.downloadDismiss, dismiss);
  const inspectHf = e.target.closest('[data-discover-inspect-hf]');
  if (inspectHf) return inspectDiscoverRepo(inspectHf.dataset.discoverInspectHf, discoverRevision, true);
  const retry = e.target.closest('[data-discover-retry]');
  if (retry) return inspectDiscoverRepo(retry.dataset.discoverRetry, discoverRevision, true);
  const find = e.target.closest('[data-discover-find]');
  if (find) {
    find.disabled = true;
    try {
      const res = await api('POST', '/api/models/find', { query: find.dataset.discoverFind });
      applyState(res.state);
      discoverNotice = `Swarm lookup sent for "${find.dataset.discoverFind}".`;
      renderDiscoverAlert();
    } catch (err) {
      discoverError = err.message;
      renderDiscoverAlert();
    } finally {
      find.disabled = false;
    }
    return;
  }
  const p2p = e.target.closest('[data-discover-p2p]');
  if (p2p) return startDiscoverPull({ swarmModelId: p2p.dataset.discoverP2p, button: p2p });
  const runLocal = e.target.closest('[data-discover-run]');
  if (runLocal) {
    managedEngineAction('/api/managed-engine/start', { model_path: runLocal.dataset.discoverRun }, runLocal).then(() => {
      discoverNotice = 'Model is running on built-in llama-server — ready in Chat and Models.';
      renderDiscover();
    });
    return;
  }
  const pullFile = e.target.closest('[data-discover-pull-file]');
  if (pullFile) {
    return startDiscoverPull({
      repo: pullFile.dataset.discoverRepo,
      revision: pullFile.dataset.discoverRev || 'main',
      file: pullFile.dataset.discoverPullFile,
      button: pullFile,
    });
  }
  const pull = e.target.closest('[data-discover-pull]');
  if (pull) {
    return startDiscoverPull({
      repo: pull.dataset.discoverPull,
      revision: pull.dataset.discoverRev || 'main',
      button: pull,
    });
  }
});

$('wanted-tbody').addEventListener('click', e => {
  const copy = e.target.closest('[data-copy]');
  if (copy) return copyText(copy, copy.dataset.copy);
  const find = e.target.closest('[data-find-dht]');
  if (find) return findOnDht(find.dataset.findDht, find);
  const pull = e.target.closest('[data-pull-hf-repo]');
  if (pull) return openDiscover(pull.dataset.pullHfRepo, pull.dataset.pullHfRev);
});

// Transient sharing error banner on Models, alongside moderation halt alerts.
let modelsError = '';

function renderModelsAlert() {
  const modErr = state.moderation.error && (modelFilter === 'attention' || modelFilter === 'all' || modelFilter === 'local');
  const html = [
    modErr ? `<span class="state" data-tone="err">Serving paused by content check: ${esc(state.moderation.error)}</span><span class="spacer"></span><button type="button" class="btn btn-sm" data-fix-moderation>Fix in Sharing settings</button>` : '',
    modelsError ? `<span class="state" data-tone="err">${esc(modelsError)}</span>` : '',
    modelsNotice ? `<span class="state" data-tone="peer">${esc(modelsNotice)}</span>` : '',
  ].filter(Boolean).join('');
  const alertEl = $('models-alert');
  alertEl.className = (modErr || modelsError) ? 'strip strip-alert' : 'strip strip-info';
  alertEl.hidden = !html;
  part('models-alert').html = html;
}

$('models-alert').addEventListener('click', e => {
  if (!e.target.closest('[data-fix-moderation]')) return;
  switchView('settings');
  showSettingsSection('sharing');
  $('s-moderation_model').focus();
});

// Under Needs attention, the engines in error are listed above the models, which they are not.
function renderModelsNote() {
  const broken = modelFilter === 'attention' ? attention.engines : [];
  $('models-note').hidden = !broken.length;
  part('models-note').html = broken.map(engine => `<span class="state" data-tone="err">Engine <code>${esc(engine.url)}</code> cannot be reached: ${esc(engine.error)}</span>`).join('');
}

// What the list says when no model is in it, by the filter chosen.
function noModels() {
  if (modelFilter === 'network' && catalog.length) return '<p><strong>No network models match these filters.</strong></p><p>Try resetting a filter above to see all available models from peers.</p>';
  if (modelsQuery.trim()) return '<p><strong>No models match this search.</strong></p><p>Clear the search box or pull a new model from <button type="button" class="btn btn-sm" id="starter-pull-hf">↓ Get Models</button>.</p>';
  if (needsStarter()) return starterPanel();
  if (modelFilter === 'attention') return '<p><strong>Nothing needs your attention.</strong></p>';
  if (modelFilter === 'network') return '<p><strong>No peers are serving models on the network yet.</strong></p><p>Models shared by connected peers appear here automatically — or pull models directly from <button type="button" class="btn btn-sm" id="starter-pull-hf">↓ Get Models</button>.</p>';
  return '<p><strong>No models on this device yet.</strong></p><p>Download a verified model from <button type="button" class="btn btn-sm" id="starter-pull-hf">↓ Get Models</button> or connect a local engine in Settings.</p>';
}

function matchesModelsQuery(row, q) {
  if (!q) return true;
  const hay = [
    nameText(row),
    row.name ?? '',
    commonText(row, quantText),
    commonText(row, licenseName),
    rowRunsOn(row).text,
  ].join(' ').toLowerCase();
  return hay.includes(q);
}

// Rows for `Models → On the network`, filtered & sorted through lib/explore.js so all catalog filters apply.
function networkFilteredRows() {
  const matched = sortedCatalog(filteredCatalog(catalog, exploreFilters), exploreSort);
  const byEntryId = new Map(modelRows().filter(MODEL_FILTERS.network).map(row => [row.listing ? row.listing.listing_id : row.model_id, row]));
  const rows = matched.map(entry => {
    const row = byEntryId.get(entry.target);
    return row ? { ...row, entryId: entry.id } : null;
  }).filter(Boolean);
  const q = exploreFilters.query.trim().toLowerCase();
  const swarmRows = modelRows().filter(row => row.swarm_only && matchesModelsQuery(row, q));
  const combined = [...rows, ...swarmRows];
  return modelView.sort ? sortedModels(combined) : combined;
}

function renderModels() {
  renderModelFilters();
  const isNetwork = modelFilter === 'network';
  $('network-filters').hidden = !isNetwork;
  renderModelsAlert();
  renderModelsNote();
  let rows;
  if (isNetwork) {
    renderNetworkFilters();
    rows = networkFilteredRows();
    $('explore-count').textContent = rows.length === catalog.length ? `${catalog.length} on the network` : `${rows.length} of ${catalog.length}`;
  } else {
    const q = modelsQuery.trim().toLowerCase();
    rows = sortedModels(modelRows().filter(MODEL_FILTERS[modelFilter] ?? MODEL_FILTERS.all).filter(row => matchesModelsQuery(row, q)));
  }
  const shown = rows.flatMap(row => [{ row }, ...(openListings.has(row.key) ? sortedModels(row.copies).map(copy => ({ row: copy, parent: row.key })) : [])]);
  if (!shown.some(({ row }) => rowKey(row) === selectedKey)) selectedKey = '';
  renderModelColumns();
  const columns = shownColumns();
  part('models-tbody').html = shown.map(({ row, parent }) => {
    const ids = row.listing ? `data-listing-id="${esc(row.listing.listing_id)}"` : `data-model-id="${esc(row.model_id)}"`;
    const entryAttr = row.entryId ? ` data-entry="${esc(row.entryId)}"` : '';
    return `<tr data-key="${esc(rowKey(row))}" ${ids}${entryAttr}${parent ? ` data-parent="${esc(parent)}"` : ''}>${columns.map(column => column.cell(row, Boolean(parent))).join('')}<td class="col-gear"></td></tr>`;
  }).join('');
  for (const box of $('models-tbody').querySelectorAll('[data-share-group]')) box.indeterminate = box.hasAttribute('data-mixed');
  const isStarter = rows.length === 0 && needsStarter();
  $('models-empty').hidden = rows.length > 0;
  $('models-empty').dataset.starter = String(isStarter);
  part('models-empty').html = rows.length ? '' : noModels();
  // Keep the unified table header, toolbar, and bottom inspector consistent across
  // Library / On this device / On the network even when empty — only hide them for full-width first-run setup.
  $('models-table').hidden = isStarter;
  $('models-splitter').hidden = isStarter;
  $('models-pane').hidden = isStarter;
  $('chat-selected').hidden = isStarter;
  renderModelSelection();
}

$('models-empty').addEventListener('change', e => {
  if (e.target.id !== 'starter-share') return;
  shareStarter = e.target.checked;
  renderModels();
});
$('models-empty').addEventListener('click', e => {
  const copy = e.target.closest('[data-copy]');
  if (copy) return copyText(copy, copy.dataset.copy);
  const pull = e.target.closest('[data-starter-pull]');
  if (pull) starterAction(() => pullStarterModel(pull.dataset.starterPull));
  else if (e.target.closest('[data-starter-cancel]')) starterAction(() => api('POST', '/api/starter/cancel', {}));
  else if (e.target.closest('#starter-pull-hf')) openDiscover();
  else if (e.target.closest('#starter-manage-engines')) {
    switchView('settings');
    showSettingsSection('engines');
  }
  else if (e.target.closest('[data-managed-install]')) managedEngineAction('/api/managed-engine/install', {}, e.target.closest('[data-managed-install]'));
  else if (e.target.closest('[data-managed-cancel]')) managedEngineAction('/api/managed-engine/cancel', {}, e.target.closest('[data-managed-cancel]'));
  else if (e.target.closest('[data-managed-uninstall]')) managedEngineAction('/api/managed-engine/uninstall', {}, e.target.closest('[data-managed-uninstall]'));
  else if (e.target.closest('[data-managed-stop]')) managedEngineAction('/api/managed-engine/stop', {}, e.target.closest('[data-managed-stop]'));
  else if (e.target.closest('[data-managed-start]')) managedEngineAction('/api/managed-engine/start', { model_path: e.target.closest('[data-managed-start]').dataset.managedStart || null }, e.target.closest('[data-managed-start]'));
  else if (e.target.closest('[data-engine-connect]')) useEngines([...new Set([...chosenEngines().map(eng => eng.url), e.target.closest('[data-engine-connect]').dataset.engineConnect])]);
  else if (e.target.closest('[data-engine-add-open]') || e.target.closest('#starter-add-engine')) {
    switchView('settings');
    showSettingsSection('engines');
    $('engine-address').focus();
  }
  else if (e.target.closest('#starter-start')) starterAction(() => api('POST', '/api/starter/start', {}));
  else if (e.target.closest('[data-engine-detect]') || e.target.closest('#starter-check')) starterAction(async () => {
    scanEngines();
    applyState(await api('POST', '/api/refresh', {}));
    await scanEngines();
  });
});
// Coming back to the window is when an engine installed meanwhile can be found.
window.addEventListener('focus', () => {
  if (currentView === 'models' && needsStarter() && !pulling) loadStarter();
});

// Marks the selected row and fills the pane under the list. The rows themselves are left
// in place, so a double-click still lands on the row its first click selected.
function renderModelSelection() {
  for (const row of $('models-tbody').children) row.setAttribute('aria-selected', String(row.dataset.key === selectedKey));
  $('chat-selected').disabled = !canChatRow(selectedRow());
  if (!['general', 'pricing', 'providers', 'api'].includes(modelTab)) modelTab = 'general';
  for (const tab of $('model-tabs').querySelectorAll('[role="tab"]')) {
    const selected = tab.dataset.tab === modelTab;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  part('model-pane').html = MODEL_TABS[modelTab]();
}

// Opens a chat with a model or a listing (`target`, its id).
function chatWith(target) {
  if (!target) return;
  selectChatModel(target);
  switchView('chat');
}

$('models-tbody').addEventListener('click', async e => {
  const seedBtn = e.target.closest('[data-seed-mode]');
  if (seedBtn) {
    e.stopPropagation();
    const seg = seedBtn.closest('[data-seed-model]');
    const name = seg?.dataset.seedModel;
    const mode = seedBtn.dataset.seedMode;
    if (!name || !mode) return;
    const model = allModels().find(m => m.local && m.name === name);
    if (model) await setModelSeeding(seedBtn, model, mode === 'on');
    return;
  }
  const modeBtn = e.target.closest('[data-share-mode]');
  if (modeBtn) {
    e.stopPropagation();
    const seg = modeBtn.closest('[data-share-model]');
    const name = seg?.dataset.shareModel;
    const mode = modeBtn.dataset.shareMode;
    if (!name || !mode) return;
    const model = allModels().find(m => m.local && m.name === name);
    const others = (state.settings.shared_models ?? []).filter(n => n !== name);
    const otherOverrides = (state.settings.public_override ?? []).filter(n => n !== name);
    if (mode === 'off') {
      await saveSharing(modeBtn, { shared_models: others, public_override: otherOverrides });
      for (const g of state.groups ?? []) {
        if (g.shared_models?.includes(name)) {
          await api('PUT', '/api/groups/models', { group_id: g.group_id, shared_models: g.shared_models.filter(n => n !== name) }).then(applyState).catch(() => {});
        }
      }
      return;
    }
    if (mode === 'swarms') {
      const overridable = model && shareState(model).overridable;
      if (overridable) {
        await saveSharing(modeBtn, { shared_models: [...others, name], public_override: otherOverrides });
      } else {
        await saveSharing(modeBtn, { shared_models: others, public_override: otherOverrides });
        for (const g of state.groups ?? []) {
          if (!g.shared_models?.includes(name)) {
            await api('PUT', '/api/groups/models', { group_id: g.group_id, shared_models: [...(g.shared_models ?? []), name] }).then(applyState).catch(() => {});
          }
        }
      }
      return;
    }
    if (mode === 'public') {
      const patch = { shared_models: [...others, name] };
      if (model && shareState(model).overridable) patch.public_override = [...otherOverrides, name];
      await saveSharing(modeBtn, patch);
      return;
    }
  }
  const expand = e.target.closest('[data-expand]')?.dataset.expand;
  if (expand) {
    if (!openListings.delete(expand)) openListings.add(expand);
    renderModels();
    // The list was drawn afresh: the keyboard goes back to the control it was on.
    $('models-tbody').querySelector(`[data-expand="${CSS.escape(expand)}"]`)?.focus();
  }
  selectedKey = e.target.closest('[data-key]')?.dataset.key ?? '';
  renderModelSelection();
});
$('models-tbody').addEventListener('contextmenu', e => {
  const tr = e.target.closest('tr[data-key]');
  if (!tr) return;
  e.preventDefault();
  selectedKey = tr.dataset.key;
  renderModelSelection();
  showRowMenu(e.clientX, e.clientY, selectedRow());
});
$('models-tbody').addEventListener('dblclick', e => {
  const key = e.target.closest('[data-key]')?.dataset.key;
  const row = selectedRow();
  if (key && row && canChatRow(row) && !e.target.closest('[data-expand], label')) chatWith(chatTargetOf(row));
});
// Keyboard navigation on the Models table: ↑/↓ select, Enter chats, Space toggles share, ←/→ expand listings.
$('models-tbody').addEventListener('keydown', e => {
  if (e.target.closest('input')) return;
  const onDisclosure = Boolean(e.target.closest('.disclosure'));
  if (!onDisclosure && e.target.closest('button')) return;
  const rows = [...$('models-tbody').querySelectorAll('tr[data-key]')];
  if (!rows.length) return;
  const at = rows.findIndex(r => r.dataset.key === selectedKey);
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault();
    const next = rows[e.key === 'ArrowDown' ? Math.min(rows.length - 1, at + 1) : Math.max(0, at === -1 ? 0 : at - 1)];
    selectedKey = next.dataset.key;
    renderModelSelection();
    if (onDisclosure) $('models-tbody').focus();
    next.scrollIntoView({ block: 'nearest' });
  } else if (e.key === 'Enter' && selectedKey && !onDisclosure) {
    const row = selectedRow();
    if (row && canChatRow(row)) {
      e.preventDefault();
      chatWith(chatTargetOf(row));
    }
  } else if (e.key === ' ' && selectedKey && !onDisclosure) {
    const row = selectedRow();
    const tr = rows[at];
    const box = tr?.querySelector('[data-share], [data-share-group]') ?? null;
    if (toggleRowSharing(row, box)) e.preventDefault();
  } else if ((e.key === 'ArrowRight' || e.key === 'ArrowLeft') && selectedKey) {
    const tr = rows[at];
    const btn = tr?.querySelector('[data-expand]');
    if (btn && ((e.key === 'ArrowRight' && btn.getAttribute('aria-expanded') === 'false') || (e.key === 'ArrowLeft' && btn.getAttribute('aria-expanded') === 'true'))) {
      e.preventDefault();
      btn.click();
      $('models-tbody').focus();
    }
  } else if ((e.key === 'ContextMenu' || (e.shiftKey && e.key === 'F10')) && selectedKey) {
    e.preventDefault();
    const tr = rows[at];
    const rect = tr?.getBoundingClientRect();
    if (rect) showRowMenu(rect.left + 24, rect.bottom, selectedRow());
  }
});
$('model-tabs').addEventListener('click', e => {
  const tab = e.target.closest('[data-tab]');
  if (!tab) return;
  modelTab = tab.dataset.tab;
  modelsPaneControl.expand();
  renderModelSelection();
});
wireTablistKeys($('model-tabs'), tab => {
  modelTab = tab.dataset.tab;
  modelsPaneControl.expand();
  renderModelSelection();
});
$('chat-selected').addEventListener('click', () => {
  const row = selectedRow();
  if (row && canChatRow(row)) chatWith(chatTargetOf(row));
});
// Saves how models are offered to peers, with the control that asked held still until the
// node has answered. A refused change puts the controls back as the node has them.
async function saveSharing(control, patch) {
  modelsError = '';
  if (control) control.disabled = true;
  try {
    applyState(await api('PUT', '/api/settings', patch));
  } catch (err) {
    modelsError = `Could not update sharing: ${err.message}`;
    drawnParts.delete('models-tbody');
    drawnParts.delete('model-pane');
    renderModels();
    renderModelSelection();
  } finally {
    if (control) control.disabled = false;
  }
}
const shareModels = (control, names) => saveSharing(control, { shared_models: names });
$('models-tbody').addEventListener('change', e => {
  const group = e.target.closest('[data-share-group]');
  if (group) {
    const names = shareableCopies(modelRows().find(row => row.key === group.dataset.shareGroup)).map(copy => copy.name);
    const others = state.settings.shared_models.filter(name => !names.includes(name));
    return shareModels(group, group.checked ? [...others, ...names] : others);
  }
  const box = e.target.closest('[data-share]');
  if (!box) return;
  const others = state.settings.shared_models.filter(name => name !== box.dataset.share);
  shareModels(box, box.checked ? [...others, box.dataset.share] : others);
});
// Saves one model's entry in a per-model setting from its fields in the details pane: `entry`
// is what the fields say, or undefined when they are empty, which removes the entry.
async function setPerModel(button, setting, fields, name, entry, invalid) {
  const values = { ...state.settings[setting] };
  if (entry === undefined) delete values[name];
  else values[name] = entry;
  const container = button.closest('dd');
  container?.querySelectorAll('.saved-pill, .inline-err').forEach(el => el.remove());
  button.disabled = true;
  try {
    applyState(await api('PUT', '/api/settings', { [setting]: values }));
    for (const field of fields) field.removeAttribute('aria-invalid');
    const freshBtn = $('model-pane').querySelector(`[data-set-${setting === 'model_base_prices' ? 'price' : setting === 'model_sizes' ? 'size' : setting === 'model_sources' ? 'source' : 'quantization'}]`);
    const pill = document.createElement('span');
    pill.className = 'saved-pill';
    pill.textContent = '✓ Saved';
    freshBtn?.insertAdjacentElement('afterend', pill);
    setTimeout(() => pill.remove(), 2200);
  } catch (err) {
    const message = (err.errors && invalid) || Object.values(err.errors ?? {}).join('; ') || err.message;
    for (const field of fields) {
      field.setAttribute('aria-invalid', 'true');
      field.title = message;
    }
    const note = document.createElement('span');
    note.className = 'inline-err';
    note.textContent = message;
    button.closest('.inline')?.insertAdjacentElement('afterend', note);
  } finally {
    button.disabled = false;
  }
}
// The number in a field, or undefined for an empty one. Thousands separators are read past.
const numberIn = field => (field.value.trim() ? Number(field.value.replace(/[,\s_]/g, '')) : undefined);

// The price the owner typed for a model, each part in credits per million tokens and read as base
// units: the parts filled in, or undefined when neither is. A part that is no amount of credits is
// sent as typed, for the node to refuse.
function typedPrice(fields) {
  const parts = PRICE_PARTS.map(([part], i) => [part, fields[i].value.trim()]).filter(([, text]) => text).map(([part, text]) => [part, creditsTyped(text)]);
  return parts.length ? Object.fromEntries(parts) : undefined;
}

$('model-pane').addEventListener('change', e => {
  const seedBox = e.target.closest('[data-toggle-seed]');
  if (seedBox) {
    const name = seedBox.dataset.toggleSeed;
    const model = allModels().find(m => m.local && m.name === name);
    if (model) return setModelSeeding(seedBox, model, seedBox.checked);
    return;
  }
  const override = e.target.closest('[data-public-override]');
  if (override) {
    const name = override.dataset.publicOverride;
    const others = state.settings.public_override.filter(other => other !== name);
    return saveSharing(override, { public_override: override.checked ? [...others, name] : others });
  }
  if (e.target.id === 'model-api-route') {
    apiRoute = e.target.value || null;
    renderModelSelection();
    $('model-api-route')?.focus();
    return;
  }
  if (e.target.id !== 'least-bits') return;
  if (e.target.value) leastBits.set(e.target.dataset.listing, Number(e.target.value));
  else leastBits.delete(e.target.dataset.listing);
  renderModelSelection();
});
async function modelDownloadAction(path, modelId, button, extra = {}) {
  modelsError = '';
  if (button) button.disabled = true;
  try {
    applyState(await api('POST', path, { model_id: modelId, ...extra }));
  } catch (err) {
    modelsError = err.message;
    renderModelsAlert();
  } finally {
    if (button) button.disabled = false;
  }
}

$('model-pane').addEventListener('click', e => {
  const copy = e.target.closest('[data-copy]');
  if (copy) return copyText(copy, copy.dataset.copy);
  const startManaged = e.target.closest('[data-managed-start]');
  if (startManaged) return managedEngineAction('/api/managed-engine/start', { model_path: startManaged.dataset.managedStart }, startManaged);
  const startDl = e.target.closest('[data-download-model]');
  if (startDl) return modelDownloadAction('/api/models/download', startDl.dataset.downloadModel, startDl);
  const startHf = e.target.closest('[data-download-hf]');
  if (startHf) return modelDownloadAction('/api/models/download', startHf.dataset.downloadHf, startHf, { allow_hf_fallback: true });
  const cancelDl = e.target.closest('[data-download-cancel]');
  if (cancelDl) return modelDownloadAction('/api/models/download/cancel', cancelDl.dataset.downloadCancel, cancelDl);
  const dlLimit = e.target.closest('[data-dl-speed-limit]');
  if (dlLimit) {
    return promptTorrentLimits(
      dlLimit,
      dlLimit.dataset.dlSpeedLimit,
      Number(dlLimit.dataset.dlCurDl) || null,
      Number(dlLimit.dataset.dlCurUl) || null,
    );
  }
  const dlSeed = e.target.closest('[data-dl-toggle-seed]');
  if (dlSeed) {
    const key = dlSeed.dataset.dlToggleSeed;
    const enable = dlSeed.dataset.dlSeedEnable === '1';
    const match = allModels().find(m => m.local && (m.name === key || m.repository === key || m.converted_from === key));
    return setModelSeeding(dlSeed, match ?? { name: key }, enable);
  }
  const dismissDl = e.target.closest('[data-download-dismiss]');
  if (dismissDl) return modelDownloadAction('/api/models/download/dismiss', dismissDl.dataset.downloadDismiss, dismissDl);
  const setLimit = e.target.closest('[data-set-torrent-limit]');
  if (setLimit) {
    const dlBps = parseMbpsToBps($('torrent-dl-limit')?.value);
    const ulBps = parseMbpsToBps($('torrent-ul-limit')?.value);
    if (Number.isNaN(dlBps) || Number.isNaN(ulBps)) {
      modelsError = 'Torrent speed caps must be non-negative numbers in MB/s (or blank for Unlimited).';
      renderModels();
      return;
    }
    return saveTorrentLimit(setLimit, setLimit.dataset.setTorrentLimit, { download_bps: dlBps, upload_bps: ulBps });
  }
  const clearLimit = e.target.closest('[data-clear-torrent-limit]');
  if (clearLimit) {
    return saveTorrentLimit(clearLimit, clearLimit.dataset.clearTorrentLimit, { download_bps: null, upload_bps: null });
  }
  const price = e.target.closest('[data-set-price]');
  if (price) {
    const fields = PRICE_PARTS.map(([part]) => $(`model-price-${part}`));
    return setPerModel(price, 'model_base_prices', fields, price.dataset.setPrice, typedPrice(fields), AS_SOME_CREDITS.invalid);
  }
  const unshare = e.target.closest('[data-unshare]');
  if (unshare) return shareModels(unshare, state.settings.shared_models.filter(name => name !== unshare.dataset.unshare));
  const quantization = e.target.closest('[data-set-quantization]');
  if (quantization) return setPerModel(quantization, 'model_quantizations', [$('model-quantization')], quantization.dataset.setQuantization, $('model-quantization').value || undefined);
  const source = e.target.closest('[data-set-source]');
  if (source) return setPerModel(source, 'model_sources', [$('model-source')], source.dataset.setSource, $('model-source').value.trim() || undefined);
  const size = e.target.closest('[data-set-size]');
  if (size) {
    const field = $('model-size');
    if (field.validity.badInput) {
      field.setAttribute('aria-invalid', 'true');
      const container = size.closest('dd');
      container?.querySelectorAll('.saved-pill, .inline-err').forEach(el => el.remove());
      const errEl = document.createElement('span');
      errEl.className = 'inline-err';
      errEl.textContent = 'Enter a number of gigabytes';
      size.insertAdjacentElement('afterend', errEl);
      return;
    }
    const gigabytes = numberIn(field);
    return setPerModel(size, 'model_sizes', [field], size.dataset.setSize, gigabytes === undefined ? undefined : Math.round(gigabytes * BYTES_PER_GB));
  }
  const button = e.target.closest('[data-share-all]');
  if (!button) return;
  const engine = state.engines.find(listed => listed.url === button.dataset.shareAll);
  const shareable = engine.models.filter(model => model.shareable).map(model => model.name);
  shareModels(button, [...new Set([...state.settings.shared_models, ...shareable])]);
});

// ============================================================
// Network model filters (lib/explore.js, unified into Models → On the network)
// ============================================================
let catalog = [];
let exploreFilters = { ...DEFAULT_FILTERS };
let exploreSort = EXPLORE_SORTS[0];

const EXPLORE_SORT_NAMES = {
  popular: ['Popular', 'Most answers on the receipts your node holds, its own and those it learned from peers'],
  cheapest: ['Lowest cost', 'Lowest ratio weight per million tokens written, then read'],
  fastest: ['Fastest', 'Most tokens per second any provider wrote for you, then the quickest first token'],
};
const CAPABILITY_NAMES = { chat: 'Chat', completions: 'Completions', embeddings: 'Embeddings', tools: 'Tools', images: 'Images' };
const UNKNOWN_LICENSE = 'unknown';

const levelName = level => ({ [OTHER_LEVEL]: 'Other', [UNKNOWN_LEVEL]: 'Not stated' })[level] ?? level.toUpperCase();
const gigabytes = bytes => `${bytes / BYTES_PER_GB} GB`;
const sizeBucketName = ({ min, max }) => (min === undefined ? `Under ${gigabytes(max)}` : max === undefined ? `Over ${gigabytes(min)}` : `${gigabytes(min)} to ${gigabytes(max)}`);
const checkbox = (attributes, checked, label) => `<label><input type="checkbox" ${attributes}${checked ? ' checked' : ''}>${label}</label>`;
const connectionsKnown = () => state.peers.some(peer => Object.hasOwn(peer, 'connection'));
const licenseFactText = terms => (terms.license === UNKNOWN_LICENSE
  ? 'Not known: no provider names a license your node has read the terms of'
  : `${esc(terms.license)}. Sharing: ${PERMISSIONS[terms.sharing].toLowerCase()}. Paid serving: ${PERMISSIONS[terms.paid_serving].toLowerCase()}`);

function closeFilterPopovers(exceptId = '') {
  for (const menu of $('network-filters').querySelectorAll('.filter-pop-menu')) {
    const keep = menu.id === exceptId;
    menu.hidden = !keep;
    const btn = $('network-filters').querySelector(`[data-pop="${menu.id}"]`);
    btn?.setAttribute('aria-expanded', String(keep));
  }
}

function renderNetworkFilters() {
  part('explore-capabilities').html = catalogCapabilities(catalog).map(capability =>
    checkbox(`data-capability="${esc(capability)}"`, exploreFilters.capabilities.includes(capability), CAPABILITY_NAMES[capability] ?? esc(capability))).join('') || '<span class="muted">None listed</span>';
  part('explore-sizes').html = SIZE_BUCKETS.map(bucket => checkbox(`data-size="${bucket.key}"`, exploreFilters.sizes.includes(bucket.key), sizeBucketName(bucket))).join('');
  part('explore-quantizations').html = catalogQuantizations(catalog).map(level =>
    checkbox(`data-quantization="${esc(level)}"`, exploreFilters.quantizations.includes(level), levelName(level))).join('') || '<span class="muted">None listed</span>';
  const highest = highestOutputPrice(catalog);
  const slider = $('explore-price');
  slider.max = highest;
  slider.value = Math.min(exploreFilters.maxOutputPrice ?? highest, highest);
  $('explore-price-value').textContent = exploreFilters.maxOutputPrice === null ? 'Any' : `Up to ${compactCredits(exploreFilters.maxOutputPrice)}`;
  for (const box of $('network-filters').querySelectorAll('[data-flag]')) {
    box.checked = exploreFilters[box.dataset.flag];
    const pill = box.closest('.filter-pill');
    if (pill) pill.dataset.active = String(box.checked);
  }
  const setPopLabel = (id, base, active) => {
    const btn = $('network-filters').querySelector(`[data-pop="${id}"]`);
    if (!btn) return;
    btn.dataset.active = String(Boolean(active));
    btn.textContent = active ? `${base}: ${active} ▾` : `${base} ▾`;
  };
  setPopLabel('pop-capabilities', 'Capabilities', exploreFilters.capabilities.length ? exploreFilters.capabilities.length : '');
  setPopLabel('pop-quant', 'Quant', exploreFilters.quantizations.length ? exploreFilters.quantizations.map(levelName).join(', ') : '');
  setPopLabel('pop-price', 'Ratio cost', exploreFilters.maxOutputPrice !== null ? `≤ ${compactCredits(exploreFilters.maxOutputPrice)}` : '');
  setPopLabel('pop-size', 'Size', exploreFilters.sizes.length ? exploreFilters.sizes.length : '');
  const licActive = exploreFilters.sharing || exploreFilters.paidServing || !exploreFilters.unknownLicense;
  setPopLabel('pop-license', 'License', licActive ? 'Filtered' : '');
  part('explore-sorts').html = EXPLORE_SORTS.map(sort =>
    `<button type="button" data-sort="${sort}" aria-pressed="${!modelView.sort && sort === exploreSort}" title="${EXPLORE_SORT_NAMES[sort][1]}">${EXPLORE_SORT_NAMES[sort][0]}</button>`).join('');
}

function changeExploreFilters(change) {
  exploreFilters = { ...exploreFilters, ...change };
  renderModels();
}

$('network-filters').addEventListener('click', e => {
  const pop = e.target.closest('[data-pop]');
  if (pop) {
    const id = pop.dataset.pop;
    const opening = $(id).hidden;
    closeAllMenus();
    if (opening) {
      closeFilterPopovers(id);
      const menu = $(id);
      const rect = pop.getBoundingClientRect();
      menu.style.left = `${Math.max(4, Math.min(rect.left, innerWidth - menu.offsetWidth - 4))}px`;
      menu.style.top = `${Math.max(4, Math.min(rect.bottom + 4, innerHeight - menu.offsetHeight - 4))}px`;
    }
    return;
  }
  const sort = e.target.closest('#explore-sorts [data-sort]')?.dataset.sort;
  if (sort) {
    exploreSort = sort;
    if (modelView.sort) changeModelView({ sort: null, descending: false });
    else renderModels();
  }
});
$('network-filters').addEventListener('input', e => {
  const box = e.target;
  if (box.id === 'explore-price') {
    const price = Number(box.value);
    return changeExploreFilters({ maxOutputPrice: price >= highestOutputPrice(catalog) ? null : price });
  }
  const toggled = (list, value) => (box.checked ? [...list, value] : list.filter(item => item !== value));
  if (box.dataset.capability) changeExploreFilters({ capabilities: toggled(exploreFilters.capabilities, box.dataset.capability) });
  else if (box.dataset.size) changeExploreFilters({ sizes: toggled(exploreFilters.sizes, box.dataset.size) });
  else if (box.dataset.quantization) changeExploreFilters({ quantizations: toggled(exploreFilters.quantizations, box.dataset.quantization) });
  else if (box.dataset.flag) changeExploreFilters({ [box.dataset.flag]: box.checked });
});
$('explore-clear').addEventListener('click', () => {
  $('list-search').value = '';
  closeFilterPopovers();
  changeExploreFilters({ ...DEFAULT_FILTERS });
});

// ============================================================
// Peers and leaderboard
// ============================================================
// Both are null until this node has asked the peer for something.
const fmtRate = rate => (rate === null ? '—' : `${Math.round(rate * 100)}%`);
const fmtSpeed = speed => (speed === null ? '—' : `${speed.toFixed(speed < 10 ? 1 : 0)} tok/s`);
// A wait, in seconds, or in milliseconds where a tenth of a second would read as nothing.
const fmtSeconds = ms => (ms === null ? '—' : ms < 100 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);
// A standing is a balance: the sign says which way it leans.
const fmtSigned = units => `${units > 0 ? '+' : ''}${formatCredits(units)}`;
// Where the address came from that led to the connection; `inbound` is a peer that connected to this node.
const FOUND_BY = { remembered: 'Memory', exchange: 'A peer', nostr: 'Nostr', dht: 'DHT', inbound: 'It found you' };

// How traffic with a peer goes now: straight to its address, or through a relay, named by its host.
// Relay hosts are written fully qualified, with a trailing dot nobody reads.
function connectionCell(connection) {
  if (!connection) return '<td class="fit wide muted" title="No path to this peer is in use at the moment">—</td>';
  if (connection.kind === 'direct') return `<td class="fit wide" data-connection="direct" title="${esc(connection.address)}"><span class="state" data-tone="ok">Direct</span></td>`;
  const host = URL.canParse(connection.relay) ? new URL(connection.relay).hostname.replace(/\.$/, '') : String(connection.relay ?? '');
  return `<td class="fit wide" data-connection="relayed" title="Through the relay at ${esc(connection.relay)}. Your traffic is encrypted end to end: the relay sees only that your node and this peer talk, never what they say."><span class="state" data-tone="peer">Relayed · ${esc(host)}</span></td>`;
}

// How spot checks of a peer went for a model, in words.
const checkedText = ({ agreed, probes, spent }) => `${agreed} of ${plural(probes, 'spot check')} answered like this model (${creditsText(spent)} spent on them)`;

// Tags beside a peer's name: the groups it is in with you, and any model it failed spot checks for.
function peerTags(peer) {
  const names = new Map(state.groups.map(group => [group.group_id, group.name]));
  const groups = peer.groups.map(groupId => `<span class="tag" title="In this group with you">${esc(names.get(groupId) ?? 'Group')}</span>`).join('');
  const failed = peer.spot_checks.filter(check => check.failed);
  const titles = failed.map(check => checkedText(check)).join('; ');
  return groups + (failed.length ? `<span class="tag" data-tone="err" title="${esc(titles)}. Not asked for that model until it answers like it again.">Failed checks</span>` : '');
}

// The network models a peer serves.
const servedBy = peer => state.network_models.filter(model => model.offers.some(offer => offer.peer_id === peer.peer_id));

function peerTransferTag(peer) {
  const active = (state?.transfers ?? []).filter(item => item.peer_id === peer.peer_id);
  if (!active.length) return '';
  const serving = active.some(item => item.direction === 'serving');
  const asking = active.some(item => item.direction === 'asking');
  const label = [serving && '↑ serving', asking && '↓ asking'].filter(Boolean).join(' · ');
  return ` <span class="tag" data-tone="live">${label}</span>`;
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

const PEER_COLUMNS = [
  {
    key: 'peer', label: 'Peer', always: true, sort: peer => peerName(peer),
    cell: peer => `<td>${esc(peerName(peer))}${peerTags(peer)}${peerTransferTag(peer)}</td>`,
  },
  {
    key: 'hardware', label: 'Hardware', head: 'fit', title: 'GPU hardware and VRAM advertised by this peer',
    sort: peer => peer.gpu_pool?.vram_mb ?? -1,
    cell: peer => {
      const hw = peerHardwareText(peer);
      if (!hw) return '<td class="fit muted">—</td>';
      const status = peer.gpu_pool?.busy ? ' · busy' : '';
      return `<td class="fit" title="${esc(peer.gpu_pool?.label || hw)}">${esc(hw)}${status ? `<span class="muted">${status}</span>` : ''}</td>`;
    },
  },
  {
    key: 'models', label: 'Models', head: 'wide', sort: peer => servedBy(peer).length,
    cell: peer => {
      const list = servedBy(peer);
      const preview = list.length > 2 ? `${list.slice(0, 2).map(m => modelName(m).title).join(', ')}, +${list.length - 2} more` : list.map(m => modelName(m).full).join(', ');
      return `<td class="wide" title="${esc(list.map(nameText).join('; '))}">${esc(preview || '—')}</td>`;
    },
  },
  { key: 'served', label: 'Served', head: 'fit num', title: 'Credits for the work you did for this peer', sort: peer => peer.served, cell: peer => `<td class="fit num">${formatCredits(peer.served)}</td>` },
  { key: 'used', label: 'Used', head: 'fit num', title: 'Credits for the work this peer did for you', sort: peer => peer.used, cell: peer => `<td class="fit num">${formatCredits(peer.used)}</td>` },
  {
    key: 'ratio', label: 'Share served', head: 'fit wide', sort: peer => (peer.served + peer.used ? peer.served / (peer.served + peer.used) : -1),
    cell: peer => {
      const exchanged = peer.served + peer.used;
      if (!exchanged) return '<td class="fit wide muted">—</td>';
      return `<td class="fit wide"><span class="bar"><i style="width:${(peer.served / exchanged) * 100}%"></i></span></td>`;
    },
  },
  {
    key: 'standing', label: 'Standing', head: 'fit num', title: 'Credits it earned by serving you, or a peer that served you, less what you served it', sort: peer => peer.standing,
    cell: peer => {
      const unsigned = peer.unsigned_receipts ? ` data-tone="err" title="${plural(peer.unsigned_receipts, 'receipt')} in a row left unsigned"` : '';
      return `<td class="fit num"><span class="standing"${unsigned}>${fmtSigned(peer.standing)}</span></td>`;
    },
  },
  { key: 'credit', label: 'Credit left', head: 'fit num wide', title: 'Credits your node would extend it right now', sort: peer => peer.credit, cell: peer => `<td class="fit num wide">${formatCredits(peer.credit)}</td>` },
  { key: 'prepaid', label: 'Prepaid', head: 'fit num wide', title: 'Credits it bought from you with a payment and has not used yet', sort: peer => peer.prepaid, cell: peer => `<td class="fit num wide">${formatCredits(peer.prepaid)}</td>` },
  { key: 'success', label: 'Success', head: 'fit num wide', title: 'Share of your recent requests this peer answered', sort: peer => peer.success_rate ?? -1, cell: peer => `<td class="fit num wide">${fmtRate(peer.success_rate)}</td>` },
  { key: 'speed', label: 'Speed', head: 'fit num wide', title: 'Tokens per second over its recent answers', sort: peer => peer.tokens_per_second ?? -1, cell: peer => `<td class="fit num wide">${fmtSpeed(peer.tokens_per_second)}</td>` },
  { key: 'latency', label: 'First token', head: 'fit num wide', title: 'The middle of its recent waits for a first token, from your request', sort: peer => peer.first_token_ms ?? Infinity, cell: peer => `<td class="fit num wide">${fmtSeconds(peer.first_token_ms)}</td>` },
  { key: 'found_by', label: 'Found by', head: 'fit wide', title: 'How your node came to be connected to this peer', sort: peer => FOUND_BY[peer.found_by] ?? '', cell: peer => `<td class="fit wide">${esc(FOUND_BY[peer.found_by] ?? peer.found_by ?? '—')}</td>` },
  { key: 'connection', label: 'Connection', head: 'fit wide', title: 'Whether your traffic with this peer goes straight to it or through a relay', sort: peer => peer.connection?.kind ?? '', cell: peer => connectionCell(peer.connection) },
];

const PEER_VIEW_KEY = 'sidecar_peers_view';
const DEFAULT_PEER_COLUMNS = ['peer', 'hardware', 'models', 'served', 'used', 'ratio', 'standing', 'speed', 'connection'];
const PEER_DESCENDING_FIRST = new Set(['hardware', 'served', 'used', 'ratio', 'standing', 'credit', 'prepaid', 'success', 'speed', 'models']);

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
  if (!column) return peers;
  const direction = peerView.descending ? -1 : 1;
  return [...peers].sort((a, b) => direction * compareValues(column.sort(a), column.sort(b)));
}

function renderPeerColumns() {
  part('peers-columns').html = shownPeerColumns().map(column => {
    const order = peerView.sort !== column.key ? 'none' : peerView.descending ? 'descending' : 'ascending';
    return `<th class="${column.head ?? ''}" aria-sort="${order}"${column.title ? ` title="${column.title}"` : ''}><button type="button" class="sort" data-peer-sort="${column.key}">${column.label}</button></th>`;
  }).join('') + '<th class="col-gear"><button type="button" id="peers-col-gear" title="Choose columns" aria-label="Choose peer columns">⚙</button></th>';
}

let peerColumnMenuOpener = '';

function showPeerColumnMenu(x, y, column = '') {
  closeAllMenus();
  peerColumnMenuOpener = column;
  const menu = $('peer-column-menu');
  menu.innerHTML = PEER_COLUMNS.map(col => `<label><input type="checkbox" data-peer-column="${col.key}"${shownPeerColumns().includes(col) ? ' checked' : ''}${col.always ? ' disabled' : ''}><span>${col.label}</span></label>`).join('')
    + '<div class="ctx-sep"></div><button type="button" class="ctx-item" data-reset-peer-columns>Reset to default columns</button>';
  menu.hidden = false;
  menu.style.left = `${Math.max(4, Math.min(x, innerWidth - menu.offsetWidth - 4))}px`;
  menu.style.top = `${Math.max(4, Math.min(y, innerHeight - menu.offsetHeight - 4))}px`;
  menu.querySelector('input:not([disabled])')?.focus();
}

function hidePeerColumnMenu(restoreFocus = false) {
  if ($('peer-column-menu').hidden) return;
  $('peer-column-menu').hidden = true;
  if (restoreFocus) ($('peers-head').querySelector(`[data-peer-sort="${peerColumnMenuOpener}"]`) ?? $('peers-head').querySelector('[data-peer-sort]'))?.focus();
}

$('peers-head').addEventListener('click', e => {
  if (e.target.closest('#peers-col-gear')) {
    const { right, bottom } = e.target.closest('#peers-col-gear').getBoundingClientRect();
    return showPeerColumnMenu(right - 180, bottom + 2, 'peer');
  }
  const key = e.target.closest('[data-peer-sort]')?.dataset.peerSort;
  if (!key) return;
  const descending = peerView.sort === key ? !peerView.descending : PEER_DESCENDING_FIRST.has(key);
  changePeerView({ sort: key, descending });
});
$('peers-head').addEventListener('contextmenu', e => {
  e.preventDefault();
  showPeerColumnMenu(e.clientX, e.clientY, e.target.closest('[data-peer-sort]')?.dataset.peerSort ?? '');
});
$('peers-head').addEventListener('keydown', e => {
  if (e.key !== 'ContextMenu' && !(e.shiftKey && e.key === 'F10')) return;
  e.preventDefault();
  const { left, bottom } = e.target.getBoundingClientRect();
  showPeerColumnMenu(left, bottom, e.target.dataset.peerSort ?? '');
});
$('peer-column-menu').addEventListener('change', e => {
  const key = e.target.dataset.peerColumn;
  if (!key) return;
  changePeerView({ columns: e.target.checked ? [...peerView.columns, key] : peerView.columns.filter(shown => shown !== key) });
});
$('peer-column-menu').addEventListener('click', e => {
  if (e.target.closest('[data-reset-peer-columns]')) {
    changePeerView({ columns: [...DEFAULT_PEER_COLUMNS], sort: null, descending: false });
    hidePeerColumnMenu(true);
  }
});

const selectedPeer = () => state?.peers.find(peer => peer.peer_id === selectedPeerId) ?? null;
const NO_PEER_SELECTION = '<p class="empty">Select a peer to inspect its models, connection, spot checks and exchanges.</p>';

const PEER_TABS = {
  general() {
    const peer = selectedPeer();
    if (!peer) return NO_PEER_SELECTION;
    const names = new Map(state.groups.map(group => [group.group_id, group.name]));
    const groups = peer.groups.map(id => names.get(id) ?? id).join(', ') || 'Public network only';
    const conn = !peer.connection ? 'No active path'
      : peer.connection.kind === 'direct' ? `Direct (${esc(peer.connection.address)})`
        : `Relayed via ${esc(peer.connection.relay)}`;
    const isPaired = (state.settings.own_machines ?? []).includes(peer.peer_id);
    const poolAction = isPaired
      ? `<span class="state" data-tone="ok">Paired</span> <button type="button" class="chat-action" data-pool-open>Open GPU Pool →</button>`
      : `<button type="button" class="btn btn-sm btn-primary" data-pool-peer="${esc(peer.peer_id)}">Pool GPUs with this peer</button>`;
    return facts([
      ['Peer', `${esc(peerName(peer))}`],
      ['Peer ID', `<span class="mono">${esc(peer.peer_id)}</span> <button class="chat-action" data-copy="${esc(peer.peer_id)}">Copy</button>`],
      ['Hardware', esc(peerHardwareText(peer) || 'Not advertising GPU')],
      ['Connection', conn],
      ['GPU Pool', poolAction],
      ['Found by', esc(FOUND_BY[peer.found_by] ?? peer.found_by)],
      ['Groups', esc(groups)],
      ['Served / Used', `${formatCredits(peer.served)} served · ${formatCredits(peer.used)} used (ratio units)`],
      ['Standing', `${fmtSigned(peer.standing)} ratio units`],
      ['Priority left here', `${formatCredits(peer.credit)}${peer.prepaid ? ` · ${formatCredits(peer.prepaid)} prepaid` : ''}`],
      ['Can spend there', peer.credit_to_spend !== null ? formatCredits(peer.credit_to_spend) : 'Not reported yet'],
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
    if (!models.length) return '<p class="empty">This peer is not offering any models right now.</p>';
    return `<table><thead><tr><th>Model</th><th class="fit">Quant</th><th class="fit num">Input / M</th><th class="fit num">Output / M</th><th class="fit num wide">Speed</th><th class="fit num wide">First token</th><th class="fit wide">Spot checks</th><th class="fit"></th></tr></thead><tbody>${models.map(model => {
      const offer = model.offers.find(o => o.peer_id === peer.peer_id);
      const canChat = Array.isArray(model.capabilities) ? model.capabilities.includes('chat') : model.capabilities?.chat !== false;
      return `<tr>
        <td title="${esc(nameText(model))}">${nameHtml(model)}</td>
        <td class="fit">${esc(quantText(model)) || '—'}</td>
        <td class="fit num">${formatCredits(offer.price.input)}</td>
        <td class="fit num">${formatCredits(offer.price.output)}</td>
        <td class="fit num wide">${fmtSpeed(offer.tokens_per_second)}</td>
        <td class="fit num wide">${fmtSeconds(offer.first_token_ms)}</td>
        <td class="fit wide">${offer.checks ? offerChecks(offer) : '<span class="muted">not checked</span>'}</td>
        <td class="fit">${canChat ? `<button type="button" class="btn btn-sm" data-peer-chat="${esc(model.model_id)}">▶ Chat</button>` : ''}</td>
      </tr>`;
    }).join('')}</tbody></table>`;
  },
  checks() {
    const peer = selectedPeer();
    if (!peer) return NO_PEER_SELECTION;
    if (!peer.spot_checks.length) return '<p class="empty">No spot checks recorded for this peer yet.</p>';
    return `<table><thead><tr><th>Model</th><th class="fit">Result</th><th class="fit num">Agreed / Probes</th><th class="fit num">Spent</th></tr></thead><tbody>${peer.spot_checks.map(check => `<tr>
      <td>${modelLabel(check.model_id)}</td>
      <td class="fit"><span class="state" data-tone="${check.failed ? 'err' : 'ok'}">${check.failed ? 'Failed (skipped)' : 'Passed'}</span></td>
      <td class="fit num">${check.agreed} / ${check.probes}</td>
      <td class="fit num">${creditsText(check.spent)}</td>
    </tr>`).join('')}</tbody></table>`;
  },
  exchanges() {
    const peer = selectedPeer();
    if (!peer) return NO_PEER_SELECTION;
    const rows = (state.activity?.rows ?? []).filter(row => row.peer_id === peer.peer_id).slice().reverse();
    if (!rows.length) return '<p class="empty">No receipted exchanges with this peer in the last 90 days.</p>';
    return `<table><thead><tr><th class="fit">Day (UTC)</th><th>Model</th><th class="fit num">Served ↑</th><th class="fit num">Used ↓</th></tr></thead><tbody>${rows.map(row => `<tr>
      <td class="fit">${esc(row.day)}</td>
      <td>${modelLabel(row.model_id)}</td>
      <td class="fit num">${formatCredits(row.served)}</td>
      <td class="fit num">${formatCredits(row.used)}</td>
    </tr>`).join('')}</tbody></table>`;
  },
};

function renderPeerSelection() {
  for (const row of $('peers-tbody').children) row.setAttribute('aria-selected', String(row.dataset.peerId === selectedPeerId));
  const peer = selectedPeer();
  const offered = peer ? servedBy(peer).length : 0;
  $('peer-models-tab').textContent = peer ? `Models offered (${offered})` : 'Models offered';
  for (const tab of $('peer-tabs').querySelectorAll('[role="tab"]')) {
    const selected = tab.dataset.tab === peerTab;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  part('peer-pane').html = PEER_TABS[peerTab]();
}

function renderPeers() {
  const q = peersQuery.trim().toLowerCase();
  const filtered = q ? state.peers.filter(peer => [
    peerName(peer),
    peer.peer_id,
    peerHardwareText(peer),
    servedBy(peer).map(nameText).join(' '),
    peer.connection?.kind ?? '',
    peer.connection?.relay ?? '',
  ].join(' ').toLowerCase().includes(q)) : state.peers;
  const rows = sortedPeers(filtered);
  if (!rows.some(peer => peer.peer_id === selectedPeerId)) selectedPeerId = rows[0]?.peer_id ?? '';
  renderPeerColumns();
  const columns = shownPeerColumns();
  part('peers-tbody').html = rows.map(peer => `<tr data-peer-id="${esc(peer.peer_id)}">${columns.map(col => col.cell(peer)).join('')}<td class="col-gear"></td></tr>`).join('');
  $('peers-empty').hidden = rows.length > 0;
  $('peers-empty').textContent = state.peers.length ? 'No peers match this filter.' : 'No peers yet. They appear here as your node finds them.';
  renderPeerSelection();
}

$('peers-tbody').addEventListener('click', e => {
  selectedPeerId = e.target.closest('tr[data-peer-id]')?.dataset.peerId ?? '';
  renderPeerSelection();
});
$('peers-tbody').addEventListener('keydown', e => {
  const rows = [...$('peers-tbody').querySelectorAll('tr[data-peer-id]')];
  if (!rows.length || (e.key !== 'ArrowDown' && e.key !== 'ArrowUp')) return;
  e.preventDefault();
  const at = rows.findIndex(r => r.dataset.peerId === selectedPeerId);
  const next = rows[e.key === 'ArrowDown' ? Math.min(rows.length - 1, at + 1) : Math.max(0, at === -1 ? 0 : at - 1)];
  selectedPeerId = next.dataset.peerId;
  renderPeerSelection();
  next.scrollIntoView({ block: 'nearest' });
});
$('peer-tabs').addEventListener('click', e => {
  const tab = e.target.closest('[data-tab]');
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
$('peer-pane').addEventListener('click', e => {
  const copy = e.target.closest('[data-copy]');
  if (copy) return copyText(copy, copy.dataset.copy);
  const chat = e.target.closest('[data-peer-chat]');
  if (chat) return chatWith(chat.dataset.peerChat);
  const poolPeer = e.target.closest('[data-pool-peer]');
  if (poolPeer) {
    pairDrawerOpen = true;
    switchView('pool');
    renderCluster();
    const sel = $('cluster-pair-peer');
    if (sel) sel.value = poolPeer.dataset.poolPeer;
    $('cluster-pair-code')?.focus();
    return;
  }
  if (e.target.closest('[data-pool-open]')) {
    switchView('pool');
  }
});

// How often the content check refused a peer, by what refused it. Counts only: the node keeps no flagged text to show.
const REFUSAL_CAUSES = {
  csam: 'by the built-in filter',
  blocked_term: 'by your blocked terms',
  moderation_model: 'by the safety model',
  moderation_failed: 'because the safety model gave no verdict',
};

function renderModeration() {
  const { error, refusals } = state.moderation;
  const counted = Object.entries(refusals).filter(([, count]) => count > 0);
  const total = counted.reduce((sum, [, count]) => sum + count, 0);
  const tally = total
    ? `Content check: ${plural(total, 'peer request')} refused since the node started (${counted.map(([category, count]) => `${count} ${REFUSAL_CAUSES[category]}`).join(', ')}).`
    : '';
  $('peers-alert').hidden = !error;
  part('peers-alert').html = error
    ? `<span class="state" data-tone="err">Serving paused by content check: ${esc(error)}</span><span class="spacer"></span><button type="button" class="btn btn-sm" data-fix-moderation>Fix in Sharing settings</button>`
    : '';
  $('moderation-note').hidden = !tally;
  part('moderation-note').html = tally;
}

$('peers-alert').addEventListener('click', e => {
  if (!e.target.closest('[data-fix-moderation]')) return;
  switchView('settings');
  showSettingsSection('sharing');
  $('s-moderation_model').focus();
});

let leaderboardView = { sort: 'rank', descending: false };

function renderLeaderboard() {
  const ranked = state.leaderboard.map((row, i) => ({
    ...row,
    rank: i + 1,
    label: peerName(row),
    reached: row.backed,
    used: row.consumed,
  }));
  const q = peersQuery.trim().toLowerCase();
  const filtered = q
    ? ranked.filter(row => row.label.toLowerCase().includes(q) || String(row.peer_id ?? '').toLowerCase().includes(q))
    : ranked;
  const sorted = sortedBy(filtered, LEADERBOARD_COLUMNS.find(c => c.key === leaderboardView.sort), leaderboardView.descending);
  part('leaderboard-columns').html = headerCells(LEADERBOARD_COLUMNS, leaderboardView, 'data-lb-sort');
  part('leaderboard-tbody').html = sorted.length
    ? sorted.map(row => `<tr${row.is_self ? ' data-self' : ''}>
      <td class="fit num">${row.rank}</td>
      <td>${esc(row.label)}${row.is_self ? '<span class="tag">you</span>' : ''}</td>
      <td class="fit num">${formatCredits(row.reached)}</td>
      <td class="fit num wide muted">${formatCredits(row.served)}</td>
      <td class="fit num wide muted">${formatCredits(row.used)}</td>
    </tr>`).join('')
    : `<tr><td colspan="5" class="muted" style="text-align:center;padding:18px">${q ? 'No peers match your filter.' : 'No leaderboard entries yet.'}</td></tr>`;
  $('leaderboard-note').textContent = state.leaderboard.length <= 1
    ? 'No peer has served you yet. Peers appear here once a request of yours is answered.'
    : `Ranked in ratio units by service that reached you (includes peers seen earlier, even if currently offline), from your ledger and ${plural(state.receipts_held, 'signed receipt')}.`;
}

$('leaderboard-head').addEventListener('click', e => {
  const key = e.target.closest('[data-lb-sort]')?.dataset.lbSort;
  if (!key) return;
  leaderboardView = nextSort(leaderboardView, key, LEADERBOARD_DESCENDING_FIRST);
  renderLeaderboard();
});

// ============================================================
// Activity
// ============================================================
// What the node earned and spent, added up in the page from the rows the node keeps (lib/activity.js).
let activityDays = DEFAULT_PERIOD;
let activityGroup = 'model';
const CHART_HEIGHT = 100;
const BAR_GAP = 0.2;

// Payments are kept as exact decimal amounts of the payment token (`usd` in the journal), and shown as such.
const usd = amount => formatTokenAmount(toBaseUnits(amount, TOKEN_DECIMALS));
const hasMoney = sums => sums.received_usd !== '0' || sums.paid_usd !== '0';
// A model as the page names it, with its exact id on hover; one no longer listed by the name it
// was asked for, else by the start of its id. HTML: names go through esc.
function modelLabel(modelId) {
  const known = allModels().find(model => model.model_id === modelId);
  const shortId = modelId ? modelId.slice(0, 8) : '';
  if (known) return `<span title="${esc(`${nameText(known)}. Model ID ${modelId}`)}">${esc(modelName(known).full)}</span> <span class="mono muted" style="font-size:11px">${esc(shortId)}</span>`;
  const wanted = state.wanted.find(model => model.model_id === modelId);
  if (wanted?.name) return `<span title="${esc(modelId)}">${esc(wanted.name)}</span> <span class="mono muted" style="font-size:11px">${esc(shortId)}</span>`;
  return `<span class="mono muted" title="Historical model ID: ${esc(modelId)}">${esc(modelId.slice(0, 12))}…</span>`;
}
const peerLabel = peerId => peerName(state.peers.find(peer => peer.peer_id === peerId) ?? { peer_id: peerId });

// Served above the line and used below it, one bar each per day. The bars stretch to the
// width; the scale is the busiest day, so a quiet period still shows its shape.
function activityChart(days) {
  const busiest = Math.max(...days.map(day => Math.max(day.served, day.used)));
  if (!busiest) {
    return `<p class="hint" style="padding:10px 0">No peer activity between ${days[0].day} and ${days.at(-1).day} (UTC). Credits served and used will appear here.</p>`;
  }
  const half = CHART_HEIGHT / 2;
  const bar = (i, value, up, kind, day) => {
    const height = (value / busiest) * half;
    return value ? `<rect class="${kind}" x="${i + BAR_GAP / 2}" y="${up ? half - height : half}" width="${1 - BAR_GAP}" height="${height}"><title>${day}: ${creditsText(value)} ${kind}</title></rect>` : '';
  };
  const bars = days.map((day, i) => bar(i, day.served, true, 'served', day.day) + bar(i, day.used, false, 'used', day.day)).join('');
  return `<svg viewBox="0 0 ${days.length} ${CHART_HEIGHT}" preserveAspectRatio="none" role="img" aria-label="Swarm ratio shared and used per day">
      <line class="axis" x1="0" x2="${days.length}" y1="${half}" y2="${half}"/>${bars}</svg>
    <div class="chart-legend"><span class="key served">Shared</span><span class="key used">Used</span><span class="spacer"></span><span>${days[0].day} to ${days.at(-1).day} (UTC) · busiest day ${formatCredits(busiest)}</span></div>`;
}

const ACTIVITY_GROUPS = {
  model: { title: 'Model', rows: summary => summary.by_model, label: row => modelLabel(row.model_id), money: false },
  peer: { title: 'Peer', rows: summary => summary.by_peer, label: row => esc(peerLabel(row.peer_id)), money: true },
  day: { title: 'Day (UTC)', rows: summary => summary.by_day.filter(day => day.served || day.used || hasMoney(day)).reverse(), label: row => row.day, money: true },
};

let activityView = { sort: 'served', descending: true };

function renderActivity() {
  if (currentView !== 'credits') return;
  const { activity, payments } = state;
  const summary = summarize(activity.rows, activityDays, Date.now());
  const { totals } = summary;
  // Money appears where payments are on or money has moved: otherwise it is a column of zeros.
  const money = payments.accepting || payments.paying || activity.rows.some(hasMoney);
  part('activity-periods').html = ACTIVITY_PERIODS.map(days => `<button type="button" data-days="${days}" aria-pressed="${days === activityDays}">${days} days</button>`).join('');
  $('activity-export').href = `/api/activity/export?days=${activityDays}`;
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
  for (const tab of $('activity-tabs').children) {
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
  const rows = sortedBy(rawRows, cols.find(c => c.key === activityView.sort), activityView.descending);
  part('activity-table').html = rows.length
    ? `<thead><tr>${headerCells(cols, activityView, 'data-act-sort')}</tr></thead>
      <tbody>${rows.map(row => `<tr><td>${group.label(row)}</td><td class="fit num">${formatCredits(row.served)}</td><td class="fit num">${formatCredits(row.used)}</td>${withMoney ? `<td class="fit num">${usd(row.received_usd)}</td><td class="fit num">${usd(row.paid_usd)}</td>` : ''}</tr>`).join('')}</tbody>`
    : '';
  const { ledger, receipted } = activity;
  const unreceipted = { served: ledger.served - receipted.served, used: ledger.used - receipted.used };
  $('activity-note').textContent = [
    rows.length ? '' : `Nothing shared or used in the last ${activityDays} days.`,
    money ? 'Swarm ratio is counted from signed receipts; optional USDC settlements appear once confirmed.' : 'Swarm ratio is counted from the receipts both sides signed.',
    unreceipted.served || unreceipted.used
      ? `Your ledger also holds ${formatCredits(unreceipted.served)} shared and ${formatCredits(unreceipted.used)} used that are on no receipt held here: a peer left it unsigned, or it is older than the receipts kept.`
      : '',
  ].filter(Boolean).join(' ');
}

$('activity-table').addEventListener('click', e => {
  const key = e.target.closest('[data-act-sort]')?.dataset.actSort;
  if (!key) return;
  activityView = nextSort(activityView, key, ACTIVITY_DESCENDING_FIRST);
  renderActivity();
});

$('activity-periods').addEventListener('click', e => {
  const days = Number(e.target.closest('[data-days]')?.dataset.days);
  if (!days) return;
  activityDays = days;
  renderActivity();
});
$('activity-tabs').addEventListener('click', e => {
  activityGroup = e.target.closest('[data-group]')?.dataset.group ?? activityGroup;
  renderActivity();
});
wireTablistKeys($('activity-tabs'), tab => {
  activityGroup = tab.dataset.group;
  renderActivity();
});

// ============================================================
// Chat
// ============================================================
const CONVERSATIONS_KEY = 'sidecar_conversations';
const LEGACY_HISTORY_KEY = 'mt_chat_history';
const COPIED_NOTICE_MS = 1500;
const NO_MODEL_NOTICE = 'No model can answer yet. Add an engine, or wait for a peer that serves one.';
const SAMPLE_PROMPTS = [
  'Explain quantum computing in simple terms',
  'Write a short poem about the ocean',
  'What are the pros and cons of remote work?',
  'Help me brainstorm a creative project idea',
];

const chats = restoreConversations(storage.read(CONVERSATIONS_KEY, null), storage.read(LEGACY_HISTORY_KEY, null));
// The reply being written in each busy conversation, by conversation id: aborting it stops the reply.
const inFlight = new Map();
// The row of the list being renamed or waiting for its delete to be confirmed: { id, mode }.
let rowEdit = null;
let editingLastMessage = false;
// Whether the newest text is in view. A reader who has scrolled up is left where they are.
let pinnedToEnd = true;

const currentChat = () => chats.conversations.find(c => c.id === chats.current);
const lastUserIndex = conversation => conversation.messages.findLastIndex(m => m.role === 'user');

function saveChats() {
  trimConversations(chats);
  storage.write(CONVERSATIONS_KEY, chats);
}

saveChats();
// The old single history goes only once the conversation made from it is safely stored.
if (storage.read(CONVERSATIONS_KEY, null)) localStorage.removeItem(LEGACY_HISTORY_KEY);
// A reply still arriving when the page closes is kept as far as it got.
addEventListener('pagehide', saveChats);

// --- The list of conversations ---
function renderConversations() {
  $('conversations').innerHTML = chats.conversations.map(conversation => {
    const title = esc(conversationTitle(conversation));
    const current = conversation.id === chats.current;
    const edit = rowEdit?.id === conversation.id ? rowEdit.mode : 'none';
    const row = {
      none: `<button class="conversation-open" data-act="open" aria-current="${current}">${title}</button>
        <button class="chat-icon" data-act="rename" title="Rename" aria-label="Rename ${title}">✎</button>
        <button class="chat-icon" data-act="confirm" title="Delete" aria-label="Delete ${title}">✕</button>`,
      rename: `<input value="${title}" maxlength="80" aria-label="Name of this conversation">`,
      delete: `<span>Delete?</span>
        <button class="btn chat-danger" data-act="delete" aria-label="Delete ${title} for good">Delete</button>
        <button class="btn" data-act="keep" aria-label="Keep ${title}">Keep</button>`,
    }[edit];
    return `<li class="conversation" data-id="${esc(conversation.id)}"${current ? ' data-current' : ''}${inFlight.has(conversation.id) ? ' data-busy' : ''}>${row}</li>`;
  }).join('');
}

// Redraws the list with one row in `mode` (`rename`, `delete` or `none`) and moves the keyboard to `focus` in it.
function editRow(id, mode, focus) {
  rowEdit = mode === 'none' ? null : { id, mode };
  renderConversations();
  const target = $('conversations').querySelector(`[data-id="${CSS.escape(id)}"] ${focus}`);
  target.focus();
  if (mode === 'rename') target.select();
}

function showConversationList(open) {
  $('chat-list').classList.toggle('open', open);
  $('chat-list-toggle').setAttribute('aria-expanded', String(open));
}

function openConversation(id) {
  chats.current = id;
  rowEdit = null;
  editingLastMessage = false;
  pinnedToEnd = true;
  saveChats();
  showConversationList(false);
  renderChat();
}

const CONVERSATION_ACTIONS = {
  open: conversation => openConversation(conversation.id),
  rename: conversation => editRow(conversation.id, 'rename', 'input'),
  confirm: conversation => editRow(conversation.id, 'delete', '[data-act="keep"]'),
  keep: conversation => editRow(conversation.id, 'none', '[data-act="confirm"]'),
  delete(conversation) {
    inFlight.get(conversation.id)?.abort();
    chats.conversations.splice(chats.conversations.indexOf(conversation), 1);
    if (!chats.conversations.length) chats.conversations.push(newConversation(conversation));
    openConversation(currentChat()?.id ?? chats.conversations[0].id);
    $('conversations').querySelector('[aria-current="true"]').focus();
  },
};

// An empty name goes back to the start of the first message.
function storeName(input) {
  chats.conversations.find(c => c.id === rowEdit.id).title = input.value.trim();
  saveChats();
}

$('conversations').addEventListener('click', e => {
  const action = CONVERSATION_ACTIONS[e.target.closest('[data-act]')?.dataset.act];
  const id = e.target.closest('[data-id]')?.dataset.id;
  if (action) action(chats.conversations.find(c => c.id === id));
});
$('conversations').addEventListener('keydown', e => {
  if (!rowEdit || (e.key !== 'Enter' && e.key !== 'Escape')) return;
  // Enter on a button of the delete question presses that button, as anywhere else.
  if (rowEdit.mode === 'delete' && e.key === 'Enter') return;
  if (rowEdit.mode === 'rename' && e.key === 'Enter') storeName(e.target);
  editRow(rowEdit.id, 'none', '[data-act="open"]');
  e.preventDefault();
  // Escape here ends the edit and nothing more: the list stays open.
  e.stopPropagation();
});
// Leaving the field keeps the name, and leaves the keyboard wherever it went.
$('conversations').addEventListener('focusout', e => {
  if (rowEdit?.mode !== 'rename' || !e.target.matches('input')) return;
  storeName(e.target);
  rowEdit = null;
  renderConversations();
});
$('chat-new').addEventListener('click', () => {
  const open = currentChat();
  // A conversation nothing was said in yet is the new one already.
  if (open.messages.length) {
    chats.conversations.unshift(newConversation(open));
    openConversation(chats.conversations[0].id);
  }
  showConversationList(false);
  $('chat-prompt').focus();
});
$('chat-list-toggle').addEventListener('click', () => {
  if (matchMedia('(max-width: 700px)').matches) showConversationList(!$('chat-list').classList.contains('open'));
  else {
    const collapsed = $('chat-list').classList.toggle('collapsed');
    $('chat-list-toggle').setAttribute('aria-expanded', String(!collapsed));
  }
});

// --- Messages ---
const chatNote = (tone, text, title = '') => `<span class="state chat-note" data-tone="${tone}"${title && ` title="${esc(title)}"`}>${esc(text)}</span>`;

// Who answered a reply and how it went, from the reply's own figures: its speed and its wait
// for a first token where they were measured (replies kept from before they were are without
// them), and for a peer what it cost. The name of the model that answered (`model`, null for a
// reply kept from before it was), and a peer's price, are in its title.
function answerNote(answer, model) {
  const toks = Number(answer.completion_tokens ?? answer.usage?.completion_tokens ?? 0);
  const figures = [
    toks > 0 && `${toks.toLocaleString()} ${toks === 1 ? 'token' : 'tokens'}`,
    answer.tokens_per_second != null && fmtSpeed(answer.tokens_per_second),
    answer.first_token_ms != null && `first token ${fmtSeconds(answer.first_token_ms)}`,
  ];
  if (answer.mode === 'local') {
    // A reply can be drawn before the node's first state arrives, or be kept from before replies named their model.
    const own = state && answer.model_id && allModels().find(candidate => candidate.local && candidate.model_id === answer.model_id);
    return chatNote('ok', [`Answered by ${own ? placeOf(own) : 'your engine'}`, ...figures].filter(Boolean).join(' · '), model);
  }
  const who = `Answered by ${peerName({ nickname: answer.nickname, peer_id: answer.peer })}`;
  // A reply kept from before credit took its present size has no `cost`, and its figure in the old unit is not shown.
  const cost = answer.cost != null && creditsText(answer.cost);
  const title = [model, `${cost ? `${cost} for prompt and reply, ` : ''}at ${priceText(answer.price)} per million tokens`].filter(Boolean).join(': ');
  return chatNote('peer', [who, ...figures, cost].filter(Boolean).join(' · '), title);
}

// The model that wrote a reply, as the page shows it, with the id it was served as (`served`,
// what the reply itself names). A model no longer listed is named by that id alone.
function answeredModel(answer, served) {
  const known = state && answer.model_id && allModels().find(model => model.model_id === answer.model_id);
  if (!known) return served;
  const { full } = modelName(known);
  return full === served || !served ? full : `${full}, served as ${served}`;
}

// The notes under a reply: who answered it and how, and how it ended if it did not finish.
// Empty for any other message.
function replyNotes({ answered_by: answer, model_name: model, truncated, stopped }) {
  const answered = answer ? answerNote(answer, answeredModel(answer, model ?? '')) : '';
  return answered
    + (truncated ? chatNote('err', 'Cut short: the reply stopped before it was finished') : '')
    + (stopped ? chatNote('', 'Stopped') : '');
}

const MESSAGE_LABELS = { user: 'You', assistant: 'Reply', error: 'Notice' };

function messageHtml(conversation, message, index) {
  const idle = !inFlight.has(conversation.id);
  const lastUser = lastUserIndex(conversation);
  const closes = index === conversation.messages.length - 1 && message.role !== 'user' && lastUser !== -1;
  const actions = [
    message.role === 'assistant' && message.content && !message.pending && ['copy', 'Copy'],
    closes && idle && spentThinking(message) && ['retry-longer', `Retry with ${2 * message.max_tokens} tokens`],
    closes && idle && spentThinking(message) && ['retry-without-thinking', 'Retry without thinking'],
    closes && idle && message.retry_max_tokens && ['retry-shorter', `Retry with ${message.retry_max_tokens.toLocaleString()} tokens`],
    closes && idle && message.short_of_credit && ['earn-credit', 'How to earn credit'],
    closes && idle && !message.retry_max_tokens && ['regenerate', message.role === 'error' ? 'Try again' : 'Regenerate'],
    index === lastUser && idle && ['edit', 'Edit'],
  ].filter(Boolean).map(([act, label]) => `<button class="chat-action" data-act="${act}">${label}</button>`).join('');
  const bubble = message.role === 'assistant'
    ? '<details class="chat-thinking" hidden><summary>Thinking</summary><div class="chat-thinking-text"></div></details><div class="chat-bubble assistant md"></div>'
    : `<div class="chat-bubble ${message.role}">${esc(message.content)}</div>`;
  const liveNote = message.role === 'assistant' && message.pending && message.live_tokens > 0
    ? chatNote('peer', `${message.live_tokens.toLocaleString()} ${message.live_tokens === 1 ? 'token' : 'tokens'}${message.live_tps ? ` · ${fmtSpeed(message.live_tps)}` : ''}`)
    : '';
  const meta = liveNote + replyNotes(message) + actions;
  const metaHtml = message.role === 'assistant'
    ? `<div class="chat-meta"${meta ? '' : ' hidden'}>${meta}</div>`
    : (meta && `<div class="chat-meta">${meta}</div>`);
  return `<article class="chat-message ${message.role}" data-index="${index}" aria-label="${MESSAGE_LABELS[message.role]}">${bubble}${metaHtml}</article>`;
}

// What each reply's bubble shows now, block by block.
const drawnBlocks = new WeakMap();

// A reply that reached its token limit while the model was still thinking, with no answer to show.
const spentThinking = message => message.role === 'assistant' && !message.pending && !message.content && Boolean(message.reasoning) && message.finish_reason === 'length';

const emptyReply = message => (spentThinking(message)
  ? `The model used all ${message.max_tokens} tokens thinking and gave no answer. Raise Max tokens or turn thinking off.`
  : 'No text in this reply');

// Draws a reply: its reasoning in the collapsed Thinking section above it, which grows while
// open, and its Markdown, replacing only the blocks that changed: while a reply is arriving its
// finished paragraphs and code blocks stay put, selection and scroll included.
function drawReply(article, message) {
  const thinking = article.querySelector('.chat-thinking');
  thinking.hidden = !message.reasoning;
  thinking.querySelector('.chat-thinking-text').textContent = message.reasoning ?? '';
  const bubble = article.querySelector('.chat-bubble');
  const blocks = message.content ? markdownBlocks(message.content) : [`<p class="muted">${message.pending ? (message.thinking === false ? 'Generating…' : 'Thinking…') : esc(emptyReply(message))}</p>`];
  const drawn = drawnBlocks.get(bubble) ?? [];
  blocks.forEach((html, index) => {
    if (drawn[index] === html) return;
    const holder = document.createElement('template');
    holder.innerHTML = html;
    if (bubble.children[index]) bubble.children[index].replaceWith(holder.content);
    else bubble.append(holder.content);
  });
  while (bubble.children.length > blocks.length) bubble.lastElementChild.remove();
  drawnBlocks.set(bubble, blocks);
  if (message.pending && message.live_tokens > 0) {
    const metaEl = article.querySelector('.chat-meta');
    if (metaEl) {
      metaEl.hidden = false;
      metaEl.innerHTML = chatNote('peer', `${message.live_tokens.toLocaleString()} ${message.live_tokens === 1 ? 'token' : 'tokens'}${message.live_tps ? ` · ${fmtSpeed(message.live_tps)}` : ''}`);
    }
  }
}

function followNewText() {
  if (pinnedToEnd) $('chat-messages').scrollTop = $('chat-messages').scrollHeight;
}

// The models of this device, one per name: sharing is chosen by name.
const localModels = () => [...new Map(state.engines.flatMap(engine => engine.models).map(model => [model.name, model])).values()];

// Set once the owner has confirmed what to share, even nothing, so that the choice is not asked for again.
const SHARE_CHOSEN_KEY = 'sidecar_share_chosen';

// The steps from a new node to one that serves peers and is served by them, from what the node
// says now: each `done`, the first that is not `now`, and the rest `todo`.
function setupSteps() {
  const engines = state.engines.filter(engine => !engine.error);
  const managedInstalled = Boolean(state.managed_engine?.installed);
  const models = localModels();
  const shared = models.filter(model => model.share_requested || model.shared);
  const steps = [
    {
      key: 'engine',
      title: engines.length ? 'Connect an engine' : managedInstalled ? 'Download a model' : 'Connect an engine',
      done: engines.length > 0,
      action: managedInstalled ? ['setup-discover', 'Get Models'] : ['setup-engine', 'Set up engine'],
      text: engines.length
        ? `${plural(engines.length, 'engine')} connected, with ${plural(models.length, 'model')}.`
        : managedInstalled
          ? 'llama-server is installed on this device, with no model running yet. Download a model to start chatting.'
          : 'None found on this device. Start llama-server, mlx_lm.server, vLLM, radiance, LM Studio, or any OpenAI-compatible engine.',
    },
    {
      key: 'share', title: 'Choose what to share', done: shared.length > 0 || storage.read(SHARE_CHOSEN_KEY, false), action: models.length ? ['setup-share', 'Choose'] : null,
      text: shared.length ? `${plural(shared.length, 'model')} shared. Serving peers is how you build your swarm ratio.` : 'Every model is private until you share it. Serving peers is how you build your swarm ratio.',
    },
    {
      key: 'peers', title: 'Meet peers', done: state.peers.length > 0, action: null,
      text: state.peers.length ? `Connected to ${plural(state.peers.length, 'peer')}.` : 'Looking for peers. Your node finds them by itself.',
    },
  ];
  const next = steps.findIndex(step => !step.done);
  return steps.map((step, index) => ({ ...step, state: step.done ? 'done' : index === next ? 'now' : 'todo' }));
}

function setupPanel(steps) {
  const offered = state.network_models.length;
  const intro = offered
    ? `You can already chat with the ${plural(offered, 'model')} peers share. Share a model of your own to build your swarm ratio.`
    : 'µSwarm answers with models on this device or on your peers\' machines, guided by your BitTorrent-style swarm ratio.';
  return `<div class="setup" id="setup">
      <div class="setup-head"><h2>Set up your node</h2><p class="hint">${intro}</p></div>
      ${steps.map((step, index) => `<div class="setup-step" data-step="${step.key}" data-state="${step.state}">
        <span class="step-mark" aria-hidden="true">${step.state === 'done' ? '✓' : index + 1}</span>
        <div><strong>${step.title}</strong><span class="hint">${esc(step.text)}</span></div>
        ${step.action && !step.done ? `<button class="btn${step.state === 'now' ? ' btn-primary' : ''}" data-setup="${step.action[0]}">${step.action[1]}</button>` : ''}
      </div>`).join('')}
    </div>`;
}

// An empty conversation: 1-click Quick-Start when no model is ready yet, live GPU Pool progress
// while starting/waiting, and sample prompts the instant a model can answer.
function emptyChat() {
  const models = chatModels();
  if (models.length) {
    const prompts = `<div class="sample-prompts">${SAMPLE_PROMPTS.map(p => `<button class="sample-prompt">${esc(p)}</button>`).join('')}</div>`;
    return `<div class="chat-welcome">
      <h2>What would you like to ask?</h2>
      <p>Type a message below — or pick a prompt to get started.</p>
      ${prompts}
    </div>`;
  }
  const pipe = state?.pipeline;
  const sysGb = Number(pipe?.system_memory_gb || 0);
  const fastRepo = sysGb >= 24 ? 'Qwen/Qwen3-8B' : 'Qwen/Qwen3-4B';
  const fastLabel = sysGb >= 24 ? 'Qwen3 8B' : 'Qwen3 4B';
  const fastHint = sysGb >= 24 ? 'Fits right on this device (~5 GB) · Fast & 100% private.' : 'Lightweight & fast right on this device (~3 GB) · 100% private.';
  let liveBanner = '';
  if (pipe?.status === 'starting') {
    const st = pipe.starting;
    const sp = st?.progress;
    const detail = sp && sp.total_files > 0
      ? `Downloading ${sp.label || 'shards'} ${sp.done_files}/${sp.total_files}${sp.bytes_done > 0 ? ` · ${fmtSize(sp.bytes_done)}` : ''}${sp.bps > 0 ? ` (${fmtSize(sp.bps)}/s)` : ''} — chat unlocks automatically when ready.`
      : st?.phase === 'loading'
        ? 'Loading model layers onto GPUs — ready in seconds…'
        : 'Connecting GPUs and preparing model layers…';
    liveBanner = `<div class="quickstart-live">
      <div class="quickstart-live-main">
        <strong>Starting ${esc(poolModelDisplayName(st?.model || pipe.model || 'model'))}…</strong>
        <span>${esc(detail)}</span>
      </div>
      <button type="button" class="btn btn-sm" data-setup="setup-pool">View GPU Pool</button>
    </div>`;
  } else if (pipe?.status === 'waiting' && pipe.waiting) {
    liveBanner = `<div class="quickstart-live">
      <div class="quickstart-live-main">
        <strong>Waiting for swarm GPUs for ${esc(poolModelDisplayName(pipe.waiting.model))}</strong>
        <span>Holding ${pipe.waiting.local_gb}/${pipe.waiting.needed_gb} GB locally. Starts automatically when a peer joins — or start a local model below right now.</span>
      </div>
      <button type="button" class="btn btn-sm" data-setup="setup-pool">View GPU Pool</button>
    </div>`;
  }
  return `<div class="quickstart-wrap">
    <div class="quickstart-head">
      <h2>Start chatting in one click</h2>
      <p>Pick a model to run right now — µSwarm downloads only what you need and keeps your prompts private on this device.</p>
    </div>
    ${liveBanner}
    <div class="quickstart-grid">
      <div class="quickstart-card">
        <span class="quickstart-tag">Runs on this device</span>
        <strong>${esc(fastLabel)}</strong>
        <p>${esc(fastHint)}</p>
        <button type="button" class="btn btn-primary btn-sm" data-quick-start="${esc(fastRepo)}" data-quick-swarm="auto">▶ Start &amp; Chat</button>
      </div>
      <div class="quickstart-card">
        <span class="quickstart-tag">Shared GPU Pool · Prompts local</span>
        <strong>Qwen4 35B MoE</strong>
        <p>Flagship coding &amp; reasoning model. Keeps first &amp; last layers on your device while pooling idle swarm GPUs.</p>
        <button type="button" class="btn btn-sm" data-quick-start="Qwen/Qwen4-35B-A3B-FP8" data-quick-swarm="auto">▶ Start on Swarm</button>
      </div>
      <div class="quickstart-card">
        <span class="quickstart-tag">BitTorrent &amp; Hugging Face</span>
        <strong>Browse or Open Magnet</strong>
        <p>Search 139,000+ open-weight models or paste any <code>magnet:?</code> link to download verified weights P2P.</p>
        <div class="inline">
          <button type="button" class="btn btn-sm" data-setup="setup-discover">Browse Models</button>
          <button type="button" class="btn btn-sm" data-quick-magnet="1">Paste Magnet…</button>
        </div>
      </div>
    </div>
  </div>`;
}

// The empty chat follows the node's state; a conversation with messages is drawn as they change.
function renderSetup() {
  if (!currentChat().messages.length) renderChatMessages();
}

function renderChatMessages() {
  const conversation = currentChat();
  const container = $('chat-messages');
  if (!conversation.messages.length) {
    part('chat-messages').html = emptyChat();
    return;
  }
  drawnParts.delete('chat-messages');
  container.innerHTML = conversation.messages.map((message, index) => messageHtml(conversation, message, index)).join('');
  for (const article of container.querySelectorAll('.chat-message.assistant')) drawReply(article, conversation.messages[article.dataset.index]);
  followNewText();
}

// Send gives way to Stop only while the open conversation is being answered.
function renderComposer() {
  const busy = inFlight.has(chats.current);
  $('chat-send').hidden = busy;
  $('chat-stop').hidden = !busy;
  $('chat-editing').hidden = !editingLastMessage;
}

// Whether the open conversation lets a thinking model think; conversations from before the switch do.
function renderThinkingSwitch() {
  $('chat-thinking').checked = currentChat().thinking !== false;
}

function renderSystemPrompt() {
  const { system } = currentChat();
  if ($('chat-system').value !== system) $('chat-system').value = system;
  $('chat-system-toggle').toggleAttribute('data-set', system.trim() !== '');
}

function renderChat() {
  renderConversations();
  renderSystemPrompt();
  renderThinkingSwitch();
  renderChatMessages();
  renderComposer();
  if (state) renderModelPicker();
}

// Stores a conversation that changed and redraws what shows it.
function conversationChanged(conversation) {
  saveChats();
  // A row being renamed is left alone: redrawing the list would throw away what was typed.
  if (!rowEdit) renderConversations();
  if (conversation !== currentChat()) return;
  renderChatMessages();
  renderComposer();
}

// --- The model ---
// What a conversation talks to, out of the models and listings that can answer.
const chatModel = (conversation = currentChat()) => conversationModel(conversation, chatTargets());

// The routes the node offers by name; Balanced, the node's own order, is sending none.
const ROUTE_NAMES = { price: 'Cheapest', throughput: 'Fastest', latency: 'Quickest first token' };

const bitsText = bits => `${Number(bits.toFixed(1))}-bit or more`;

// What the picker says of a listing: how many copies, where it is answered, and the least precision asked for.
const listingMeta = (listing, least) => [
  `Any of ${listing.copies.length} copies`,
  listing.local ? 'yours first' : plural(listing.providers, 'peer'),
  least !== undefined && bitsText(least),
].filter(Boolean).join(' · ');

// Lists everything that can answer, listings of several copies first, and reports the state of
// the open conversation's choice, with the route it asks for where peers answer it.
function renderModelPicker() {
  const conversation = currentChat();
  const models = chatModels();
  const selected = chatModel();
  $('chat-model-name').textContent = selected ? shownName(selected).title : 'No model yet';
  $('chat-model').title = selected ? nameText(selected) : '';

  const option = (m, meta) => `<button type="button" class="picker-option" role="option" data-model-id="${esc(m.model_id)}" aria-selected="${m.model_id === selected?.model_id}" title="${esc(nameText(m))}">
      <span class="picker-name">${nameHtml(m)}</span>
      <span class="picker-meta">${esc(meta)}</span>
    </button>`;
  const isPooledModel = m => Boolean(state?.pipeline?.status === 'running' && m.local && (m.engine_url === state.pipeline.url || (state.pipeline.model && m.name === state.pipeline.model)));
  const privacyBadge = m => {
    if (!m) return '';
    if (isPooledModel(m)) return state.pipeline?.shielded ? '⚡ Pooled · Prompts local' : '⚡ Pooled';
    return m.local ? '🔒 Local' : '🌐 Peer';
  };
  const fileMeta = m => [privacyBadge(m), formatOf(m), fmtSize(m.file_bytes), !m.verified && 'not verified', ...(m.local ? [shareState(m).text] : [m.source, `${priceText(m.price)} per M`])].filter(Boolean).join(' · ');
  const group = (title, list, meta) => (list.length ? `<h3>${esc(title)}</h3>${list.map(m => option(m, meta(m))).join('')}` : '');
  part('model-menu').html = group('Any copy', chatListings(), listing => listingMeta(listing, leastBits.get(listing.model_id)))
    + [...new Set(models.filter(model => model.local).map(placeOf))].map(place => group(`On ${place}`, models.filter(model => model.local && placeOf(model) === place), fileMeta)).join('')
    + group('On the network', models.filter(model => !model.local), fileMeta)
    || `<p class="picker-empty">${NO_MODEL_NOTICE}</p>`;

  const where = !selected
    ? (state.managed_engine?.installed ? 'llama-server installed · no model running yet' : 'No engine or peer serves a model')
    : selected.local ? `${privacyBadge(selected)} · ${selected.listing ? 'your machines' : placeOf(selected)}` : `🌐 Through ${selected.listing ? plural(selected.providers, 'peer') : selected.source}`;
  const servedAs = selected && shownName(selected).served_as;
  $('chat-status').textContent = [where, servedAs && !isFsPath(servedAs) && servedAs, selected?.listing && conversation.min_bits_per_weight !== undefined && bitsText(conversation.min_bits_per_weight)].filter(Boolean).join(' · ');
  $('chat-status').dataset.tone = selected ? (selected.local ? 'ok' : 'peer') : '';

  part('chat-route').html = ['<option value="">Balanced</option>', ...state.route_sorts.map(sort => `<option value="${esc(sort)}">${esc(ROUTE_NAMES[sort] ?? sort)}</option>`)].join('');
  $('chat-route').value = state.route_sorts.includes(conversation.route) ? conversation.route : '';
  // A model on this device answers here first, whatever the route: there is no peer to choose.
  const here = !selected || selected.local;
  $('chat-route').disabled = here;
  $('chat-route').parentElement.hidden = here;
  $('chat-route').title = here ? 'Answered by your own engine: no peer is chosen' : 'How the peer that answers is chosen';
}

// Has the open conversation talk to a model or a listing (`target`, its id). A listing is asked
// for at the least precision chosen for it in the Models view, if any.
function selectChatModel(target) {
  if (!target) return;
  const conversation = currentChat();
  const entry = isListingId(target)
    ? [...state.local_listings, ...state.network_listings].find(listing => listing.listing_id === target)
    : allModels().find(model => model.model_id === target);
  if (!entry) return;
  Object.assign(conversation, { model_id: target, model_name: entry.name });
  if (isListingId(target) && leastBits.has(target)) conversation.min_bits_per_weight = leastBits.get(target);
  else delete conversation.min_bits_per_weight;
  saveChats();
  renderModelPicker();
}

function showModelMenu(open) {
  $('model-menu').hidden = !open;
  $('chat-model').setAttribute('aria-expanded', String(open));
}

function sanitizeMaxTokens() {
  const field = $('chat-max-tokens');
  if (!field) return 2048;
  const rawMax = Math.floor(Number(field.value));
  const maxTokens = Number.isFinite(rawMax) && rawMax >= 1 ? rawMax : 2048;
  if (String(maxTokens) !== field.value) field.value = String(maxTokens);
  return maxTokens;
}

$('chat-model').addEventListener('click', () => showModelMenu($('model-menu').hidden));
$('chat-max-tokens').addEventListener('change', sanitizeMaxTokens);
$('chat-max-tokens').addEventListener('blur', sanitizeMaxTokens);
$('chat-options-btn').addEventListener('click', e => {
  e.stopPropagation();
  const pop = $('chat-options-pop');
  const nextHidden = !pop.hidden;
  if (nextHidden) sanitizeMaxTokens();
  pop.hidden = nextHidden;
  $('chat-options-btn').setAttribute('aria-expanded', String(!pop.hidden));
});
$('model-menu').addEventListener('click', e => {
  const option = e.target.closest('[data-model-id]');
  if (!option) return;
  showModelMenu(false);
  selectChatModel(option.dataset.modelId);
});
// The path is read as the click was made: a row that redrew itself has left the page by now.
document.addEventListener('click', e => {
  if (!e.target.closest('.picker')) showModelMenu(false);
  if (!e.target.closest('.composer-opt-wrap')) {
    if (!$('chat-options-pop').hidden) sanitizeMaxTokens();
    $('chat-options-pop').hidden = true;
    $('chat-options-btn').setAttribute('aria-expanded', 'false');
  }
  if (!e.target.closest('#column-menu, #models-col-gear')) hideColumnMenu(false);
  if (!e.target.closest('#peer-column-menu, #peers-col-gear')) hidePeerColumnMenu(false);
  if (!e.target.closest('#row-menu')) hideRowMenu(false);
  if (!e.target.closest('#pool-row-menu')) hidePoolRowMenu(false);
  if (!e.target.closest('.filter-pop')) closeFilterPopovers();
  if (!e.composedPath().some(el => el === $('chat-list') || el === $('chat-list-toggle'))) showConversationList(false);
});
document.addEventListener('pointerdown', e => {
  if (e.button !== 0) return;
  if (!e.target.closest('#row-menu')) hideRowMenu(false);
  if (!e.target.closest('#pool-row-menu')) hidePoolRowMenu(false);
  if (!e.target.closest('#column-menu, #models-col-gear')) hideColumnMenu(false);
  if (!e.target.closest('#peer-column-menu, #peers-col-gear')) hidePeerColumnMenu(false);
});
document.addEventListener('keydown', e => {
  if (e.key === '/' && (currentView === 'models' || currentView === 'peers' || currentView === 'discover') && !e.target.closest('input, textarea, select, [contenteditable]')) {
    e.preventDefault();
    const field = currentView === 'discover' ? $('discover-search') : $('list-search');
    field.focus();
    field.select();
  }
  if (((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'j') && ['models', 'peers', 'discover', 'swarms', 'pool'].includes(currentView)) {
    e.preventDefault();
    ({ models: modelsPaneControl, discover: discoverPaneControl, peers: peersPaneControl, swarms: swarmsPaneControl, pool: poolPaneControl })[currentView].toggle();
  }
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'n' && currentView === 'chat') {
    e.preventDefault();
    $('chat-new').click();
  }
  if (e.key !== 'Escape') return;
  showModelMenu(false);
  showConversationList(false);
  hideColumnMenu(true);
  hidePeerColumnMenu(true);
  hideRowMenu(true);
  hidePoolRowMenu(true);
  closeFilterPopovers();
});

// --- Asking and answering ---
// Asks the node for a streamed reply, calls `onPiece({ content, reasoning_content })` with each
// piece of the answer and of the model's reasoning as it arrives, and resolves to the node's
// account of who answered, with how the reply ended. Aborting `signal` hangs up, which stops the
// reply all the way down to the engine writing it.
async function streamChat(body, signal, onPiece) {
  const response = await fetch('/v1/chat/completions', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...body, stream: true, stream_options: { include_usage: true } }), signal,
  });
  if (!response.ok) {
    const { error } = await response.json();
    // Only a refusal for lack of credit says how long a reply the credit would hold, null when none.
    throw Object.assign(new Error(error.message), Object.hasOwn(error, 'retry_max_tokens') && { retryMaxTokens: error.retry_max_tokens });
  }
  let answer;
  let usage = null;
  let finish = null;
  let modelName = null;
  const tStart = performance.now();
  let firstAt = null;
  let estTokens = 0;
  for await (const chunk of sseEvents(response.body)) {
    const [choice] = chunk.choices ?? [];
    if (chunk.usage) usage = chunk.usage;
    const pieceText = `${choice?.delta?.content ?? ''}${choice?.delta?.reasoning_content ?? ''}`;
    if (pieceText) {
      const now = performance.now();
      if (firstAt === null) firstAt = now;
      estTokens += Math.max(1, Math.round(pieceText.length / 4));
      const decSec = Math.max(0.05, (now - firstAt) / 1000);
      const liveTps = estTokens >= 2 && (now - firstAt) >= 120 ? Number((estTokens / decSec).toFixed(1)) : null;
      onPiece({ ...choice.delta, live_tokens: estTokens, live_tps: liveTps });
    }
    finish = choice?.finish_reason ?? finish;
    answer = chunk.sidecar ?? answer;
    modelName = chunk.model ?? modelName;
  }
  if (!answer) throw new Error('The node closed the reply without saying who answered');
  const completionTokens = Number(usage?.completion_tokens ?? 0) || estTokens || null;
  const elapsedSec = firstAt !== null ? Math.max(0.05, (performance.now() - firstAt) / 1000) : Math.max(0.05, (performance.now() - tStart) / 1000);
  const measuredTps = completionTokens ? Number((completionTokens / elapsedSec).toFixed(1)) : null;
  return {
    ...answer,
    ...(completionTokens ? { completion_tokens: completionTokens } : {}),
    ...(usage ? { usage } : {}),
    ...(answer.tokens_per_second == null && measuredTps != null ? { tokens_per_second: measuredTps } : {}),
    ...(answer.first_token_ms == null && firstAt !== null ? { first_token_ms: Math.round(firstAt - tStart) } : {}),
    finish_reason: finish,
    model_name: modelName,
  };
}

// What the owner is told when every peer refused a request for lack of credit.
const creditNotice = (maxTokens, retry) => (retry
  ? `Not enough credit for a reply this long. A reply of up to ${maxTokens.toLocaleString()} tokens could cost more than the credit your peers extend to you; one of up to ${retry.toLocaleString()} fits.`
  : 'Not enough credit for this request. Even a short reply could cost more than the credit your peers extend to you.');

// Has the conversation's model answer its messages as they stand.
async function requestReply(conversation) {
  const model = chatModel(conversation);
  if (!model) {
    conversation.messages.push({ role: 'error', content: NO_MODEL_NOTICE });
    return conversationChanged(conversation);
  }
  // The name goes with the id: a model keeps its name when its file has been read and its id changes.
  Object.assign(conversation, { model_id: model.model_id, model_name: model.name });
  const maxTokens = sanitizeMaxTokens();
  const body = {
    model: model.model_id, messages: requestMessages(conversation), max_tokens: maxTokens,
    ...(conversation.thinking === false && { reasoning_effort: 'none' }),
    ...requestRouting(conversation, state.route_sorts),
  };
  const reply = { role: 'assistant', content: '', reasoning: '', max_tokens: maxTokens, thinking: conversation.thinking !== false, pending: true };
  conversation.messages.push(reply);
  const stop = new AbortController();
  inFlight.set(conversation.id, stop);
  conversationChanged(conversation);
  try {
    const { finish_reason, model_name, ...answer } = await streamChat(body, stop.signal, ({ content, reasoning_content: reasoning, live_tokens, live_tps }) => {
      if (stop.signal.aborted) return;
      reply.content += content ?? '';
      reply.reasoning += reasoning ?? '';
      if (live_tokens) reply.live_tokens = live_tokens;
      if (live_tps != null) reply.live_tps = live_tps;
      if (conversation !== currentChat() || conversation.messages.at(-1) !== reply) return;
      const last = $('chat-messages').lastElementChild;
      if (!last || !last.querySelector('.chat-thinking')) return;
      drawReply(last, reply);
      followNewText();
    });
    delete reply.live_tokens;
    delete reply.live_tps;
    Object.assign(reply, { answered_by: answer, model_name, truncated: answer.truncated, finish_reason });
  } catch (e) {
    if (stop.signal.aborted) reply.stopped = true;
    else if (reply.content) {
      // The connection to the node broke off: what arrived stays, marked as unfinished.
      console.warn('[chat] reply cut short:', e);
      reply.truncated = true;
    } else if (e.retryMaxTokens !== undefined) {
      Object.assign(reply, { role: 'error', content: creditNotice(maxTokens, e.retryMaxTokens), short_of_credit: true, retry_max_tokens: e.retryMaxTokens });
    } else Object.assign(reply, { role: 'error', content: e.message });
  }
  delete reply.pending;
  inFlight.delete(conversation.id);
  conversationChanged(conversation);
  // Read out once, when it is whole: announcing each piece as it arrives would never let a screen reader finish.
  if (conversation === currentChat()) $('chat-announce').textContent = reply.stopped ? 'Reply stopped' : reply.content;
}

function sendChat() {
  const conversation = currentChat();
  const prompt = $('chat-prompt').value.trim();
  if (!prompt || inFlight.has(conversation.id)) return;
  if (editingLastMessage) conversation.messages.length = lastUserIndex(conversation);
  editingLastMessage = false;
  conversation.messages.push({ role: 'user', content: prompt });
  $('chat-prompt').value = '';
  pinnedToEnd = true;
  requestReply(conversation);
}

function stopEditing() {
  editingLastMessage = false;
  $('chat-prompt').value = '';
  renderComposer();
}

async function writeClipboard(text) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall back to execCommand when Clipboard API permission is unavailable.
    }
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  ta.style.pointerEvents = 'none';
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand('copy');
  } finally {
    ta.remove();
  }
  return ok;
}

async function copyText(button, text) {
  if (button.dataset.copying) return;
  const label = button.textContent;
  const width = button.offsetWidth;
  button.dataset.copying = '1';
  if (width) button.style.minWidth = `${width}px`;
  button.disabled = true;
  const keepLabel = button.id === 'self-id';
  try {
    const ok = await writeClipboard(text);
    if (!ok) throw new Error('Clipboard write failed');
    button.textContent = keepLabel ? `${label.replace(/\s*⧉$/, '')} ✓` : 'Copied';
  } catch (e) {
    console.warn('[copy] could not copy:', e);
    button.textContent = 'Could not copy';
  }
  setTimeout(() => {
    delete button.dataset.copying;
    button.style.minWidth = '';
    button.textContent = label;
    button.disabled = false;
    if (keepLabel && state) renderStatusBar();
  }, COPIED_NOTICE_MS);
}

const MESSAGE_ACTIONS = {
  copy: (conversation, message, button) => copyText(button, message.content),
  regenerate(conversation) {
    conversation.messages.length = lastUserIndex(conversation) + 1;
    pinnedToEnd = true;
    requestReply(conversation);
  },
  // The two ways out of a reply that was all thinking: room to finish, or no thinking at all.
  'retry-longer'(conversation, message) {
    $('chat-max-tokens').value = 2 * message.max_tokens;
    MESSAGE_ACTIONS.regenerate(conversation);
  },
  // A request refused for lack of credit, asked again for as long a reply as that credit holds.
  'retry-shorter'(conversation, message) {
    $('chat-max-tokens').value = message.retry_max_tokens;
    MESSAGE_ACTIONS.regenerate(conversation);
  },
  'earn-credit': () => showEarnCredit(),
  'retry-without-thinking'(conversation) {
    conversation.thinking = false;
    renderThinkingSwitch();
    MESSAGE_ACTIONS.regenerate(conversation);
  },
  edit(conversation, message) {
    editingLastMessage = true;
    $('chat-prompt').value = message.content;
    renderComposer();
    $('chat-prompt').focus();
  },
};

$('composer').addEventListener('submit', e => {
  e.preventDefault();
  sendChat();
});
$('chat-prompt').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendChat();
  } else if (e.key === 'Escape' && editingLastMessage) stopEditing();
});
$('chat-edit-cancel').addEventListener('click', stopEditing);
$('chat-stop').addEventListener('click', () => {
  inFlight.get(chats.current)?.abort();
  $('chat-prompt').focus();
});
$('chat-clear').addEventListener('click', () => {
  const conversation = currentChat();
  inFlight.get(conversation.id)?.abort();
  conversation.messages = [];
  editingLastMessage = false;
  conversationChanged(conversation);
});
$('chat-messages').addEventListener('click', e => {
  const conversation = currentChat();
  const sample = e.target.closest('.sample-prompt');
  const codeCopy = e.target.closest('.md-copy');
  const action = e.target.closest('[data-act]');
  const setup = e.target.closest('[data-setup]')?.dataset.setup;
  const quickStartBtn = e.target.closest('[data-quick-start]');
  const quickMagnetBtn = e.target.closest('[data-quick-magnet]');
  if (quickStartBtn) {
    const repo = quickStartBtn.dataset.quickStart;
    const swarm = quickStartBtn.dataset.quickSwarm || 'auto';
    quickStartBtn.disabled = true;
    quickStartBtn.textContent = 'Starting…';
    (async () => {
      try {
        addPoolModel(repo, swarm);
        selectedPoolRepo = repo;
        if (state?.pipeline?.status === 'waiting' || state?.pipeline?.status === 'running' || state?.pipeline?.status === 'starting') {
          await api('POST', '/api/pipeline/stop', {});
        }
        applyState(await api('PUT', '/api/settings', { pipeline_model_dir: repo, pipeline_swarm: swarm }));
        applyState(await api('POST', '/api/pipeline/start', { model_dir: repo, swarm }));
      } catch (err) {
        quickStartBtn.disabled = false;
        quickStartBtn.textContent = '▶ Start & Chat';
        openModal(`<h2>Could not start model</h2><p class="hint">${esc(err.message)}</p><div class="modal-actions"><button type="button" class="btn btn-primary" data-close>OK</button></div>`);
      }
    })();
    return;
  }
  if (quickMagnetBtn) {
    openPasteMagnetDialog();
    return;
  }
  if (setup === 'setup-pool') {
    switchView('cluster');
  } else if (setup === 'setup-discover') {
    switchView('discover');
  } else if (setup === 'setup-engine') {
    switchView('settings');
    showSettingsSection('engines');
  }
  else if (setup === 'setup-share') openShareChooser();
  else if (sample) {
    $('chat-prompt').value = sample.textContent;
    sendChat();
  } else if (codeCopy) copyText(codeCopy, codeCopy.closest('.md-code').querySelector('code').textContent);
  else if (action) MESSAGE_ACTIONS[action.dataset.act](conversation, conversation.messages[action.closest('[data-index]').dataset.index], action);
});
$('chat-messages').addEventListener('scroll', e => {
  const { scrollHeight, scrollTop, clientHeight } = e.currentTarget;
  pinnedToEnd = scrollHeight - scrollTop - clientHeight < 24;
});
// The pane shrinks when the composer grows or the system prompt opens: the newest text stays in view.
new ResizeObserver(followNewText).observe($('chat-messages'));
$('chat-system-toggle').addEventListener('click', e => {
  const open = $('chat-system-row').hidden;
  $('chat-system-row').hidden = !open;
  e.currentTarget.setAttribute('aria-expanded', String(open));
  if (open) $('chat-system').focus();
});
$('chat-route').addEventListener('change', e => {
  currentChat().route = e.target.value || null;
  saveChats();
});
$('chat-thinking').addEventListener('change', e => {
  currentChat().thinking = e.target.checked;
  saveChats();
});
$('chat-system').addEventListener('input', e => {
  currentChat().system = e.target.value;
  saveChats();
  renderSystemPrompt();
});

// ============================================================
// Settings
// ============================================================
const lines = text => text.split('\n').map(line => line.trim()).filter(Boolean);
const AS_TEXT = { show: value => value, read: text => text.trim() };
const AS_LINES = { show: value => value.join('\n'), read: lines };
const AS_NUMBER = { show: String, read: Number };
// Credit is typed in credits, and kept in base units.
const AS_CREDITS = { show: formatCredits, read: creditsTyped, invalid: `Enter an amount of credits, such as 2,000, 0.2 or 1.5k, with at most ${CREDIT_DECIMALS} decimals` };
const AS_SOME_CREDITS = { ...AS_CREDITS, invalid: `Enter an amount of credits, such as 2,000, 0.2 or 1.5k, ${formatCredits(1)} or more` };

// How each setting is shown in its field and read back from it, and, where the node's own
// reason would not fit the field as shown, what the owner is told when the node refuses it.
const SETTING_FIELDS = {
  nickname: AS_TEXT,
  models_dir: AS_TEXT,
  moderation_model: AS_TEXT,
  pipeline_backend: AS_TEXT,
  pipeline_privacy_shield: AS_TEXT,
  nostr_relays: AS_LINES,
  dht_bootstrap: AS_LINES,
  iroh_relays: AS_LINES,
  newcomer_credit: AS_SOME_CREDITS,
  receipt_credit_cap: AS_CREDITS,
  newcomer_credit_budget: { ...AS_CREDITS, invalid: 'Enter an amount of credits, no less than the credits for a new peer' },
  max_tokens: AS_NUMBER,
  max_concurrent: AS_NUMBER,
  price_floor: AS_NUMBER,
  price_ceiling: AS_NUMBER,
  max_price: AS_NUMBER,
  price_cap_per_million: AS_SOME_CREDITS,
  spot_check_every: AS_NUMBER,
  spot_checks_per_minute: AS_NUMBER,
};

// The field that shows a setting, wherever it is on the page.
const fieldOf = key => $(`s-${key}`) ?? $(`d-${key}`) ?? $(`p-${key}`);
// A field whose label reads on into a unit beside it (two read "Never pay more than") is named with that unit.
function nameOf(key) {
  const field = fieldOf(key);
  if (!field) return key;
  const label = document.querySelector(`label[for="${field.id}"]`)?.textContent ?? key;
  const unit = $(field.getAttribute('aria-describedby'))?.textContent;
  return unit ? `${label} ${unit}` : label;
}
const SETTING_NAME = /\b[a-z]+(?:_[a-z]+)+\b/g;

// A refusal from the node in the owner's terms: every refused field is marked and named by
// its label, as is any setting a reason mentions. `overrides` replaces a reason by setting.
function explainRefusal(err, overrides = {}) {
  const errors = err.errors ?? {};
  for (const key of Object.keys(errors)) fieldOf(key)?.setAttribute('aria-invalid', 'true');
  const named = reason => reason.replace(SETTING_NAME, key => (fieldOf(key) ? `"${nameOf(key)}"` : key));
  return Object.entries(errors).map(([key, reason]) => `${nameOf(key)}: ${overrides[key] ?? named(reason)}`).join('; ') || err.message;
}

const clearRefusal = form => {
  for (const field of form.querySelectorAll('[aria-invalid]')) field.removeAttribute('aria-invalid');
};

function showSettingsSection(section) {
  if (section === 'asking' || section === 'advanced') section = 'sharing';
  if (!['general', 'engines', 'sharing', 'keys'].includes(section)) section = 'general';
  settingsSection = section;
  for (const tab of $('settings-tabs').children) {
    const selected = tab.dataset.section === section;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  for (const group of $('settings-form').querySelectorAll(':scope > [data-section]')) group.hidden = group.dataset.section !== section;
  $('settings-form').scrollTop = 0;
  if (state) renderNav();
}

$('settings-tabs').addEventListener('click', e => {
  const tab = e.target.closest('[data-section]');
  if (tab) showSettingsSection(tab.dataset.section);
});
wireTablistKeys($('settings-tabs'), tab => showSettingsSection(tab.dataset.section));
showSettingsSection('general');

// Engines are chosen from what is running, not typed: a tick takes effect at once.
let detectedEngines = [];

// The engines the owner chose. Cluster and managed engines are run by the node itself.
const chosenEngines = () => state.engines.filter(engine => !engine.cluster && engine.url !== state.managed_engine?.url);

function renderManagedEngine() {
  const box = $('managed-engine-box');
  if (!box || !state?.managed_engine) return;
  const m = state.managed_engine;
  const models = m.available_models ?? [];
  const prevSelect = $('managed-model-select')?.value ?? '';
  const uninstallBtn = m.source === 'managed'
    ? ' <button type="button" class="btn" data-managed-uninstall title="Stop and remove the µSwarm-installed llama-server binary">Uninstall</button>'
    : '';
  let statusBadge;
  let primaryAction;
  if (m.status === 'installing') {
    const pct = typeof m.progress === 'number' ? m.progress : 0;
    statusBadge = `<span class="state" data-tone="busy">${pct >= 99 ? 'Verifying…' : `Downloading ${pct}%`}</span>`;
    primaryAction = '<button type="button" class="btn" data-managed-cancel>Cancel</button>';
  } else if (m.status === 'starting') {
    statusBadge = '<span class="state" data-tone="unverified">Starting…</span>';
    primaryAction = '<button type="button" class="btn btn-warn" data-managed-stop>Stop</button>';
  } else if (m.status === 'running') {
    statusBadge = `<span class="state" data-tone="ok">Running${m.model_name ? ` · ${esc(m.model_name)}` : ''}</span>`;
    primaryAction = `<button type="button" class="btn btn-warn" data-managed-stop>Stop</button>${uninstallBtn}`;
  } else if (m.status === 'error') {
    statusBadge = `<span class="state" data-tone="err">${esc(m.error ?? 'Error')}</span>`;
    primaryAction = m.installed
      ? `<button type="button" class="btn btn-primary" data-managed-start="${esc(models[0]?.path ?? '')}"${models.length ? '' : ' disabled'}>Retry</button>${uninstallBtn}`
      : '<button type="button" class="btn btn-primary" data-managed-install>Retry install</button>';
  } else if (m.installed) {
    const src = m.source === 'managed' && m.version ? `Installed · ${m.version}` : `Installed (${m.source_label ?? 'system'})`;
    statusBadge = `<span class="state" data-tone="ok">${esc(src)}</span>`;
    primaryAction = `<button type="button" class="btn btn-primary" data-managed-start="${esc(models[0]?.path ?? '')}"${models.length ? '' : ' disabled title="Download a GGUF model first"'}>Start</button>${uninstallBtn}`;
  } else {
    statusBadge = '<span class="state">Not installed</span>';
    primaryAction = '<button type="button" class="btn btn-primary" data-managed-install>Install llama-server</button>';
  }

  const selectedModelPath = (m.model_path && models.some(x => x.path === m.model_path))
    ? m.model_path
    : (prevSelect && models.some(x => x.path === prevSelect) ? prevSelect : models[0]?.path ?? '');
  const selectedModelInfo = models.find(x => x.path === selectedModelPath) ?? models[0] ?? null;
  const modelRow = m.installed && models.length
    ? `<div class="inline" style="align-items:center;flex-wrap:wrap">
        <select id="managed-model-select" aria-label="GGUF model to load" style="max-width:340px">${models.map(item =>
          `<option value="${esc(item.path)}"${selectedModelPath === item.path ? ' selected' : ''}>${esc(item.name)} (${fmtSize(item.size_bytes)})</option>`).join('')}</select>
        ${m.status === 'running' ? '<button type="button" class="btn" data-managed-switch>Switch model</button>' : ''}
        ${primaryAction}
        ${selectedModelInfo ? `<button type="button" class="btn btn-danger" id="managed-delete-model-btn" title="Permanently delete the selected model file from disk">Delete model</button>` : ''}
        <button type="button" class="btn" id="managed-discover-btn">↓ Get Models</button>
      </div>`
    : `<div class="inline" style="align-items:center;flex-wrap:wrap">
        ${primaryAction}
        <button type="button" class="btn" id="managed-discover-btn">↓ Get Models</button>
        ${m.installed && !models.length ? '<span class="muted" style="font-size:12px">Download a GGUF model first (e.g. Qwen3-4B) to start chatting.</span>' : ''}
      </div>`;

  box.innerHTML = `<div class="engine-hero">
    <div class="engine-hero-head">
      <strong>Built-in Engine · llama-server</strong>
      <span class="chip">Recommended</span>
      ${statusBadge}
    </div>
    <p class="engine-hero-sub">This is the only engine you need to run local GGUF models on this machine.</p>
    ${modelRow}
    <div class="engine-hero-foot">
      <span>Pooling GPUs across multiple machines (e.g. Mac + RTX 3090)? µSwarm sets up its multi-GPU worker automatically in <strong>GPU Pool</strong>.</span>
      <button type="button" class="btn btn-sm" id="open-gpu-pool-btn">Open GPU Pool →</button>
    </div>
  </div>`;
}

async function managedEngineAction(path, body, button) {
  if (button) button.disabled = true;
  try {
    applyState(await api('POST', path, body));
    if (currentView === 'settings') {
      const msg = path.endsWith('/stop') ? 'Managed engine stopped'
        : path.endsWith('/cancel') ? 'Download canceled'
          : path.endsWith('/uninstall') ? 'Managed llama-server removed'
            : 'Managed engine ready';
      showSettingsStatus(msg, 'ok');
    }
  } catch (err) {
    if (currentView === 'settings') showSettingsStatus(err.message, 'err');
    else starterError = err.message;
    renderModels();
  } finally {
    if (button) button.disabled = false;
    renderManagedEngine();
  }
}

$('managed-engine-box').addEventListener('click', e => {
  if (e.target.closest('[data-managed-install]')) {
    managedEngineAction('/api/managed-engine/install', {}, e.target.closest('[data-managed-install]'));
  } else if (e.target.closest('[data-managed-cancel]')) {
    managedEngineAction('/api/managed-engine/cancel', {}, e.target.closest('[data-managed-cancel]'));
  } else if (e.target.closest('[data-managed-uninstall]')) {
    managedEngineAction('/api/managed-engine/uninstall', {}, e.target.closest('[data-managed-uninstall]'));
  } else if (e.target.closest('[data-managed-start]') || e.target.closest('[data-managed-switch]')) {
    const btn = e.target.closest('[data-managed-start],[data-managed-switch]');
    const modelPath = $('managed-model-select')?.value || btn.dataset.managedStart || null;
    managedEngineAction('/api/managed-engine/start', { model_path: modelPath }, btn);
  } else if (e.target.closest('[data-managed-stop]')) {
    managedEngineAction('/api/managed-engine/stop', {}, e.target.closest('[data-managed-stop]'));
  } else if (e.target.closest('[data-engine-connect]')) {
    useEngines([...new Set([...chosenEngines().map(eng => eng.url), e.target.closest('[data-engine-connect]').dataset.engineConnect])]);
  } else if (e.target.closest('[data-engine-detect]')) {
    scanEngines();
    api('POST', '/api/refresh', {}).then(applyState).catch(() => {});
  } else if (e.target.closest('[data-engine-add-open]')) {
    $('engine-address').focus();
  } else if (e.target.closest('#managed-delete-model-btn')) {
    const sel = $('managed-model-select');
    const chosenPath = sel?.value || '';
    const info = (state?.managed_engine?.available_models ?? []).find(x => x.path === chosenPath);
    if (chosenPath) {
      deleteLocalModelAction({
        path: chosenPath,
        label: info?.name || chosenPath.split(/[\\/]/).pop() || 'this model',
        sizeBytes: info?.size_bytes || 0,
        button: e.target.closest('#managed-delete-model-btn'),
      });
    }
  } else if (e.target.closest('#managed-discover-btn')) {
    openDiscover();
  } else if (e.target.closest('#open-gpu-pool-btn')) {
    switchView('pool');
  }
});

function renderPrivacyUi() {
  if (!state) return;
  const on = Boolean(state.settings.privacy_relay_only);
  $('s-nickname').disabled = on;
  $('s-nickname-hint').textContent = on
    ? 'Hidden from peers while relay-only privacy mode is on.'
    : 'Peers see it next to your peer ID.';
}

function renderEngineChoices() {
  const configured = chosenEngines().map(engine => engine.url);
  const names = new Map(detectedEngines.map(engine => [engine.url, engine.name]));
  const rows = [
    ...chosenEngines().map(engine => ({ url: engine.url, on: true, tone: engine.error ? 'err' : 'ok', status: `${engine.error ? 'Not reachable' : plural(engine.models.length, 'model')}${engine.has_key ? ', key saved' : ''}` })),
    ...detectedEngines.filter(engine => !configured.includes(engine.url))
      .map(engine => ({ url: engine.url, on: false, tone: '', status: `Found, ${plural(engine.models.length, 'model')}` })),
  ];
  const labelFor = url => {
    const detected = names.get(url);
    if (detected) return detected;
    try { return new URL(url).host; } catch { return 'Engine'; }
  };
  part('engine-choices').html = rows.length ? `<table>
    <thead><tr><th class="fit">Use</th><th>Engine</th><th>Address</th><th class="fit">Status</th></tr></thead>
    <tbody>${rows.map(row => `<tr>
      <td class="fit"><input type="checkbox" data-engine-url="${esc(row.url)}" title="Use this engine"${row.on ? ' checked' : ''}></td>
      <td><strong>${esc(labelFor(row.url))}</strong></td>
      <td class="mono">${esc(row.url)}</td>
      <td class="fit"><span class="state" data-tone="${row.tone}">${esc(row.status)}</span></td>
    </tr>`).join('')}</tbody></table>`
    : '<p class="empty" style="padding:10px 12px">No other local engine detected. Start LM Studio, Ollama, mlx_lm, or vLLM and click Scan local.</p>';
}

async function scanEngines() {
  try {
    detectedEngines = await api('GET', '/api/engines');
    renderEngineChoices();
  } catch (err) {
    console.warn('[engines] could not scan local engines:', err.message);
  }
}
$('engines-scan-btn').addEventListener('click', async e => {
  const btn = e.currentTarget;
  btn.disabled = true;
  try {
    applyState(await api('POST', '/api/refresh', {}));
    await scanEngines();
    showSettingsStatus('Scanned local engines', 'ok');
  } catch (err) {
    showSettingsStatus(err.message, 'err');
  } finally {
    btn.disabled = false;
  }
});

// `keys` holds only the keys to set; the node keeps the others, which the page never sees.
async function useEngines(urls, keys) {
  try {
    applyState(await api('PUT', '/api/settings', { engines: urls, ...(keys && { engine_keys: keys }) }));
    showSettingsStatus('Engines updated', 'ok');
  } catch (err) {
    // The ticks on screen no longer match the node's engines, so the list is drawn afresh.
    drawnParts.delete('engine-choices');
    renderEngineChoices();
    showSettingsStatus(Object.values(err.errors ?? {}).join('; ') || err.message, 'err');
  }
}

$('engine-choices').addEventListener('change', () => {
  useEngines([...$('engine-choices').querySelectorAll('input:checked')].map(box => box.dataset.engineUrl));
});
$('engine-add').addEventListener('click', async () => {
  const url = $('engine-address').value.trim();
  if (!url) return;
  const key = $('engine-key').value.trim();
  await useEngines([...new Set([...chosenEngines().map(engine => engine.url), url])], key ? { [url]: key } : undefined);
  if (state.engines.some(engine => engine.url === url)) {
    $('engine-address').value = '';
    $('engine-key').value = '';
  }
});

// The folders each chosen engine names its files by, mapped to this device's (`engine_paths`).
function renderEngineFolders() {
  const mapped = Object.entries(state.settings.engine_paths).flatMap(([url, folders]) => Object.entries(folders).map(([from, to]) => ({ url, from, to })));
  part('engine-folders').html = mapped.map(({ url, from, to }) => `<div class="choice">
      <span class="choice-main"><strong class="mono">${esc(from)} → ${esc(to)}</strong><span class="mono">${esc(url)}</span></span>
      <button type="button" class="btn" data-unmap-engine="${esc(url)}" data-unmap-folder="${esc(from)}">Remove</button>
    </div>`).join('') || '<p class="empty">No folder mapped.</p>';
  part('engine-folder-engine').html = chosenEngines().map(engine => `<option value="${esc(engine.url)}">${esc(engine.url)}</option>`).join('');
  // Most engines run directly on the machine and never need this: it stays folded until opened or
  // used, and with no engine there is nothing to map a folder for.
  const engines = chosenEngines().length > 0;
  showEngineFolders(engines && (engineFoldersOpen || mapped.length > 0));
  $('engine-folders-folded').hidden = !engines || engineFoldersOpen || mapped.length > 0;
}

let engineFoldersOpen = false;
function showEngineFolders(open) {
  $('engine-folders-unfolded').hidden = !open;
  $('engine-folders-folded').hidden = open;
}
$('engine-folders-open').addEventListener('click', () => {
  engineFoldersOpen = true;
  showEngineFolders(true);
  $('engine-folder-from').focus();
});

// Saves one engine's folders, the others as they are; an engine left with none is left out.
async function saveEngineFolders(url, folders) {
  const { [url]: _, ...others } = state.settings.engine_paths;
  try {
    applyState(await api('PUT', '/api/settings', { engine_paths: { ...others, ...(Object.keys(folders).length && { [url]: folders }) } }));
    showSettingsStatus('Folders updated', 'ok');
    return true;
  } catch (err) {
    showSettingsStatus(Object.values(err.errors ?? {}).join('; ') || err.message, 'err');
    return false;
  }
}

$('engine-folder-add').addEventListener('click', async () => {
  const url = $('engine-folder-engine').value;
  const [from, to] = [$('engine-folder-from').value.trim(), $('engine-folder-to').value.trim()];
  if (!url || !from || !to) return;
  if (await saveEngineFolders(url, { ...state.settings.engine_paths[url], [from]: to })) {
    $('engine-folder-from').value = '';
    $('engine-folder-to').value = '';
  }
});
$('engine-folders').addEventListener('click', e => {
  const button = e.target.closest('[data-unmap-engine]');
  if (!button) return;
  const { [button.dataset.unmapFolder]: _, ...kept } = state.settings.engine_paths[button.dataset.unmapEngine];
  saveEngineFolders(button.dataset.unmapEngine, kept);
});

// ============================================================
// Cluster: one model across the owner's own machines
// ============================================================
const ENGINE_STATES = { stopped: ['', 'Stopped'], waiting: ['kept', 'Waiting for GPUs'], starting: ['kept', 'Starting'], running: ['ok', 'Running'], failed: ['err', 'Failed'] };
const MEBIBYTE = 1024 * 1024;
const machineName = peerId => peerName({ peer_id: peerId, nickname: state.peers.find(peer => peer.peer_id === peerId)?.nickname ?? '' });
const savingCluster = new Set();
let pairDrawerOpen = false;
let pairDismissedCode = null;
let poolTab = 'general';
let localModelsCache = { snapshots: [], ggufs: [] };
let loadingLocalModels = false;

const poolPaneControl = wirePaneSplitter('pool-splitter', 'pool-pane', 'pool-pane-toggle', 'sidecar_pool_pane');
const swarmsPaneControl = wirePaneSplitter('swarms-splitter', 'swarms-pane', 'swarms-pane-toggle', 'sidecar_swarms_pane');

function showPoolTab(tab) {
  poolTab = ['general', 'details', 'memory', 'advanced', 'logger'].includes(tab) ? tab : 'general';
  for (const btn of $('pool-tabs').querySelectorAll('[data-pool-tab]')) {
    const active = btn.dataset.poolTab === poolTab;
    btn.setAttribute('aria-selected', String(active));
    btn.tabIndex = active ? 0 : -1;
  }
  $('pool-general-panel').hidden = poolTab !== 'general';
  $('pool-detail-panel').hidden = poolTab !== 'details';
  $('pool-memory-panel').hidden = poolTab !== 'memory';
  $('pool-advanced-panel').hidden = poolTab !== 'advanced';
  $('pool-logger-panel').hidden = poolTab !== 'logger';
}
$('pool-tabs').addEventListener('click', e => {
  const btn = e.target.closest('[data-pool-tab]');
  if (btn) { showPoolTab(btn.dataset.poolTab); poolPaneControl.expand(); }
});
wireTablistKeys($('pool-tabs'), btn => { showPoolTab(btn.dataset.poolTab); poolPaneControl.expand(); });

const SHARD_ONLY_POOL_PRESETS = [
  { repo: 'Qwen/Qwen3-32B', label: 'Qwen/Qwen3-32B · 64L (~62 GB)', gb: 62, layers: 64 },
  { repo: 'Qwen/Qwen4-35B-A3B-FP8', label: 'Qwen/Qwen4-35B-A3B-FP8 · 40L (~56 GB)', gb: 56, layers: 40 },
  { repo: 'Qwen/Qwen3.8-Flash-Next-FP8', label: 'Qwen/Qwen3.8-Flash-Next-FP8 · 48L (~173 GB)', gb: 173, layers: 48 },
  { repo: 'Qwen/Qwen3-235B-A22B', label: 'Qwen/Qwen3-235B-A22B · MoE (~120 GB)', gb: 120, layers: 94 },
  { repo: 'moonshotai/Kimi-K2.5', label: 'moonshotai/Kimi-K2.5 · 1T INT4 (~620 GB)', gb: 620, layers: 61 },
  { repo: 'moonshotai/Kimi-K2-Instruct', label: 'moonshotai/Kimi-K2-Instruct · 1T FP8 (~980 GB)', gb: 980, layers: 61 },
  { repo: 'deepseek-ai/DeepSeek-V3', label: 'deepseek-ai/DeepSeek-V3 · 671B (~680 GB)', gb: 680, layers: 61 },
  { repo: 'Qwen/Qwen3-0.6B', label: 'Qwen/Qwen3-0.6B · 28L (~2 GB smoke test)', gb: 2, layers: 28 },
];
const POOL_MODELS_STORAGE_KEY = 'sidecar_pool_models_v2';
let selectedPoolRepo = '';

function loadPoolModels() {
  try {
    const raw = JSON.parse(localStorage.getItem(POOL_MODELS_STORAGE_KEY) || 'null');
    if (Array.isArray(raw)) {
      return raw.filter(m => m && typeof m.repo === 'string' && m.repo.trim()).map(m => ({
        repo: m.repo.trim(),
        swarm: typeof m.swarm === 'string' && m.swarm ? m.swarm : 'auto',
      }));
    }
  } catch {}
  return [];
}
function savePoolModels(list) {
  try { localStorage.setItem(POOL_MODELS_STORAGE_KEY, JSON.stringify(list)); } catch {}
}
function addPoolModel(repo, swarm = 'auto') {
  const clean = String(repo || '').trim();
  if (!clean) return;
  const list = loadPoolModels();
  const existing = list.find(m => m.repo === clean);
  if (existing) {
    if (swarm) existing.swarm = swarm;
  } else {
    list.unshift({ repo: clean, swarm: swarm || 'auto' });
  }
  savePoolModels(list);
  selectedPoolRepo = clean;
}
function removePoolModel(repo) {
  const list = loadPoolModels().filter(m => m.repo !== repo);
  savePoolModels(list);
  if (selectedPoolRepo === repo) selectedPoolRepo = list[0]?.repo || '';
}
function estimateModelGb(repo, pipeline) {
  if (pipeline?.waiting?.needed_gb && (pipeline.waiting.model === repo || state?.settings?.pipeline_model_dir === repo)) {
    return Number(pipeline.waiting.needed_gb);
  }
  const snap = (localModelsCache.snapshots ?? []).find(s => s.path === repo);
  if (snap?.size_bytes) return Math.max(1, Math.ceil(snap.size_bytes / (1024 ** 3)));
  const preset = SHARD_ONLY_POOL_PRESETS.find(p => p.repo.toLowerCase() === String(repo).toLowerCase());
  if (preset?.gb) return preset.gb;
  const m = String(repo).match(/(\d+(?:\.\d+)?)\s*B\b/i);
  if (m) {
    const b = parseFloat(m[1]);
    const isSmallQuant = /4bit|int4|q4|awq|gptq|fp4/i.test(repo);
    const is8bit = /fp8|8bit|int8|q8/i.test(repo);
    return Math.max(2, Math.round(b * (isSmallQuant ? 0.65 : is8bit ? 1.15 : 2.0)));
  }
  return 0;
}
function poolModelDisplayName(repo) {
  if (!repo) return 'Unnamed model';
  if (/^[\w.-]+\/[\w.-]+$/.test(repo)) return repo;
  const snap = (localModelsCache.snapshots ?? []).find(s => s.path === repo);
  if (snap?.label) return snap.label;
  const parts = String(repo).split(/[\\/]/).filter(Boolean);
  return parts.length > 2 ? parts.slice(-2).join('/') : repo;
}
function swarmDisplayName(swarmId) {
  if (!swarmId || swarmId === 'auto') return 'Public Swarm';
  if (swarmId === 'public') return 'Public Swarm';
  if (swarmId === 'private') return 'My Devices';
  const grp = (state?.groups ?? []).find(g => g.group_id === swarmId);
  return grp ? grp.name : 'Private Swarm';
}

function shortFolderLabel(value, emptyLabel) {
  if (!value) return emptyLabel;
  if (/^[\w.-]+\/[\w.-]+$/.test(value)) return `Auto-sharded: ${value}`;
  const snap = (localModelsCache.snapshots ?? []).find(s => s.path === value);
  if (snap) return formatLocalModelOption(snap);
  const gguf = (localModelsCache.ggufs ?? []).find(g => g.path === value);
  if (gguf) return formatLocalModelOption(gguf);
  const parts = value.split(/[\\/]/).filter(Boolean);
  return parts.length > 2 ? `…/${parts.slice(-2).join('/')}` : value;
}

function setFolderPill(pillId, value, emptyLabel) {
  const pill = $(pillId);
  if (!pill) return;
  pill.textContent = shortFolderLabel(value, emptyLabel);
  pill.title = value || emptyLabel;
  pill.dataset.empty = value ? 'false' : 'true';
}

function formatLocalModelOption(item) {
  const parts = [item.label];
  if (item.layers) parts.push(`${item.layers}L`);
  if (item.size_bytes) parts.push(fmtSize(item.size_bytes));
  return parts.join(' · ');
}

function renderLocalModelSelects() {
  if (!state) return;
  const settings = state.settings;
  const snaps = localModelsCache.snapshots ?? [];
  const ggufs = localModelsCache.ggufs ?? [];

  const fillSelect = (selectId, items, currentValue, emptyLabel, noneLabel) => {
    const el = $(selectId);
    if (!el) return;
    const opts = [`<option value="">${esc(items.length ? noneLabel : emptyLabel)}</option>`];
    const hasCurrent = currentValue && items.some(item => item.path === currentValue);
    if (currentValue && !hasCurrent) {
      const short = currentValue.split(/[\\/]/).filter(Boolean).slice(-2).join('/') || currentValue;
      opts.push(`<option value="${esc(currentValue)}">Custom: ${esc(short)}</option>`);
    }
    for (const item of items) {
      opts.push(`<option value="${esc(item.path)}">${esc(formatLocalModelOption(item))}</option>`);
    }
    part(selectId).html = opts.join('');
    el.value = currentValue || '';
  };

  const poolSel = $('c-pipeline_model_select');
  if (poolSel) {
    const opts = ['<option value="">Choose a preset or local model…</option>'];
    if (snaps.length) {
      opts.push(`<optgroup label="On this machine">${snaps.map(item => `<option value="${esc(item.path)}">${esc(formatLocalModelOption(item))}</option>`).join('')}</optgroup>`);
    }
    opts.push(`<optgroup label="Large models — each GPU downloads only its own layers">${SHARD_ONLY_POOL_PRESETS.map(p => `<option value="${esc(p.repo)}">${esc(p.label)}</option>`).join('')}</optgroup>`);
    part('c-pipeline_model_select').html = opts.join('');
  }
  const DRAFT_PRESETS = [
    { repo: 'Qwen/Qwen3-0.6B', label: 'Qwen/Qwen3-0.6B · for Qwen3 models (~350 MB 4-bit)' },
    { repo: 'Qwen/Qwen2.5-0.5B-Instruct', label: 'Qwen/Qwen2.5-0.5B-Instruct · for Qwen2.5 models' },
    { repo: 'meta-llama/Llama-3.2-1B-Instruct', label: 'meta-llama/Llama-3.2-1B-Instruct · for Llama 3.1/3.3' },
    { repo: 'google/gemma-3-1b-it', label: 'google/gemma-3-1b-it · for Gemma 3 models' },
  ];
  const draftSel = $('c-pipeline_draft_select');
  if (draftSel) {
    const cur = settings.pipeline_draft_dir || '';
    const draftSnaps = [...snaps].sort((a, b) => (a.size_bytes - b.size_bytes) || a.label.localeCompare(b.label));
    const opts = ['<option value="">Auto (EAGLE-3 / Native MTP / Auto-Draft)</option>'];
    const inSnaps = cur && draftSnaps.some(s => s.path === cur);
    const inPresets = cur && DRAFT_PRESETS.some(p => p.repo === cur);
    if (cur && !inSnaps && !inPresets) {
      const short = /^[\w.-]+\/[\w.-]+$/.test(cur) ? `Auto-download: ${cur}` : `Custom: ${cur.split(/[\\/]/).filter(Boolean).slice(-2).join('/') || cur}`;
      opts.push(`<option value="${esc(cur)}">${esc(short)}</option>`);
    }
    if (draftSnaps.length) {
      opts.push(`<optgroup label="On this machine">${draftSnaps.map(item => `<option value="${esc(item.path)}">${esc(formatLocalModelOption(item))}</option>`).join('')}</optgroup>`);
    }
    opts.push(`<optgroup label="Tiny draft models (auto-downloaded on demand)">${DRAFT_PRESETS.map(p => `<option value="${esc(p.repo)}">${esc(p.label)}</option>`).join('')}</optgroup>`);
    part('c-pipeline_draft_select').html = opts.join('');
    draftSel.value = cur;
  }
  fillSelect('c-cluster_model_select', ggufs, settings.cluster_model || '', 'No .gguf files detected — click Choose .gguf…', 'Choose a local .gguf model…');
}

async function refreshLocalModels() {
  if (loadingLocalModels) return;
  loadingLocalModels = true;
  try {
    const found = await api('GET', '/api/local-models');
    localModelsCache = {
      snapshots: Array.isArray(found?.snapshots) ? found.snapshots : [],
      ggufs: Array.isArray(found?.ggufs) ? found.ggufs : [],
    };
    renderLocalModelSelects();
  } catch {
    // Non-fatal: the Choose folder / file buttons still work directly.
  } finally {
    loadingLocalModels = false;
  }
}

function renderCluster() {
  const { cluster, settings, pipeline } = state;

  // Pairing bar
  const strangers = state.peers.filter(peer => !settings.own_machines.includes(peer.peer_id));
  const selectedPeer = $('cluster-pair-peer').value;
  part('cluster-pair-peer').html = strangers.length
    ? `<option value="">Choose a connected machine</option>${strangers.map(peer => `<option value="${esc(peer.peer_id)}">${esc(peer.nickname ? `${peer.nickname} (${peer.peer_id.slice(0, 12)})` : peer.peer_id.slice(0, 16))}</option>`).join('')}`
    : '<option value="">No other machine is connected</option>';
  if (selectedPeer && strangers.some(peer => peer.peer_id === selectedPeer)) $('cluster-pair-peer').value = selectedPeer;
  $('cluster-code').textContent = cluster.pairing ? `${cluster.pairing.code} (expires ${new Date(cluster.pairing.expires_at).toLocaleTimeString()})` : '';
  if (!cluster.pairing) pairDismissedCode = null;
  const activePairing = Boolean(cluster.pairing && cluster.pairing.code !== pairDismissedCode);
  const showPair = pairDrawerOpen || activePairing;
  const connectBar = $('swarms-connect-bar');
  if (connectBar && showPair) {
    connectBar.hidden = false;
    $('cluster-pair-drawer').hidden = false;
    $('swarms-join-bar').hidden = true;
    for (const b of $('swarms-connect-mode').querySelectorAll('[data-connect-mode]')) {
      b.setAttribute('aria-pressed', String(b.dataset.connectMode === 'pair'));
    }
  } else if (connectBar && $('swarms-join-bar').hidden) {
    connectBar.hidden = true;
  }

  // Swarm dropdowns (Add bar + Memory & Privacy tab)
  const groups = state.groups ?? [];
  const swarmOptsHtml = [
    '<option value="auto">Public + My Devices (Auto)</option>',
    '<option value="public">Public Swarm only</option>',
    '<option value="private">My paired devices only</option>',
    ...groups.map(g => `<option value="${esc(g.group_id)}">Friends: ${esc(g.name)}</option>`),
  ].join('');
  const validSwarms = ['auto', 'public', 'private', ...groups.map(g => g.group_id)];
  const addSwarmSel = $('pool-add-swarm');
  if (addSwarmSel) {
    const prev = addSwarmSel.value || settings.pipeline_swarm || 'auto';
    part('pool-add-swarm').html = swarmOptsHtml;
    addSwarmSel.value = validSwarms.includes(prev) ? prev : 'auto';
  }

  // Toolbar Lend GPU pill (Off / Friends / Public)
  const lendMode = settings.pipeline_public_helper ? 'public' : settings.pipeline_helper ? 'private' : 'off';
  const lendSel = $('pool-lend-select');
  if (lendSel) {
    lendSel.dataset.mode = lendMode;
    if (!savingCluster.has('pipeline_helper') && !savingCluster.has('pipeline_public_helper')) {
      lendSel.value = lendMode;
    }
  }

  // Build REAL model-swarm rows only: user-added models, active/waiting pipeline,
  // sessions this device is currently seeding, and live warm swarms advertised by connected peers.
  const savedModels = loadPoolModels();
  const configuredRepo = (settings.pipeline_model_dir || '').trim();
  const activePipelineRepo = (pipeline?.status && pipeline.status !== 'stopped' && pipeline.status !== 'failed')
    ? (configuredRepo || pipeline.waiting?.model || pipeline.model || '')
    : '';
  const poolMap = new Map();
  const upsertRow = (repo, swarm, flags = {}) => {
    const clean = String(repo || '').trim();
    if (!clean) return;
    const key = clean.toLowerCase();
    const prev = poolMap.get(key);
    if (prev) {
      if (flags.userAdded) prev.userAdded = true;
      if (flags.helping) prev.helping = true;
      if (flags.warmPeers) prev.warmPeers = Math.max(prev.warmPeers || 0, flags.warmPeers);
      return;
    }
    poolMap.set(key, { repo: clean, swarm: swarm || 'auto', userAdded: Boolean(flags.userAdded), helping: Boolean(flags.helping), warmPeers: flags.warmPeers || 0 });
  };
  if (activePipelineRepo) upsertRow(activePipelineRepo, settings.pipeline_swarm || 'auto', { userAdded: true });
  else if (configuredRepo) upsertRow(configuredRepo, settings.pipeline_swarm || 'auto', { userAdded: true });
  for (const h of (pipeline?.helping ?? [])) {
    if (h?.model) upsertRow(h.model, 'auto', { helping: true });
  }
  for (const m of savedModels) upsertRow(m.repo, m.swarm, { userAdded: true });
  // Discover real peer-seeded (warm-cached) model swarms from connected GPU pool peers
  const warmCounts = new Map();
  for (const p of state.peers) {
    if (!p.gpu_pool?.public && !p.gpu_pool?.private) continue;
    for (const r of (p.gpu_pool.cached_models ?? [])) {
      const clean = String(r || '').trim();
      if (!clean) continue;
      warmCounts.set(clean, (warmCounts.get(clean) || 0) + 1);
    }
  }
  for (const [repo, count] of warmCounts) {
    upsertRow(repo, 'auto', { warmPeers: count });
  }
  const poolModels = [...poolMap.values()];
  if (!selectedPoolRepo || !poolModels.some(m => m.repo === selectedPoolRepo)) {
    selectedPoolRepo = activePipelineRepo || poolModels[0]?.repo || '';
  }
  const selectedEntry = poolModels.find(m => m.repo === selectedPoolRepo) || null;
  const selectedSwarm = selectedEntry?.swarm || settings.pipeline_swarm || 'auto';
  const swarmSel = $('c-pipeline_swarm');
  if (swarmSel) {
    part('c-pipeline_swarm').html = swarmOptsHtml;
    if (!savingCluster.has('pipeline_swarm')) {
      swarmSel.value = validSwarms.includes(selectedSwarm) ? selectedSwarm : 'auto';
    }
  }

  // Compute local & peer VRAM capacity helpers
  const stages = pipeline?.stages ?? [];
  const capGb = Number(settings.pipeline_max_vram_gb || 0);
  const sysGb = Number(pipeline?.system_memory_gb || 0);
  const localHw = pipeline?.env?.label || 'This device';
  const localVramGb = capGb > 0
    ? capGb
    : (pipeline?.unified_memory && sysGb > 0 ? Math.floor(sysGb * 0.75) : Math.max(8, Math.round((stages[0]?.vram_mb || 16384) / 1024)));
  const memTag = capGb > 0
    ? `${capGb} GB cap`
    : (pipeline?.unified_memory && sysGb > 0 ? `Auto ${Math.floor(sysGb * 0.75)}/${sysGb} GB` : `${localVramGb} GB`);

  const peersForSwarm = swarmId => {
    const ids = new Set();
    const list = [];
    const allowDevices = swarmId === 'auto' || swarmId === 'private';
    const allowPublic = swarmId === 'auto' || swarmId === 'public';
    const isGroup = !['auto', 'public', 'private'].includes(swarmId);
    if (allowDevices) {
      for (const m of cluster.machines) {
        if (!m.connected || ids.has(m.peer_id)) continue;
        ids.add(m.peer_id);
        const peerObj = state.peers.find(p => p.peer_id === m.peer_id);
        list.push({ peer_id: m.peer_id, name: machineName(m.peer_id), label: peerObj?.gpu_pool?.label || 'Paired device', vram_gb: Math.round((peerObj?.gpu_pool?.vram_mb || 24576) / 1024), group: 'My Devices', busy: Boolean(peerObj?.gpu_pool?.busy), cached_models: peerObj?.gpu_pool?.cached_models || [], paired: true });
      }
    }
    for (const p of state.peers) {
      if (ids.has(p.peer_id)) continue;
      const isPrivateOk = (p.gpu_pool?.private || p.gpu_pool?.public) && (p.groups?.length > 0) && (!isGroup || p.groups.includes(swarmId));
      const isPublicOk = allowPublic && p.gpu_pool?.public;
      if (isGroup ? isPrivateOk : (isPrivateOk || isPublicOk)) {
        ids.add(p.peer_id);
        const gNames = (p.groups ?? []).map(gid => groups.find(g => g.group_id === gid)?.name || gid.slice(0, 8)).join(', ');
        list.push({ peer_id: p.peer_id, name: peerName(p), label: p.gpu_pool?.label || 'Remote GPU', vram_gb: Math.round((p.gpu_pool?.vram_mb || 24576) / 1024), group: isPrivateOk && gNames ? gNames : 'Public Swarm', busy: Boolean(p.gpu_pool?.busy), cached_models: p.gpu_pool?.cached_models || [], paired: false });
      }
    }
    return list;
  };

  // Render main GPU Pool Models table (1 row = 1 model)
  const modelRows = poolModels.map(entry => {
    const isSelected = entry.repo === selectedPoolRepo;
    const isRowActive = Boolean(activePipelineRepo && (entry.repo === activePipelineRepo || entry.repo === configuredRepo));
    const isRunning = isRowActive && pipeline?.status === 'running';
    const isStarting = isRowActive && pipeline?.status === 'starting';
    const isWaiting = isRowActive && pipeline?.status === 'waiting';
    const swarmPeers = peersForSwarm(entry.swarm);
    const startingHelperIds = new Set(isStarting ? (pipeline?.starting?.helpers ?? []) : []);
    const freePeers = swarmPeers.filter(p => !p.busy || startingHelperIds.has(p.peer_id));
    const activeRemoteStages = isRunning ? stages.filter(s => s.role === 'remote' || s.role === 'remote-head') : [];
    const peerVramGb = isRunning
      ? activeRemoteStages.reduce((sum, s) => sum + Math.round((s.vram_mb || 24576) / 1024), 0)
      : freePeers.reduce((sum, p) => sum + p.vram_gb, 0);
    const rowAllCloud = isRunning ? Boolean(pipeline?.all_cloud) : Boolean(settings.pipeline_all_cloud);
    const availGb = rowAllCloud ? peerVramGb : (localVramGb + peerVramGb);
    const rawNeededGb = estimateModelGb(entry.repo, isRowActive ? pipeline : null);
    const isInt4Running = isRunning && stages.some(s => s.quantized_bits === 4);
    const neededGb = isInt4Running && rawNeededGb > 0 ? Math.max(1, Math.round(rawNeededGb * 0.5)) : rawNeededGb;
    const pct = neededGb > 0 ? Math.min(100, Math.round((availGb / neededGb) * 100)) : 100;
    const readyEnough = isRunning || !neededGb || availGb >= neededGb;
    const fmtDurationShort = sec => {
      if (!(sec > 0)) return '';
      if (sec < 60) return `${sec}s`;
      const m = Math.floor(sec / 60);
      const s = sec % 60;
      if (m < 60) return `${m}m ${s}s`;
      return `${Math.floor(m / 60)}h ${m % 60}m`;
    };
    const spRow = isStarting ? pipeline?.starting?.progress : null;
    const isRowDownloading = Boolean(spRow && (spRow.total_files > 0 || spRow.bytes_total > 0));
    const dlPct = isRowDownloading
      ? (spRow.bytes_total > 0
          ? Math.min(99, Math.max(1, Math.round((spRow.bytes_done / spRow.bytes_total) * 100)))
          : Math.min(99, Math.round((spRow.done_files / Math.max(1, spRow.total_files)) * 100)))
      : 0;
    const barPct = isRowDownloading ? dlPct : pct;
    const barTone = isRowDownloading ? 'wait' : (readyEnough ? 'ok' : 'wait');
    const compactDlSize = (done, total) => total >= 1e9
      ? `${(done / 1e9).toFixed(1)}/${(total / 1e9).toFixed(1)} GB`
      : `${fmtSize(done)}${total > 0 ? `/${fmtSize(total)}` : ''}`;
    const vramText = isRowDownloading
      ? `${dlPct}% · ${compactDlSize(spRow.bytes_done || 0, spRow.bytes_total || 0)}`
      : (neededGb > 0 ? `${pct}% · ${availGb}/${neededGb} GB` : `${availGb} GB ready`);
    const gpuCount = isRunning
      ? Math.max(1, (rowAllCloud ? 0 : 1) + activeRemoteStages.length)
      : (rowAllCloud ? freePeers.length : 1 + freePeers.length);

    let statusTone = '';
    let statusLabel = 'Ready';
    let timeLeftText = '—';
    if (isRunning) { statusTone = 'ok'; statusLabel = 'Running'; }
    else if (isStarting) {
      statusTone = 'peer';
      if (isRowDownloading) {
        statusLabel = spRow.total_files > 0 ? `Downloading (${spRow.done_files || 0}/${spRow.total_files})` : 'Downloading';
        const etaSec = spRow.eta_s > 0
          ? Math.ceil(spRow.eta_s)
          : (spRow.bps > 0 && spRow.bytes_total > spRow.bytes_done ? Math.ceil((spRow.bytes_total - spRow.bytes_done) / spRow.bps) : 0);
        timeLeftText = etaSec > 0 ? fmtDurationShort(etaSec) : 'Estimating…';
      } else if (pipeline?.starting?.phase === 'loading') {
        statusLabel = 'Loading onto GPUs…';
        timeLeftText = '~30s';
      } else {
        statusLabel = 'Probing GPUs…';
        timeLeftText = 'Starting…';
      }
    }
    else if (isWaiting) { statusTone = 'unverified'; statusLabel = 'Waiting for GPUs'; }
    else if (entry.helping) { statusTone = 'ok'; statusLabel = 'Seeding layers'; }
    else if (readyEnough) { statusTone = 'ok'; statusLabel = 'Ready'; }
    else { statusTone = 'kept'; statusLabel = `Needs +${Math.max(1, neededGb - availGb)} GB`; }

    const warmBadge = entry.warmPeers > 0 ? ` <span class="badge badge-ok" title="${esc(plural(entry.warmPeers, 'peer'))} already cached shards for this model">⚡ Warm</span>` : '';
    const speedText = isRunning && pipeline?.metrics?.tokens_per_second
      ? `${pipeline.metrics.tokens_per_second} tok/s`
      : isRowDownloading && spRow.bps > 0
        ? `${fmtSize(spRow.bps)}/s`
        : '—';

    return `<tr data-pool-repo="${esc(entry.repo)}" aria-selected="${isSelected}">
      <td><strong>${esc(poolModelDisplayName(entry.repo))}</strong>${warmBadge}</td>
      <td class="fit">${esc(swarmDisplayName(entry.swarm))}</td>
      <td><span class="pool-vram-cell"><span class="pool-bar" data-tone="${barTone}"><i style="width:${Math.max(4, barPct)}%"></i></span><span class="pool-bar-text">${esc(vramText)}</span></span></td>
      <td class="fit"><span class="state" data-tone="${statusTone}">${esc(statusLabel)}</span></td>
      <td class="fit num">${esc(plural(gpuCount, 'GPU'))}</td>
      <td class="fit num mono">${esc(speedText)}</td>
      <td class="fit num mono" data-col="eta">${esc(timeLeftText)}</td>
    </tr>`;
  });
  part('pool-tbody').html = modelRows.join('');
  $('pool-empty').hidden = poolModels.length > 0;

  // Render Bottom Inspector: GPUs & Layers (piece-map bars)
  const isPipelineLive = ['running', 'starting', 'waiting'].includes(pipeline?.status);
  const isSelActive = Boolean(selectedEntry && isPipelineLive && activePipelineRepo && (selectedEntry.repo === activePipelineRepo || selectedEntry.repo === configuredRepo));
  const isSelFailed = Boolean(selectedEntry && pipeline?.status === 'failed' && (selectedEntry.repo === activePipelineRepo || selectedEntry.repo === configuredRepo || !configuredRepo));
  const selRunning = isSelActive && pipeline?.status === 'running';
  const selWaiting = isSelActive && pipeline?.status === 'waiting';
  const selStarting = isSelActive && pipeline?.status === 'starting';
  const selStartingHelpers = new Set(selStarting ? (pipeline?.starting?.helpers ?? []) : []);
  const plannedStages = selStarting && Array.isArray(pipeline?.starting?.planned_stages) ? pipeline.starting.planned_stages : [];
  const selPreset = SHARD_ONLY_POOL_PRESETS.find(p => p.repo.toLowerCase() === String(selectedPoolRepo).toLowerCase());
  const totalLayers = selRunning
    ? stages.reduce((max, s) => Math.max(max, Number(s.end_layer) || 0), 0)
    : (selStarting && Number(pipeline?.starting?.num_layers) > 0
        ? Number(pipeline.starting.num_layers)
        : (selPreset?.layers || 64));

  const pieceBarHtml = (slices, peer = false) => {
    const segs = slices.map(s => {
      const left = Math.max(0, Math.min(100, ((Number(s.start_layer) || 0) / Math.max(1, totalLayers)) * 100));
      const width = Math.max(3, Math.min(100 - left, (((Number(s.end_layer) || 0) - (Number(s.start_layer) || 0)) / Math.max(1, totalLayers)) * 100));
      const isPeer = s.peer !== undefined ? Boolean(s.peer) : peer;
      const pendingCls = s.pending ? ' pending' : '';
      return `<span class="piece-seg${isPeer ? ' peer' : ''}${pendingCls}" style="left:${left.toFixed(1)}%;width:${width.toFixed(1)}%"></span>`;
    }).join('');
    return `<div class="piece-bar" aria-hidden="true">${segs}</div>`;
  };

  const localStages = selRunning ? stages.filter(s => s.role === 'local' || s.role === 'local-tail') : [];
  const plannedLocalStages = plannedStages.filter(s => s.role === 'local' || s.role === 'local-tail');
  const plannedLocalReady = plannedLocalStages.length > 0 && plannedLocalStages.every(s => s.status === 'ready');
  const hasConnectedOwn = cluster.machines.some(m => m.connected);
  const publicSwarmEnforced = selectedSwarm === 'public' || (selectedSwarm === 'auto' && !hasConnectedOwn);
  const desiredAllCloud = Boolean(settings.pipeline_all_cloud);
  const desiredShielded = desiredAllCloud ? false : (publicSwarmEnforced ? true : Boolean(settings.pipeline_shielded ?? true));
  const desiredShieldTier = String(settings.pipeline_privacy_shield || 'standard');
  const allCloudOn = selRunning ? Boolean(pipeline?.all_cloud) : (selStarting && plannedStages.length ? plannedStages.every(s => s.role === 'remote' || s.role === 'remote-head') : desiredAllCloud);
  const shieldedOn = selRunning ? Boolean(pipeline?.shielded) : desiredShielded;
  const shieldPillLabel = !shieldedOn ? ''
    : desiredShieldTier === 'maximum' ? '🔒 Shield: Maximum'
      : desiredShieldTier === 'enhanced' ? '🔒 Shield: Enhanced'
        : '🔒 Prompts local';
  const previewHeadEnd = Math.max(2, Math.round(totalLayers * 0.16));
  const previewTailStart = Math.max(previewHeadEnd + 1, totalLayers - previewHeadEnd);
  const headSlices = allCloudOn
    ? []
    : localStages.length
      ? localStages
      : plannedLocalStages.length
        ? plannedLocalStages.map(s => ({ ...s, pending: s.status !== 'ready' }))
        : (shieldedOn ? [{ start_layer: 0, end_layer: previewHeadEnd }, { start_layer: previewTailStart, end_layer: totalLayers }] : [{ start_layer: 0, end_layer: previewHeadEnd }]);
  const selStartProg = selStarting ? (pipeline?.starting?.head_progress ?? pipeline?.starting?.progress) : null;
  const selHelperStates = (selStarting && pipeline?.starting?.helperStates) ? pipeline.starting.helperStates : {};
  const headDlPct = !allCloudOn && selStartProg && (selStartProg.total_files > 0 || selStartProg.bytes_total > 0)
    ? (selStartProg.bytes_total > 0
        ? Math.min(99, Math.max(1, Math.round((selStartProg.bytes_done / selStartProg.bytes_total) * 100)))
        : Math.min(99, Math.round((selStartProg.done_files / Math.max(1, selStartProg.total_files)) * 100)))
    : null;
  const headLayersText = allCloudOn
    ? '0 layers (All Cloud)'
    : localStages.length
      ? `Layers ${localStages.map(s => `${s.start_layer}–${s.end_layer}`).join(' & ')}`
      : plannedLocalReady
        ? `Ready · Layers ${plannedLocalStages.map(s => `${s.start_layer}–${s.end_layer}`).join(' & ')}`
        : selStarting && headDlPct !== null
          ? `Downloading ${headDlPct}%`
          : selStarting && pipeline?.starting?.phase === 'loading'
            ? (plannedLocalStages.length ? `Loading ${plannedLocalStages.map(s => `${s.start_layer}–${s.end_layer}`).join(' & ')}…` : 'Loading onto GPU…')
            : selWaiting && pipeline?.waiting
              ? `Holding ${pipeline.waiting.local_gb}/${pipeline.waiting.needed_gb} GB`
              : shieldedOn ? 'First & last layers' : 'First layers';
  const headMeta = allCloudOn
    ? '<span class="muted">Cloud relay</span>'
    : shieldedOn
      ? `<span class="privacy-pill" title="Input &amp; output layers stay on your device so cloud or swarm helpers never see raw text">${esc(shieldPillLabel)}</span>`
      : (localStages[0]?.share_pct ? `${Math.round(localStages[0].share_pct)}% share` : '<span class="muted">Local</span>');

  const gpuRows = [
    `<div class="pool-gpu-row">
      <span class="pool-gpu-role">${allCloudOn ? 'Local' : 'Head'}</span>
      <span class="pool-gpu-name"><strong>This device</strong> <span class="muted">· ${allCloudOn ? 'Relay only (0 GB used)' : `${esc(localHw)} (${esc(memTag)})`}</span></span>
      ${pieceBarHtml(headSlices, false)}
      <span class="pool-gpu-layers">${esc(headLayersText)}</span>
      <span class="pool-gpu-meta">${headMeta}</span>
    </div>`,
  ];

  const selSwarmPeers = peersForSwarm(selectedSwarm);
  const selModelLow = String(selectedPoolRepo || '').toLowerCase();
  const isWarmPeer = p => Boolean(selModelLow && Array.isArray(p.cached_models) && p.cached_models.some(r => selModelLow.includes(String(r).toLowerCase())));
  const shownGpuPeerIds = new Set();

  // Include paired machines (even if offline) when swarm allows them
  if (selectedSwarm === 'auto' || selectedSwarm === 'private') {
    for (const m of cluster.machines) {
      shownGpuPeerIds.add(m.peer_id);
      const st = selRunning ? stages.find(s => s.peer_id === m.peer_id) : null;
      const ps = !st && selStarting ? plannedStages.find(s => (s.role === 'remote' || s.role === 'remote-head') && s.peer_id === m.peer_id) : null;
      const peerObj = selSwarmPeers.find(p => p.peer_id === m.peer_id);
      const isCloudHead = (st?.role === 'remote-head') || (ps?.role === 'remote-head');
      const slices = st ? [st] : ps ? [{ ...ps, pending: ps.status !== 'ready' }] : [];
      const joiningUs = selStarting && m.connected && (selStartingHelpers.has(m.peer_id) || selStartingHelpers.size === 0);
      const layersLabel = st
        ? `Layers ${st.start_layer}–${st.end_layer}`
        : ps?.status === 'ready'
          ? `Ready · Layers ${ps.start_layer}–${ps.end_layer}`
          : joiningUs
            ? (selHelperStates[m.peer_id] || (pipeline?.starting?.phase === 'loading' ? 'Loading middle layers…' : 'Joining this pool…'))
            : selRunning && m.connected
              ? 'Standby'
              : m.connected
                ? 'Auto-assigned'
                : 'Offline';
      const meta = [
        st?.share_pct ? `${Math.round(st.share_pct)}% share` : '',
        peerObj && isWarmPeer(peerObj) ? '<span class="badge badge-ok">⚡ Warm</span>' : '',
        `<button type="button" class="btn btn-sm" data-forget="${esc(m.peer_id)}">Forget</button>`,
      ].filter(Boolean).join(' ');
      gpuRows.push(`<div class="pool-gpu-row">
        <span class="pool-gpu-role">${isCloudHead ? 'Head' : 'Helper'}</span>
        <span class="pool-gpu-name"><strong>${esc(machineName(m.peer_id))}</strong> <span class="muted">· ${esc(peerObj?.label || 'Paired device')}${peerObj ? ` (${peerObj.vram_gb} GB)` : ''}</span></span>
        ${pieceBarHtml(slices, true)}
        <span class="pool-gpu-layers">${esc(layersLabel)}</span>
        <span class="pool-gpu-meta">${meta}</span>
      </div>`);
    }
  }

  // Online Friends & Public helper peers in this swarm
  for (const p of selSwarmPeers) {
    if (shownGpuPeerIds.has(p.peer_id)) continue;
    shownGpuPeerIds.add(p.peer_id);
    const st = selRunning ? stages.find(s => s.peer_id === p.peer_id) : null;
    const ps = !st && selStarting ? plannedStages.find(s => (s.role === 'remote' || s.role === 'remote-head') && s.peer_id === p.peer_id) : null;
    const slices = st ? [st] : ps ? [{ ...ps, pending: ps.status !== 'ready' }] : [];
    const joiningUs = selStarting && (selStartingHelpers.has(p.peer_id) || (selStartingHelpers.size === 0 && p.busy));
    const layersLabel = st
      ? `Layers ${st.start_layer}–${st.end_layer}`
      : ps?.status === 'ready'
        ? `Ready · Layers ${ps.start_layer}–${ps.end_layer}`
        : joiningUs
          ? (selHelperStates[p.peer_id] || (pipeline?.starting?.phase === 'loading' ? 'Loading middle layers…' : 'Joining this pool…'))
          : p.busy
            ? 'Helping another pool'
            : 'Auto-assigned';
    const meta = [
      st?.share_pct ? `${Math.round(st.share_pct)}% share` : esc(p.group),
      isWarmPeer(p) ? '<span class="badge badge-ok">⚡ Warm</span>' : '',
    ].filter(Boolean).join(' ');
    gpuRows.push(`<div class="pool-gpu-row">
      <span class="pool-gpu-role">Helper</span>
      <span class="pool-gpu-name"><strong>${esc(p.name)}</strong> <span class="muted">· ${esc(p.label)} (${p.vram_gb} GB)</span></span>
      ${pieceBarHtml(slices, true)}
      <span class="pool-gpu-layers">${esc(layersLabel)}</span>
      <span class="pool-gpu-meta">${meta}</span>
    </div>`);
  }

  // If no remote helper GPUs are online yet, show the automatic swarm slot cleanly
  if (shownGpuPeerIds.size === 0 && (selectedSwarm === 'auto' || selectedSwarm === 'public')) {
    gpuRows.push(`<div class="pool-gpu-row">
      <span class="pool-gpu-role">Public</span>
      <span class="pool-gpu-name"><strong>Public Swarm GPUs</strong> <span class="muted">· auto-joins idle GPUs for this model</span></span>
      ${pieceBarHtml([], true)}
      <span class="pool-gpu-layers">Waiting for peers</span>
      <span class="pool-gpu-meta"><span class="muted">None online</span></span>
    </div>`);
  }
  if (!selectedEntry) {
    part('pool-gpu-list').html = '<div class="empty" style="padding:16px"><p>Add a model above to see its GPUs and layer split.</p></div>';
  } else {
    part('pool-gpu-list').html = gpuRows.join('');
  }
  const poolFoot = $('pipeline-engine-state')?.parentElement;
  if (poolFoot) poolFoot.hidden = !selectedEntry;

  // Show Remove button for any selected model that is not actively running/starting/waiting
  const removeBtn = $('pool-remove-model');
  if (removeBtn) {
    removeBtn.hidden = !selectedEntry || selRunning || selWaiting || (isSelActive && pipeline?.status === 'starting');
  }

  // Legacy LAN RPC controls in Tuning tab
  const choices = [...cluster.interfaces];
  if (settings.cluster_interface && !choices.some(choice => choice.address === settings.cluster_interface)) choices.push({ name: 'gone', address: settings.cluster_interface, internal: false });
  part('c-cluster_interface').html = `<option value="">Choose an interface</option>${choices.map(choice =>
    `<option value="${esc(choice.address)}">${esc(choice.name)} ${esc(choice.address)}${choice.internal ? ' (this machine only)' : ''}</option>`).join('')}`;
  for (const key of ['cluster_network_trusted', 'cluster_helper']) if (!savingCluster.has(key)) $(`c-${key}`).checked = settings[key];
  for (const key of ['cluster_interface', 'cluster_model']) if (!savingCluster.has(key) && document.activeElement !== $(`c-${key}`)) $(`c-${key}`).value = settings[key];
  $('cluster-helping').textContent = cluster.helping
    ? `Lending to ${machineName(cluster.helping.main)}, reached at ${cluster.helping.address}`
    : settings.cluster_helper ? 'Ready for your paired machines' : 'Off';
  part('cluster-helpers').html = cluster.machines.map(machine => `<label class="choice">
      <input type="checkbox" data-cluster-helper="${esc(machine.peer_id)}"${settings.cluster_helpers.includes(machine.peer_id) ? ' checked' : ''}>
      <span class="choice-main"><strong>${esc(machineName(machine.peer_id))}</strong></span>
    </label>`).join('') || '<p class="empty">Pair a machine first.</p>';
  const { engine } = cluster;
  const [tone, label] = ENGINE_STATES[engine.status];
  $('cluster-engine-state').dataset.tone = tone;
  $('cluster-engine-state').textContent = label;
  $('cluster-start').disabled = engine.status === 'running' || engine.status === 'starting';
  $('cluster-stop').disabled = engine.status === 'stopped' || engine.status === 'failed';
  const lenders = engine.helpers.map(helper => `${machineName(helper.peer_id)} (${fmtSize(helper.memory?.total_mib * MEBIBYTE) || 'memory not known'})`).join(', ');
  $('cluster-engine-note').textContent = engine.status === 'running' ? `Serving ${engine.model} across this machine and ${lenders}. Listed in Library.`
    : engine.error ?? 'Runs a GGUF file across paired machines on a trusted LAN.';

  if (pipeline) {
    for (const key of ['pipeline_shielded', 'pipeline_all_cloud', 'pipeline_symmetric_access']) {
      if (!savingCluster.has(key) && $(`c-${key}`)) {
        $(`c-${key}`).checked = key === 'pipeline_shielded' ? desiredShielded : key === 'pipeline_all_cloud' ? desiredAllCloud : Boolean(settings[key]);
      }
    }
    if ($('c-pipeline_shielded')) $('c-pipeline_shielded').disabled = publicSwarmEnforced && !desiredAllCloud;
    if ($('c-pipeline_all_cloud')) $('c-pipeline_all_cloud').disabled = false;
    const privSelect = $('pool-privacy-select');
    if (privSelect && !savingCluster.has('pipeline_shielded') && !savingCluster.has('pipeline_all_cloud') && !savingCluster.has('pipeline_privacy_shield')) {
      const privVal = desiredAllCloud ? 'all_cloud' : desiredShielded ? desiredShieldTier : 'off';
      privSelect.value = privVal;
      privSelect.dataset.mode = (privVal === 'off' || privVal === 'all_cloud') ? 'off' : 'shield';
      const offOpt = privSelect.querySelector('option[value="off"]');
      if (offOpt) offOpt.disabled = publicSwarmEnforced;
      const cloudOpt = privSelect.querySelector('option[value="all_cloud"]');
      if (cloudOpt) cloudOpt.disabled = false;
    }
    const shieldedNote = $('pool-shielded-note');
    if (shieldedNote) {
      shieldedNote.textContent = desiredAllCloud
        ? (publicSwarmEnforced
          ? 'All Cloud is ON — 100% of layers run on remote Public Swarm GPUs (0 local RAM/VRAM, 0 local downloads; prompts are processed on remote GPUs).'
          : 'All Cloud is ON — 100% of layers run on your paired cloud GPUs (0 local layers, 0 local RAM/VRAM, 0 local downloads).')
        : publicSwarmEnforced
          ? 'Prompts stay local by default on Public Swarm (first & last layers run here). Switch Privacy to All Cloud (0 local) to run 100% on public GPUs.'
          : desiredShielded
            ? 'Privacy is ON — cloud, Modal, or paired GPUs only process opaque middle layers while prompts and replies stay on this device.'
            : 'Privacy is OFF — only allowed for your own paired GPUs; switch Privacy to Standard, Enhanced, or Maximum to keep prompts local when using cloud GPUs.';
    }
    for (const key of ['pipeline_backend', 'pipeline_python', 'pipeline_model_dir', 'pipeline_draft_dir', 'pipeline_wire_dtype', 'pipeline_privacy_shield']) {
      if (!savingCluster.has(key) && document.activeElement !== $(`c-${key}`)) $(`c-${key}`).value = settings[key] ?? (key === 'pipeline_privacy_shield' ? 'standard' : '');
    }
    const shardCapInput = $('c-pipeline_max_shard_cache_gb');
    if (shardCapInput && !savingCluster.has('pipeline_max_shard_cache_gb') && document.activeElement !== shardCapInput) {
      shardCapInput.value = String(settings.pipeline_max_shard_cache_gb ?? 50);
    }
    const memInput = $('c-pipeline_max_vram_gb');
    if (memInput && !savingCluster.has('pipeline_max_vram_gb') && document.activeElement !== memInput) {
      memInput.value = capGb > 0 ? String(capGb) : '';
    }
    const presetsEl = $('pool-mem-presets');
    if (presetsEl) {
      const autoLabel = pipeline.unified_memory && sysGb > 0 ? `Auto (${Math.floor(sysGb * 0.75)} GB)` : 'Auto';
      const candidates = pipeline.unified_memory && sysGb > 0
        ? [...new Set([Math.max(4, Math.floor(sysGb * 0.25)), Math.max(8, Math.floor(sysGb * 0.5)), Math.max(12, Math.floor(sysGb * 0.75))].filter(g => g < sysGb))]
        : [8, 16, 24];
      const buttons = [
        `<button type="button" data-mem-cap="0" aria-pressed="${capGb === 0}">${esc(autoLabel)}</button>`,
        ...candidates.map(gb => `<button type="button" data-mem-cap="${gb}" aria-pressed="${capGb === gb}">${gb} GB</button>`),
      ];
      part('pool-mem-presets').html = buttons.join('');
    }
    const memHint = $('pool-mem-cap-hint');
    if (memHint) {
      memHint.textContent = pipeline.unified_memory && sysGb > 0
        ? `${sysGb} GB unified memory — caps RAM used for both running & lending layers`
        : '0 / blank = Auto (full GPU VRAM). Limits memory used for running & lending layers.';
    }
    $('pool-lending-summary').innerHTML = pipeline.helping.length
      ? `<strong>Currently lending:</strong> ${esc(pipeline.helping.map(h => `layers ${h.start_layer ?? '?'}–${h.end_layer ?? '?'} of ${h.model ?? 'model'} for ${machineName(h.peer_id)}`).join('; '))}`
      : lendMode === 'public'
        ? 'Advertising this GPU to the Public Swarm (max 1 public session; prompts never leave the requester).'
        : lendMode === 'private'
          ? 'Ready to serve middle layers for your paired devices and Friends swarms.'
          : 'Off — use the Lend GPU menu in the toolbar to contribute this GPU.';

    const env = pipeline.env;
    if (env) {
      const envTone = env.status === 'ready' ? 'ok' : env.status === 'installing' ? 'busy' : env.status === 'error' ? 'err' : '';
      const envLabel = env.status === 'ready'
        ? `Ready · ${env.label || 'GPU runtime'}`
        : env.status === 'installing'
          ? `Installing${env.progress != null ? ` (${Math.round(env.progress * 100)}%)` : '…'}`
          : env.status === 'error'
            ? 'Install failed'
            : `Auto-installs on first use${env.label ? ` · ${env.label}` : ''}`;
      $('pipeline-env-state').dataset.tone = envTone;
      $('pipeline-env-state').textContent = envLabel;
      const installBtn = $('pipeline-env-install');
      const uninstallBtn = $('pipeline-env-uninstall');
      installBtn.hidden = env.status === 'ready';
      installBtn.disabled = env.status === 'installing';
      installBtn.textContent = env.status === 'installing' ? 'Installing…' : 'Pre-install runtime';
      uninstallBtn.hidden = env.status !== 'ready' || env.source === 'system';
      uninstallBtn.disabled = pipeline.status === 'running' || pipeline.status === 'starting';
      $('pipeline-env-note').textContent = env.status === 'installing'
        ? (env.message || 'Setting up GPU worker runtime…')
        : env.status === 'ready'
          ? (env.source === 'system' ? 'Reusing your existing Python GPU environment.' : 'Managed automatically by µSwarm.')
          : env.error || 'Installs automatically when you start a pool or lend this GPU.';
      const banner = $('pipeline-env-banner');
      banner.hidden = env.status !== 'installing' && env.status !== 'error';
      if (!banner.hidden) {
        $('pipeline-env-live-state').dataset.tone = envTone;
        $('pipeline-env-live-state').textContent = envLabel;
        $('pipeline-env-live-note').textContent = env.status === 'installing' ? (env.message || 'Setting up GPU worker…') : (env.error || 'Setup failed');
        $('pipeline-env-retry').hidden = env.status !== 'error';
      }
    }
    setFolderPill('c-pipeline_draft_display', settings.pipeline_draft_dir || '', 'Auto — uses Native MTP, EAGLE-3, or a tiny matching draft model automatically');
    setFolderPill('c-pipeline_python_display', settings.pipeline_python || '', 'Auto-managed by µSwarm');
    setFolderPill('c-cluster_model_display', settings.cluster_model || '', 'No GGUF file selected');

    const [pTone, pLabel] = isSelActive || isSelFailed
      ? (ENGINE_STATES[pipeline.status] ?? ['', pipeline.status])
      : ['', 'Stopped'];
    $('pipeline-engine-state').dataset.tone = pTone;
    $('pipeline-engine-state').textContent = pLabel;
    $('pipeline-start').disabled = !selectedPoolRepo || pipeline.status === 'starting' || isSelActive;
    $('pipeline-stop').disabled = !isPipelineLive;
    const chatToolbarBtn = $('pipeline-chat-btn');
    if (chatToolbarBtn) chatToolbarBtn.hidden = !selRunning;
    const startingShielded = selStarting && plannedStages.some(s => s.role === 'local-tail');
    const startingAllCloud = selStarting && plannedStages.length > 0 && plannedStages.every(s => s.role === 'remote' || s.role === 'remote-head');
    const privacyDrift = (selRunning && (Boolean(pipeline.shielded) !== desiredShielded || Boolean(pipeline.all_cloud) !== desiredAllCloud))
      || (selStarting && plannedStages.length > 0 && (startingShielded !== desiredShielded || startingAllCloud !== desiredAllCloud));
    const restartBtn = $('pool-restart-apply');
    if (restartBtn) restartBtn.hidden = !privacyDrift;
    const metrics = pipeline.metrics ? ` · ${pipeline.metrics.tokens_per_second} tok/s` : '';
    const specTag = pipeline.speculative_mode && pipeline.speculative_mode !== 'off' && pipeline.speculative_mode !== 'auto'
      ? ` · ${pipeline.speculative_mode === 'eagle3' ? 'EAGLE-3' : pipeline.speculative_mode === 'mtp' ? 'Native MTP' : pipeline.speculative_mode === 'draft' ? 'Auto-Draft' : pipeline.speculative_mode}`
      : '';
    const startingNote = (() => {
      if (!selStarting) return '';
      const st = pipeline?.starting;
      const sp = st?.progress;
      if (sp && (sp.total_files > 0 || sp.bytes_total > 0)) {
        const pctNum = sp.bytes_total > 0
          ? Math.min(99, Math.max(1, Math.round((sp.bytes_done / sp.bytes_total) * 100)))
          : Math.min(99, Math.round((sp.done_files / Math.max(1, sp.total_files)) * 100));
        const bytesPart = sp.bytes_done > 0
          ? ` · ${fmtSize(sp.bytes_done)}${sp.bytes_total > 0 ? ` / ${fmtSize(sp.bytes_total)}` : ''}`
          : '';
        const speed = sp.bps > 0 ? ` · ${fmtSize(sp.bps)}/s` : '';
        const etaSec = sp.eta_s > 0
          ? Math.ceil(sp.eta_s)
          : (sp.bps > 0 && sp.bytes_total > sp.bytes_done ? Math.ceil((sp.bytes_total - sp.bytes_done) / sp.bps) : 0);
        const readySec = etaSec > 0 ? etaSec + 30 : 0;
        const fmtDur = s => (s < 60 ? `${s}s` : s < 3600 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`);
        const etaPart = etaSec > 0 ? ` · ETA ${fmtDur(etaSec)} (~${fmtDur(readySec)} until ready)` : '';
        return `Downloading ${sp.label || 'shards'} ${pctNum}%${bytesPart}${speed}${etaPart} (${sp.done_files}/${sp.total_files} files).`;
      }
      if (st?.phase === 'loading') return `Loading ${st.model || 'model'} layers onto GPUs…`;
      return `Connecting GPUs and preparing layer split for ${st?.model || poolModelDisplayName(selectedEntry?.repo || '')}…`;
    })();
    const statusNote = selRunning
      ? privacyDrift
        ? `Running ${pipeline.model} (${pipeline.all_cloud ? 'All Cloud' : (pipeline.shielded ? 'Prompts local' : 'Unshielded')}). Privacy setting changed — click Restart to apply.`
        : `Running ${pipeline.model}${metrics}${specTag} across ${plural(stages.length || 1, 'stage')}. Ready in Chat and Library.`
      : selStarting
        ? startingNote
        : selWaiting && pipeline.waiting
          ? `Swarm open for ${pipeline.waiting.model} (~${pipeline.waiting.needed_gb} GB needed) — launches automatically as soon as helper GPUs join.`
          : isSelFailed && pipeline.error
            ? pipeline.error
            : selectedEntry
              ? `Click ▶ Start to run ${poolModelDisplayName(selectedEntry.repo)} on ${swarmDisplayName(selectedEntry.swarm)}.`
              : 'Click ＋ Add model above to add a model to GPU Pool.';
    $('pipeline-engine-note').textContent = statusNote;

    // 1) Classic µTorrent General tab: full-width Layers piece-map bar + native 2-col .facts grid
    const genPiecesEl = $('pool-general-pieces');
    const genFactsEl = $('pool-general-facts');
    if (genPiecesEl && genFactsEl) {
      if (!selectedEntry) {
        genPiecesEl.hidden = true;
        part('pool-general-facts').html = '<div class="empty" style="padding:18px"><p>Select or add a model above to inspect its transfer, layer map, and privacy status.</p></div>';
      } else {
        genPiecesEl.hidden = false;
        const remoteStages = selRunning ? stages.filter(s => s.role === 'remote' || s.role === 'remote-head') : [];
        const allSegs = selStarting && plannedStages.length
          ? plannedStages.map(s => ({ ...s, peer: s.role === 'remote' || s.role === 'remote-head', pending: s.status !== 'ready' }))
          : [
              ...headSlices.map(s => ({ ...s, peer: false })),
              ...remoteStages.map(s => ({ ...s, peer: true })),
            ];
        const segHtml = allSegs.map(s => {
          const left = Math.max(0, Math.min(100, ((Number(s.start_layer) || 0) / Math.max(1, totalLayers)) * 100));
          const width = Math.max(2, Math.min(100 - left, (((Number(s.end_layer) || 0) - (Number(s.start_layer) || 0)) / Math.max(1, totalLayers)) * 100));
          return `<span class="piece-seg${s.peer ? ' peer' : ''}${s.pending ? ' pending' : ''}" style="left:${left.toFixed(1)}%;width:${width.toFixed(1)}%"></span>`;
        }).join('');
        const coveredLayers = selRunning
          ? stages.reduce((sum, s) => sum + Math.max(0, (Number(s.end_layer) || 0) - (Number(s.start_layer) || 0)), 0)
          : plannedStages.filter(s => s.status === 'ready').reduce((sum, s) => sum + Math.max(0, (Number(s.end_layer) || 0) - (Number(s.start_layer) || 0)), 0);
        const sp = pipeline?.starting?.progress;
        const genDownloading = selStarting && sp && sp.total_files > 0;
        const genDlPct = genDownloading
          ? (sp.bytes_total > 0
              ? Math.min(99, Math.max(1, Math.round((sp.bytes_done / sp.bytes_total) * 100)))
              : Math.min(99, Math.round((sp.done_files / Math.max(1, sp.total_files)) * 100)))
          : 0;
        const barHtml = selStarting && plannedStages.length
          ? `<div class="piece-bar" aria-hidden="true">${segHtml}</div>`
          : genDownloading
            ? `<div class="piece-bar" aria-hidden="true"><span class="piece-seg peer" style="left:0%;width:${genDlPct}%"></span></div>`
            : `<div class="piece-bar" aria-hidden="true">${segHtml}</div>`;
        const pieceLabel = 'Layers';
        const genDlEtaRaw = genDownloading
          ? (sp.eta_s > 0 ? Math.ceil(sp.eta_s) : (sp.bps > 0 && sp.bytes_total > sp.bytes_done ? Math.ceil((sp.bytes_total - sp.bytes_done) / sp.bps) : 0))
          : 0;
        const genEtaSec = genDlEtaRaw > 0 ? genDlEtaRaw + 30 : 0;
        const genEtaStr = genEtaSec > 0
          ? ` · ~${genEtaSec < 60 ? `${genEtaSec}s` : genEtaSec < 3600 ? `${Math.floor(genEtaSec / 60)}m ${genEtaSec % 60}s` : `${Math.floor(genEtaSec / 3600)}h ${Math.floor((genEtaSec % 3600) / 60)}m`} to ready`
          : '';
        const readyPrefix = plannedStages.length ? `${coveredLayers}/${totalLayers} ready` : '';
        const dlSubject = sp?.label || (allCloudOn ? 'Cloud GPUs' : 'Head');
        const pieceMeta = selRunning
          ? `${coveredLayers}/${totalLayers} layers · ${plural(stages.length || 1, 'stage')}`
          : genDownloading
            ? `${readyPrefix ? `${readyPrefix} · ` : ''}${dlSubject} ${genDlPct}% (${fmtSize(sp.bytes_done || 0)}${sp.bytes_total > 0 ? `/${fmtSize(sp.bytes_total)}` : ''}${sp.bps > 0 ? ` · ${fmtSize(sp.bps)}/s` : ''})${genEtaStr}`
            : selStarting
              ? `${readyPrefix ? `${readyPrefix} · ` : ''}${pipeline?.starting?.phase === 'loading' ? 'Loading weights (~30s)…' : 'Probing GPUs…'}`
              : `${totalLayers} layers · ${allCloudOn ? 'All Cloud' : (shieldedOn ? 'Prompts local' : 'Unshielded')}`;
        part('pool-general-pieces').html = `<span class="pool-general-pieces-label">${esc(pieceLabel)}</span>${barHtml}<span class="pool-general-pieces-meta">${esc(pieceMeta)}</span>`;

        const onlineSwarmPeers = peersForSwarm(selectedEntry.swarm);
        const remoteAvailGb = onlineSwarmPeers.reduce((sum, p) => sum + (Number(p.vram_gb) || 0), 0);
        const totalAvailGb = allCloudOn ? remoteAvailGb : (localVramGb + remoteAvailGb);
        const rawNeed = selPreset?.gb || pipeline?.waiting?.needed_gb || 0;
        const neededGb = (selRunning && stages.some(s => s.quantized_bits === 4) && rawNeed > 0) ? Math.max(1, Math.round(rawNeed * 0.5)) : rawNeed;
        const gpuLabel = allCloudOn ? plural(onlineSwarmPeers.length, 'cloud GPU') : plural(1 + onlineSwarmPeers.length, 'GPU');
        const vramFact = neededGb > 0
          ? `${totalAvailGb} / ${neededGb} GB (${gpuLabel} online)`
          : `${totalAvailGb} GB (${gpuLabel} online)`;
        const statusFact = `<span class="state" data-tone="${esc(pTone)}">${esc(pLabel)}</span> <span class="muted">${esc(statusNote)}</span>`
          + (privacyDrift ? ' <button type="button" class="link-btn" data-pool-restart>Restart to apply</button>' : '');
        const privFact = allCloudOn
          ? `<span class="muted">All Cloud (0 local layers · ${selectedEntry.swarm === 'public' ? 'Public Swarm GPUs' : 'remote cloud GPUs'})</span>`
          : shieldedOn
            ? `<span class="privacy-pill">${esc(shieldPillLabel)}</span> <span class="muted">${desiredShieldTier === 'maximum' ? '6+3 local layers, decoy padding & relay-only' : desiredShieldTier === 'enhanced' ? '4+2 local layers, 32-tok decoys & Stage-0 noise' : 'First & last layers stay on this device'}</span>`
            : '<span class="muted">Off (1 local layer · paired devices only)</span>';
        const topoFact = selRunning
          ? `${pipeline.direct_transport ? 'Direct TLS 1.3' : pipeline.ring_chained ? 'Ring QUIC' : 'Star QUIC'}${pipeline.ring_rtt_ms != null ? ` · ${Math.round(pipeline.ring_rtt_ms)} ms RTT` : ''}`
          : 'Auto Ring QUIC / Direct TLS 1.3';
        const specFact = selRunning
          ? (pipeline.speculative_mode && pipeline.speculative_mode !== 'off'
              ? (pipeline.speculative_mode === 'mtp' ? 'Native MTP' : pipeline.speculative_mode === 'eagle3' ? 'EAGLE-3' : pipeline.speculative_mode)
              : 'Off')
          : 'Auto (Native MTP / EAGLE-3 / Draft)';
        const wireFact = selRunning && pipeline.wire_dtype
          ? String(pipeline.wire_dtype).toUpperCase()
          : String(settings.pipeline_wire_dtype || 'auto').toUpperCase();
        const endpointFact = selRunning && pipeline.url
          ? `<span class="mono">${esc(pipeline.url)}</span> <button type="button" class="chat-action" data-copy="${esc(pipeline.url)}">Copy</button>`
          : '<span class="muted">Not started</span>';

        part('pool-general-facts').html = facts([
          ['Status', statusFact],
          ['Model', `<span class="mono">${esc(selectedEntry.repo)}</span>`],
          ['Speed', selRunning && pipeline.metrics?.tokens_per_second ? `<span class="mono"><strong>${esc(String(pipeline.metrics.tokens_per_second))} tok/s</strong></span>` : '<span class="muted">—</span>'],
          ['First token', selRunning && pipeline.metrics?.first_token_ms ? `<span class="mono">${esc(String(Math.round(pipeline.metrics.first_token_ms)))} ms</span>` : '<span class="muted">—</span>'],
          ['VRAM pool', esc(vramFact)],
          ['Network', esc(swarmDisplayName(selectedEntry.swarm))],
          ['Privacy', privFact],
          ['Topology', esc(topoFact)],
          ['Speculative', esc(specFact)],
          ['Wire format', `<span class="mono">${esc(wireFact)}</span>`],
          ['Local endpoint', endpointFact],
          ['Runtime', esc(pipeline.env?.label || 'Auto')],
        ]);
      }
    }

    // 2) Classic µTorrent Logger tab: clean native table of timestamped milestones
    const loggerBody = $('pool-logger-tbody');
    if (loggerBody) {
      const fmtLogTime = ts => {
        try { return new Date(ts).toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' }); }
        catch { return ''; }
      };
      const logRows = [];
      const sp = pipeline?.starting?.progress;
      if (pipeline.status === 'starting' && sp && sp.total_files > 0) {
        const doneBytes = sp.bytes_done > 0 ? ` · ${fmtSize(sp.bytes_done)}` : '';
        const speed = sp.bps > 0 ? ` (${fmtSize(sp.bps)}/s)` : '';
        logRows.push(`<tr><td class="fit mono muted">LIVE</td><td><span class="pool-log-dot" data-tone="info"></span>Downloading ${esc(sp.label || 'shards')} ${sp.done_files}/${sp.total_files}${esc(doneBytes)}${esc(speed)}${sp.current_file ? ` · ${esc(sp.current_file)}` : ''}</td></tr>`);
      }
      const events = Array.isArray(pipeline.events) ? [...pipeline.events].reverse() : [];
      for (const ev of events) {
        logRows.push(`<tr><td class="fit mono muted">${esc(fmtLogTime(ev.ts))}</td><td><span class="pool-log-dot" data-tone="${esc(ev.tone || 'info')}"></span>${esc(ev.text)}</td></tr>`);
      }
      if (!logRows.length) {
        logRows.push(`<tr><td class="fit mono muted">—</td><td class="muted">No pool events yet. Start a model to record GPU probing, layer splits, and transfer milestones here.</td></tr>`);
      }
      part('pool-logger-tbody').html = logRows.join('');
    }
  }
  renderLocalModelSelects();
}

function showSwarmsStatus(message, tone) {
  const targetId = currentView === 'pool' ? 'pool-status' : 'swarms-status';
  const el = $(targetId);
  if (!el) return;
  el.textContent = message;
  el.className = `status-msg ${tone}`;
}

async function saveCluster(patch, keys = Object.keys(patch)) {
  for (const key of keys) savingCluster.add(key);
  let ok = false;
  try {
    applyState(await api('PUT', '/api/settings', patch));
    showSwarmsStatus('Saved', 'ok');
    ok = true;
  } catch (err) {
    showSwarmsStatus(Object.values(err.errors ?? {}).join('; ') || err.message, 'err');
  } finally {
    for (const key of keys) savingCluster.delete(key);
    for (const id of ['cluster-helpers', 'pool-tbody']) drawnParts.delete(id);
    renderCluster();
  }
  return ok;
}

async function clusterAction(path, body, done) {
  try {
    applyState(await api('POST', path, body));
    if (done) showSwarmsStatus(done, 'ok');
  } catch (err) {
    showSwarmsStatus(err.message, 'err');
  }
}

$('view-pool').addEventListener('change', e => {
  const field = e.target;
  const key = field.dataset.clusterSetting;
  if (key) {
    const val = field.type === 'checkbox'
      ? field.checked
      : field.type === 'number'
        ? Math.max(0, Number(field.value) || 0)
        : field.value.trim();
    if (key === 'pipeline_swarm' && selectedPoolRepo) {
      addPoolModel(selectedPoolRepo, val);
    }
    if (key === 'pipeline_all_cloud' && val) {
      saveCluster({ pipeline_all_cloud: true, pipeline_shielded: false });
    } else if (key === 'pipeline_shielded' && val) {
      saveCluster({ pipeline_shielded: true, pipeline_all_cloud: false });
    } else {
      saveCluster({ [key]: val });
    }
  }
  if (field.dataset.clusterHelper) {
    saveCluster({ cluster_helpers: [...$('cluster-helpers').querySelectorAll('input:checked')].map(box => box.dataset.clusterHelper) });
  }
});
$('pool-tbody').addEventListener('click', e => {
  const row = e.target.closest('tr[data-pool-repo]');
  if (!row) return;
  selectedPoolRepo = row.dataset.poolRepo;
  renderCluster();
});
$('pool-tbody').addEventListener('dblclick', e => {
  const row = e.target.closest('tr[data-pool-repo]');
  if (!row) return;
  selectedPoolRepo = row.dataset.poolRepo;
  renderCluster();
  if (!$('pipeline-start').disabled) $('pipeline-start').click();
});
function hidePoolRowMenu(restoreFocus = false) {
  const menu = $('pool-row-menu');
  if (!menu || menu.hidden) return;
  menu.hidden = true;
  if (restoreFocus) $('pool-tbody').focus();
}

let pendingChatPoolRepo = '';

function findPooledChatModel(repo) {
  const clean = String(repo || '').trim().toLowerCase();
  const pipeUrl = state?.pipeline?.url || '';
  const models = chatModels();
  return models.find(m => m.local && pipeUrl && m.engine_url === pipeUrl)
    ?? models.find(m => m.local && clean && (String(m.name || '').toLowerCase() === clean || String(m.repository || '').toLowerCase() === clean))
    ?? null;
}

function showPoolRowMenu(x, y, repo) {
  if (!repo) return;
  closeAllMenus();
  const menu = $('pool-row-menu');
  const pipeline = state?.pipeline;
  const activeRepo = pipeline?.model || state?.settings?.pipeline_model_dir || '';
  const isActive = repo === activeRepo && (pipeline?.status === 'running' || pipeline?.status === 'starting' || pipeline?.status === 'waiting');
  const isRunning = repo === activeRepo && pipeline?.status === 'running';
  const items = [
    `<button type="button" class="ctx-item${isRunning ? ' primary' : ''}" role="menuitem" data-pool-act="chat"><span>💬 Chat with this model</span></button>`,
    isActive
      ? '<button type="button" class="ctx-item" role="menuitem" data-pool-act="stop"><span>■ Stop</span></button>'
      : '<button type="button" class="ctx-item primary" role="menuitem" data-pool-act="start"><span>▶ Start</span></button>',
    '<button type="button" class="ctx-item" role="menuitem" data-pool-act="copy"><span>Copy model ID</span></button>',
    '<div class="ctx-sep" role="separator"></div>',
    `<button type="button" class="ctx-item danger" role="menuitem" data-pool-act="remove"${isActive ? ' disabled title="Stop this model before removing"' : ''}><span>Remove from GPU Pool</span><span class="ctx-kbd">⌫</span></button>`,
  ];
  menu.innerHTML = items.join('');
  menu.dataset.repo = repo;
  menu.hidden = false;
  menu.style.left = `${Math.min(x, innerWidth - menu.offsetWidth - 8)}px`;
  menu.style.top = `${Math.min(y, innerHeight - menu.offsetHeight - 8)}px`;
  menu.querySelector('button:not(:disabled)')?.focus();
}

async function removeSelectedPoolModel(repo) {
  if (!repo) return;
  removePoolModel(repo);
  if (state?.settings?.pipeline_model_dir === repo && (!state.pipeline || state.pipeline.status === 'stopped' || state.pipeline.status === 'failed')) {
    await saveCluster({ pipeline_model_dir: '' });
  } else {
    renderCluster();
  }
}

$('pool-tbody').addEventListener('contextmenu', e => {
  const tr = e.target.closest('tr[data-pool-repo]');
  if (!tr) return;
  e.preventDefault();
  selectedPoolRepo = tr.dataset.poolRepo;
  renderCluster();
  showPoolRowMenu(e.clientX, e.clientY, selectedPoolRepo);
});

$('pool-row-menu').addEventListener('click', async e => {
  const btn = e.target.closest('[data-pool-act]');
  const repo = $('pool-row-menu').dataset.repo;
  hidePoolRowMenu(false);
  if (!btn || !repo) return;
  const act = btn.dataset.poolAct;
  if (act === 'chat') {
    selectedPoolRepo = repo;
    renderCluster();
    const existing = findPooledChatModel(repo);
    if (existing) {
      pendingChatPoolRepo = '';
      selectChatModel(existing.model_id);
      switchView('chat');
      $('chat-prompt')?.focus();
    } else {
      pendingChatPoolRepo = repo;
      const pipe = state?.pipeline;
      const activeRepo = pipe?.model || state?.settings?.pipeline_model_dir || '';
      const alreadyLaunching = repo === activeRepo && (pipe?.status === 'starting' || pipe?.status === 'waiting');
      if (!alreadyLaunching && !$('pipeline-start').disabled) $('pipeline-start').click();
      switchView('chat');
    }
  } else if (act === 'start') {
    selectedPoolRepo = repo;
    renderCluster();
    if (!$('pipeline-start').disabled) $('pipeline-start').click();
  } else if (act === 'stop') {
    if (!$('pipeline-stop').disabled) $('pipeline-stop').click();
  } else if (act === 'copy') {
    navigator.clipboard?.writeText(repo).catch(() => {});
    showSwarmsStatus('Copied model ID', 'ok');
  } else if (act === 'remove') {
    await removeSelectedPoolModel(repo);
  }
});

$('pool-row-menu').addEventListener('keydown', e => {
  if (e.key === 'Escape') { e.preventDefault(); hidePoolRowMenu(true); }
});

$('pool-tbody').addEventListener('keydown', async e => {
  if (e.key === 'Delete' || e.key === 'Backspace') {
    if (!selectedPoolRepo) return;
    const p = state?.pipeline;
    const activeRepo = p?.model || state?.settings?.pipeline_model_dir || '';
    const isActive = selectedPoolRepo === activeRepo && (p?.status === 'running' || p?.status === 'starting' || p?.status === 'waiting');
    if (isActive) return;
    e.preventDefault();
    await removeSelectedPoolModel(selectedPoolRepo);
    return;
  }
  if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
  const rows = [...$('pool-tbody').querySelectorAll('tr[data-pool-repo]')];
  if (!rows.length) return;
  e.preventDefault();
  const idx = Math.max(0, rows.findIndex(r => r.dataset.poolRepo === selectedPoolRepo));
  const next = e.key === 'ArrowDown' ? Math.min(rows.length - 1, idx + 1) : Math.max(0, idx - 1);
  selectedPoolRepo = rows[next].dataset.poolRepo;
  renderCluster();
});
$('pool-gpu-list').addEventListener('click', e => {
  const peerId = e.target.closest('[data-forget]')?.dataset.forget;
  if (!peerId) return;
  const without = list => list.filter(id => id !== peerId);
  saveCluster({ own_machines: without(state.settings.own_machines), cluster_helpers: without(state.settings.cluster_helpers), pipeline_helpers: without(state.settings.pipeline_helpers ?? []) });
});
$('pool-remove-model').addEventListener('click', async () => {
  await removeSelectedPoolModel(selectedPoolRepo);
});
$('pool-empty').addEventListener('click', async e => {
  const repo = e.target.closest('[data-quick-pool]')?.dataset.quickPool;
  if (!repo) return;
  const swarm = state?.settings?.pipeline_swarm || 'auto';
  addPoolModel(repo, swarm);
  const active = state?.pipeline?.status === 'running' || state?.pipeline?.status === 'waiting' || state?.pipeline?.status === 'starting';
  if (!active) await saveCluster({ pipeline_model_dir: repo, pipeline_swarm: swarm });
  else renderCluster();
});
$('pool-mem-presets').addEventListener('click', e => {
  const btn = e.target.closest('[data-mem-cap]');
  if (!btn) return;
  saveCluster({ pipeline_max_vram_gb: Number(btn.dataset.memCap) || 0 });
});
$('pool-lend-select').addEventListener('change', e => {
  const mode = e.target.value;
  e.target.dataset.mode = mode;
  if (mode === 'off') saveCluster({ pipeline_helper: false, pipeline_public_helper: false });
  else if (mode === 'private') saveCluster({ pipeline_helper: true, pipeline_public_helper: false });
  else if (mode === 'public') saveCluster({ pipeline_helper: true, pipeline_public_helper: true });
});
$('pool-privacy-select')?.addEventListener('change', e => {
  const val = e.target.value;
  e.target.dataset.mode = (val === 'off' || val === 'all_cloud') ? 'off' : 'shield';
  if (val === 'all_cloud') {
    saveCluster({ pipeline_shielded: false, pipeline_all_cloud: true, pipeline_privacy_shield: 'standard' });
  } else if (val === 'off') {
    saveCluster({ pipeline_shielded: false, pipeline_all_cloud: false, pipeline_privacy_shield: 'standard' });
  } else {
    saveCluster({ pipeline_shielded: true, pipeline_all_cloud: false, pipeline_privacy_shield: val });
  }
});
$('pipeline-chat-btn')?.addEventListener('click', () => {
  const repo = selectedPoolRepo || state?.pipeline?.model || '';
  const existing = findPooledChatModel(repo);
  if (existing) {
    pendingChatPoolRepo = '';
    selectChatModel(existing.model_id);
  }
  switchView('chat');
  $('chat-prompt')?.focus();
});
$('pool-restart-apply')?.addEventListener('click', async () => {
  await clusterAction('/api/pipeline/stop', {}, 'Restarting with new privacy settings…');
  if (!$('pipeline-start').disabled) $('pipeline-start').click();
});
$('pool-general-facts')?.addEventListener('click', async e => {
  if (!e.target.closest('[data-pool-restart]')) return;
  await clusterAction('/api/pipeline/stop', {}, 'Restarting with new privacy settings…');
  if (!$('pipeline-start').disabled) $('pipeline-start').click();
});
$('pool-add-btn').addEventListener('click', () => {
  const bar = $('pool-add-bar');
  bar.hidden = !bar.hidden;
  if (!bar.hidden) $('pool-inline-repo').focus();
});
$('pool-add-cancel').addEventListener('click', () => {
  $('pool-add-bar').hidden = true;
  $('pool-inline-repo').value = '';
});
$('c-pipeline_model_select').addEventListener('change', e => {
  const val = e.target.value.trim();
  if (val) $('pool-inline-repo').value = val;
});
function isValidPoolModelRef(v) {
  if (typeof v !== 'string' || !v || v.length > 4096 || v.includes('\0')) return false;
  return v.startsWith('/') || /^[A-Za-z]:[\\/]/.test(v) || /^[\w.-]+\/[\w.-]+$/.test(v);
}
async function confirmAddPoolModel() {
  const raw = ($('pool-inline-repo').value.trim() || $('c-pipeline_model_select').value.trim());
  if (!raw) return showSwarmsStatus('Choose a model or paste a Hugging Face repo like Qwen/Qwen4-35B-A3B-FP8', 'err');
  if (!isValidPoolModelRef(raw)) {
    return showSwarmsStatus('Must be an absolute model snapshot folder path or a Hugging Face repo id (org/model)', 'err');
  }
  const swarm = $('pool-add-swarm').value || 'auto';
  const active = state?.pipeline?.status === 'running' || state?.pipeline?.status === 'waiting' || state?.pipeline?.status === 'starting';
  if (!active) {
    const ok = await saveCluster({ pipeline_model_dir: raw, pipeline_swarm: swarm });
    if (!ok) return;
  }
  addPoolModel(raw, swarm);
  $('pool-inline-repo').value = '';
  $('c-pipeline_model_select').value = '';
  $('pool-add-bar').hidden = true;
  renderCluster();
}
$('pool-add-confirm').addEventListener('click', confirmAddPoolModel);
$('pool-inline-repo').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); confirmAddPoolModel(); } });
let swarmsConnectMode = 'pair';
function openSwarmsConnect(mode = 'pair', toggle = false) {
  const bar = $('swarms-connect-bar');
  $('swarms-create-bar').hidden = true;
  if (toggle && !bar.hidden && swarmsConnectMode === mode) {
    bar.hidden = true;
    pairDrawerOpen = false;
    pairDismissedCode = state?.cluster?.pairing?.code ?? null;
    return;
  }
  swarmsConnectMode = mode;
  bar.hidden = false;
  pairDrawerOpen = mode === 'pair';
  if (mode === 'pair') pairDismissedCode = null;
  else pairDismissedCode = state?.cluster?.pairing?.code ?? null;
  $('cluster-pair-drawer').hidden = mode !== 'pair';
  $('swarms-join-bar').hidden = mode !== 'invite';
  for (const b of $('swarms-connect-mode').querySelectorAll('[data-connect-mode]')) {
    b.setAttribute('aria-pressed', String(b.dataset.connectMode === mode));
  }
  if (mode === 'pair') {
    selectedSwarmId = 'devices';
    renderGroups();
    renderCluster();
    $('cluster-pair-code')?.focus();
  } else {
    $('g-invite-in')?.focus();
  }
}
$('swarms-tb-connect').addEventListener('click', () => openSwarmsConnect(swarmsConnectMode, true));
$('peers-tb-connect').addEventListener('click', () => {
  switchView('swarms');
  openSwarmsConnect('pair', false);
});
$('swarms-connect-mode').addEventListener('click', e => {
  const mode = e.target.closest('[data-connect-mode]')?.dataset.connectMode;
  if (mode) openSwarmsConnect(mode, false);
});
$('cluster-pair-close').addEventListener('click', () => {
  pairDrawerOpen = false;
  pairDismissedCode = state?.cluster?.pairing?.code ?? null;
  $('swarms-connect-bar').hidden = true;
  $('swarms-join-bar').hidden = true;
  renderCluster();
});
$('cluster-show-code').addEventListener('click', async () => {
  pairDrawerOpen = true;
  pairDismissedCode = null;
  await clusterAction('/api/cluster/pairing', {});
  if (state && !state.settings.pipeline_helper) {
    await saveCluster({ pipeline_helper: true });
  }
});
async function pairMachine() {
  const peerId = $('cluster-pair-peer').value;
  const code = $('cluster-pair-code').value.trim();
  if (!peerId || !code) return showSwarmsStatus('Choose a connected machine and type the code it shows', 'err');
  await clusterAction('/api/cluster/pair', { peer_id: peerId, code }, 'Paired');
  if (state.settings.own_machines.includes(peerId)) {
    $('cluster-pair-code').value = '';
    pairDrawerOpen = false;
    renderCluster();
  }
}
$('cluster-pair').addEventListener('click', pairMachine);
$('cluster-pair-code').addEventListener('keydown', e => {
  if (e.key !== 'Enter') return;
  e.preventDefault();
  pairMachine();
});
$('cluster-start').addEventListener('click', () => clusterAction('/api/cluster/start', {}, 'Cluster started'));
$('cluster-stop').addEventListener('click', () => clusterAction('/api/cluster/stop', {}, 'Cluster stopped'));
$('pipeline-start').addEventListener('click', async () => {
  const repo = selectedPoolRepo;
  if (!repo) return showSwarmsStatus('Add a model first', 'err');
  const saved = loadPoolModels().find(m => m.repo === repo);
  const swarm = saved?.swarm || state?.settings?.pipeline_swarm || 'auto';
  addPoolModel(repo, swarm);
  const patch = {};
  if (state?.settings?.pipeline_model_dir !== repo) patch.pipeline_model_dir = repo;
  if (state?.settings?.pipeline_swarm !== swarm) patch.pipeline_swarm = swarm;
  if (state?.pipeline?.status === 'running' || state?.pipeline?.status === 'waiting' || state?.pipeline?.status === 'starting') {
    await clusterAction('/api/pipeline/stop', {});
  }
  if (Object.keys(patch).length) await saveCluster(patch);
  await clusterAction('/api/pipeline/start', {}, 'GPU Pool started');
});
$('pipeline-stop').addEventListener('click', () => clusterAction('/api/pipeline/stop', {}, 'GPU Pool stopped'));
$('pipeline-env-install').addEventListener('click', () => clusterAction('/api/pipeline/env/install', {}, 'GPU worker runtime ready'));
$('pipeline-env-retry').addEventListener('click', () => clusterAction('/api/pipeline/env/install', {}, 'GPU worker runtime ready'));
$('pipeline-env-uninstall').addEventListener('click', () => clusterAction('/api/pipeline/env/uninstall', {}, 'GPU worker runtime uninstalled'));

const LOCAL_MODEL_SELECT_MAP = {
  'c-pipeline_draft_select': { inputId: 'c-pipeline_draft_dir', setting: 'pipeline_draft_dir' },
  'c-cluster_model_select': { inputId: 'c-cluster_model', setting: 'cluster_model' },
};
for (const [selectId, { inputId, setting }] of Object.entries(LOCAL_MODEL_SELECT_MAP)) {
  $(selectId).addEventListener('change', e => {
    const val = e.target.value.trim();
    $(inputId).value = val;
    saveCluster({ [setting]: val });
  });
}

async function applyPickedPath(target, value) {
  target.value = value;
  const clusterKey = target.dataset.clusterSetting;
  if (clusterKey) {
    if (clusterKey === 'pipeline_model_dir' && value) {
      addPoolModel(value, $('pool-add-swarm')?.value || state?.settings?.pipeline_swarm || 'auto');
      $('pool-add-bar').hidden = true;
    }
    await saveCluster({ [clusterKey]: value });
    return;
  }
  if (target.id === 's-models_dir') {
    try {
      applyState(await api('PUT', '/api/settings', { models_dir: value }));
      fillSettings();
      showSettingsStatus(value ? 'Models folder updated' : 'Using default models folder', 'ok');
    } catch (err) {
      showSettingsStatus(Object.values(err.errors ?? {}).join('; ') || err.message, 'err');
    }
    return;
  }
  target.dispatchEvent(new Event('input', { bubbles: true }));
}

document.addEventListener('click', async e => {
  const pickBtn = e.target.closest('[data-pick-target]');
  if (pickBtn) {
    const target = $(pickBtn.dataset.pickTarget);
    if (!target) return;
    const prevText = pickBtn.textContent;
    pickBtn.disabled = true;
    pickBtn.textContent = 'Opening…';
    try {
      const extensions = pickBtn.dataset.pickExt ? pickBtn.dataset.pickExt.split(',').map(s => s.trim()).filter(Boolean) : [];
      const defaultPath = target.value.trim() || (target.id === 's-models_dir' ? (state?.models_dir ?? '') : '');
      const res = await api('POST', '/api/dialog/pick', {
        kind: pickBtn.dataset.pickKind || 'directory',
        title: pickBtn.dataset.pickTitle || '',
        default_path: defaultPath,
        extensions,
      });
      if (!res?.canceled && res?.path) {
        await applyPickedPath(target, res.path);
      }
    } catch (err) {
      if (target.dataset.clusterSetting) showSwarmsStatus(err.message, 'err');
      else showSettingsStatus(err.message, 'err');
    } finally {
      pickBtn.disabled = false;
      pickBtn.textContent = prevText;
    }
    return;
  }
  const clearBtn = e.target.closest('[data-clear-target]');
  if (clearBtn) {
    const target = $(clearBtn.dataset.clearTarget);
    if (!target) return;
    await applyPickedPath(target, '');
  }
});

function fillSettings() {
  for (const [key, field] of Object.entries(SETTING_FIELDS)) $(`s-${key}`).value = field.show(state.settings[key]);
  setFolderPill('s-models_dir-display', state.settings.models_dir || '', 'Default (app data/models)');
  $('s-peer-id').value = state.peer_id;
  for (const key of INSTANT_SETTINGS) $(`s-${key}`).checked = state.settings[key];
  const backendHint = $('s-pipeline-backend-hint');
  if (backendHint && state.pipeline?.env) {
    const env = state.pipeline.env;
    backendHint.textContent = env.status === 'ready'
      ? `Active runtime: ${env.label || 'GPU runtime'} · Used for Safetensors & GPU Pool models.`
      : 'Used for single-device and multi-GPU Safetensors models in GPU Pool.';
  }
  $('unsigned-limit').textContent = state.unsigned_receipt_limit;
  clearRefusal($('settings-form'));
}

function showSettingsStatus(message, tone) {
  $('settings-status').textContent = message;
  $('settings-status').className = `status-msg ${tone}`;
}

async function saveAllSettings() {
  const patch = Object.fromEntries(Object.entries(SETTING_FIELDS).map(([key, field]) => [key, field.read($(`s-${key}`).value)]));
  try {
    applyState(await api('PUT', '/api/settings', patch));
    fillSettings();
    if (state.moderation.error) showSettingsStatus(state.moderation.error, 'err');
    else showSettingsStatus('Saved', 'ok');
  } catch (err) {
    clearRefusal($('settings-form'));
    const invalid = Object.fromEntries(Object.entries(SETTING_FIELDS).filter(([, field]) => field.invalid).map(([key, field]) => [key, field.invalid]));
    showSettingsStatus(explainRefusal(err, invalid), 'err');
    const first = $('settings-form').querySelector('[aria-invalid]');
    if (first) {
      showSettingsSection(first.closest('[data-section]').dataset.section);
      first.closest('details')?.setAttribute('open', '');
      first.focus();
    }
  }
}

$('settings-form').addEventListener('click', async e => {
  if (e.target.closest('#settings-open-pool-btn')) {
    switchView('cluster');
    return;
  }
  const quickEng = e.target.closest('[data-quick-engine]');
  if (quickEng) {
    const url = quickEng.dataset.quickEngine;
    if (!url) return;
    if (state.settings.engines.includes(url)) {
      showSettingsStatus(`${url} is already added`, 'ok');
      return;
    }
    quickEng.disabled = true;
    try {
      applyState(await api('PUT', '/api/settings', { engines: [...state.settings.engines, url] }));
      showSettingsStatus(`Added ${url}`, 'ok');
    } catch (err) {
      showSettingsStatus(err.message, 'err');
    } finally {
      quickEng.disabled = false;
    }
  }
});
$('settings-form').addEventListener('change', e => {
  const id = e.target.id;
  if (!id?.startsWith('s-')) return;
  const key = id.slice(2);
  if (INSTANT_SETTINGS.includes(key) || !Object.hasOwn(SETTING_FIELDS, key)) return;
  saveAllSettings();
});
$('settings-form').addEventListener('submit', e => {
  e.preventDefault();
  saveAllSettings();
});

// Switches that take effect as soon as they are changed: nothing more is looked up once the
// owner says no, and models are shared, or not, from the next one an engine lists.
const INSTANT_SETTINGS = ['license_lookup', 'share_new_models', 'idle_seeding', 'share_model_files', 'seed_models_dir', 'privacy_relay_only'];
for (const key of INSTANT_SETTINGS) {
  $(`s-${key}`).addEventListener('change', async ({ target }) => {
    try {
      applyState(await api('PUT', '/api/settings', { [key]: target.checked }));
      showSettingsStatus('Settings saved', 'ok');
    } catch (err) {
      target.checked = state.settings[key];
      showSettingsStatus(err.message, 'err');
    }
  });
}

// ============================================================
// Swarms (Public Swarm + Private Swarms in one table)
// ============================================================
let selectedSwarmId = 'public';
let swarmsPaneTab = 'overview';
let leavingGroup = '';
let invitingGroup = '';
const generatedInvites = new Map();
let savingPublic = false;

function showSwarmsPaneTab(tab) {
  swarmsPaneTab = tab === 'models' ? 'models' : 'overview';
  for (const btn of $('swarms-pane-tabs').querySelectorAll('[data-swarms-pane]')) {
    const active = btn.dataset.swarmsPane === swarmsPaneTab;
    btn.setAttribute('aria-selected', String(active));
    btn.tabIndex = active ? 0 : -1;
  }
  renderSwarmDetail();
}

function renderSwarmDetail() {
  if (!state) return;
  if (selectedSwarmId !== 'public' && selectedSwarmId !== 'devices' && !state.groups.some(g => g.group_id === selectedSwarmId)) {
    selectedSwarmId = 'public';
  }
  const isPublic = selectedSwarmId === 'public';
  const isDevices = selectedSwarmId === 'devices';
  const group = (isPublic || isDevices) ? null : state.groups.find(g => g.group_id === selectedSwarmId);
  const pubSharedCount = state.engines.flatMap(e => e.models).filter(m => m.shared_publicly).length;
  $('swarms-pane-models-tab').hidden = isDevices;
  $('swarms-pane-models-tab').textContent = isPublic
    ? `Shared models (${pubSharedCount})`
    : `Shared models (${group?.shared_models?.length ?? 0})`;

  if (isDevices) {
    const machines = state.cluster?.machines ?? [];
    const devRows = machines.map(m => `<tr>
      <td>${esc(machineName(m.peer_id))}</td>
      <td class="mono muted">${esc(m.peer_id.slice(0, 12))}…</td>
      <td class="fit"><span class="state" data-tone="${m.connected ? 'ok' : ''}">${m.connected ? 'Online' : 'Offline'}</span></td>
      <td class="fit"><button type="button" class="btn btn-sm" data-device-forget="${esc(m.peer_id)}">Forget</button></td>
    </tr>`).join('');
    part('swarms-detail').html = `<div class="strip">
        <strong>My Devices</strong>
        <span class="muted">${plural(machines.length, 'paired device')} · Unlimited private sharing &amp; GPU pooling</span>
        <span class="spacer"></span>
        <button type="button" class="btn btn-sm" data-swarm-pool="private">⚡ Pool GPUs →</button>
        <button type="button" class="btn btn-sm btn-primary" data-devices-pair-open>＋ Pair a device</button>
      </div>
      ${devRows
        ? `<table><thead><tr><th>Device</th><th>Peer ID</th><th class="fit">Status</th><th class="fit">Action</th></tr></thead><tbody>${devRows}</tbody></table>`
        : '<div class="empty"><p>No other devices paired yet. Pair your own Mac, Windows PC, or Linux GPU rig once with a 6-digit code to pool GPUs with zero limits.</p></div>'}`;
    return;
  }

  if (isPublic) {
    const pubOn = Boolean(state.settings.public_network);
    if (swarmsPaneTab === 'models') {
      const pubModels = allModels().filter(m => m.local && m.shared_publicly);
      part('swarms-detail').html = `<div class="strip">
          <span class="muted">Choose which local models are shared publicly in <strong>Library</strong> (Sharing column).</span>
        </div>
        ${pubModels.length
          ? `<table><thead><tr><th>Model</th><th class="fit">Status</th></tr></thead><tbody>${pubModels.map(m => `<tr><td>${nameHtml(m)}</td><td class="fit"><span class="state" data-tone="ok">Public</span></td></tr>`).join('')}</tbody></table>`
          : '<div class="empty"><p>No models are shared publicly yet. Open <strong>Library</strong> and set a model\'s Sharing switch to Public.</p></div>'}`;
      return;
    }
    const peerRows = state.peers.map(p => `<tr>
      <td>${esc(peerName(p))}</td>
      <td class="fit"><span class="state" data-tone="${p.connection?.kind === 'direct' ? 'ok' : ''}">${p.connection?.kind === 'direct' ? 'Direct' : 'Relayed'}</span></td>
      <td class="fit num">${p.models?.length ?? 0}</td>
      <td class="fit num">${fmtSigned(p.standing)}</td>
    </tr>`).join('');
    part('swarms-detail').html = `<div class="strip">
        <strong>Public Swarm</strong>
        <span class="state" data-tone="${pubOn ? 'ok' : ''}">${pubOn ? `Connected · ${plural(state.peers.length, 'peer')}` : 'Private swarms only'}</span>
        <span class="muted">Toggle <strong>Joined</strong> above for invite-only · set model sharing in Library</span>
        <span class="spacer"></span>
        <button type="button" class="btn btn-sm" data-swarm-pool="public">⚡ Pool GPUs →</button>
      </div>
      ${peerRows
        ? `<table><thead><tr><th>Peer</th><th class="fit">Connection</th><th class="fit num">Models</th><th class="fit num">Standing</th></tr></thead><tbody>${peerRows}</tbody></table>`
        : '<div class="empty"><p>No public peers connected yet.</p></div>'}`;
    return;
  }

  // Selected private swarm
  const shareable = state.engines.flatMap(engine => engine.models).filter(model => model.shareable);
  if (swarmsPaneTab === 'models') {
    const models = shareable.map(model => `<label class="choice"><input type="checkbox" data-group-model="${esc(model.name)}"${group.shared_models.includes(model.name) ? ' checked' : ''}><span class="choice-main"><strong>${esc(shownName(model).full)}</strong></span></label>`).join('');
    part('swarms-detail').html = `<div data-group="${esc(group.group_id)}">
      <div class="strip"><span class="muted">Models checked below are shared with <strong>${esc(group.name)}</strong> members even if kept off the public swarm.</span></div>
      ${models ? `<div class="choices" style="padding:10px 14px">${models}</div>` : '<div class="empty"><p>No shareable local model running yet.</p></div>'}
    </div>`;
    return;
  }

  const inviteBtn = group.owner
    ? `<button type="button" class="btn btn-sm btn-primary" data-group-invite-toggle="${esc(group.group_id)}">${invitingGroup === group.group_id ? 'Close invite' : '+ Invite peer'}</button>`
    : '';
  const inviteVal = generatedInvites.get(group.group_id) ?? '';
  const inviteDrawer = group.owner && invitingGroup === group.group_id
    ? `<div class="strip" style="background:var(--bg-raised)">
        <input type="text" data-group-invite-peer placeholder="Peer ID (32 hex characters)" spellcheck="false" autocomplete="off" style="flex:1;max-width:300px;height:24px;padding:0 8px;border:1px solid var(--border-active);border-radius:var(--radius);background:var(--bg-surface)">
        <button type="button" class="btn btn-sm btn-primary" data-group-invite-make>Make invite</button>
        ${inviteVal ? `<input type="text" data-group-invite-out readonly value="${esc(inviteVal)}" style="flex:1;max-width:260px;height:24px;padding:0 8px;border:1px solid var(--border-active);border-radius:var(--radius);background:var(--bg-surface)"><button type="button" class="btn btn-sm" data-group-invite-copy>Copy invite</button>` : ''}
        <span class="muted" style="font-size:11.5px">Single-peer invite — send privately</span>
      </div>`
    : '';
  const leave = leavingGroup === group.group_id
    ? `<button type="button" class="btn btn-sm" data-group-leave-confirm>${group.owner ? 'Confirm leave' : 'Leave for good'}</button> <button type="button" class="btn btn-sm" data-group-stay>Stay</button>`
    : '<button type="button" class="btn btn-sm" data-group-leave>Leave</button>';
  const memberRows = group.members.map(member => {
    const tone = member.is_self || member.connected ? 'ok' : '';
    const who = member.is_self ? 'You' : peerName(member);
    const role = member.peer_id === group.owner_id ? ' <span class="tag">Owner</span>' : '';
    const remove = group.owner && !member.is_self ? `<button type="button" class="btn btn-sm" data-group-remove="${esc(member.peer_id)}">Remove</button>` : '';
    return `<tr>
      <td><span class="state" data-tone="${tone}" title="${esc(member.peer_id)}">${esc(who)}${role}</span></td>
      <td class="mono muted">${esc(member.peer_id.slice(0, 12))}…</td>
      <td class="fit">${remove}</td>
    </tr>`;
  }).join('');
  part('swarms-detail').html = `<div data-group="${esc(group.group_id)}">
    <div class="strip">
      <strong>${esc(group.name)}</strong>
      <span class="muted">${group.owner ? 'Owner' : 'Member'} · ${plural(group.members.length, 'member')}</span>
      <span class="spacer"></span>
      <button type="button" class="btn btn-sm" data-swarm-pool="${esc(group.group_id)}">⚡ Pool GPUs →</button>
      ${inviteBtn}
      ${leave}
    </div>
    ${inviteDrawer}
    <table><thead><tr><th>Member</th><th>Peer ID</th><th class="fit">Action</th></tr></thead><tbody>${memberRows}</tbody></table>
  </div>`;
}

function renderGroups() {
  $('g-own-id-short').textContent = state.peer_id ? `${state.peer_id.slice(0, 8)}…${state.peer_id.slice(-4)}` : '';
  $('g-own-id-wrap').title = state.peer_id ? `Your permanent Peer ID: ${state.peer_id}` : 'Your permanent Peer ID';
  const pubOn = Boolean(state.settings.public_network);
  const pubSharedCount = state.engines.flatMap(e => e.models).filter(m => m.shared_publicly).length;
  const pairedMachines = state.cluster?.machines ?? [];
  const pairedOnline = pairedMachines.filter(m => m.connected).length;
  const q = swarmsQuery.trim().toLowerCase();
  const entries = [
    {
      search: 'public swarm open network',
      html: `<tr data-swarm-id="public" aria-selected="${selectedSwarmId === 'public'}">
        <td>Public Swarm</td>
        <td class="fit">Open network</td>
        <td class="fit"><label class="inline" style="gap:4px;font-size:12px"><input type="checkbox" id="g-public_network" aria-label="Join Public Swarm"${pubOn ? ' checked' : ''}> ${pubOn ? 'On' : 'Off'}</label></td>
        <td class="fit num">${state.peers.length}</td>
        <td class="fit num">${pubSharedCount + (state.network_models?.length ?? 0)}</td>
        <td class="fit"><span class="state" data-tone="${pubOn ? 'ok' : ''}">${pubOn ? 'Connected' : 'Paused'}</span></td>
        <td class="fit"><span class="muted">—</span></td>
      </tr>`,
    },
    {
      search: 'my devices paired 6-digit code',
      html: `<tr data-swarm-id="devices" aria-selected="${selectedSwarmId === 'devices'}">
        <td>My Devices</td>
        <td class="fit">6-digit code</td>
        <td class="fit"><span class="muted">—</span></td>
        <td class="fit num">${pairedOnline + 1} / ${pairedMachines.length + 1}</td>
        <td class="fit num">All</td>
        <td class="fit"><span class="state" data-tone="ok">${pairedOnline ? `${pairedOnline} online` : 'Ready'}</span></td>
        <td class="fit"><button type="button" class="btn btn-sm" data-devices-pair-open>Pair</button></td>
      </tr>`,
    },
    ...state.groups.map(group => {
      const online = group.members.filter(m => m.is_self || m.connected).length;
      return {
        search: `${group.name} private invite`.toLowerCase(),
        html: `<tr data-swarm-id="${esc(group.group_id)}" aria-selected="${selectedSwarmId === group.group_id}">
          <td>${esc(group.name)}</td>
          <td class="fit">Private invite</td>
          <td class="fit"><span class="muted">—</span></td>
          <td class="fit num">${online} / ${group.members.length}</td>
          <td class="fit num">${group.shared_models.length}</td>
          <td class="fit"><span class="state" data-tone="ok">Connected</span></td>
          <td class="fit">${group.owner ? `<button type="button" class="btn btn-sm" data-swarm-invite-row="${esc(group.group_id)}">Invite</button>` : '<span class="muted">—</span>'}</td>
        </tr>`,
      };
    }),
  ];
  const shown = q ? entries.filter(e => e.search.includes(q)) : entries;
  part('swarms-tbody').html = shown.map(e => e.html).join('');
  $('swarms-empty').hidden = shown.length > 0;
  $('g-starter-chips').hidden = state.groups.length > 0;
  renderSwarmDetail();
}

async function groupAction(method, path, body, done) {
  try {
    const result = await api(method, path, body);
    if (result.peer_id) applyState(result);
    showSwarmsStatus(done, 'ok');
    return result;
  } catch (err) {
    showSwarmsStatus(err.message, 'err');
    return null;
  }
}

$('swarms-tb-create').addEventListener('click', () => {
  $('swarms-connect-bar').hidden = true;
  pairDrawerOpen = false;
  $('swarms-create-bar').hidden = !$('swarms-create-bar').hidden;
  if (!$('swarms-create-bar').hidden) $('g-new-name').focus();
});
$('swarms-create-close').addEventListener('click', () => { $('swarms-create-bar').hidden = true; });

$('swarms-tbody').addEventListener('click', async e => {
  if (e.target.id === 'g-public_network' || e.target.closest('label')?.querySelector('#g-public_network')) return;
  const poolScope = e.target.closest('[data-swarm-pool]')?.dataset.swarmPool;
  if (poolScope) {
    await saveCluster({ pipeline_swarm: poolScope });
    switchView('pool');
    return;
  }
  if (e.target.closest('[data-devices-pair-open]')) {
    openSwarmsConnect('pair', false);
    return;
  }
  const inviteRow = e.target.closest('[data-swarm-invite-row]')?.dataset.swarmInviteRow;
  if (inviteRow) {
    selectedSwarmId = inviteRow;
    invitingGroup = inviteRow;
    swarmsPaneControl.expand();
    renderGroups();
    return;
  }
  const tr = e.target.closest('tr[data-swarm-id]');
  if (!tr) return;
  selectedSwarmId = tr.dataset.swarmId;
  for (const row of $('swarms-tbody').children) row.setAttribute('aria-selected', String(row.dataset.swarmId === selectedSwarmId));
  swarmsPaneControl.expand();
  renderSwarmDetail();
});
$('swarms-tbody').addEventListener('change', async e => {
  if (e.target.id !== 'g-public_network') return;
  savingPublic = true;
  const saved = await groupAction('PUT', '/api/settings', { public_network: e.target.checked }, e.target.checked ? 'Joined Public Swarm' : 'Left Public Swarm (private swarms only)');
  savingPublic = false;
  if (!saved) e.target.checked = state.settings.public_network;
});
$('swarms-pane-tabs').addEventListener('click', e => {
  const btn = e.target.closest('[data-swarms-pane]');
  if (btn) { showSwarmsPaneTab(btn.dataset.swarmsPane); swarmsPaneControl.expand(); }
});
wireTablistKeys($('swarms-pane-tabs'), btn => { showSwarmsPaneTab(btn.dataset.swarmsPane); swarmsPaneControl.expand(); });

$('s-copy-id').addEventListener('click', e => state && copyText(e.currentTarget, state.peer_id));
$('g-copy-id').addEventListener('click', e => state && copyText(e.currentTarget, state.peer_id));
$('g-create').addEventListener('click', async () => {
  const created = await groupAction('POST', '/api/groups', { name: $('g-new-name').value }, 'Swarm created — click + Invite peer below');
  if (created) {
    $('g-new-name').value = '';
    $('swarms-create-bar').hidden = true;
    const newest = state.groups.at(-1);
    if (newest) selectedSwarmId = newest.group_id;
    renderGroups();
  }
});
$('g-starter-chips').addEventListener('click', async e => {
  const chip = e.target.closest('[data-starter-swarm]');
  if (!chip) return;
  const created = await groupAction('POST', '/api/groups', { name: chip.dataset.starterSwarm }, `${chip.dataset.starterSwarm} swarm created`);
  if (created) {
    $('swarms-create-bar').hidden = true;
    const newest = state.groups.at(-1);
    if (newest) selectedSwarmId = newest.group_id;
    renderGroups();
  }
});
$('g-join').addEventListener('click', async () => {
  const joined = await groupAction('POST', '/api/groups/join', { invite: $('g-invite-in').value.trim() }, 'Joined swarm');
  if (joined) {
    $('g-invite-in').value = '';
    $('swarms-connect-bar').hidden = true;
    $('swarms-join-bar').hidden = true;
    const newest = state.groups.at(-1);
    if (newest) selectedSwarmId = newest.group_id;
    renderGroups();
  }
});
$('swarms-detail').addEventListener('click', async e => {
  const poolScope = e.target.closest('[data-swarm-pool]')?.dataset.swarmPool;
  if (poolScope) {
    await saveCluster({ pipeline_swarm: poolScope });
    switchView('pool');
    return;
  }
  if (e.target.closest('[data-devices-pair-open]')) {
    pairDrawerOpen = true;
    renderCluster();
    $('cluster-pair-code')?.focus();
    return;
  }
  const forgetId = e.target.closest('[data-device-forget]')?.dataset.deviceForget;
  if (forgetId) {
    const without = list => list.filter(id => id !== forgetId);
    await saveCluster({ own_machines: without(state.settings.own_machines), cluster_helpers: without(state.settings.cluster_helpers), pipeline_helpers: without(state.settings.pipeline_helpers ?? []) });
    renderGroups();
    return;
  }
  const card = e.target.closest('[data-group]');
  if (!card) return;
  const groupId = card.dataset.group;
  const remove = e.target.closest('[data-group-remove]');
  if (remove) {
    await groupAction('POST', '/api/groups/remove', { group_id: groupId, peer_id: remove.dataset.groupRemove }, 'Removed member');
  } else if (e.target.closest('[data-group-invite-toggle]')) {
    invitingGroup = invitingGroup === groupId ? '' : groupId;
  } else if (e.target.closest('[data-group-invite-make]')) {
    const peerInput = card.querySelector('[data-group-invite-peer]');
    const peerId = peerInput?.value.trim().toLowerCase() ?? '';
    const made = await groupAction('POST', '/api/groups/invite', { group_id: groupId, peer_id: peerId }, 'Invite made — copy and send it privately');
    if (made?.invite) generatedInvites.set(groupId, made.invite);
  } else if (e.target.closest('[data-group-invite-copy]')) {
    const out = card.querySelector('[data-group-invite-out]');
    if (out?.value) copyText(e.target.closest('[data-group-invite-copy]'), out.value);
    return;
  } else if (e.target.closest('[data-group-leave]')) {
    leavingGroup = groupId;
  } else if (e.target.closest('[data-group-stay]')) {
    leavingGroup = '';
  } else if (e.target.closest('[data-group-leave-confirm]')) {
    leavingGroup = '';
    if (invitingGroup === groupId) invitingGroup = '';
    generatedInvites.delete(groupId);
    selectedSwarmId = 'public';
    await groupAction('POST', '/api/groups/leave', { group_id: groupId }, 'Left swarm');
  } else return;
  drawnParts.delete('swarms-detail');
  renderGroups();
});
$('swarms-detail').addEventListener('change', async e => {
  const card = e.target.closest('[data-group]');
  if (!card || !e.target.dataset.groupModel) return;
  const names = [...card.querySelectorAll('[data-group-model]:checked')].map(box => box.dataset.groupModel);
  await groupAction('PUT', '/api/groups/models', { group_id: card.dataset.group, shared_models: names }, 'Swarm sharing updated');
  drawnParts.delete('swarms-detail');
  renderGroups();
});

// ============================================================
// API keys
// ============================================================
// How each limit typed as a number is read, and what its owner is told when it cannot be; an empty field is no limit.
const AS_COUNT = { read: typedCount, invalid: 'Enter a whole number, such as 2,000 or 200k' };
const KEY_NUMBER_LIMITS = {
  requests_per_minute: AS_COUNT,
  tokens_per_day: AS_COUNT,
  max_price_per_million: { read: typedCredits, invalid: AS_SOME_CREDITS.invalid },
};
const usageText = used => `${plural(used.requests, 'request')}, ${plural(used.prompt_tokens + used.completion_tokens, 'token')}, ${formatCredits(used.credits)} ratio units at peers`;

function keyLimitsText({ requests_per_minute: perMinute, tokens_per_day: perDay, max_price_per_million: price, models }) {
  const limits = [
    perMinute && `${perMinute} a minute`,
    perDay && `${perDay.toLocaleString()} tokens a day`,
    price && `peers at ${formatCredits(price)} ratio cost per million at most`,
    models && `only ${models.join(', ')}`,
  ].filter(Boolean);
  return limits.length ? limits.join(' · ') : 'No limits';
}

function keyCard(key) {
  const action = key.revoked ? '<span class="muted">Revoked</span>' : `<button type="button" class="btn" data-key-revoke="${esc(key.id)}">Revoke</button>`;
  return `<section class="group-card" data-key="${esc(key.id)}">
      <div class="group-head"><strong>${esc(key.name)}</strong><span class="muted mono">${esc(key.prefix)}</span><span class="spacer"></span>${action}</div>
      <p class="hint">${esc(keyLimitsText(key.limits))}</p>
      <p class="hint">Today: ${esc(usageText(key.today))}. Last 30 days: ${esc(usageText(key.last_30_days))}.</p>
    </section>`;
}

function renderApiKeys() {
  const { listener, keys } = state.api_keys;
  const origin = location.origin.replace('127.0.0.1', 'localhost');
  $('k-local-openai').value = `${origin}/v1`;
  $('k-local-anthropic').value = origin;
  // The field follows the setting when it changes, and is otherwise left as the owner is typing it.
  const field = $('k-listen');
  if (field.dataset.shown !== state.settings.api_listen) field.value = field.dataset.shown = state.settings.api_listen;
  $('k-listening').textContent = listener.url ? `Answering at ${listener.url}/v1 for anyone with a key.`
    : listener.error ? `Not listening: ${listener.error}` : 'Off. Write host:port, such as 127.0.0.1:8090 for this machine alone behind a proxy or tunnel; 0.0.0.0 means every network interface.';
  part('k-list').html = keys.length ? keys.map(keyCard).join('') : '<p class="hint">No keys yet.</p>';
}

async function keyAction(method, path, body, done) {
  try {
    const result = await api(method, path, body);
    if (result.peer_id) applyState(result);
    showSettingsStatus(done, 'ok');
    return result;
  } catch (err) {
    showSettingsStatus(err.message, 'err');
    return null;
  }
}

$('k-listen-save').addEventListener('click', () => keyAction('PUT', '/api/settings', { api_listen: $('k-listen').value.trim() }, 'Listening address saved'));
$('k-create').addEventListener('click', async () => {
  const typed = {};
  for (const [limit, { read, invalid }] of Object.entries(KEY_NUMBER_LIMITS)) {
    const text = $(`k-${limit}`).value.trim();
    if (!text) continue;
    typed[limit] = read(text);
    // Unreadable or zero: a limit of none would be a key that can do nothing.
    if (!typed[limit]) return showSettingsStatus(`${document.querySelector(`label[for="k-${limit}"]`).textContent}: ${invalid}`, 'err');
  }
  const models = lines($('k-models').value);
  const made = await keyAction('POST', '/api/keys', { name: $('k-name').value, limits: { ...typed, ...(models.length && { models }) } }, 'Key created. Copy it now');
  $('k-made').hidden = !made;
  $('k-secret').value = made?.key ?? '';
  if (made) {
    for (const id of ['k-name', 'k-models', ...Object.keys(KEY_NUMBER_LIMITS).map(limit => `k-${limit}`)]) $(id).value = '';
    try { applyState(await api('GET', '/api/state')); } catch {}
  }
});
$('k-copy').addEventListener('click', e => copyText(e.currentTarget, $('k-secret').value));
$('k-copy-openai').addEventListener('click', e => copyText(e.currentTarget, $('k-local-openai').value));
$('k-copy-anthropic').addEventListener('click', e => copyText(e.currentTarget, $('k-local-anthropic').value));
$('k-list').addEventListener('click', e => {
  const id = e.target.closest('[data-key-revoke]')?.dataset.keyRevoke;
  if (id) keyAction('POST', '/api/keys/revoke', { id }, 'Key revoked: it opens nothing from now on');
});
// Enter in these fields must not save the rest of the settings form.
$('settings-form').querySelector('[data-section="keys"]').addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.target.tagName === 'INPUT') e.preventDefault();
});

// ============================================================
// Desktop app settings
// ============================================================
// Only the desktop app can do these, so a node run on its own shows none of them.
// Each takes effect as soon as it is changed.
const DESKTOP_TOGGLES = ['share_when_idle', 'share_on_ac_only', 'auto_update', 'start_at_login'];
const UPDATE_NOTES = {
  disabled: () => 'Updates are off when run from source.',
  idle: () => 'Up to date.',
  checking: () => 'Checking GitHub Releases for updates…',
  downloading: (version, progress) => `Downloading version ${version}${typeof progress === 'number' ? ` (${progress}%)` : ''}…`,
  ready: version => `Version ${version} is verified and ready — restart now to update, or it will install automatically when you quit.`,
  failed: () => 'The last update check failed. Try again in a moment.',
};

// Fields whose change is on its way to the node. A state pushed meanwhile still holds the
// old value and must not put it back over what the owner just chose.
const savingDesktop = new Set();
let dismissedUpdateBanner = null;

async function triggerCheckUpdates() {
  const btn = $('update-check-btn');
  if (btn) btn.disabled = true;
  try {
    applyState(await api('POST', '/api/updates/check', {}));
  } catch (err) {
    showSettingsStatus(err.message, 'err');
  } finally {
    renderDesktopSettings();
  }
}

async function triggerInstallUpdate() {
  const controls = [$('update-install-btn'), $('update-banner-install'), $('toolbar-update'), $('update-status')];
  for (const el of controls) if (el) el.disabled = true;
  try {
    await api('POST', '/api/updates/install', {});
  } catch (err) {
    for (const el of controls) if (el) el.disabled = false;
    showSettingsStatus(err.message, 'err');
  }
}

$('update-check-btn').addEventListener('click', triggerCheckUpdates);
$('update-install-btn').addEventListener('click', triggerInstallUpdate);
$('update-banner-install').addEventListener('click', triggerInstallUpdate);
$('update-banner-later').addEventListener('click', () => {
  dismissedUpdateBanner = state?.shell?.updates?.version ?? '__dismissed__';
  renderDesktopSettings();
});
$('toolbar-update').addEventListener('click', async () => {
  const upd = state?.shell?.updates;
  if (!upd) return;
  if (upd.status === 'ready') {
    await triggerInstallUpdate();
    return;
  }
  switchView('settings');
  showSettingsSection('general');
});

function renderDesktopSettings() {
  for (const group of document.querySelectorAll('.shell-only')) group.hidden = !state.shell;
  const pill = $('update-status');
  const banner = $('update-banner');
  const toolbarBtn = $('toolbar-update');
  if (!state.shell) {
    pill.hidden = true;
    banner.hidden = true;
    toolbarBtn.hidden = true;
    return;
  }
  for (const key of DESKTOP_TOGGLES) if (!savingDesktop.has(`d-${key}`)) $(`d-${key}`).checked = state.settings[key];
  $('d-start_at_login').closest('.choice').hidden = !state.shell.can_start_at_login;
  // A pushed state must not overwrite a number that is being typed.
  if (document.activeElement !== $('d-idle_minutes')) $('d-idle_minutes').value = state.settings.idle_minutes;
  if (state.shell?.version) $('welcome-version').textContent = `Version ${state.shell.version}`;
  const { status, version, progress } = state.shell.updates;
  $('app-version').textContent = [`Version ${state.shell.version}.`, UPDATE_NOTES[status]?.(version, progress) ?? ''].filter(Boolean).join(' ');
  const checkBtn = $('update-check-btn');
  const installBtn = $('update-install-btn');
  checkBtn.hidden = status === 'ready';
  checkBtn.disabled = !['idle', 'failed'].includes(status);
  checkBtn.textContent = status === 'checking' ? 'Checking…'
    : status === 'downloading' ? `Downloading${typeof progress === 'number' ? ` ${progress}%` : '…'}`
      : status === 'failed' ? 'Try update check again'
        : 'Check for updates';
  installBtn.hidden = status !== 'ready';
  installBtn.disabled = false;
  installBtn.textContent = version ? `Restart to update to v${version}` : 'Restart to update';

  if (status === 'downloading') {
    pill.hidden = false;
    pill.disabled = false;
    pill.dataset.state = 'downloading';
    pill.textContent = `↓ Update v${version}${typeof progress === 'number' ? ` · ${progress}%` : ''}`;
    pill.title = 'Downloading verified update from GitHub Releases. Click to view in Settings.';
    toolbarBtn.hidden = false;
    toolbarBtn.disabled = false;
    toolbarBtn.className = 'btn';
    toolbarBtn.dataset.state = 'downloading';
    toolbarBtn.textContent = `↓ Updating v${version}${typeof progress === 'number' ? ` · ${progress}%` : ''}`;
    toolbarBtn.title = 'Downloading verified update in the background. Click to view details.';
    banner.hidden = true;
  } else if (status === 'ready') {
    const verTag = version ? `v${String(version).replace(/^v/i, '')}` : '';
    pill.hidden = false;
    pill.disabled = false;
    pill.dataset.state = 'ready';
    pill.textContent = `↻ Update ready: ${verTag}`;
    pill.title = `µSwarm ${verTag} is verified and ready. Click to restart and install.`;
    toolbarBtn.hidden = false;
    toolbarBtn.disabled = false;
    toolbarBtn.className = 'btn btn-primary';
    toolbarBtn.dataset.state = 'ready';
    toolbarBtn.textContent = `↻ Update to ${verTag}`;
    toolbarBtn.title = `Restart µSwarm now to install verified release ${verTag}.`;
    $('update-banner-title').textContent = `µSwarm ${verTag} is ready to install`;
    $('update-banner-install').disabled = false;
    $('update-banner-notes').href = verTag
      ? `https://github.com/bradAGI/uswarm/releases/tag/${encodeURIComponent(verTag)}`
      : 'https://github.com/bradAGI/uswarm/releases/latest';
    banner.hidden = dismissedUpdateBanner === (version ?? '__dismissed__');
  } else {
    pill.hidden = true;
    delete pill.dataset.state;
    toolbarBtn.hidden = true;
    delete toolbarBtn.dataset.state;
    banner.hidden = true;
  }
}

$('settings-form').addEventListener('change', async e => {
  const field = e.target;
  if (!field.id.startsWith('d-')) return;
  const value = field.type === 'checkbox' ? field.checked : field.valueAsNumber;
  savingDesktop.add(field.id);
  try {
    const saved = await api('PUT', '/api/settings', { [field.id.slice('d-'.length)]: value });
    savingDesktop.delete(field.id);
    applyState(saved);
    showSettingsStatus('Settings saved', 'ok');
  } catch (err) {
    savingDesktop.delete(field.id);
    // Blurred first, so that a refused number is replaced by the stored one.
    field.blur();
    renderDesktopSettings();
    showSettingsStatus(Object.values(err.errors ?? {}).join('; ') || err.message, 'err');
  }
});

// ============================================================
// Payments
// ============================================================
// Amounts of the payment token, real money: shown in whole tokens and kept by the node in its base units (lib/money.js).
const AMOUNT_FIELDS = ['payment_min_sale', 'payment_max_per_payment', 'payment_max_per_day'];
// Each switch, by its setting, and what the node reports of it: whether that is being done now.
const PAYMENT_SWITCHES = { accept_payments: 'accepting', pay_automatically: 'paying' };
const PAYMENT_STATUS = {
  settled: 'Received',
  settling: 'Being settled, or interrupted: looked up on the chain',
  not_settled: 'Never settled',
  confirmed: 'Confirmed on the chain',
  unconfirmed: 'Unconfirmed: the provider\'s word only',
  signed: 'Waiting for the provider',
  lapsed: 'Never collected',
};
const settler = () => document.querySelector('input[name="p-settler"]:checked')?.value;

function showPaymentsStatus(message, tone) {
  $('payments-status').textContent = message;
  $('payments-status').className = `status-msg ${tone}`;
}

async function renderBinding() {
  const address = $('p-payment_pay_to').value.trim();
  $('p-binding').hidden = !address;
  if (!address) return;
  try {
    $('p-binding-statement').value = (await api('GET', `/api/wallet/binding-statement?address=${encodeURIComponent(address)}`)).statement;
  } catch (err) {
    $('p-binding-statement').value = err.message;
  }
}

function networkDefaults(networkId) {
  return state?.payments?.networks?.[networkId] ?? null;
}

function fillPayments() {
  const { settings, payments } = state;
  for (const key of AMOUNT_FIELDS) $(`p-${key}`).value = fromBaseUnits(settings[key], TOKEN_DECIMALS);
  const known = Object.entries(payments.networks).map(([id, network]) => [id, `${network.name}, USDC`]);
  const options = Object.hasOwn(payments.networks, settings.payment_network) ? known : [...known, [settings.payment_network, `${settings.payment_network}, ${settings.payment_asset.name}`]];
  $('p-payment_network').innerHTML = options.map(([id, label]) => `<option value="${esc(id)}">${esc(label)}</option>`).join('');
  $('p-payment_network').value = settings.payment_network;
  const defaults = networkDefaults(settings.payment_network);
  $('p-payment_rpc_url').value = '';
  $('p-payment_rpc_url').placeholder = settings.payment_rpc_url
    ? `Saved: ${settings.payment_rpc_url}`
    : defaults?.rpcUrl
      ? `Default: ${defaults.rpcUrl}`
      : 'https://… (custom RPC server)';
  $('p-rpc-remove').hidden = !settings.payment_rpc_url;
  $('p-rpc-note').textContent = settings.payment_rpc_url
    ? 'Using your saved custom RPC server to read balances and confirm payments.'
    : defaults?.rpcUrl
      ? `Using Base's public RPC (${defaults.rpcUrl}) by default. Paste a custom Alchemy/QuickNode URL to override.`
      : 'Set an RPC server to read balances and confirm payments on-chain.';
  const self = settings.payment_facilitator === payments.self_facilitator;
  for (const radio of document.querySelectorAll('input[name="p-settler"]')) radio.checked = radio.value === (self ? 'self' : 'facilitator');
  $('p-payment_facilitator').value = self ? '' : (settings.payment_facilitator || defaults?.facilitatorUrl || '');
  $('p-sanctions_list_url').value = settings.sanctions_list_url;
  $('p-payment_pay_to').value = settings.payment_pay_to;
  $('p-payment_pay_to_signature').value = settings.payment_pay_to_signature;
  $('p-daily-cap-hint').textContent = `Per-payment cap: ${fromBaseUnits(settings.payment_max_per_payment, TOKEN_DECIMALS)} USDC (editable in Advanced).`;
  clearRefusal($('wallet-form'));
  renderBinding();
}

// The payment settings as the fields have them, switches aside. Throws when an amount is not one.
function paymentsPatch({ forKey = null } = {}) {
  const netId = $('p-payment_network').value;
  const defaults = networkDefaults(netId);
  let facilitator = settler() === 'self'
    ? state.payments.self_facilitator
    : $('p-payment_facilitator').value.trim();
  // 1-click default: on testnets with a public facilitator use it; on Base Mainnet default to self-settle over Base RPC.
  if (forKey === 'accept_payments' && !facilitator) {
    facilitator = defaults?.facilitatorUrl || state.payments.self_facilitator;
  }
  const patch = {
    payment_facilitator: facilitator,
    sanctions_list_url: $('p-sanctions_list_url').value.trim(),
    payment_pay_to: $('p-payment_pay_to').value.trim(),
    payment_pay_to_signature: $('p-payment_pay_to').value.trim() ? $('p-payment_pay_to_signature').value.trim() : '',
  };
  for (const key of AMOUNT_FIELDS) {
    const text = $(`p-${key}`).value.trim();
    patch[key] = toBaseUnits(text, TOKEN_DECIMALS);
    if (patch[key] === null) {
      const err = new Error(`${nameOf(key)}: enter an amount of USDC such as 0.05, with at most ${TOKEN_DECIMALS} decimals`);
      err.field = `p-${key}`;
      throw err;
    }
  }
  if (patch.payment_max_per_day < patch.payment_max_per_payment) {
    patch.payment_max_per_payment = patch.payment_max_per_day;
  }
  const network = state.payments.networks[netId];
  if (network) Object.assign(patch, { payment_network: netId, payment_asset: network.asset });
  const rpcInput = $('p-payment_rpc_url').value.trim();
  if (rpcInput) {
    patch.payment_rpc_url = rpcInput;
  } else if (forKey && !state.settings.payment_rpc_url && defaults?.rpcUrl) {
    // 1-click default Base RPC so balance & on-chain confirmation work immediately with zero API keys!
    patch.payment_rpc_url = defaults.rpcUrl;
  }
  return patch;
}

function dismissInlineDisclosure() {
  const box = $('payment-disclosure-inline');
  box.hidden = true;
  box.innerHTML = '';
}

// Saves `patch`; `fromForm` says it holds every field, which are then shown as the node stored them.
async function savePayments(patch, fromForm) {
  clearRefusal($('wallet-form'));
  try {
    applyState(await api('PUT', '/api/settings', patch));
  } catch (err) {
    showPaymentsStatus(explainRefusal(err), 'err');
    const first = $('wallet-form').querySelector('[aria-invalid]');
    if (first) {
      if (first.closest('#wallet-advanced')) $('wallet-advanced').open = true;
      first.focus();
    }
    return;
  }
  if (fromForm) fillPayments();
  refreshWallet();
  showPaymentsStatus('Payment settings saved', 'ok');
}

// Inline 2-line confirmation the first time the owner switches Earn USDC or Auto-pay on.
function showPaymentDisclosure(patch) {
  const { version, statements } = state.payments.disclosure;
  const box = $('payment-disclosure-inline');
  box.hidden = false;
  box.innerHTML = `<div class="wallet-inline-confirm">
    <p><strong>Enable USDC payments on Base?</strong> µSwarm will create a local hot wallet on this machine. Peer payments are final and non-refundable, and whoever can read your data directory can spend this wallet.</p>
    <details><summary style="font-size:12px;color:var(--text-secondary);cursor:pointer">Read full payment notice</summary><div class="prose" style="margin-top:6px;font-size:12px">${statements.map(s => `<p>${esc(s)}</p>`).join('')}</div></details>
    <div class="inline"><button type="button" class="btn btn-primary" id="payment-disclosure-accept">Confirm &amp; turn on</button><button type="button" class="btn" id="payment-disclosure-cancel">Cancel</button></div>
  </div>`;
  $('payment-disclosure-cancel').onclick = dismissInlineDisclosure;
  $('payment-disclosure-accept').onclick = async () => {
    dismissInlineDisclosure();
    try {
      applyState(await api('POST', '/api/payments/disclosure', { version }));
    } catch (err) {
      return showPaymentsStatus(err.message, 'err');
    }
    await savePayments(patch, true);
  };
}

function showPaymentsFieldError(err) {
  showPaymentsStatus(err.message, 'err');
  if (err.field && $(err.field)) {
    const field = $(err.field);
    field.setAttribute('aria-invalid', 'true');
    if (field.closest('#wallet-advanced')) $('wallet-advanced').open = true;
    field.focus();
  }
}

// Turning a switch on saves defaults + fields with it so 1-click works out of the box; turning it off saves the switch alone.
function setPaymentSwitch(key, on) {
  if (!on) {
    dismissInlineDisclosure();
    return savePayments({ [key]: false }, false);
  }
  let patch;
  try {
    patch = { ...paymentsPatch({ forKey: key }), [key]: true };
  } catch (err) {
    return showPaymentsFieldError(err);
  }
  const { disclosure } = state.payments;
  if (disclosure.accepted?.version !== disclosure.version) return showPaymentDisclosure(patch);
  return savePayments(patch, true);
}

for (const [key, doing] of Object.entries(PAYMENT_SWITCHES)) {
  // The box shows what the node does, never what was asked of it: a click asks, and the box
  // changes only when the node's state says the switch is on or off.
  $(`p-${key}`).addEventListener('click', e => {
    e.preventDefault();
    setPaymentSwitch(key, !state.payments[doing]);
  });
}

// Saving the simple Daily spend cap auto-derives a sensible per-payment cap (min(daily/5, 0.25 USDC))
// unless the user already edited per-payment cap directly in Advanced.
$('p-payment_max_per_day').addEventListener('change', async () => {
  const daily = toBaseUnits($('p-payment_max_per_day').value.trim(), TOKEN_DECIMALS);
  if (daily === null || daily <= 0) {
    showPaymentsStatus('Enter a daily cap in USDC such as 1.00', 'err');
    fillPayments();
    return;
  }
  const currentPer = state.settings.payment_max_per_payment;
  const derivedPer = Math.max(10_000, Math.min(Math.floor(daily / 5), 250_000, daily));
  const nextPer = currentPer > daily ? daily : (currentPer === 250_000 || currentPer === 100_000 ? derivedPer : Math.min(currentPer, daily));
  await savePayments({ payment_max_per_day: daily, payment_max_per_payment: nextPer }, true);
});
$('p-payment_pay_to').addEventListener('change', renderBinding);
$('p-rpc-remove').addEventListener('click', () => savePayments({ payment_rpc_url: '' }, true));
$('wallet-form').addEventListener('submit', e => {
  e.preventDefault();
  let patch;
  try {
    patch = paymentsPatch();
  } catch (err) {
    return showPaymentsFieldError(err);
  }
  return savePayments(patch, true);
});

// The wallet is read from the node when its view is open and something about it may have changed.
let walletSeen = '';
let lastWalletData = null;

async function refreshWallet() {
  let wallet;
  try {
    wallet = await api('GET', '/api/wallet');
  } catch (err) {
    return showPaymentsStatus(err.message, 'err');
  }
  lastWalletData = wallet;
  if (!wallet.address) {
    part('wallet-panel').html = '<label>Status</label><p class="muted">No wallet created yet. µSwarm creates a local Base wallet automatically when you turn on Earn USDC or Auto-pay below.</p>';
    return;
  }
  const { settings, payments } = state;
  const amount = units => `${formatTokenAmount(units)} in ${settings.payment_asset.name}`;
  const networkName = payments.networks[settings.payment_network]?.name ?? settings.payment_network;
  const balance = wallet.balance !== null ? amount(wallet.balance) : wallet.balance_error ?? 'Not read: set an RPC server in Advanced';
  const rows = wallet.payments.map(entry => `<tr>
      <td class="fit">${esc(new Date(entry.timestamp).toLocaleString())}</td>
      <td class="fit">${entry.direction === 'paid' ? 'Paid to' : 'Received from'}</td>
      <td>${esc(entry.peer_id.slice(0, 16))}</td>
      <td class="fit num">${usd(entry.usd)}</td>
      <td class="fit">${esc(PAYMENT_STATUS[entry.status] ?? entry.status)}</td>
    </tr>`).join('');
  part('wallet-panel').html = `<label for="wallet-balance">Balance</label>
    <div class="inline"><input type="text" id="wallet-balance" readonly value="${esc(balance)}"><button type="button" class="btn btn-primary" id="wallet-withdraw">Withdraw USDC</button></div>
    <label for="wallet-address">Address (${esc(networkName)})</label>
    <div class="inline"><input type="text" id="wallet-address" readonly value="${esc(wallet.address)}"><button type="button" class="btn" id="wallet-copy">Copy</button></div>
    <p class="hint">Send USDC on ${esc(networkName)} to top up (${usd(wallet.earned_usd)} earned · ${usd(wallet.spent_usd)} spent). Tokens sent on any other network are lost.</p>
    <label>Recent payments</label>
    <div class="recent-payments">${rows ? `<table><thead><tr><th class="fit">When</th><th class="fit"></th><th>Peer</th><th class="fit num" title="In USDC. A payment buys one credit for each 0.01 USDC with the peer paid">Amount</th><th class="fit">Status</th></tr></thead><tbody>${rows}</tbody></table>` : '<p class="hint">No USDC payments yet.</p>'}</div>
    <div class="payment-actions"><a class="btn" id="payments-export" href="/api/payments/export" download>Export CSV</a><button type="button" class="btn" id="wallet-recovery">Show recovery key</button></div>`;
}

function showWithdrawModal() {
  const wallet = lastWalletData;
  if (!wallet?.address) return;
  const balUnits = wallet.balance !== null ? BigInt(wallet.balance) : 0n;
  const balStr = fromBaseUnits(Number(balUnits), TOKEN_DECIMALS);
  const noGas = wallet.eth_balance !== null && BigInt(wallet.eth_balance) === 0n;
  const networkName = state.payments.networks[state.settings.payment_network]?.name ?? state.settings.payment_network;
  openModal(`<h3>Withdraw USDC (${esc(networkName)})</h3>
    <div class="prose">
      <p>Send USDC from this node's wallet to any ${esc(networkName)} address. Available: <strong>${esc(balStr)} USDC</strong>.</p>
      ${noGas ? '<p style="color:var(--warn, #d29922)"><strong>Gas note:</strong> This wallet currently has 0 ETH on Base. Send ~$0.01 of ETH on Base to this wallet address to pay network gas for a withdrawal.</p>' : ''}
    </div>
    <div class="form" style="padding:0;grid-template-columns:1fr;gap:8px;margin-top:8px">
      <label for="withdraw-to">Destination address (0x…)</label>
      <input type="text" id="withdraw-to" placeholder="0x…" spellcheck="false" autocomplete="off">
      <label for="withdraw-amount">Amount (USDC)</label>
      <div class="inline"><input type="text" inputmode="decimal" id="withdraw-amount" placeholder="${esc(balStr)}" spellcheck="false"><button type="button" class="btn" id="withdraw-max">Max</button></div>
    </div>
    <p class="status-msg err" id="withdraw-error" hidden></p>
    <p class="status-msg ok" id="withdraw-ok" hidden></p>
    <div class="inline" style="margin-top:12px"><button type="button" class="btn btn-primary" id="withdraw-confirm">Send withdrawal</button><button type="button" class="btn" id="withdraw-close">Close</button></div>`, true);
  $('withdraw-close').onclick = closeModal;
  $('withdraw-max').onclick = () => { $('withdraw-amount').value = balStr; };
  $('withdraw-confirm').onclick = async () => {
    $('withdraw-error').hidden = true;
    $('withdraw-ok').hidden = true;
    const to = $('withdraw-to').value.trim();
    const amount = toBaseUnits($('withdraw-amount').value.trim(), TOKEN_DECIMALS);
    if (!/^0x[0-9a-fA-F]{40}$/.test(to)) {
      $('withdraw-error').textContent = 'Enter a valid 0x destination address.';
      $('withdraw-error').hidden = false;
      return;
    }
    if (!amount || amount <= 0) {
      $('withdraw-error').textContent = 'Enter an amount of USDC greater than 0.';
      $('withdraw-error').hidden = false;
      return;
    }
    $('withdraw-confirm').disabled = true;
    $('withdraw-confirm').textContent = 'Sending…';
    try {
      const res = await api('POST', '/api/wallet/withdraw', { to, amount, confirm: true });
      $('withdraw-ok').textContent = `Sent ${fromBaseUnits(amount, TOKEN_DECIMALS)} USDC! Tx: ${res.hash.slice(0, 18)}…`;
      $('withdraw-ok').hidden = false;
      $('withdraw-confirm').hidden = true;
      refreshWallet();
    } catch (err) {
      $('withdraw-error').textContent = err.message;
      $('withdraw-error').hidden = false;
      $('withdraw-confirm').disabled = false;
      $('withdraw-confirm').textContent = 'Send withdrawal';
    }
  };
}

function renderPaymentsStatus() {
  const { payments } = state;
  const doing = [payments.accepting && 'Earning USDC', payments.paying && 'Auto-paying', payments.awaiting && `${plural(payments.awaiting, 'payment')} unanswered`].filter(Boolean);
  $('payments-state').hidden = doing.length === 0;
  $('payments-state').textContent = doing.join(' · ');
}

function renderPayments() {
  const { payments, settings, totals } = state;
  renderPaymentsStatus();
  const doing = [payments.accepting && 'Earning USDC', payments.paying && 'Auto-paying', payments.awaiting && `${plural(payments.awaiting, 'payment')} unanswered`].filter(Boolean);
  for (const [key, on] of Object.entries(PAYMENT_SWITCHES)) $(`p-${key}`).checked = payments[on];
  part('payments-banner').html = doing.length
    ? `<span class="state" data-tone="ok">On</span><span>${esc(doing.join(' · '))}.</span>`
    : '<span class="state">Optional</span><span><strong>µSwarm runs on free swarm ratio by default</strong> — no wallet or crypto required. Turn on USDC below only if you want to settle credit tabs in USDC or auto-top-up.</span>';
  const { addresses, refreshed_at: refreshedAt, error } = payments.sanctions;
  $('p-sanctions-note').textContent = `${addresses.toLocaleString()} addresses listed here, ${refreshedAt ? `last fetched ${new Date(refreshedAt).toLocaleString()}` : 'not fetched since the node started'}.`
    + (error ? ` The last fetch failed: ${error}` : '');
  const seen = JSON.stringify([payments.wallet, payments.awaiting, totals]);
  if (seen !== walletSeen && currentView === 'credits' && creditsTab === 'wallet') refreshWallet();
  walletSeen = seen;
}

// The key is shown only to an owner who asked for it and was told what showing it means.
function showRecoveryKey() {
  openModal(`<h3>Show the recovery key?</h3>
    <div class="prose">
      <p>The recovery key is the wallet. <strong>Anyone who sees it can take everything in it</strong>, and nobody can take that back.</p>
      <p>Show it only where nobody else can see your screen, write it down or keep it in a password manager, and never paste it into a website or a message.</p>
    </div>
    <textarea id="recovery-key" rows="3" readonly hidden></textarea>
    <p class="status-msg err" id="recovery-error" hidden></p>
    <div class="inline"><button class="btn" id="recovery-confirm">Show the key</button><button class="btn btn-primary" id="recovery-close">Close</button></div>`, true);
  $('recovery-close').onclick = closeModal;
  $('recovery-confirm').onclick = async () => {
    $('recovery-error').hidden = true;
    $('recovery-confirm').disabled = true;
    try {
      $('recovery-key').value = (await api('POST', '/api/wallet/recovery-key', { confirm: true })).recovery_key;
      $('recovery-key').hidden = false;
      $('recovery-confirm').hidden = true;
    } catch (err) {
      $('recovery-error').textContent = err.message;
      $('recovery-error').hidden = false;
    } finally {
      $('recovery-confirm').disabled = false;
    }
  };
}

$('wallet-panel').addEventListener('click', e => {
  if (e.target.id === 'wallet-recovery') showRecoveryKey();
  if (e.target.id === 'wallet-copy') copyText(e.target, $('wallet-address').value);
  if (e.target.id === 'wallet-withdraw') showWithdrawModal();
});

// ============================================================
// Dialogs
// ============================================================
// One dialog at a time. Escape closes one that may be left unanswered, and the keyboard goes
// back to where it was; the first-run notice must be answered.
let modalDismissable = false;
let modalOpener = null;

function openModal(html, dismissable) {
  modalOpener = document.activeElement;
  modalDismissable = dismissable;
  $('modal').innerHTML = html;
  $('modal-backdrop').classList.add('open');
  $('modal').focus();
}

function closeModal() {
  $('modal-backdrop').classList.remove('open');
  $('modal').innerHTML = '';
  modalOpener?.focus();
}

let lastHandledPendingLinkId = null;

function openPasteMagnetDialog() {
  openModal(`
    <h2>Open Magnet Link</h2>
    <p class="hint">Paste any BitTorrent <code>magnet:?xt=urn:btih:…</code> link for an open-weight model to download and verify it in µSwarm.</p>
    <form id="paste-magnet-form" class="modal-form">
      <label for="paste-magnet-input">Magnet link</label>
      <input type="text" id="paste-magnet-input" placeholder="magnet:?xt=urn:btih:…" spellcheck="false" autocomplete="off" required>
      <p class="status-msg err" id="paste-magnet-err" hidden></p>
      <div class="modal-actions">
        <button type="button" class="btn" id="paste-magnet-cancel">Cancel</button>
        <button type="submit" class="btn btn-primary" id="paste-magnet-go">Download Model</button>
      </div>
    </form>
  `, true);
  const input = $('paste-magnet-input');
  const errEl = $('paste-magnet-err');
  $('paste-magnet-cancel').addEventListener('click', closeModal);
  $('paste-magnet-form').addEventListener('submit', async e => {
    e.preventDefault();
    const raw = input.value.trim();
    if (!/^magnet:/i.test(raw)) {
      errEl.textContent = 'Paste a valid magnet:? link.';
      errEl.hidden = false;
      return;
    }
    const btn = $('paste-magnet-go');
    btn.disabled = true;
    btn.textContent = 'Starting…';
    errEl.hidden = true;
    try {
      await api('POST', '/api/pirateface/download', { magnet: raw });
      closeModal();
      switchView('models', 'local');
    } catch (err) {
      btn.disabled = false;
      btn.textContent = 'Download Model';
      errEl.textContent = err.message;
      errEl.hidden = false;
    }
  });
  input.focus();
}

function handlePendingLink() {
  const link = state?.pending_link;
  if (!link || !link.id || link.id === lastHandledPendingLinkId) return;
  lastHandledPendingLinkId = link.id;
  const clearLink = () => api('DELETE', `/api/external-link?id=${encodeURIComponent(link.id)}`).catch(() => {});

  if (link.kind === 'magnet') {
    const relayBlocked = Boolean(state?.settings?.privacy_relay_only);
    openModal(`
      <h2>Download Model from Magnet Link</h2>
      <p><strong>${esc(link.name || 'BitTorrent model')}</strong></p>
      <p class="hint mono" style="word-break:break-all">Infohash: ${esc(link.infohash || '')}</p>
      ${relayBlocked
        ? '<p class="status-msg err">Relay-only privacy mode is currently ON, which disables direct BitTorrent downloads. Turn off Relay-only mode in Settings to download magnet links.</p>'
        : '<p class="hint">µSwarm will download verified model files into your Library and never execute remote code.</p>'}
      <p class="status-msg err" id="ext-link-err" hidden></p>
      <div class="modal-actions">
        <button type="button" class="btn" id="ext-link-cancel">Cancel</button>
        ${relayBlocked ? '' : '<button type="button" class="btn btn-primary" id="ext-link-accept">Download Model</button>'}
      </div>
    `, true);
    $('ext-link-cancel').addEventListener('click', () => { clearLink(); closeModal(); });
    $('ext-link-accept')?.addEventListener('click', async () => {
      const btn = $('ext-link-accept');
      btn.disabled = true;
      btn.textContent = 'Starting…';
      try {
        await clearLink();
        await api('POST', '/api/pirateface/download', { magnet: link.uri });
        closeModal();
        switchView('models', 'local');
      } catch (err) {
        btn.disabled = false;
        btn.textContent = 'Download Model';
        const errEl = $('ext-link-err');
        errEl.textContent = err.message;
        errEl.hidden = false;
      }
    });
    return;
  }

  if (link.kind === 'model' && link.repo) {
    openModal(`
      <h2>Start Model in µSwarm</h2>
      <p><strong>${esc(link.repo)}</strong></p>
      <p class="hint">Runs locally on this device or automatically pools idle GPU Swarm peers while keeping prompts local.</p>
      <p class="status-msg err" id="ext-link-err" hidden></p>
      <div class="modal-actions">
        <button type="button" class="btn" id="ext-link-cancel">Cancel</button>
        <button type="button" class="btn btn-primary" id="ext-link-accept">▶ Start &amp; Chat</button>
      </div>
    `, true);
    $('ext-link-cancel').addEventListener('click', () => { clearLink(); closeModal(); });
    $('ext-link-accept').addEventListener('click', async () => {
      const btn = $('ext-link-accept');
      btn.disabled = true;
      btn.textContent = 'Starting…';
      try {
        await clearLink();
        addPoolModel(link.repo, 'auto');
        selectedPoolRepo = link.repo;
        applyState(await api('PUT', '/api/settings', { pipeline_model_dir: link.repo, pipeline_swarm: 'auto' }));
        applyState(await api('POST', '/api/pipeline/start', { model_dir: link.repo, swarm: 'auto' }));
        closeModal();
        switchView('chat');
      } catch (err) {
        btn.disabled = false;
        btn.textContent = '▶ Start & Chat';
        const errEl = $('ext-link-err');
        errEl.textContent = err.message;
        errEl.hidden = false;
      }
    });
  }
}

$('modal-backdrop').addEventListener('click', e => {
  if (e.target === $('modal-backdrop') && modalDismissable) closeModal();
});
document.addEventListener('keydown', e => {
  const open = $('modal-backdrop').classList.contains('open');
  if (!open) return;
  if (e.key === 'Escape' && modalDismissable) return closeModal();
  if (e.key !== 'Tab') return;
  const focusable = [...$('modal').querySelectorAll('a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')].filter(el => !el.hidden);
  if (!focusable.length) return;
  const first = focusable[0];
  const last = focusable.at(-1);
  if (e.shiftKey && (document.activeElement === first || document.activeElement === $('modal'))) {
    e.preventDefault();
    last.focus();
  } else if (!e.shiftKey && document.activeElement === last) {
    e.preventDefault();
    first.focus();
  }
});

// Every model of this device, to tick for sharing: ticked to begin with are those shared now and
// those that may be shared (lib/model-status.js); the rest say why not. Nothing changes until the owner confirms.
function openShareChooser() {
  const models = localModels();
  const rows = models.map(model => {
    const choice = shareChoice(model);
    const ticked = model.share_requested || choice.preselected;
    return `<label class="choice"><input type="checkbox" data-choose="${esc(model.name)}"${ticked ? ' checked' : ''}${choice.selectable ? '' : ' disabled'}>
      <span class="choice-main"><strong>${esc(model.name)}</strong>${choice.reason ? `<span>${esc(choice.reason)}</span>` : ''}</span></label>`;
  }).join('');
  openModal(`<h3>Choose what to share</h3>
    <div class="prose"><p>Peers can use the models you tick, and each answer earns you credit. Ticked to begin with are the models whose license is known to allow sharing.</p></div>
    <div class="choices">${rows}</div>
    <p class="status-msg err" id="share-error" hidden></p>
    <div class="inline"><button class="btn btn-primary" id="share-confirm">Share the ticked models</button><button class="btn" id="share-cancel">Cancel</button></div>`, true);
  $('share-cancel').onclick = closeModal;
  $('share-confirm').onclick = async () => {
    const listed = models.map(model => model.name);
    const ticked = [...$('modal').querySelectorAll('[data-choose]:checked')].map(box => box.dataset.choose);
    try {
      applyState(await api('PUT', '/api/settings', { shared_models: [...state.settings.shared_models.filter(name => !listed.includes(name)), ...ticked] }));
    } catch (err) {
      $('share-error').textContent = Object.values(err.errors ?? {}).join('; ') || err.message;
      $('share-error').hidden = false;
      return;
    }
    storage.write(SHARE_CHOSEN_KEY, true);
    closeModal();
    renderSetup();
  };
}

// What earns credit, for an owner whose request was refused for lack of it, with the way to start.
function showEarnCredit() {
  const models = localModels();
  openModal(`<h3>How to earn credit</h3>
    <div class="prose">
      <p>Peers extend credit to the nodes that serve them. A peer you answer lets you spend there what your answers earned, and peers that learn of your work from the receipts it signed extend you some credit too.</p>
      <p>Until you have earned some, each peer lets a newcomer spend a small allowance. <strong>Share a model</strong> and leave your node running to earn more.</p>
    </div>
    <div class="inline">${models.length ? '<button class="btn btn-primary" id="earn-share">Choose what to share</button>' : '<button class="btn btn-primary" id="earn-engine">Connect an engine</button>'}<button class="btn" id="earn-close">Close</button></div>`, true);
  $('earn-close').onclick = closeModal;
  if (models.length) {
    $('earn-share').onclick = () => {
      closeModal();
      openShareChooser();
    };
  } else {
    $('earn-engine').onclick = () => {
      closeModal();
      switchView('settings');
      showSettingsSection('engines');
    };
  }
}

// ============================================================
// Theme
// ============================================================
const THEME_KEY = 'sidecar_theme';
const THEMES = { system: 'System', light: 'Light', dark: 'Dark' };

// `system` follows the device; the other two pin the theme through the root's data-theme.
function applyTheme(theme) {
  if (theme === 'system') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  $('theme-name').textContent = `Theme: ${THEMES[theme]}`;
  $('theme-toggle').dataset.theme = theme;
}

$('theme-toggle').addEventListener('click', e => {
  const names = Object.keys(THEMES);
  const next = names[(names.indexOf(e.currentTarget.dataset.theme) + 1) % names.length];
  storage.write(THEME_KEY, next);
  applyTheme(next);
});
const savedTheme = storage.read(THEME_KEY, 'system');
applyTheme(Object.hasOwn(THEMES, savedTheme) ? savedTheme : 'system');

// ============================================================
// First run (LM Studio-inspired full-window welcome screen)
// ============================================================
const DISCLAIMER_KEY = 'sidecar_welcome_v3_2';
// The model the second step offers: the file as its repository lists it (size read 2026-12-11).
const FIRST_MODEL = {
  publisher: 'Qwen',
  name: 'Qwen3-4B',
  repo: 'Qwen/Qwen3-4B-GGUF',
  revision: 'main',
  file: 'Qwen3-4B-Q4_K_M.gguf',
  bytes: 2_497_280_256,
  tags: ['Q4_K_M', '4B', 'Apache-2.0'],
};
// The settings the third step offers, each shown only where it applies.
const WELCOME_TOGGLES = [
  { id: 'w-privacy-relay', setting: 'privacy_relay_only', title: 'Relay-only privacy mode', hint: 'Route peer traffic through relays to hide your IP address and nickname.', shown: () => true },
  { id: 'w-share-new', setting: 'share_new_models', title: 'Share open-license models automatically', hint: 'Offer each new open-license model to peers and build your swarm ratio.', shown: () => true },
  { id: 'w-seed-files', setting: 'share_model_files', title: 'Seed downloaded model files', hint: 'Let connected peers download the verified model files you share.', shown: () => true },
  { id: 'w-start-login', setting: 'start_at_login', title: 'Start µSwarm at login', hint: 'Launch quietly in the menu bar when you log in.', shown: () => Boolean(state.shell?.can_start_at_login) },
  { id: 'w-auto-update', setting: 'auto_update', title: 'Check for updates automatically', hint: 'Download verified GitHub Releases in the background and install on restart.', shown: () => Boolean(state.shell) },
];
$('welcome-model-publisher').textContent = FIRST_MODEL.publisher;
$('welcome-model-name').textContent = FIRST_MODEL.name;
$('welcome-model-tags').innerHTML = FIRST_MODEL.tags.map(tag => `<span>${esc(tag)}</span>`).join('');
$('welcome-toggles').innerHTML = WELCOME_TOGGLES.map(t => `<label class="welcome-toggle" for="${t.id}"><span><strong>${esc(t.title)}</strong><small>${esc(t.hint)}</small></span><input type="checkbox" id="${t.id}"></label>`).join('');

let welcomeStep = 1;
let welcomeStartedDownload = false;

const engineToInstall = () => Boolean(state?.managed_engine && !state.managed_engine.installed && state.managed_engine.status !== 'installing');

function welcomeEngineStatus(m) {
  if (!m) return ['muted', 'Not available on this node. Add an engine of your own under Engines.'];
  if (m.status === 'running') return ['ok', 'Running'];
  if (m.status === 'installing') return ['muted', `Installing… ${m.progress ?? 0}%`];
  if (m.installed) return ['ok', m.source === 'managed' && m.version ? `Installed · ${m.version}` : `Ready (${m.source_label ?? 'system'})`];
  if (m.status === 'error') return ['err', m.error ?? 'Could not be installed'];
  return ['muted', 'Not installed yet — installs automatically when you download below'];
}

function welcomeFirstModelState() {
  if (!state) return { status: 'missing', pct: 0 };
  const targetFile = FIRST_MODEL.file.toLowerCase();
  const targetRepo = FIRST_MODEL.repo.toLowerCase();
  const baseRepo = targetRepo.replace(/-gguf$/, '');
  const matchesText = v => typeof v === 'string' && (v.toLowerCase().includes(targetFile) || v.toLowerCase() === targetRepo || v.toLowerCase() === baseRepo);

  const downloads = state.downloads ?? [];
  const activeDl = downloads.find(d => isActiveDownload(d) && (matchesText(d.repo) || matchesText(d.file) || matchesText(d.name) || matchesText(d.path)));
  if (activeDl) {
    const pct = activeDl.total_bytes ? Math.min(100, Math.round(100 * activeDl.downloaded_bytes / activeDl.total_bytes)) : 0;
    return { status: 'downloading', pct, verifying: activeDl.status === 'verifying' };
  }
  const doneDl = downloads.find(d => d.status === 'completed' && (matchesText(d.repo) || matchesText(d.file) || matchesText(d.name) || matchesText(d.path)));
  if (doneDl) return { status: 'ready', pct: 100 };

  const inSeeded = (state.seeded_models ?? []).some(m => matchesText(m.path) || matchesText(m.name) || matchesText(m.repository) || matchesText(m.converted_from));
  if (inSeeded) return { status: 'ready', pct: 100 };

  const inLocal = (state.local_models ?? []).some(m => matchesText(m.name) || matchesText(m.repository) || matchesText(m.converted_from) || matchesText(m.declared_name));
  if (inLocal) return { status: 'ready', pct: 100 };

  const inManaged = (state.managed_engine?.available_models ?? []).some(m => matchesText(m.path) || matchesText(m.name));
  if (inManaged) return { status: 'ready', pct: 100 };

  return { status: 'missing', pct: 0 };
}

// The engine row, model status, and button wording follow the node's state while the second step shows.
function renderWelcomeEngine() {
  const m = state?.managed_engine;
  const [tone, text] = welcomeEngineStatus(m);
  const action = m?.installed || m?.status === 'running'
    ? '<span class="welcome-ready">✓ Ready</span>'
    : engineToInstall() ? '<button type="button" class="btn btn-sm" id="welcome-install-engine-btn">Install</button>' : '';
  $('welcome-engine').innerHTML = `<div class="welcome-card-head">
    <span class="welcome-card-name"><strong>llama-server</strong><span class="welcome-pill">Managed</span></span>
    <span class="welcome-card-tags"><span>GGUF</span>${action}</span>
  </div>
  <p class="welcome-status" data-tone="${tone}">${esc(text)}</p>`;

  const fm = welcomeFirstModelState();
  const extraTag = fm.status === 'ready'
    ? '<span class="welcome-ready">✓ Downloaded</span>'
    : fm.status === 'downloading'
      ? `<span class="welcome-pill">${fm.verifying ? 'Verifying…' : `Downloading ${fm.pct}%`}</span>`
      : '';
  $('welcome-model-tags').innerHTML = FIRST_MODEL.tags.map(tag => `<span>${esc(tag)}</span>`).join('') + extraTag;

  const btn = $('welcome-download-btn');
  const skipLink = $('welcome-next-btn');
  if (fm.status === 'ready') {
    btn.innerHTML = engineToInstall() ? 'Install engine &amp; continue →' : 'Continue →';
    skipLink.hidden = true;
  } else if (fm.status === 'downloading') {
    btn.innerHTML = 'Continue while downloading →';
    skipLink.hidden = true;
  } else {
    btn.innerHTML = `↓ ${engineToInstall() ? 'Install engine &amp; download' : 'Download'} ${esc(FIRST_MODEL.name)}<span class="welcome-cta-size">${fmtSize(FIRST_MODEL.bytes)}</span>`;
    skipLink.hidden = false;
  }
}

function fillWelcomeToggles() {
  for (const t of WELCOME_TOGGLES) {
    $(t.id).closest('.welcome-toggle').hidden = !state || !t.shown();
    $(t.id).checked = Boolean(state?.settings[t.setting]);
  }
  $('welcome-downloading').hidden = !welcomeStartedDownload;
  $('welcome-downloading').textContent = `Downloading ${FIRST_MODEL.name} in the background — Transfers will open next.`;
}

function showWelcomeStep(step) {
  welcomeStep = step;
  for (const id of ['welcome-error', 'welcome-error-3']) $(id).hidden = true;
  if (step === 3) renderWelcomeEngine();
  if (step === 4) fillWelcomeToggles();
  for (const el of document.querySelectorAll('[data-welcome-step]')) {
    el.hidden = el.dataset.welcomeStep !== String(step);
    // The step itself takes the focus, so that Tab starts at its top and no button is ringed unasked.
    if (!el.hidden) el.focus();
  }
}

function openWelcomeScreen() {
  welcomeStartedDownload = false;
  $('welcome-details').hidden = true;
  $('welcome-screen').hidden = false;
  showWelcomeStep(1);
}

function closeWelcomeScreen() {
  storage.write(DISCLAIMER_KEY, 1);
  $('welcome-screen').hidden = true;
}

function showDisclaimer() {
  if (storage.read(DISCLAIMER_KEY, null)) return;
  openWelcomeScreen();
}

// The engine's whole download is awaited by the node, so nothing here waits for it: the row
// follows the pushed state, and a failure arrives there as the engine's own error.
function installWelcomeEngine() {
  api('POST', '/api/managed-engine/install', {}).then(applyState, err => console.warn(`Managed engine install: ${err.message}`));
}

$('disclaimer-accept-btn').addEventListener('click', () => {
  storage.write(DISCLAIMER_KEY, 1);
  showWelcomeStep(2);
});
$('welcome-terms-toggle').addEventListener('click', () => {
  const details = $('welcome-details');
  details.hidden = !details.hidden;
  $('welcome-screen').classList.toggle('terms-open', !details.hidden);
});
$('welcome-back-btn').addEventListener('click', () => showWelcomeStep(1));
$('welcome-how-next-btn').addEventListener('click', () => showWelcomeStep(3));
$('welcome-back-3').addEventListener('click', () => showWelcomeStep(2));
$('welcome-back-4').addEventListener('click', () => showWelcomeStep(3));
$('welcome-skip-btn').addEventListener('click', closeWelcomeScreen);
$('welcome-skip-btn-3').addEventListener('click', closeWelcomeScreen);
$('welcome-skip-btn-4').addEventListener('click', closeWelcomeScreen);
$('welcome-next-btn').addEventListener('click', () => showWelcomeStep(4));
$('welcome-engine').addEventListener('click', e => {
  if (e.target.closest('#welcome-install-engine-btn')) installWelcomeEngine();
});
$('welcome-download-btn').addEventListener('click', async e => {
  const button = e.currentTarget;
  button.disabled = true;
  $('welcome-error').hidden = true;
  if (engineToInstall()) installWelcomeEngine();
  const fm = welcomeFirstModelState();
  if (fm.status === 'ready' || fm.status === 'downloading') {
    welcomeStartedDownload = fm.status === 'downloading';
    button.disabled = false;
    showWelcomeStep(4);
    return;
  }
  try {
    const { repo, revision, file } = FIRST_MODEL;
    const pulled = await api('POST', '/api/models/pull-hf', { repo, revision, file });
    applyState(pulled.state);
    welcomeStartedDownload = true;
    showWelcomeStep(4);
  } catch (err) {
    $('welcome-error').textContent = err.message;
    $('welcome-error').hidden = false;
  } finally {
    button.disabled = false;
  }
});
$('welcome-toggles').addEventListener('change', () => { $('welcome-error-3').hidden = true; });
$('welcome-finish-btn').addEventListener('click', async e => {
  const button = e.currentTarget;
  const changed = state ? WELCOME_TOGGLES.filter(t => t.shown() && $(t.id).checked !== Boolean(state.settings[t.setting])) : [];
  button.disabled = true;
  $('welcome-error-3').hidden = true;
  try {
    if (changed.length) {
      applyState(await api('PUT', '/api/settings', Object.fromEntries(changed.map(t => [t.setting, $(t.id).checked]))));
      fillSettings();
    }
  } catch (err) {
    $('welcome-error-3').textContent = Object.values(err.errors ?? {}).join('; ') || err.message;
    $('welcome-error-3').hidden = false;
    return;
  } finally {
    button.disabled = false;
  }
  closeWelcomeScreen();
  if (!welcomeStartedDownload) return;
  discoverTab = 'transfers';
  switchView('discover');
  discoverPaneControl.expand();
  renderDiscover();
});
$('show-welcome-btn')?.addEventListener('click', openWelcomeScreen);

// Drag-to-resize column headers across all main tables (persisted in localStorage; double-click to reset).
const COL_WIDTHS_KEY = 'sidecar_col_widths';
const savedColWidths = storage.read(COL_WIDTHS_KEY, {}) || {};

function colKeyOf(th, idx) {
  const sortEl = th.querySelector('[data-sort], [data-peer-sort], [data-discover-sort]');
  return sortEl?.dataset.sort || sortEl?.dataset.peerSort || sortEl?.dataset.discoverSort || th.textContent.trim().toLowerCase() || `col-${idx}`;
}

function decorateResizableTable(table) {
  if (!table?.id) return;
  const ths = [...table.querySelectorAll('thead tr:first-child > th')];
  if (!ths.length) return;
  const widths = savedColWidths[table.id] || {};
  let hasCustom = false;
  ths.forEach((th, idx) => {
    if (th.classList.contains('col-gear')) return;
    const key = colKeyOf(th, idx);
    th.dataset.colKey = key;
    if (Number.isFinite(widths[key]) && widths[key] >= 44) {
      th.style.width = `${widths[key]}px`;
      th.style.maxWidth = 'none';
      hasCustom = true;
    }
    if (!th.querySelector('.col-resizer')) {
      const handle = document.createElement('span');
      handle.className = 'col-resizer';
      handle.title = 'Drag to resize column (double-click to reset)';
      handle.setAttribute('aria-hidden', 'true');
      th.append(handle);
    }
  });
  table.classList.toggle('cols-resized', hasCustom);
  if (!hasCustom) table.style.tableLayout = '';
}

function initResizableTables() {
  const tables = [...document.querySelectorAll('table[id]')];
  for (const t of tables) {
    decorateResizableTable(t);
    const thead = t.querySelector('thead');
    if (thead) {
      new MutationObserver(() => decorateResizableTable(t)).observe(thead, { childList: true, subtree: true });
    }
  }
  let suppressClickUntil = 0;
  document.addEventListener('click', e => {
    if (Date.now() < suppressClickUntil && e.target.closest('th')) {
      e.stopPropagation();
      e.preventDefault();
    }
  }, true);

  document.addEventListener('dblclick', e => {
    const handle = e.target.closest('.col-resizer');
    if (!handle) return;
    e.preventDefault();
    e.stopPropagation();
    const th = handle.closest('th');
    const table = handle.closest('table[id]');
    if (!th || !table) return;
    const key = th.dataset.colKey;
    th.style.width = '';
    th.style.maxWidth = '';
    if (savedColWidths[table.id] && key) {
      delete savedColWidths[table.id][key];
      if (!Object.keys(savedColWidths[table.id]).length) {
        delete savedColWidths[table.id];
        table.classList.remove('cols-resized');
        table.style.tableLayout = '';
      }
      storage.write(COL_WIDTHS_KEY, savedColWidths);
    }
    suppressClickUntil = Date.now() + 250;
  });

  document.addEventListener('pointerdown', e => {
    const handle = e.target.closest('.col-resizer');
    if (!handle || e.button !== 0) return;
    const th = handle.closest('th');
    const table = handle.closest('table[id]');
    if (!th || !table) return;
    e.preventDefault();
    e.stopPropagation();

    // Freeze current widths on all sibling headers before switching to fixed layout so nothing jumps.
    const ths = [...table.querySelectorAll('thead tr:first-child > th')];
    for (const col of ths) {
      if (col.classList.contains('col-gear')) continue;
      if (!col.style.width) {
        col.style.width = `${Math.max(48, Math.round(col.getBoundingClientRect().width))}px`;
        col.style.maxWidth = 'none';
      }
    }
    table.classList.add('cols-resized');

    const startX = e.clientX;
    const startW = Math.round(th.getBoundingClientRect().width);
    const key = th.dataset.colKey || colKeyOf(th, ths.indexOf(th));
    handle.classList.add('dragging');
    document.body.classList.add('col-resizing');
    handle.setPointerCapture?.(e.pointerId);

    const onMove = ev => {
      const nextW = Math.max(44, Math.min(900, Math.round(startW + (ev.clientX - startX))));
      th.style.width = `${nextW}px`;
      th.style.maxWidth = 'none';
    };
    const onUp = () => {
      handle.classList.remove('dragging');
      document.body.classList.remove('col-resizing');
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      const finalW = Math.round(th.getBoundingClientRect().width);
      savedColWidths[table.id] = { ...(savedColWidths[table.id] || {}), [key]: finalW };
      storage.write(COL_WIDTHS_KEY, savedColWidths);
      suppressClickUntil = Date.now() + 250;
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  });
}

initResizableTables();
switchView('chat');
renderChat();
showDisclaimer();
