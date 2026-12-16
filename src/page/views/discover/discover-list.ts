// Discover: the Swarm P2P and Hugging Face catalog, loading it, and its list of repositories.
import { esc } from '../../shared/ui/escape-html.ts';
import { DISCOVER_COLUMNS, FORMAT_LABELS, sortedBy } from '../../shared/ui/table-sort.ts';
import { plural } from '../../lib/format.ts';
import { discoverModels, downloadSwarmModel, fetchHfFiles, findModels, pullHf } from '../../store/actions/models.ts';
import { receiveNodeState } from '../../store/actions/node.ts';
import { allModels } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { alertContent, alertMessage, showAlertStrip } from '../../components/alert-strip.ts';
import { badge, chip } from '../../components/badge.ts';
import { button } from '../../components/button.ts';
import { icon } from '../../components/icon.ts';
import { stateChip } from '../../components/state-chip.ts';
import { $, into, part } from '../../components/dom.ts';
import { headerCells, plainHeaderCells } from '../../components/data-table.ts';
import { isActiveDownload } from '../models/model-pane.ts';
import { MAGNET_ICO } from '../models/row-menu.ts';
import { renderWanted } from '../models/wanted.ts';
import { discoverPaneControl, switchView } from '../shell/sidebar.ts';
import { renderDiscoverDetail } from './discover-detail.ts';

// (DHT lookups in Discover run automatically in the background; Wanted rows keep targeted Find on DHT.)

// TODO(framework): Discover keeps the catalog it loaded, its paging and the request in flight in
// this module, and loadDiscover() and loadMoreDiscover() fetch, keep the answer and draw in one go.
// The filters and selection are in the store; the loaded catalog would move there with its loading.
let discoverItems = [];
let discoverTotal = 0;
let discoverOffset = 0;
export const discoverFilesCache = new Map(); // "repo@rev" -> { loading, data, error }
const discoverDhtProbed = new Set(); // avoid redundant background DHT probes per session
let discoverReqSeq = 0;

export function probeDhtQuietly(query) {
  if (!query || discoverDhtProbed.has(query.toLowerCase())) return;
  discoverDhtProbed.add(query.toLowerCase());
  findModels({ query }).catch(() => {});
}

export function fmtCompact(n) {
  if (n === null || n === undefined) return '—';
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1).replace(/\.0$/, '')}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1).replace(/\.0$/, '')}K`;
  return String(n);
}

export function discoverKeyOf(item) {
  if (item.repo) return item.repo.toLowerCase();
  if (item.pirateface?.infohash) return `pf:${item.pirateface.infohash}`;
  return `id:${item.swarm_model_id}`;
}

export function discoverDownloadFor(item, fileName = null) {
  const dls = getState().node?.downloads ?? [];
  if (item.pirateface?.infohash) {
    const byHash = dls.find(d => d.model_id === `pf:${item.pirateface.infohash}`);
    if (byHash) return byHash;
  }
  if (fileName && item.repo) {
    const exact = dls.find(d => d.model_id === `hf:${item.repo.toLowerCase()}@${getState().discoverRevision}/${fileName}`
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

export function sortedDiscoverItems() {
  const column = DISCOVER_COLUMNS.find(c => c.key === getState().discoverView.sort);
  return column ? sortedBy(discoverItems, column, getState().discoverView.descending) : discoverItems;
}

export function selectedDiscoverItem() {
  return discoverItems.find(item => discoverKeyOf(item) === getState().discoverSelected) ?? null;
}

export async function loadDiscover() {
  const seq = ++discoverReqSeq;
  update({ discoverLoading: true });
  update({ discoverLoadingMore: false });
  discoverOffset = 0;
  update({ discoverHasMore: false });
  update({ discoverError: '' });
  renderDiscover();
  try {
    const pageLimit = (getState().discoverSource === 'bt_index' || getState().discoverSource === 'pirateface') ? 100 : 50;
    const serverSort = (getState().discoverView.sort === 'seeders' || getState().discoverView.sort === 'leechers')
      ? getState().discoverView.sort
      : getState().discoverSort;
    const serverDir = (getState().discoverView.sort === 'seeders' || getState().discoverView.sort === 'leechers')
      ? (getState().discoverView.descending ? 'desc' : 'asc')
      : 'desc';
    const qs = new URLSearchParams({
      q: getState().discoverQuery,
      format: getState().discoverFormat,
      source: getState().discoverSource,
      sort: serverSort,
      dir: serverDir,
      limit: String(pageLimit),
      offset: '0',
    });
    const res = await discoverModels(qs);
    if (seq !== discoverReqSeq) return;
    discoverItems = res.items ?? [];
    discoverTotal = res.total ?? discoverItems.length;
    update({ discoverHasMore: Boolean(res.has_more) });
    discoverOffset = typeof res.next_offset === 'number' ? res.next_offset : discoverItems.length;
    update({ discoverLoaded: true });
    update({ discoverError: res.hf_error ? `Showing live P2P swarm models only (${res.hf_error})` : '' });
    if (getState().discoverSelected && !selectedDiscoverItem()) update({ discoverSelected: null });
    if (!getState().discoverSelected && discoverItems.length) {
      const first = sortedDiscoverItems()[0];
      update({ discoverSelected: discoverKeyOf(first) });
      if (first.repo && !first.swarm_downloadable) inspectDiscoverRepo(first.repo, 'main');
    }
    const scroller = $('discover-scroll');
    if (scroller) scroller.scrollTop = 0;
  } catch (err) {
    if (seq !== discoverReqSeq) return;
    update({ discoverError: err.message });
  } finally {
    if (seq === discoverReqSeq) {
      update({ discoverLoading: false });
      renderDiscover();
    }
  }
}

export async function loadMoreDiscover() {
  if (getState().discoverLoading || getState().discoverLoadingMore || !getState().discoverHasMore || getState().discoverWantedMode) return;
  const seq = discoverReqSeq;
  update({ discoverLoadingMore: true });
  renderDiscoverMore();
  try {
    const pageLimit = 100;
    const serverSort = (getState().discoverView.sort === 'seeders' || getState().discoverView.sort === 'leechers')
      ? getState().discoverView.sort
      : getState().discoverSort;
    const serverDir = (getState().discoverView.sort === 'seeders' || getState().discoverView.sort === 'leechers')
      ? (getState().discoverView.descending ? 'desc' : 'asc')
      : 'desc';
    const qs = new URLSearchParams({
      q: getState().discoverQuery,
      format: getState().discoverFormat,
      source: getState().discoverSource,
      sort: serverSort,
      dir: serverDir,
      limit: String(pageLimit),
      offset: String(discoverOffset),
    });
    const res = await discoverModels(qs);
    if (seq !== discoverReqSeq) return;
    const seen = new Set(discoverItems.map(discoverKeyOf));
    const incoming = (res.items ?? []).filter(item => !seen.has(discoverKeyOf(item)));
    discoverItems = [...discoverItems, ...incoming];
    discoverTotal = Math.max(res.total ?? 0, discoverItems.length);
    discoverOffset = typeof res.next_offset === 'number' ? res.next_offset : (discoverOffset + (res.items ?? []).length);
    update({ discoverHasMore: Boolean(res.has_more) && (res.items ?? []).length > 0 });
  } catch (err) {
    if (seq === discoverReqSeq) update({ discoverError: err.message });
  } finally {
    if (seq === discoverReqSeq) {
      update({ discoverLoadingMore: false });
      renderDiscover();
    }
  }
}

function renderDiscoverMore() {
  const el = $('discover-more');
  if (!el) return;
  if (getState().discoverWantedMode || getState().discoverLoading || !discoverItems.length || !getState().discoverHasMore) {
    el.hidden = true;
    return;
  }
  const remaining = Math.max(0, discoverTotal - discoverItems.length);
  el.hidden = false;
  part('discover-more').html = `<span class="muted">Showing ${discoverItems.length.toLocaleString()} of ${discoverTotal.toLocaleString()} models${remaining ? ` (${remaining.toLocaleString()} more in local BitTorrent index)` : ''}</span>
    <span class="spacer"></span>
    ${button({ tip: 'Fetch the next 100 results', label: getState().discoverLoadingMore ? 'Loading more…' : 'Load 100 more', small: true, id: 'discover-load-more', disabled: getState().discoverLoadingMore })}`;
}

export async function inspectDiscoverRepo(repo, revision = 'main', force = false) {
  if (!repo) return;
  const key = `${repo.toLowerCase()}@${revision}`;
  const cached = discoverFilesCache.get(key);
  if (!force && (cached?.loading || cached?.data)) return;
  discoverFilesCache.set(key, { loading: true, data: null, error: null });
  renderDiscoverDetail();
  try {
    const data = await fetchHfFiles(repo, revision);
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

export async function openDiscover(repo = '', revision = 'main') {
  update({ discoverNotice: '' });
  update({ discoverError: '' });
  update({ discoverRevision: revision || 'main' });
  if (repo) {
    update({ discoverQuery: repo.trim() });
    update({ discoverFormat: 'all' });
    ($('discover-search') as HTMLInputElement).value = getState().discoverQuery;
    update({ discoverSelected: getState().discoverQuery.toLowerCase() });
    update({ discoverTab: 'files' });
  }
  switchView('discover');
  discoverPaneControl.expand();
  await loadDiscover();
  if (repo) {
    const match = discoverItems.find(item => item.repo?.toLowerCase() === repo.trim().toLowerCase());
    if (match) {
      update({ discoverSelected: discoverKeyOf(match) });
      inspectDiscoverRepo(match.repo, getState().discoverRevision);
      renderDiscover();
    }
  }
}

// A pull from the swarm names the model's id and may name no repository.
interface DiscoverPull {
  repo?: string;
  revision?: string;
  file?: string;
  swarmModelId?: string;
  button?: HTMLButtonElement;
  autoStart?: boolean;
  autoShare?: boolean;
}

export async function startDiscoverPull({ repo, revision = 'main', file = null, swarmModelId = null, button = null, autoStart = true, autoShare = false }: DiscoverPull) {
  update({ discoverError: '' });
  update({ discoverNotice: '' });
  if (button) button.disabled = true;
  try {
    if (swarmModelId && !file) {
      await downloadSwarmModel({ model_id: swarmModelId });
      update({ discoverNotice: `Downloading ${repo ?? swarmModelId.slice(0, 12)} directly from the µSwarm P2P network over encrypted iroh QUIC.` });
    } else {
      const res = await pullHf({ repo, revision, ...(file ? { file } : {}), auto_start: autoStart, auto_share: autoShare });
      receiveNodeState(res.state);
      const isGguf = !file || file.toLowerCase().endsWith('.gguf');
      update({ discoverNotice: res.source === 'p2p'
        ? `Downloading ${repo} directly from the µSwarm P2P network over encrypted iroh QUIC${autoStart && isGguf ? ' — will start automatically when done' : ''}.`
        : `Pulling ${file ? `${repo}/${file}` : repo} over verified HTTPS${autoStart && isGguf ? ' — will auto-start llama-server when done' : ''}.` });
    }
    discoverPaneControl.expand();
    renderDiscover();
  } catch (err) {
    if (err.message.includes('pick which') && repo) {
      update({ discoverSelected: repo.toLowerCase() });
      update({ discoverTab: 'files' });
      discoverPaneControl.expand();
      update({ discoverNotice: err.message });
      inspectDiscoverRepo(repo, revision);
      renderDiscover();
    } else {
      update({ discoverError: err.message });
      renderDiscoverAlert();
    }
  } finally {
    if (button) button.disabled = false;
  }
}

export function renderDiscoverAlert() {
  const messages = [
    getState().discoverError ? alertMessage(getState().discoverError, 'err') : '',
    getState().discoverNotice ? alertMessage(getState().discoverNotice, 'peer') : '',
  ].filter(Boolean);
  showAlertStrip($('discover-alert'), alertContent(messages), getState().discoverError ? 'err' : 'info');
}

// Live-syncs newly connected P2P/DHT swarm seeders from SSE `state` into `discoverItems`.
function mergeLiveSwarmIntoDiscover() {
  if (!getState().node) return;
  const swarmByRepo = new Map();
  const swarmById = new Map();
  for (const m of [...(getState().node.network_models ?? []), ...(getState().node.swarm_models ?? [])] as Record<string, any>[]) {
    if (!m.downloadable && !m.seeders) continue;
    const peers = Math.max(1, (m.offers ?? []).filter(o => o.downloadable).length || (m.seeders ?? 0) || 1);
    const info = { model_id: m.model_id, peers, file_bytes: m.file_bytes ?? null };
    swarmById.set(m.model_id, info);
    for (const r of [m.repository, m.converted_from, m.name]) {
      if (typeof r === 'string' && r.includes('/')) swarmByRepo.set(r.toLowerCase(), info);
    }
  }
  const localIds = new Set([...allModels().filter(m => m.local).map(m => m.model_id)]);
  const dhtCounts = getState().node.pirateface_counts?.counts ?? {};
  const dhtPending = new Set(getState().node.pirateface_counts?.pending ?? []);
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

export function renderDiscover() {
  mergeLiveSwarmIntoDiscover();
  ($('discover-source') as HTMLSelectElement).value = getState().discoverSource;
  ($('discover-format') as HTMLSelectElement).value = getState().discoverFormat;
  ($('discover-sort') as HTMLSelectElement).value = getState().discoverSort;
  $('discover-sort').parentElement.hidden = getState().discoverWantedMode || getState().discoverSource === 'swarm';
  const wantedN = getState().node?.wanted?.length ?? 0;
  $('discover-wanted-count').textContent = String(wantedN);
  $('discover-wanted-toggle').hidden = wantedN === 0 && !getState().discoverWantedMode;
  $('discover-wanted-toggle').setAttribute('aria-pressed', String(getState().discoverWantedMode));
  $('discover-table').hidden = getState().discoverWantedMode;
  $('wanted-table').hidden = !getState().discoverWantedMode;
  if (getState().discoverWantedMode) {
    $('discover-empty').hidden = true;
    $('discover-more').hidden = true;
    $('discover-count').textContent = plural(wantedN, 'requested model');
    renderDiscoverAlert();
    renderWanted();
    renderDiscoverDetail();
    return;
  }
  $('wanted-empty').hidden = true;
  const pfBtn = $('discover-pf-sync') as HTMLButtonElement;
  if (pfBtn && getState().node?.pirateface) {
    const pf = getState().node.pirateface;
    pfBtn.disabled = pf.status === 'syncing';
    const pfText = pf.status === 'syncing'
      ? 'Syncing magnets…'
      : pf.count > 0
        ? `${fmtCompact(pf.count)} magnets`
        : 'Sync magnets';
    into(pfBtn).html = `${icon('refresh')} <span class="filter-pill__label">${esc(pfText)}</span>`;
    pfBtn.dataset.tip = pf.count > 0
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
  countEl.textContent = getState().discoverLoading ? 'Searching…' : `${countLabel}${suffix}`;
  countEl.title = getState().discoverLoading
    ? ''
    : `Showing ${rows.length.toLocaleString()} of ${discoverTotal.toLocaleString()} models (${pfCount} BitTorrent${swarmCount ? `, ${swarmCount} from µSwarm peers` : ''})`;
  renderDiscoverAlert();
  part('discover-columns').html = `${headerCells(DISCOVER_COLUMNS, getState().discoverView, 'data-discover-sort')}${plainHeaderCells([{ label: 'Action', head: 'fit col-action' }])}`;

  part('discover-tbody').html = rows.map(item => {
    const key = discoverKeyOf(item);
    const selected = key === getState().discoverSelected;
    const dl = discoverDownloadFor(item);
    const sourceBadge = item.swarm_downloadable
      ? `${stateChip(plural(item.swarm_peers || 1, 'peer'), 'ok', { title: 'Seeded by connected peers' })}${item.pirateface ? ` ${badge('', { ok: true, html: MAGNET_ICO, title: 'Also available via BitTorrent magnet' })}` : ''}`
      : item.pirateface
        ? stateChip('BitTorrent', 'ok', { html: MAGNET_ICO, title: `BitTorrent magnet (${item.pirateface.infohash?.slice(0, 12) || ''})` })
        : item.gated
          ? '<span class="muted" title="Requires approval on Hugging Face">Gated</span>'
          : '<span class="muted" title="Downloads from Hugging Face and seeds to peers once saved">Hugging Face</span>';
    const formatBadge = chip(FORMAT_LABELS[item.format] ?? item.format ?? 'Other', { modifier: 'format' });
    let action;
    if (isActiveDownload(dl)) {
      const pct = dl.total_bytes ? Math.min(100, Math.round(100 * dl.downloaded_bytes / dl.total_bytes)) : 0;
      const lbl = dl.status === 'verifying' ? 'Verifying…' : dl.phase === 'metadata' ? 'Finding peers…' : `${pct}%`;
      action = `<span class="mono">${esc(lbl)}</span> ${button({ tip: 'Stop this download', label: 'Cancel', small: true, data: { downloadCancel: dl.model_id } })}`;
    } else if (item.local || dl?.status === 'completed') {
      action = button({ tip: 'Show this model in the Library', label: 'Open in Library', html: icon('library'), small: true, className: 'btn-row', data: { discoverLibrary: item.repo ?? item.name ?? '' } });
    } else if (item.pirateface?.raw_magnet) {
      action = button({ tip: 'Download it over BitTorrent from its magnet link', label: 'Download', html: MAGNET_ICO, small: true, className: 'btn-row', data: { discoverPfMagnet: item.pirateface.magnet } });
    } else if (item.swarm_downloadable) {
      action = button({ tip: 'Download it from peers, checked against its fingerprint', label: 'Download', html: icon('download'), small: true, className: 'btn-row', data: { discoverP2p: item.swarm_model_id, discoverRepo: item.repo ?? '' } });
    } else if (item.gated) {
      action = '<span class="muted">Gated</span>';
    } else if ((getState().discoverSource === 'bt_index' || getState().discoverSource === 'pirateface') && item.repo && item.pirateface) {
      action = button({ tip: 'Download it over BitTorrent, each file checked against Hugging Face', label: 'Download', html: MAGNET_ICO, small: true, className: 'btn-row', data: { discoverPfRepo: item.repo } });
    } else if (item.format === 'gguf') {
      action = button({ tip: 'Choose which of its files to download', label: 'Files…', html: `<span class="row-action__icon">${icon('folder')}</span>`, small: true, className: 'btn-row', data: { discoverInspect: item.repo } });
    } else if (item.repo) {
      action = button({ tip: 'Download it from Hugging Face, then seed it to peers', label: 'Download', html: icon('download'), small: true, className: 'btn-row', data: { discoverPull: item.repo } });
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
      <td class="fit num"${totalSeeds === null && !item.dht_pending ? ' data-empty' : ''} title="${esc(seedsTitle)}">${seedsCell}</td>
      <td class="fit num"${totalLeechers === null && !item.dht_pending ? ' data-empty' : ''} title="${esc(leechersTitle)}">${leechersCell}</td>
      <td class="fit wide">${esc(item.license ?? '—')}</td>
      <td class="fit num wide">${fmtCompact(item.downloads)}</td>
      <td class="fit num wide">${fmtCompact(item.likes)}</td>
      <td class="fit col-action">${action}</td>
    </tr>`;
  }).join('');

  $('discover-empty').hidden = rows.length > 0;
  if (!rows.length) {
    into($('discover-empty')).html = getState().discoverLoading
      ? '<p>Loading available models…</p>'
      : '<p>No models found. Try another search term, change filters, or paste any Hugging Face <code>org/repo</code> id.</p>';
  }
  renderDiscoverMore();
  renderDiscoverDetail();
}
