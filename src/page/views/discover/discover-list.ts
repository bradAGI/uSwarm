// Discover: the Swarm P2P and Hugging Face catalog, loading it, and its list of repositories.
import { esc } from '../../shared/ui/escape-html.ts';
import { DISCOVER_COLUMNS, FORMAT_LABELS, sortedBy } from '../../shared/ui/table-sort.ts';
import { plural } from '../../lib/format.ts';
import { discoverModels, downloadSwarmModel, fetchHfFiles, findModels, pullHf } from '../../store/actions/models.ts';
import { receiveNodeState } from '../../store/actions/node.ts';
import { allModels } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { alertContent, alertMessage, showAlertStrip } from '../../components/alert-strip.ts';
import { chip } from '../../components/badge.ts';
import { button } from '../../components/button.ts';
import { icon } from '../../components/icon.ts';
import { stateChip } from '../../components/state-chip.ts';
import { $, into, part } from '../../components/dom.ts';
import { headerCells, plainHeaderCells } from '../../components/data-table.ts';
import { downloadPace, isActiveDownload, isUnfinishedDownload } from '../models/model-pane.ts';
import { pauseButton } from '../../components/download-strip.ts';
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
  return `id:${item.swarm_model_id}`;
}

export function discoverDownloadFor(item, fileName = null) {
  const dls = getState().node?.downloads ?? [];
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
    const qs = new URLSearchParams({
      q: getState().discoverQuery,
      format: getState().discoverFormat,
      source: getState().discoverSource,
      sort: getState().discoverSort,
      dir: 'desc',
      limit: '50',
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
    const qs = new URLSearchParams({
      q: getState().discoverQuery,
      format: getState().discoverFormat,
      source: getState().discoverSource,
      sort: getState().discoverSort,
      dir: 'desc',
      limit: '50',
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
  part('discover-more').html = `<span class="muted">Showing ${discoverItems.length.toLocaleString()} of ${discoverTotal.toLocaleString()} models${remaining ? ` (${remaining.toLocaleString()} more)` : ''}</span>
    <span class="spacer"></span>
    ${button({ tip: 'Fetch the next 50 results', label: getState().discoverLoadingMore ? 'Loading more…' : 'Load more', small: true, id: 'discover-load-more', disabled: getState().discoverLoadingMore })}`;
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
  for (const item of discoverItems) {
    const sw = (item.repo && swarmByRepo.get(item.repo.toLowerCase())) || (item.swarm_model_id && swarmById.get(item.swarm_model_id));
    if (sw) {
      item.swarm_downloadable = true;
      item.swarm_peers = sw.peers;
      item.swarm_model_id = sw.model_id;
      if (sw.file_bytes) item.file_bytes = sw.file_bytes;
    }
    if (item.swarm_model_id && localIds.has(item.swarm_model_id)) item.local = true;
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
  const rows = sortedDiscoverItems();
  const swarmCount = rows.filter(item => item.swarm_downloadable).length;
  const countEl = $('discover-count');
  const countLabel = discoverTotal > rows.length
    ? `Showing ${rows.length.toLocaleString()} of ${fmtCompact(discoverTotal)}`
    : plural(rows.length, 'result');
  const suffix = swarmCount ? ` · ${swarmCount} from peers` : '';
  countEl.textContent = getState().discoverLoading ? 'Searching…' : `${countLabel}${suffix}`;
  countEl.title = getState().discoverLoading
    ? ''
    : `Showing ${rows.length.toLocaleString()} of ${discoverTotal.toLocaleString()} models${swarmCount ? ` (${swarmCount} from µSwarm peers)` : ''}`;
  renderDiscoverAlert();
  part('discover-columns').html = `${headerCells(DISCOVER_COLUMNS, getState().discoverView, 'data-discover-sort')}${plainHeaderCells([{ label: 'Action', head: 'fit col-action' }])}`;

  part('discover-tbody').html = rows.map(item => {
    const key = discoverKeyOf(item);
    const selected = key === getState().discoverSelected;
    const dl = discoverDownloadFor(item);
    const sourceBadge = item.swarm_downloadable
      ? stateChip(plural(item.swarm_peers || 1, 'peer'), 'ok', { title: 'Seeded by connected peers over iroh QUIC' })
      : item.gated
        ? `<span class="muted" title="${esc(getState().node?.has_hf_token ? 'Gated: your Hugging Face token is used' : 'Requires approval on Hugging Face and a token in Settings')}">Gated</span>`
        : '<span class="muted" title="Downloads verified files from Hugging Face">Hugging Face</span>';
    const formatBadge = chip(FORMAT_LABELS[item.format] ?? item.format ?? 'Other', { modifier: 'format' });
    let action;
    const gatedBlocked = item.gated && !getState().node?.has_hf_token;
    if (isUnfinishedDownload(dl)) {
      const pct = dl.total_bytes ? Math.min(100, Math.round(100 * dl.downloaded_bytes / dl.total_bytes)) : 0;
      const lbl = dl.status === 'verifying' ? 'Verifying…' : dl.status === 'paused' ? `Paused ${pct}%` : dl.phase === 'metadata' ? 'Finding peers…' : `${pct}%`;
      const pace = downloadPace(dl);
      action = `<span class="mono"${pace ? ` title="${esc(pace)}"` : ''}>${esc(pace && dl.bytes_per_second ? `${lbl} · ${pace}` : lbl)}</span> ${pauseButton(dl.model_id, dl.status)} ${button({ tip: 'Stop this download and delete what arrived', label: 'Cancel', small: true, data: { downloadCancel: dl.model_id } })}`;
    } else if (item.local || dl?.status === 'completed') {
      action = button({ tip: 'Show this model in the Library', label: 'Open in Library', html: icon('library'), small: true, className: 'btn-row', data: { discoverLibrary: item.repo ?? item.name ?? '' } });
    } else if (item.swarm_downloadable) {
      action = button({ tip: 'Download it from peers, checked against its fingerprint', label: 'Download', html: icon('download'), small: true, className: 'btn-row', data: { discoverP2p: item.swarm_model_id, discoverRepo: item.repo ?? '' } });
    } else if (gatedBlocked) {
      action = '<span class="muted" title="Accept its terms on Hugging Face, then add a Hugging Face token in Settings">Gated: needs a token</span>';
    } else if (item.format === 'gguf') {
      action = button({ tip: 'Choose which of its files to download', label: 'Files…', html: `<span class="row-action__icon">${icon('folder')}</span>`, small: true, className: 'btn-row', data: { discoverInspect: item.repo } });
    } else if (item.repo) {
      action = button({ tip: 'Download verified files from Hugging Face', label: 'Download', html: icon('download'), small: true, className: 'btn-row', data: { discoverPull: item.repo } });
    } else {
      action = '—';
    }
    const swarmPeers = item.swarm_downloadable ? (item.swarm_peers || 0) : 0;
    const peersCell = swarmPeers > 0
      ? `<span class="verified">${fmtCompact(swarmPeers)}</span>`
      : '<span class="muted">—</span>';
    return `<tr data-dkey="${esc(key)}" aria-selected="${selected}">
      <td class="name" title="${esc(item.repo ?? item.name)}">${esc(item.repo ?? item.name)}</td>
      <td class="fit">${sourceBadge}</td>
      <td class="fit">${formatBadge}</td>
      <td class="fit num"${swarmPeers > 0 ? '' : ' data-empty'} title="${esc(swarmPeers > 0 ? `${swarmPeers} connected µSwarm ${swarmPeers === 1 ? 'peer' : 'peers'}` : 'Not yet seeded by connected peers')}">${peersCell}</td>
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
