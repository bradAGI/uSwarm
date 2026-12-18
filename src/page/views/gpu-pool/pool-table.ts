// GPU Pool hardware monitor: active multi-GPU split summary card and the Available GPUs table
// (local device + paired machines + connected peers with their VRAM, lending mode, and live job).
import { esc } from '../../shared/ui/escape-html.ts';
import { badge } from '../../components/badge.ts';
import { button } from '../../components/button.ts';
import { icon } from '../../components/icon.ts';
import { $, part } from '../../components/dom.ts';
import { sortableHead, sortedRows } from '../../components/data-table.ts';
import { numberSort, rankSort, textSort } from '../../shared/ui/table-sort.ts';
import { stateChip } from '../../components/state-chip.ts';
import { peerName, plural } from '../../lib/format.ts';
import { getState } from '../../store/store.ts';
import { buildPoolPiecesHtml } from './pool-general.ts';
import { machineName, poolModelDisplayName, savingCluster } from './pool-models.ts';
import { poolEntryMetrics } from './pool-snapshot.ts';
import type { PoolSnapshot } from './pool-snapshot.ts';

interface AvailableGpuRow {
  html: string;
  machine: string;
  runtime: string;
  vramGb: number;
  lending: string;
  activityRank: string;
}

const LENDING_ORDER = rankSort(['public', 'friends', 'devices', 'off', 'offline']);
const ACTIVITY_ORDER = rankSort(['serving', 'split', 'helping', 'idle', 'offline']);

const GPU_MONITOR_COLUMNS = [
  { key: 'machine', label: 'Machine & GPU', sort: (row: AvailableGpuRow) => textSort(row.machine) },
  { key: 'runtime', label: 'Runtime', head: 'fit wide', sort: (row: AvailableGpuRow) => textSort(row.runtime) },
  { key: 'vram', label: 'VRAM', head: 'fit num', title: 'Memory available for multi-GPU splits', sort: (row: AvailableGpuRow) => numberSort(row.vramGb) },
  { key: 'lending', label: 'Lending', head: 'fit', title: 'Who may borrow this GPU', sort: (row: AvailableGpuRow) => LENDING_ORDER(row.lending) },
  { key: 'activity', label: 'Current activity', head: 'pool-col-activity', title: 'What this machine is serving or helping with right now', sort: (row: AvailableGpuRow) => ACTIVITY_ORDER(row.activityRank) },
  { key: 'action', label: 'Action', head: 'fit', plain: true },
];

// Finds the best live chatable model a specific peer (or this device) is currently serving.
function liveModelForPeer(peerId: string | null): { modelId: string; name: string; tps: number | null } | null {
  const node = getState().node;
  if (!node) return null;
  if (peerId === null) {
    const pipeUrl = node.pipeline?.url || '';
    for (const engine of (node.engines ?? [])) {
      if (pipeUrl && engine.url === pipeUrl) continue;
      const first = (engine.models ?? []).find(m => m?.name && (Array.isArray(m.capabilities) ? m.capabilities.includes('chat') : m.capabilities?.chat !== false));
      if (first) return { modelId: first.model_id, name: first.name, tps: null };
    }
    return null;
  }
  let best: { modelId: string; name: string; tps: number | null } | null = null;
  for (const m of (node.network_models ?? [])) {
    const offer = (m.offers ?? []).find(o => o.peer_id === peerId);
    if (!offer) continue;
    const tps = offer.tokens_per_second > 0 ? Math.round(offer.tokens_per_second) : null;
    if (!best || (tps ?? -1) > (best.tps ?? -1)) {
      best = { modelId: m.model_id, name: m.name, tps };
    }
  }
  return best;
}

function cachedModelsSummaryHtml(cached: unknown): string {
  const list = Array.isArray(cached) ? cached.map(v => String(v || '').trim()).filter(Boolean) : [];
  if (!list.length) return '';
  const shown = list.slice(0, 2).map(repo => button({
    label: poolModelDisplayName(repo),
    kind: 'bare',
    className: 'link-btn',
    tip: `Cached on disk (${repo}) — click to open in Models`,
    data: { poolOpenLibrarySplit: repo },
  })).join(', ');
  const extra = list.length > 2 ? ` <span class="muted">+${list.length - 2}</span>` : '';
  return ` <span class="muted">· Cached:</span> ${shown}${extra}`;
}

function renderActiveSplitCard(view: PoolSnapshot, totalGpus: number, totalVramGb: number) {
  const { pipeline, activePipelineRepo, poolModels, stages } = view;
  const helping = pipeline?.helping ?? [];
  const activeEntry = activePipelineRepo
    ? poolModels.find(e => e.repo === activePipelineRepo) ?? { repo: activePipelineRepo, swarm: view.settings?.pipeline_swarm || 'auto', userAdded: true, helping: false, localCached: false, warmPeers: 0, warmMachines: [], seekingPeers: 0, seekingNeededGb: 0, seekingHaveGb: 0 }
    : null;
  if (activeEntry && pipeline && ['running', 'starting', 'waiting'].includes(pipeline.status)) {
    const m = poolEntryMetrics(activeEntry, view);
    const activeSnap = { ...view, selectedEntry: activeEntry, isSelActive: true, selRunning: pipeline.status === 'running', selStarting: pipeline.status === 'starting', selWaiting: pipeline.status === 'waiting' };
    const pieces = buildPoolPiecesHtml(activeSnap);
    const liveLocal = pipeline.status === 'running'
      ? (getState().node?.engines ?? []).find(e => pipeline.url && e.url === pipeline.url)?.models?.[0]
      : null;
    const speedPart = m.speedText !== '—' ? ` · ${m.speedText}` : '';
    const etaPart = m.timeLeftText !== '—' ? ` · ${m.timeLeftText} left` : '';
    part('pool-active-card').html = `<div class="pool-active-card__head">
        <div class="pool-active-card__title">
          <span class="pool-active-card__label">Active split</span>
          <strong>${esc(poolModelDisplayName(activeEntry.repo))}</strong>
          ${stateChip(`${m.statusLabel}${speedPart}${etaPart}`, m.statusTone)}
          <span class="muted mono">${esc(plural(stages.length || m.gpuCount, 'stage'))}</span>
        </div>
        <div class="pool-active-card__actions">
          ${liveLocal ? button({ label: 'Chat', html: icon('chat'), kind: 'primary', small: true, tip: 'Open a chat with this running split model', data: { poolOpenChat: liveLocal.model_id } }) : ''}
          ${button({ label: 'Manage in Models', html: icon('library'), small: true, tip: 'Inspect and control this split in Models', data: { poolOpenLibrarySplit: activeEntry.repo } })}
          ${button({ label: 'Stop', html: icon('stop'), small: true, tip: 'Stop the active multi-GPU split', data: { poolAction: 'stop' } })}
        </div>
      </div>
      ${pieces}`;
    return;
  }
  if (helping.length > 0) {
    const summary = helping.map(h => `${h.model ? poolModelDisplayName(h.model) : 'Starting split'}${h.start_layer != null && h.end_layer != null ? ` (layers ${h.start_layer}–${h.end_layer})` : ''} for ${machineName(h.peer_id)}`).join('; ');
    part('pool-active-card').html = `<div class="pool-active-card__head">
      <div class="pool-active-card__title">
        ${stateChip('Helping peer', 'ok')}
        <span>${esc(summary)}</span>
      </div>
      <div class="pool-active-card__actions">
        ${button({ label: 'Stop helping', html: icon('stop'), small: true, tip: 'Stop helping this peer and abort any active shard download on this device', data: { poolAction: 'stop' } })}
        ${button({ label: 'Split models', html: icon('library'), small: true, tip: 'Manage multi-GPU splits in Models', data: { poolNavSplit: true } })}
      </div>
    </div>`;
    return;
  }
  const capSummary = `${plural(totalGpus, 'GPU')} · ${totalVramGb} GB VRAM ready across your pool`;
  part('pool-active-card').html = `<div class="pool-active-card__head">
    <div class="pool-active-card__title">
      <strong>No multi-GPU split running</strong>
      <span class="muted">${esc(capSummary)}</span>
    </div>
    <div class="pool-active-card__actions">
      ${button({ label: 'Split a model', html: icon('library'), kind: 'primary', small: true, tip: 'Add or start a multi-GPU split in Models → Split across GPUs', data: { poolNavSplit: true } })}
    </div>
  </div>`;
}

export function renderPoolTable(view: PoolSnapshot) {
  const {
    cluster, pipeline, groups, lendMode, stages, localHw, localVramGb, memTag,
  } = view;

  // Toolbar Lend GPU pill (Off / My Devices / Friends / Public)
  const lendSel = $<HTMLSelectElement>('pool-lend-select');
  if (lendSel) {
    lendSel.dataset.mode = lendMode;
    if (!savingCluster.has('pipeline_own_helper') && !savingCluster.has('pipeline_helper') && !savingCluster.has('pipeline_public_helper')) {
      lendSel.value = lendMode;
    }
  }

  const rows: AvailableGpuRow[] = [];
  const seenPeerIds = new Set<string>();
  const isRunning = pipeline?.status === 'running';
  const activeModelName = pipeline?.model ? poolModelDisplayName(pipeline.model) : '';

  // 1) Local device
  const localStages = isRunning ? stages.filter(s => s.role === 'local' || s.role === 'local-tail') : [];
  const localLive = liveModelForPeer(null);
  const localLendLabel = lendMode === 'public' ? 'Public' : lendMode === 'private' ? 'Friends' : lendMode === 'own' ? 'My Devices' : 'Off';
  const localLendTone = lendMode === 'public' ? 'ok' : (lendMode === 'private' || lendMode === 'own') ? 'peer' : '';
  let localActivityHtml = `${stateChip('Idle · Ready', '')}${cachedModelsSummaryHtml(pipeline?.cached_models)}`;
  let localActivityRank = 'idle';
  let localActionHtml = '';
  if (localStages.length) {
    const range = localStages.map(s => `${s.start_layer}–${s.end_layer}`).join(' & ');
    localActivityHtml = `${stateChip(`Layers ${range}`, 'ok')} <span class="muted">${esc(activeModelName)}</span>`;
    localActivityRank = 'split';
  } else if (pipeline?.helping?.length) {
    const h = pipeline.helping[0];
    const helpTarget = h.model ? poolModelDisplayName(h.model) : `peer ${machineName(h.peer_id)}`;
    const layerPart = h.start_layer != null && h.end_layer != null ? ` · layers ${h.start_layer}–${h.end_layer}` : '';
    localActivityHtml = `${stateChip('Helping split', 'ok')} <span class="muted">${esc(`${helpTarget}${layerPart}`)}</span>`;
    localActivityRank = 'helping';
    localActionHtml = button({ label: 'Stop helping', html: icon('stop'), small: true, tip: 'Stop helping this peer and free this device\'s GPU immediately', data: { poolAction: 'stop' } });
  } else if (localLive) {
    localActivityHtml = `${stateChip('Serving', 'ok')} <span>${esc(localLive.name)}</span>`;
    localActivityRank = 'serving';
    localActionHtml = button({ label: 'Chat', html: icon('chat'), small: true, tip: `Open a chat with ${localLive.name}`, data: { poolOpenChat: localLive.modelId } });
  }
  rows.push({
    machine: 'This device',
    runtime: localHw,
    vramGb: localVramGb,
    lending: lendMode === 'public' ? 'public' : lendMode === 'private' ? 'friends' : lendMode === 'own' ? 'my devices' : 'off',
    activityRank: localActivityRank,
    html: `<tr>
      <td><strong>This device</strong> ${badge('Local', { ok: true })}</td>
      <td class="fit wide muted">${esc(localHw)}</td>
      <td class="fit num mono">${esc(memTag)}</td>
      <td class="fit">${stateChip(localLendLabel, localLendTone)}</td>
      <td class="pool-col-activity">${localActivityHtml}</td>
      <td class="fit">${localActionHtml}</td>
    </tr>`,
  });

  // Helper to build a remote machine row (paired device or connected peer with GPU or live model)
  const pushPeerRow = (peerId: string, paired: boolean, connected: boolean) => {
    if (seenPeerIds.has(peerId)) return;
    seenPeerIds.add(peerId);
    const peerObj = (getState().node?.peers ?? []).find(p => p.peer_id === peerId);
    const name = paired ? machineName(peerId) : (peerObj ? peerName(peerObj) : peerId.slice(0, 8));
    const runtime = peerObj?.gpu_pool?.label || (paired ? 'Paired device' : 'Remote GPU');
    const vramGb = peerObj?.gpu_pool?.vram_mb ? Math.round(peerObj.gpu_pool.vram_mb / 1024) : 0;
    const gNames = (peerObj?.groups ?? []).map(gid => groups.find(g => g.group_id === gid)?.name || gid.slice(0, 8)).join(', ');
    const scopeBadge = paired ? badge('My Devices', { ok: connected }) : (gNames ? badge(gNames) : badge('Public'));

    let lendKey = 'offline';
    let lendChip = stateChip('Offline', '');
    if (connected) {
      if (peerObj?.gpu_pool?.public) { lendKey = 'public'; lendChip = stateChip('Public', 'ok'); }
      else if (peerObj?.gpu_pool?.private && paired) { lendKey = 'devices'; lendChip = stateChip('My Devices', 'peer'); }
      else if (peerObj?.gpu_pool?.private) { lendKey = 'friends'; lendChip = stateChip('Friends', 'peer'); }
      else { lendKey = 'off'; lendChip = stateChip('Serving only', ''); }
    }

    const st = isRunning ? stages.find(s => s.peer_id === peerId) : null;
    const live = connected ? liveModelForPeer(peerId) : null;
    let actHtml = stateChip('Offline', '');
    let actRank = 'offline';
    const actions: string[] = [];
    if (connected) {
      if (st) {
        actHtml = `${stateChip(`Layers ${st.start_layer}–${st.end_layer}`, 'ok')} <span class="muted">${esc(activeModelName)}</span>`;
        actRank = 'split';
      } else if (live) {
        const speedPart = live.tps ? ` · ${live.tps} tok/s` : '';
        actHtml = `${stateChip('Serving', 'ok')} <span>${esc(live.name)}</span>${speedPart ? ` <span class="muted mono">${esc(speedPart)}</span>` : ''}`;
        actRank = 'serving';
        actions.push(button({ label: 'Chat', html: icon('chat'), small: true, kind: 'primary', tip: `Open a chat with ${live.name} on ${name}`, data: { poolOpenChat: live.modelId } }));
      } else if (peerObj?.gpu_pool?.busy) {
        actHtml = stateChip(paired ? 'Busy · running split' : 'Helping another split', 'peer');
        actRank = 'helping';
      } else {
        actHtml = `${stateChip('Idle · Ready', '')}${cachedModelsSummaryHtml(peerObj?.gpu_pool?.cached_models)}`;
        actRank = 'idle';
      }
    }
    if (paired && connected && !getState().activeTargetPeerId) {
      actions.push(button({ tip: `View and control ${name} directly in this window`, label: 'Manage', small: true, data: { manageDevice: peerId } }));
    }
    if (paired) {
      actions.push(button({ tip: 'Stop using this machine in the pool', label: 'Forget', small: true, data: { forget: peerId } }));
    }

    rows.push({
      machine: name,
      runtime,
      vramGb,
      lending: lendKey,
      activityRank: actRank,
      html: `<tr>
        <td><strong>${esc(name)}</strong> ${scopeBadge}</td>
        <td class="fit wide muted">${esc(runtime)}</td>
        <td class="fit num mono">${vramGb > 0 ? esc(`${vramGb} GB`) : '—'}</td>
        <td class="fit">${lendChip}</td>
        <td class="pool-col-activity">${actHtml}</td>
        <td class="fit"><span class="inline">${actions.join('')}</span></td>
      </tr>`,
    });
  };

  // 2) Paired machines (always shown, even offline)
  for (const m of (cluster?.machines ?? [])) {
    pushPeerRow(m.peer_id, true, Boolean(m.connected));
  }

  // 3) Connected peers advertising GPU Pool or serving live models
  for (const p of (getState().node?.peers ?? [])) {
    if (seenPeerIds.has(p.peer_id)) continue;
    if (p.gpu_pool || liveModelForPeer(p.peer_id)) {
      pushPeerRow(p.peer_id, false, true);
    }
  }

  const onlineGpuRows = rows.filter(r => r.lending !== 'offline');
  const totalVramGb = onlineGpuRows.reduce((sum, r) => sum + (r.vramGb || 0), 0);
  renderActiveSplitCard(view, onlineGpuRows.length, totalVramGb);

  part('pool-columns').html = sortableHead('pool-table', GPU_MONITOR_COLUMNS);
  part('pool-tbody').html = sortedRows('pool-table', GPU_MONITOR_COLUMNS, rows).map(row => row.html).join('');

  // Shard cache summary (lives in GPU Pool -> Memory & cache panel)
  const cached = Array.isArray(pipeline?.cached_models) ? pipeline.cached_models.length : 0;
  const cacheEl = $('pool-cache-summary');
  if (cacheEl) {
    cacheEl.textContent = cached ? `Shard cache: ${cached === 1 ? '1 model' : `${cached} models`} warm on this device` : 'Shard cache: empty';
  }
}
