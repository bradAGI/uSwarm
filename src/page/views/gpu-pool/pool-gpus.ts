// GPU Pool › GPUs & layers: each GPU of the selected model's swarm with the layers it holds, as
// a piece map, and the foot that says how its engine is doing.
import { esc } from '../../shared/ui/escape-html.ts';
import { badge } from '../../components/badge.ts';
import { button } from '../../components/button.ts';
import { percent } from '../../components/download-strip.ts';
import { $, part } from '../../components/dom.ts';
import { getState } from '../../store/store.ts';
import { machineName } from './pool-models.ts';
import { sortableTable } from '../../components/data-table.ts';
import { numberSort, rankSort, textSort } from '../../shared/ui/table-sort.ts';
import type { PoolSnapshot } from './pool-snapshot.ts';

// One GPU of the pool: its role, which machine, the layers it holds (a piece map and their
// range), its share of the work and what can be done with it.
interface GpuRow { role: string; name: string; detail: string; slices: any[]; peer: boolean; layers: string; share: string; action: string }
const ROLE_ORDER = rankSort(['head', 'local', 'helper', 'public']);
// Layers by the first one a GPU holds, then by what the column says of one that holds none yet;
// the share by its percentage, then by what the column says.
const firstLayer = (row: GpuRow) => [numberSort(row.slices[0]?.start_layer) ?? Number.MAX_SAFE_INTEGER, row.layers];
const shareOf = (row: GpuRow) => [numberSort(row.slices[0]?.share_pct) ?? -1, row.share.replace(/<[^>]*>/g, '').trim()];
const GPU_COLUMNS = [
  { key: 'gpu', label: 'GPU', sort: (row: GpuRow) => textSort(row.name) },
  { key: 'role', label: 'Role', head: 'fit', sort: (row: GpuRow) => ROLE_ORDER(row.role) },
  { key: 'layers', label: 'Layers', head: 'pool-col-layers', title: 'The layers each GPU holds, as a map of the model', sort: firstLayer },
  { key: 'share', label: 'Share', head: 'fit', title: 'Its share of the work', sort: shareOf },
  { key: 'action', label: 'Action', head: 'fit', plain: true },
];

export function renderPoolGpus(view: PoolSnapshot) {
  const {
    cluster, pipeline, selectedEntry, selectedSwarm, stages, localHw, memTag, peersForSwarm,
    isSelActive, selRunning, selWaiting, selStarting, selStartingHelpers, plannedStages,
    totalLayers, localStages, plannedLocalStages, plannedLocalReady, allCloudOn, shieldedOn,
    shieldPillLabel, headSlices, selHelperStates, headDlPct, engine,
  } = view;
  const pieceBarHtml = (slices, peer = false) => {
    const segs = slices.map(s => {
      const left = Math.max(0, Math.min(100, ((Number(s.start_layer) || 0) / Math.max(1, totalLayers)) * 100));
      const width = Math.max(3, Math.min(100 - left, (((Number(s.end_layer) || 0) - (Number(s.start_layer) || 0)) / Math.max(1, totalLayers)) * 100));
      const isPeer = s.peer !== undefined ? Boolean(s.peer) : peer;
      const pendingCls = s.pending ? ' pending' : '';
      return `<span class="piece-seg${isPeer ? ' peer' : ''}${pendingCls}" data-left="${esc(percent(left))}" data-fill="${esc(percent(width))}"></span>`;
    }).join('');
    return `<div class="piece-bar" aria-hidden="true">${segs}</div>`;
  };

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
      ? `<span class="privacy-pill" title="Input &amp; output layers stay on your device so helpers receive intermediate activations rather than raw text (use trusted helpers for sensitive chats)">${esc(shieldPillLabel)}</span>`
      : (localStages[0]?.share_pct ? `${Math.round(localStages[0].share_pct)}% share` : '<span class="muted">Local</span>');

  const gpuRows: GpuRow[] = [
    { role: allCloudOn ? 'Local' : 'Head', name: 'This device', detail: allCloudOn ? 'Relay only (0 GB used)' : `${localHw} (${memTag})`, slices: headSlices, peer: false, layers: headLayersText, share: headMeta, action: '' },
  ];

  const selSwarmPeers = peersForSwarm(selectedSwarm);
  const selModelLow = String(getState().selectedPoolRepo || '').toLowerCase();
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
        peerObj && isWarmPeer(peerObj) ? badge('Warm', { ok: true }) : '',
      ].filter(Boolean).join(' ');
      gpuRows.push({
        role: isCloudHead ? 'Head' : 'Helper', name: machineName(m.peer_id), detail: `${peerObj?.label || 'Paired device'}${peerObj ? ` (${peerObj.vram_gb} GB)` : ''}`,
        slices, peer: true, layers: layersLabel, share: meta,
        action: button({ tip: 'Stop using this machine in the pool', label: 'Forget', small: true, data: { forget: m.peer_id } }),
      });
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
      isWarmPeer(p) ? badge('Warm', { ok: true }) : '',
    ].filter(Boolean).join(' ');
    gpuRows.push({ role: 'Helper', name: p.name, detail: `${p.label} (${p.vram_gb} GB)`, slices, peer: true, layers: layersLabel, share: meta, action: '' });
  }

  // If no remote helper GPUs are online yet, show the automatic swarm slot cleanly
  if (shownGpuPeerIds.size === 0 && (selectedSwarm === 'auto' || selectedSwarm === 'public')) {
    gpuRows.push({ role: 'Public', name: 'Public Swarm GPUs', detail: 'auto-joins idle GPUs for this model', slices: [], peer: true, layers: 'Waiting for peers', share: '<span class="muted">None online</span>', action: '' });
  }
  const note = selectedEntry ? '' : '<div class="strip"><span class="muted">Available GPUs — add a model above to see its layer split.</span></div>';
  // In a narrow window each GPU is a card, its name first (table--stack).
  part('pool-gpu-list').html = note + sortableTable({ id: 'pool-gpus-table', className: 'table--stack', columns: GPU_COLUMNS, rows: gpuRows, row: row => `<tr>
    <td class="pool-gpu-name" title="${esc(`${row.name} · ${row.detail}`)}"><strong>${esc(row.name)}</strong> <span class="muted">· ${esc(row.detail)}</span></td>
    <td class="fit pool-gpu-role">${esc(row.role)}</td>
    <td class="pool-col-layers"><span class="pool-gpu-layers-cell">${pieceBarHtml(row.slices, row.peer)}<span class="pool-gpu-layers">${esc(row.layers)}</span></span></td>
    <td class="fit pool-gpu-meta">${row.share}</td>
    <td class="fit">${row.action}</td>
  </tr>` });
  const poolFoot = $('pipeline-engine-state')?.parentElement;
  if (poolFoot) poolFoot.hidden = !selectedEntry;

  // Show Remove button for any selected model that is not actively running/starting/waiting
  const removeBtn = $('pool-remove-model');
  if (removeBtn) {
    removeBtn.hidden = !selectedEntry || selRunning || selWaiting || (isSelActive && pipeline?.status === 'starting');
  }

  const cached = Array.isArray(pipeline?.cached_models) ? pipeline.cached_models.length : 0;
  $('pool-cache-summary').textContent = cached ? `Shard cache: ${cached === 1 ? '1 model' : `${cached} models`} warm on this device` : 'Shard cache: empty';

  if (engine) {
    $('pipeline-engine-state').dataset.tone = engine.tone;
    $('pipeline-engine-state').textContent = engine.label;
    const restartBtn = $('pool-restart-apply');
    if (restartBtn) restartBtn.hidden = !engine.privacyDrift;
    $('pipeline-engine-note').textContent = engine.note;
  }
}
