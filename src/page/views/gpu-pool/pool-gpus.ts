// GPU Pool › GPUs & layers: each GPU of the selected model's swarm with the layers it holds, as
// a piece map, and the foot that says how its engine is doing.
import { esc } from '../../shared/ui/escape-html.ts';
import { badge } from '../../components/badge.ts';
import { button } from '../../components/button.ts';
import { percent } from '../../components/download-strip.ts';
import { $, part } from '../../components/dom.ts';
import { emptyState } from '../../components/empty-state.ts';
import { getState } from '../../store/store.ts';
import { machineName } from './pool-models.ts';
import type { PoolSnapshot } from './pool-snapshot.ts';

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
        button({ tip: 'Stop using this machine in the pool', label: 'Forget', small: true, data: { forget: m.peer_id } }),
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
      isWarmPeer(p) ? badge('Warm', { ok: true }) : '',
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
    part('pool-gpu-list').html = emptyState('Add a model above to see its GPUs and layer split.', { block: true });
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

  if (engine) {
    $('pipeline-engine-state').dataset.tone = engine.tone;
    $('pipeline-engine-state').textContent = engine.label;
    const restartBtn = $('pool-restart-apply');
    if (restartBtn) restartBtn.hidden = !engine.privacyDrift;
    $('pipeline-engine-note').textContent = engine.note;
  }
}
