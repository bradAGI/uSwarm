// Drawing the GPU Pool view: one model across the owner's own machines.
import { esc } from '../../shared/ui/escape-html.ts';
import { fmtSize, peerName, plural } from '../../lib/format.ts';
import { loadDismissedPoolModels, loadPoolModels } from '../../store/gpu-pool-models.ts';
import { getState, update } from '../../store/store.ts';
import { $, part } from '../../components/dom.ts';
import { facts } from '../models/model-facts.ts';
import {
  ENGINE_STATES, estimateModelGb, machineName, MEBIBYTE, poolModelDisplayName,
  renderLocalModelSelects, savingCluster, setFolderPill, SHARD_ONLY_POOL_PRESETS, swarmDisplayName,
} from './pool-models.ts';

// TODO(framework): one function draws the whole GPU Pool view and reads part of the DOM back as it
// goes (fields being edited are left alone); splitting it into components means deciding which of
// those reads become state, which this restructuring does not change.
export function renderGpuPool() {
  const { cluster, settings, pipeline } = getState().node;

  // Pairing bar
  const strangers = getState().node.peers.filter(peer => !settings.own_machines.includes(peer.peer_id));
  const selectedPeer = $<HTMLSelectElement>('cluster-pair-peer').value;
  part('cluster-pair-peer').html = strangers.length
    ? `<option value="">Choose a connected machine</option>${strangers.map(peer => `<option value="${esc(peer.peer_id)}">${esc(peer.nickname ? `${peer.nickname} (${peer.peer_id.slice(0, 12)})` : peer.peer_id.slice(0, 16))}</option>`).join('')}`
    : '<option value="">No other machine is connected</option>';
  if (selectedPeer && strangers.some(peer => peer.peer_id === selectedPeer)) $<HTMLSelectElement>('cluster-pair-peer').value = selectedPeer;
  $('cluster-code').textContent = cluster.pairing ? `${cluster.pairing.code} (expires ${new Date(cluster.pairing.expires_at).toLocaleTimeString()})` : '';
  if (!cluster.pairing) update({ pairDismissedCode: null });
  const activePairing = Boolean(cluster.pairing && cluster.pairing.code !== getState().pairDismissedCode);
  const showPair = getState().pairDrawerOpen || activePairing;
  const connectBar = $('swarms-connect-bar');
  if (connectBar && showPair) {
    connectBar.hidden = false;
    $('cluster-pair-drawer').hidden = false;
    $('swarms-join-bar').hidden = true;
    for (const b of $('swarms-connect-mode').querySelectorAll<HTMLElement>('[data-connect-mode]')) {
      b.setAttribute('aria-pressed', String(b.dataset.connectMode === 'pair'));
    }
  } else if (connectBar && $('swarms-join-bar').hidden) {
    connectBar.hidden = true;
  }

  // Swarm dropdowns (Add bar + Memory & Privacy tab)
  const groups = getState().node.groups ?? [];
  const swarmOptsHtml = [
    '<option value="auto">Public + My Devices (Auto)</option>',
    '<option value="public">Public Swarm only</option>',
    '<option value="private">My paired devices only</option>',
    ...groups.map(g => `<option value="${esc(g.group_id)}">Friends: ${esc(g.name)}</option>`),
  ].join('');
  const validSwarms = ['auto', 'public', 'private', ...groups.map(g => g.group_id)];
  const addSwarmSel = $<HTMLSelectElement>('pool-add-swarm');
  if (addSwarmSel) {
    const prev = addSwarmSel.value || settings.pipeline_swarm || 'auto';
    part('pool-add-swarm').html = swarmOptsHtml;
    addSwarmSel.value = validSwarms.includes(prev) ? prev : 'auto';
  }

  // Toolbar Lend GPU pill (Off / Friends / Public)
  const lendMode = settings.pipeline_public_helper ? 'public' : settings.pipeline_helper ? 'private' : 'off';
  const lendSel = $<HTMLSelectElement>('pool-lend-select');
  if (lendSel) {
    lendSel.dataset.mode = lendMode;
    if (!savingCluster.has('pipeline_helper') && !savingCluster.has('pipeline_public_helper')) {
      lendSel.value = lendMode;
    }
  }

  // Build REAL model-swarm rows only: user-added models, active/waiting pipeline,
  // sessions this device is currently seeding, and live warm swarms advertised by connected peers.
  const savedModels = loadPoolModels();
  const dismissedModels = loadDismissedPoolModels();
  const configuredRepo = (settings.pipeline_model_dir || '').trim();
  const activePipelineRepo = (pipeline?.status && pipeline.status !== 'stopped' && pipeline.status !== 'failed')
    ? (configuredRepo || pipeline.waiting?.model || pipeline.model || '')
    : '';
  const poolMap = new Map();
  const upsertRow = (repo, swarm, flags: { userAdded?: boolean; helping?: boolean; warmPeers?: number } = {}) => {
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
  else if (configuredRepo && !dismissedModels.has(configuredRepo.toLowerCase())) upsertRow(configuredRepo, settings.pipeline_swarm || 'auto', { userAdded: true });
  for (const h of (pipeline?.helping ?? [])) {
    if (h?.model) upsertRow(h.model, 'auto', { helping: true });
  }
  for (const m of savedModels) upsertRow(m.repo, m.swarm, { userAdded: true });
  // Discover real peer-seeded (warm-cached) model swarms from connected GPU pool peers
  const warmCounts = new Map();
  for (const p of getState().node.peers) {
    if (!p.gpu_pool?.public && !p.gpu_pool?.private) continue;
    for (const r of (p.gpu_pool.cached_models ?? [])) {
      const clean = String(r || '').trim();
      if (!clean) continue;
      warmCounts.set(clean, (warmCounts.get(clean) || 0) + 1);
    }
  }
  for (const [repo, count] of warmCounts) {
    const key = repo.toLowerCase();
    if (dismissedModels.has(key) && !poolMap.has(key)) continue;
    upsertRow(repo, 'auto', { warmPeers: count });
  }
  const poolModels = [...poolMap.values()];
  if (!getState().selectedPoolRepo || !poolModels.some(m => m.repo === getState().selectedPoolRepo)) {
    update({ selectedPoolRepo: activePipelineRepo || poolModels[0]?.repo || '' });
  }
  const selectedEntry = poolModels.find(m => m.repo === getState().selectedPoolRepo) || null;
  const selectedSwarm = selectedEntry?.swarm || settings.pipeline_swarm || 'auto';
  const swarmSel = $<HTMLSelectElement>('c-pipeline_swarm');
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
        const peerObj = getState().node.peers.find(p => p.peer_id === m.peer_id);
        list.push({ peer_id: m.peer_id, name: machineName(m.peer_id), label: peerObj?.gpu_pool?.label || 'Paired device', vram_gb: Math.round((peerObj?.gpu_pool?.vram_mb || 24576) / 1024), group: 'My Devices', busy: Boolean(peerObj?.gpu_pool?.busy), cached_models: peerObj?.gpu_pool?.cached_models || [], paired: true });
      }
    }
    for (const p of getState().node.peers) {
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
    const isSelected = entry.repo === getState().selectedPoolRepo;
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
  const selPreset = SHARD_ONLY_POOL_PRESETS.find(p => p.repo.toLowerCase() === String(getState().selectedPoolRepo).toLowerCase());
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
    part('pool-gpu-list').html = '<div class="empty"><p>Add a model above to see its GPUs and layer split.</p></div>';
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
  for (const key of ['cluster_network_trusted', 'cluster_helper']) if (!savingCluster.has(key)) $<HTMLInputElement>(`c-${key}`).checked = settings[key];
  for (const key of ['cluster_interface', 'cluster_model']) if (!savingCluster.has(key) && document.activeElement !== $(`c-${key}`)) $<HTMLSelectElement | HTMLInputElement>(`c-${key}`).value = settings[key];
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
  $<HTMLButtonElement>('cluster-start').disabled = engine.status === 'running' || engine.status === 'starting';
  $<HTMLButtonElement>('cluster-stop').disabled = engine.status === 'stopped' || engine.status === 'failed';
  const lenders = engine.helpers.map(helper => `${machineName(helper.peer_id)} (${fmtSize(helper.memory?.total_mib * MEBIBYTE) || 'memory not known'})`).join(', ');
  $('cluster-engine-note').textContent = engine.status === 'running' ? `Serving ${engine.model} across this machine and ${lenders}. Listed in Library.`
    : engine.error ?? 'Runs a GGUF file across paired machines on a trusted LAN.';

  if (pipeline) {
    for (const key of ['pipeline_shielded', 'pipeline_all_cloud', 'pipeline_symmetric_access', 'pipeline_ram_offload']) {
      if (!savingCluster.has(key) && $(`c-${key}`)) {
        $<HTMLInputElement>(`c-${key}`).checked = key === 'pipeline_shielded'
          ? desiredShielded
          : key === 'pipeline_all_cloud'
            ? desiredAllCloud
            : key === 'pipeline_ram_offload'
              ? settings.pipeline_ram_offload !== false
              : Boolean(settings[key]);
      }
    }
    if ($('c-pipeline_shielded')) $<HTMLInputElement>('c-pipeline_shielded').disabled = publicSwarmEnforced && !desiredAllCloud;
    if ($('c-pipeline_all_cloud')) $<HTMLInputElement>('c-pipeline_all_cloud').disabled = false;
    const privSelect = $<HTMLSelectElement>('pool-privacy-select');
    if (privSelect && !savingCluster.has('pipeline_shielded') && !savingCluster.has('pipeline_all_cloud') && !savingCluster.has('pipeline_privacy_shield')) {
      const privVal = desiredAllCloud ? 'all_cloud' : desiredShielded ? desiredShieldTier : 'off';
      privSelect.value = privVal;
      privSelect.dataset.mode = (privVal === 'off' || privVal === 'all_cloud') ? 'off' : 'shield';
      const offOpt = privSelect.querySelector<HTMLOptionElement>('option[value="off"]');
      if (offOpt) offOpt.disabled = publicSwarmEnforced;
      const cloudOpt = privSelect.querySelector<HTMLOptionElement>('option[value="all_cloud"]');
      if (cloudOpt) cloudOpt.disabled = false;
    }
    const shieldedNote = $('pool-shielded-note');
    if (shieldedNote) {
      shieldedNote.textContent = desiredAllCloud
        ? (publicSwarmEnforced
          ? 'All Cloud is ON — 100% of layers run on remote Public Swarm GPUs (0 local RAM/VRAM, 0 local downloads; full prompts and replies are processed on remote GPUs).'
          : 'All Cloud is ON — 100% of layers run on your paired remote GPUs (0 local layers, 0 local RAM/VRAM, 0 local downloads; full prompts and replies are processed remotely).')
        : publicSwarmEnforced
          ? 'Opening and closing layers run locally by default on Public Swarm so helpers receive intermediate hidden-state activations rather than raw text (best-effort defense, not cryptographic encryption). Switch to All Cloud (0 local) to run 100% on remote GPUs.'
          : desiredShielded
            ? 'Opening and closing layers run locally so remote helpers only receive intermediate hidden-state activations rather than raw prompt or reply text (best-effort defense, not cryptographic encryption).'
            : 'Shield is OFF — only allowed for your own paired GPUs; remote helpers receive later activations and output tokens. Choose Standard, Enhanced, or Maximum to keep opening and closing layers local.';
    }
    for (const key of ['pipeline_backend', 'pipeline_python', 'pipeline_model_dir', 'pipeline_draft_dir', 'pipeline_wire_dtype', 'pipeline_privacy_shield']) {
      if (!savingCluster.has(key) && document.activeElement !== $(`c-${key}`)) $<HTMLSelectElement | HTMLInputElement>(`c-${key}`).value = settings[key] ?? (key === 'pipeline_privacy_shield' ? 'standard' : '');
    }
    const shardCapInput = $<HTMLInputElement>('c-pipeline_max_shard_cache_gb');
    if (shardCapInput && !savingCluster.has('pipeline_max_shard_cache_gb') && document.activeElement !== shardCapInput) {
      shardCapInput.value = String(settings.pipeline_max_shard_cache_gb ?? 50);
    }
    const memInput = $<HTMLInputElement>('c-pipeline_max_vram_gb');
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
      const installBtn = $<HTMLButtonElement>('pipeline-env-install');
      const uninstallBtn = $<HTMLButtonElement>('pipeline-env-uninstall');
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
    $<HTMLButtonElement>('pipeline-start').disabled = !getState().selectedPoolRepo || pipeline.status === 'starting' || isSelActive;
    $<HTMLButtonElement>('pipeline-stop').disabled = !isPipelineLive;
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
        part('pool-general-facts').html = '<div class="empty"><p>Select or add a model above to inspect its transfer, layer map, and privacy status.</p></div>';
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
          ? `<span class="muted">All Cloud (0 local layers · full prompts &amp; replies run on ${selectedEntry.swarm === 'public' ? 'Public Swarm GPUs' : 'remote GPUs'})</span>`
          : shieldedOn
            ? `<span class="privacy-pill">${esc(shieldPillLabel)}</span> <span class="muted">${desiredShieldTier === 'maximum' ? '6+3 local layers, decoy padding, Stage-0 noise & relay-only (helpers receive intermediate activations, not raw text)' : desiredShieldTier === 'enhanced' ? '4+2 local layers, 32-tok decoys & Stage-0 noise (helpers receive intermediate activations, not raw text)' : 'Opening & closing layers run locally (helpers receive intermediate activations, not raw text)'}</span>`
            : '<span class="muted">Off (1 local layer · paired devices only; remote GPUs see output tokens)</span>';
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
        const offloadStages = selRunning ? stages.filter(s => s.moe_offload) : [];
        const offloadFact = offloadStages.length
          ? (() => {
              const ramGb = (offloadStages.reduce((sum, s) => sum + (Number(s.moe_offload.ram_mb) || 0), 0) / 1024).toFixed(1);
              const s0 = offloadStages[0].moe_offload;
              const hits = offloadStages.reduce((sum, s) => sum + (Number(s.moe_offload.hits) || 0), 0);
              const misses = offloadStages.reduce((sum, s) => sum + (Number(s.moe_offload.misses) || 0), 0);
              const hitPart = hits + misses > 0 ? ` · ${Math.round((hits / (hits + misses)) * 100)}% LRU hit` : '';
              return `<span class="mono">${esc(String(s0.gpu_slots_per_layer))}/${esc(String(s0.experts_per_layer))} GPU LRU · ${esc(ramGb)} GB RAM${esc(hitPart)}</span>`;
            })()
          : (settings.pipeline_ram_offload !== false
              ? '<span class="muted">Auto (on MoE VRAM overflow)</span>'
              : '<span class="muted">Off</span>');
        const endpointFact = selRunning && pipeline.url
          ? `<span class="mono">${esc(pipeline.url)}</span> <button type="button" class="chat-action" data-copy="${esc(pipeline.url)}">Copy</button>`
          : '<span class="muted">Not started</span>';

        part('pool-general-facts').html = facts([
          ['Status', statusFact],
          ['Model', `<span class="mono">${esc(selectedEntry.repo)}</span>`],
          ['Speed', selRunning && pipeline.metrics?.tokens_per_second ? `<span class="mono"><strong>${esc(String(pipeline.metrics.tokens_per_second))} tok/s</strong></span>` : '<span class="muted">—</span>'],
          ['First token', selRunning && pipeline.metrics?.first_token_ms ? `<span class="mono">${esc(String(Math.round(pipeline.metrics.first_token_ms)))} ms</span>` : '<span class="muted">—</span>'],
          ['VRAM pool', esc(vramFact)],
          ['RAM offload', offloadFact],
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
