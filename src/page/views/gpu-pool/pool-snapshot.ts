// GPU Pool: what its panes are drawn from, worked out once per drawing from the node's state:
// the models in the pool (one row each), the one selected, the GPUs each swarm offers, where the
// selected model's layers run, and how its engine is doing. The panes draw from it
// (pool-table.ts, pool-general.ts, pool-gpus.ts, pool-memory.ts, pool-tuning.ts, pool-logger.ts).
import { esc } from '../../shared/ui/escape-html.ts';
import { fmtSize, peerName, plural } from '../../lib/format.ts';
import { loadDismissedPoolModels, loadPoolModels } from '../../store/gpu-pool-models.ts';
import { getState, update } from '../../store/store.ts';
import { ENGINE_STATES, estimateModelGb, machineName, poolModelDisplayName, SHARD_ONLY_POOL_PRESETS, swarmDisplayName } from './pool-models.ts';

// Selects another model when the one selected is no longer in the pool.
export function poolSnapshot() {
  const { cluster, settings, pipeline } = getState().node;

  // Swarm dropdowns (Add bar + Memory & privacy tab)
  const groups = getState().node.groups ?? [];
  const swarmOptsHtml = [
    '<option value="auto">Public + My Devices (Auto)</option>',
    '<option value="public">Public Swarm only</option>',
    '<option value="private">My paired devices only</option>',
    ...groups.map(g => `<option value="${esc(g.group_id)}">Friends: ${esc(g.name)}</option>`),
  ].join('');
  const validSwarms = ['auto', 'public', 'private', ...groups.map(g => g.group_id)];

  // Toolbar Lend GPU pill (Off / Friends / Public)
  const lendMode = settings.pipeline_public_helper ? 'public' : settings.pipeline_helper ? 'private' : 'off';

  // Build REAL model-swarm rows only: user-added models, active/waiting pipeline,
  // sessions this device is currently seeding, and live warm swarms advertised by connected peers.
  const savedModels = loadPoolModels();
  // Models the owner took off the list stay off, even while a peer still advertises them warm.
  const dismissedModels = loadDismissedPoolModels();
  const configuredRepo = (settings.pipeline_model_dir || '').trim();
  const activePipelineRepo = (pipeline?.status && pipeline.status !== 'stopped' && pipeline.status !== 'failed')
    ? (configuredRepo || pipeline.waiting?.model || pipeline.model || '')
    : '';
  const poolMap = new Map();
  const upsertRow = (repo, swarm, flags: { userAdded?: boolean; helping?: boolean; warmPeers?: number; seekingPeers?: number; seekingNeededGb?: number; seekingHaveGb?: number } = {}) => {
    const clean = String(repo || '').trim();
    if (!clean) return;
    const key = clean.toLowerCase();
    const prev = poolMap.get(key);
    if (prev) {
      if (flags.userAdded) prev.userAdded = true;
      if (flags.helping) prev.helping = true;
      if (flags.warmPeers) prev.warmPeers = Math.max(prev.warmPeers || 0, flags.warmPeers);
      if (flags.seekingPeers) prev.seekingPeers = (prev.seekingPeers || 0) + flags.seekingPeers;
      if (flags.seekingNeededGb) prev.seekingNeededGb = Math.max(prev.seekingNeededGb || 0, flags.seekingNeededGb);
      if (flags.seekingHaveGb) prev.seekingHaveGb = Math.max(prev.seekingHaveGb || 0, flags.seekingHaveGb);
      return;
    }
    poolMap.set(key, {
      repo: clean,
      swarm: swarm || 'auto',
      userAdded: Boolean(flags.userAdded),
      helping: Boolean(flags.helping),
      warmPeers: flags.warmPeers || 0,
      seekingPeers: flags.seekingPeers || 0,
      seekingNeededGb: flags.seekingNeededGb || 0,
      seekingHaveGb: flags.seekingHaveGb || 0,
    });
  };
  if (activePipelineRepo) upsertRow(activePipelineRepo, settings.pipeline_swarm || 'auto', { userAdded: true });
  else if (configuredRepo && !dismissedModels.has(configuredRepo.toLowerCase())) upsertRow(configuredRepo, settings.pipeline_swarm || 'auto', { userAdded: true });
  for (const h of (pipeline?.helping ?? [])) {
    if (h?.model) upsertRow(h.model, 'auto', { helping: true });
  }
  for (const m of savedModels) upsertRow(m.repo, m.swarm, { userAdded: true });
  // Discover real peer-seeded (warm-cached) model swarms and peers actively waiting for GPUs
  const warmCounts = new Map();
  for (const p of getState().node.peers) {
    if (p.gpu_pool?.public || p.gpu_pool?.private) {
      for (const r of (p.gpu_pool.cached_models ?? [])) {
        const clean = String(r || '').trim();
        if (!clean) continue;
        warmCounts.set(clean, (warmCounts.get(clean) || 0) + 1);
      }
    }
    const seeking = p.gpu_pool?.seeking;
    if (seeking?.model) {
      const peerSwarm = p.gpu_pool.public ? 'auto' : (p.groups?.[0] || 'private');
      upsertRow(seeking.model, peerSwarm, {
        seekingPeers: 1,
        seekingNeededGb: Number(seeking.needed_gb) || 0,
        seekingHaveGb: Number(seeking.have_gb) || 0,
      });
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

  // The selected model: whether it runs, where its layers are and how private it is.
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

  const localStages = selRunning ? stages.filter(s => s.role === 'local' || s.role === 'local-tail') : [];
  const plannedLocalStages = plannedStages.filter(s => s.role === 'local' || s.role === 'local-tail');
  const plannedLocalReady = plannedLocalStages.length > 0 && plannedLocalStages.every(s => s.status === 'ready');
  const hasConnectedOwn = cluster.machines.some(m => m.connected);
  const publicSwarmEnforced = selectedSwarm === 'public' || (selectedSwarm === 'auto' && !hasConnectedOwn);
  const desiredAllCloud = Boolean(settings.pipeline_all_cloud);
  const desiredShielded = desiredAllCloud ? false : (publicSwarmEnforced ? true : Boolean(settings.pipeline_shielded ?? true));
  const allCloudOn = selRunning ? Boolean(pipeline?.all_cloud) : (selStarting && plannedStages.length ? plannedStages.every(s => s.role === 'remote' || s.role === 'remote-head') : desiredAllCloud);
  const shieldedOn = selRunning ? Boolean(pipeline?.shielded) : desiredShielded;
  const shieldPillLabel = !shieldedOn ? '' : 'Split (Head + Tail)';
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

  // How the selected model's engine is doing, said in the GPUs tab's foot and the General tab.
  let engine: { tone: string; label: string; note: string; privacyDrift: boolean } | null = null;
  if (pipeline) {
    const [pTone, pLabel] = isSelActive || isSelFailed
      ? (ENGINE_STATES[pipeline.status] ?? ['', pipeline.status])
      : ['', 'Stopped'];
    const startingShielded = selStarting && plannedStages.some(s => s.role === 'local-tail');
    const startingAllCloud = selStarting && plannedStages.length > 0 && plannedStages.every(s => s.role === 'remote' || s.role === 'remote-head');
    const privacyDrift = (selRunning && (Boolean(pipeline.shielded) !== desiredShielded || Boolean(pipeline.all_cloud) !== desiredAllCloud))
      || (selStarting && plannedStages.length > 0 && (startingShielded !== desiredShielded || startingAllCloud !== desiredAllCloud));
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
        ? `Running ${pipeline.model} (${pipeline.all_cloud ? 'All Cloud' : (pipeline.shielded ? 'Split Head + Tail' : 'One-sided split')}). Split setting changed — click Restart to apply.`
        : `Running ${pipeline.model}${metrics}${specTag} across ${plural(stages.length || 1, 'stage')}. Ready in Chat and Library.`
      : selStarting
        ? startingNote
        : selWaiting && pipeline.waiting
          ? `Swarm open for ${pipeline.waiting.model} (~${pipeline.waiting.needed_gb} GB needed) — launches automatically as soon as helper GPUs join.`
          : isSelFailed && pipeline.error
            ? pipeline.error
            : selectedEntry?.seekingPeers > 0
              ? `${plural(selectedEntry.seekingPeers, 'peer')} opened a split for ${poolModelDisplayName(selectedEntry.repo)} (~${selectedEntry.seekingNeededGb || estimateModelGb(selectedEntry.repo, null)} GB needed) — leave Lend GPU on to join automatically.`
              : selectedEntry
                ? `Click Start to run ${poolModelDisplayName(selectedEntry.repo)} on ${swarmDisplayName(selectedEntry.swarm)}.`
                : 'Click Add model above to add a model to GPU Pool.';
    engine = { tone: pTone, label: pLabel, note: statusNote, privacyDrift };
  }

  return {
    cluster, settings, pipeline, groups, swarmOptsHtml, validSwarms, lendMode, configuredRepo,
    activePipelineRepo, poolModels, selectedEntry, selectedSwarm, stages, capGb, sysGb, localHw,
    localVramGb, memTag, peersForSwarm, isPipelineLive, isSelActive, isSelFailed, selRunning,
    selWaiting, selStarting, selStartingHelpers, plannedStages, selPreset, totalLayers,
    localStages, plannedLocalStages, plannedLocalReady, publicSwarmEnforced, desiredAllCloud,
    desiredShielded, allCloudOn, shieldedOn, shieldPillLabel, headSlices,
    selHelperStates, headDlPct, engine,
  };
}

export type PoolSnapshot = ReturnType<typeof poolSnapshot>;
