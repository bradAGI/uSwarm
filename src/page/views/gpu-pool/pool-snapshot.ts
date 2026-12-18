// GPU Pool: what its panes are drawn from, worked out once per drawing from the node's state:
// the models in the pool (one row each), the one selected, the GPUs each swarm offers, where the
// selected model's layers run, and how its engine is doing. The panes draw from it
// (pool-table.ts, pool-general.ts, pool-gpus.ts, pool-memory.ts, pool-tuning.ts, pool-logger.ts).
import { esc } from '../../shared/ui/escape-html.ts';
import { fmtSize, peerName, plural } from '../../lib/format.ts';
import { collectPoolEntries } from '../../store/gpu-pool-models.ts';
import type { PoolModelEntry } from '../../store/gpu-pool-models.ts';
import { getState, update } from '../../store/store.ts';
import { ENGINE_STATES, estimateModelGb, machineName, poolModelDisplayName, SHARD_ONLY_POOL_PRESETS, swarmDisplayName } from './pool-models.ts';

// Selects another model when the one selected is no longer in the pool.
export function poolSnapshot(overrideRepo?: string) {
  const node = getState().node;
  const { cluster, settings, pipeline } = node;

  // Swarm dropdowns (Add bar + Memory & privacy tab)
  const groups = node.groups ?? [];
  const swarmOptsHtml = [
    '<option value="auto">Public + My Devices (Auto)</option>',
    '<option value="public">Public Swarm only</option>',
    '<option value="private">My paired devices only</option>',
    ...groups.map(g => `<option value="${esc(g.group_id)}">Friends: ${esc(g.name)}</option>`),
  ].join('');
  const validSwarms = ['auto', 'public', 'private', ...groups.map(g => g.group_id)];

  // Toolbar Lend GPU pill (Off / My Devices / Friends / Public)
  const lendMode = settings.pipeline_public_helper
    ? 'public'
    : settings.pipeline_helper
      ? 'private'
      : settings.pipeline_own_helper
        ? 'own'
        : 'off';

  const { configuredRepo, activePipelineRepo, entries: poolModels } = collectPoolEntries(node);
  const targetRepo = overrideRepo || getState().selectedPoolRepo;
  if (!overrideRepo && (!targetRepo || !poolModels.some(m => m.repo === targetRepo))) {
    update({ selectedPoolRepo: activePipelineRepo || poolModels[0]?.repo || '' });
  }
  const effectiveRepo = overrideRepo || getState().selectedPoolRepo;
  const selectedEntry = poolModels.find(m => m.repo === effectiveRepo)
    || (overrideRepo ? { repo: overrideRepo, swarm: settings.pipeline_swarm || 'auto', userAdded: true, helping: false, warmPeers: 0, seekingPeers: 0, seekingNeededGb: 0, seekingHaveGb: 0 } : null);
  const selectedSwarm = selectedEntry?.swarm || settings.pipeline_swarm || 'auto';

  // Compute local & peer VRAM capacity helpers
  const stages = pipeline?.stages ?? [];
  const capGb = Number(settings.pipeline_max_vram_gb || 0);
  const sysGb = Number(pipeline?.system_memory_gb || 0);
  const envGpus = Array.isArray(pipeline?.env?.gpus) ? pipeline.env.gpus : [];
  const rawConfigs = (settings.pipeline_gpu_configs && typeof settings.pipeline_gpu_configs === 'object' && !Array.isArray(settings.pipeline_gpu_configs))
    ? settings.pipeline_gpu_configs
    : {};
  const hasConfigs = Object.keys(rawConfigs).length > 0;
  const rawDevices = String(settings.pipeline_gpu_devices || '').trim();
  const pickedGpus = (() => {
    if (!envGpus.length) return null;
    if (hasConfigs) {
      const picked = envGpus.filter(g => {
        const c = rawConfigs[String(g.index)];
        return c?.use !== false || c?.lend === 'own' || c?.lend === 'private' || c?.lend === 'public';
      });
      return picked.length && picked.length < envGpus.length ? picked : null;
    }
    if (envGpus.length <= 1 || !rawDevices) return null;
    const want = new Set(rawDevices.split(',').map(s => Number.parseInt(s.trim(), 10)).filter(n => Number.isFinite(n) && n >= 0));
    if (!want.size) return null;
    const picked = envGpus.filter(g => want.has(Number(g.index)));
    return picked.length && picked.length < envGpus.length ? picked : null;
  })();
  const localHw = (() => {
    if (!pickedGpus) return pipeline?.env?.label || 'This device';
    const counts = new Map<string, number>();
    for (const g of pickedGpus) counts.set(g.name, (counts.get(g.name) || 0) + 1);
    const names = [...counts.entries()].map(([n, c]) => (c > 1 ? `${c}× ${n}` : n)).join(' + ');
    if (pipeline?.env?.profile === 'cuda') return `NVIDIA CUDA (${names})`;
    if (pipeline?.env?.profile === 'rocm') return `AMD ROCm (${names})`;
    return names || pipeline?.env?.label || 'This device';
  })();
  const activeGpus = pickedGpus ?? envGpus;
  const envVramGb = activeGpus.length
    ? Math.round(activeGpus.reduce((s, g) => {
      const cfgCap = hasConfigs ? Number(rawConfigs[String(g.index)]?.max_vram_gb || 0) : 0;
      const cardGb = Number(g.vram_mb || 0) / 1024;
      return s + (cfgCap > 0 ? Math.min(cfgCap, cardGb || cfgCap) : cardGb);
    }, 0))
    : (Number(pipeline?.env?.vram_mb || 0) > 0 ? Math.round(Number(pipeline.env.vram_mb) / 1024) : 0);
  const localVramGb = capGb > 0
    ? capGb
    : (pipeline?.unified_memory && sysGb > 0
      ? Math.floor(sysGb * 0.75)
      : (envVramGb > 0 ? envVramGb : Math.max(8, Math.round((stages[0]?.vram_mb || 16384) / 1024))));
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
  const selPreset = SHARD_ONLY_POOL_PRESETS.find(p => p.repo.toLowerCase() === String(effectiveRepo || '').toLowerCase());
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

// Per-entry split metrics shared by Library's unified table and GPU Pool's active split banner.
export function poolEntryMetrics(entry: PoolModelEntry, view: PoolSnapshot) {
  const { settings, pipeline, configuredRepo, activePipelineRepo, stages, localVramGb, peersForSwarm } = view;
  const isRowActive = Boolean(activePipelineRepo && (entry.repo === activePipelineRepo || entry.repo === configuredRepo));
  const isRunning = isRowActive && pipeline?.status === 'running';
  const isStarting = isRowActive && pipeline?.status === 'starting';
  const isWaiting = isRowActive && pipeline?.status === 'waiting';
  const isFailed = Boolean(pipeline?.status === 'failed' && (entry.repo === configuredRepo || entry.repo === activePipelineRepo));
  const swarmPeers = peersForSwarm(entry.swarm);
  const startingHelperIds = new Set(isStarting ? (pipeline?.starting?.helpers ?? []) : []);
  const freePeers = swarmPeers.filter(p => !p.busy || startingHelperIds.has(p.peer_id));
  const activeRemoteStages = isRunning ? stages.filter(s => s.role === 'remote' || s.role === 'remote-head') : [];
  const peerVramGb = isRunning
    ? activeRemoteStages.reduce((sum, s) => sum + Math.round((s.vram_mb || 24576) / 1024), 0)
    : freePeers.reduce((sum, p) => sum + p.vram_gb, 0);
  const rowAllCloud = isRunning ? Boolean(pipeline?.all_cloud) : Boolean(settings.pipeline_all_cloud);
  const availGb = Math.max(rowAllCloud ? peerVramGb : (localVramGb + peerVramGb), entry.seekingHaveGb || 0);
  const rawNeededGb = estimateModelGb(entry.repo, isRowActive ? pipeline : null) || (entry.seekingNeededGb || 0);
  const isInt4Running = isRunning && stages.some(s => s.quantized_bits === 4);
  const neededGb = isInt4Running && rawNeededGb > 0 ? Math.max(1, Math.round(rawNeededGb * 0.5)) : rawNeededGb;
  const pct = neededGb > 0 ? Math.min(100, Math.round((availGb / neededGb) * 100)) : 100;
  const readyEnough = isRunning || !neededGb || availGb >= neededGb;
  const fmtDurationShort = (sec: number) => {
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
  const compactDlSize = (done: number, total: number) => total >= 1e9
    ? `${(done / 1e9).toFixed(1)}/${(total / 1e9).toFixed(1)} GB`
    : `${fmtSize(done)}${total > 0 ? `/${fmtSize(total)}` : ''}`;
  const vramText = isRowDownloading
    ? `${dlPct}% · ${compactDlSize(spRow.bytes_done || 0, spRow.bytes_total || 0)}`
    : (neededGb > 0 ? `${pct}% · ${availGb}/${neededGb} GB` : `${availGb} GB ready`);
  const gpuCount = isRunning
    ? Math.max(1, (rowAllCloud ? 0 : 1) + activeRemoteStages.length)
    : (rowAllCloud ? freePeers.length : 1 + freePeers.length);

  let statusTone = '';
  let statusLabel = 'Ready to start';
  let statusKey = 'ready';
  let timeLeftText = '—';
  let etaSeconds: number | null = null;
  if (isRunning) { statusTone = 'ok'; statusLabel = 'Running'; statusKey = 'running'; }
  else if (isStarting) {
    statusTone = 'peer';
    statusKey = 'starting';
    if (isRowDownloading) {
      statusLabel = spRow.total_files > 0 ? `Downloading (${spRow.done_files || 0}/${spRow.total_files})` : 'Downloading';
      const etaSec = spRow.eta_s > 0
        ? Math.ceil(spRow.eta_s)
        : (spRow.bps > 0 && spRow.bytes_total > spRow.bytes_done ? Math.ceil((spRow.bytes_total - spRow.bytes_done) / spRow.bps) : 0);
      timeLeftText = etaSec > 0 ? fmtDurationShort(etaSec) : 'Estimating…';
      etaSeconds = etaSec > 0 ? etaSec : null;
    } else if (pipeline?.starting?.phase === 'loading') {
      statusLabel = 'Loading onto GPUs…';
      timeLeftText = '~30s';
      etaSeconds = 30;
    } else {
      statusLabel = 'Probing GPUs…';
      timeLeftText = 'Starting…';
    }
  } else if (isWaiting || entry.seekingPeers > 0) {
    statusTone = 'unverified';
    statusLabel = 'Waiting for GPUs';
    statusKey = 'waiting';
  } else if (entry.helping) {
    statusTone = 'ok';
    statusLabel = 'Seeding layers';
    statusKey = 'seeding';
  } else if (isFailed) {
    statusTone = 'err';
    statusLabel = 'Failed';
    statusKey = 'short';
  } else if (readyEnough) {
    statusTone = 'ok';
    statusLabel = 'Ready to start';
  } else {
    statusTone = 'kept';
    statusLabel = `Needs +${Math.max(1, neededGb - availGb)} GB`;
    statusKey = 'short';
  }

  const speedValue = isRunning && pipeline?.metrics?.tokens_per_second
    ? Number(pipeline.metrics.tokens_per_second)
    : isRowDownloading && spRow.bps > 0 ? Number(spRow.bps) : null;
  const speedText = isRunning && pipeline?.metrics?.tokens_per_second
    ? `${pipeline.metrics.tokens_per_second} tok/s`
    : isRowDownloading && spRow.bps > 0
      ? `${fmtSize(spRow.bps)}/s`
      : '—';

  return {
    isRowActive, isRunning, isStarting, isWaiting, isFailed, isRowDownloading,
    availGb, neededGb, pct, dlPct, barPct, barTone, vramText, gpuCount,
    statusTone, statusLabel, statusKey, timeLeftText, etaSeconds, speedValue, speedText,
  };
}
