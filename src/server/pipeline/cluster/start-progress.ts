// What one attempt to build a pipeline shows in the cluster's `starting` state (phase, download
// progress, each helper's phase, the planned stages). An attempt only ever changes `starting`
// while it is still the current attempt, so a superseded one cannot overwrite a newer one.
// Download progress is kept per node (`progressByNode`: `local` for the head, a peer id for each
// helper, which reports it with `pipeline_progress`) and added up by `aggregateStartProgress`.

// One node's shard download (or load) progress, as `ensureStageShards` reports it or a helper's
// `pipeline_progress` message carries it.
export type NodeProgress = {
  phase?: string;
  label?: string;
  done_files?: number;
  total_files?: number;
  bytes_done?: number;
  bytes_total?: number;
  bps?: number;
};

// The head's own download, shown beside the pool-wide figures.
export type HeadProgress = {
  done_files: number;
  total_files: number;
  bytes_done: number;
  bytes_total: number;
  bps: number;
  label: string;
};

// The pool-wide download: sums over every node, with the ETA of the slowest node still downloading.
export type PoolProgress = {
  done_files: number;
  total_files: number;
  bytes_done: number;
  bytes_total: number;
  bps: number;
  eta_s: number;
  label: string;
  active_gpus: number;
};

export type AggregatedStartProgress = {
  phase: 'downloading' | 'loading' | null;
  progress: PoolProgress | null;
  headProgress: HeadProgress | null;
};

// A helper's `pipeline_progress` message, as `src/shared/protocol` normalizes it.
export type PipelineProgressMessage = {
  attempt_id: string;
  phase: 'downloading' | 'loading' | 'ready';
  start_layer: number;
  end_layer: number;
  done_files: number;
  total_files: number;
  bytes_done: number;
  bytes_total: number;
  bps: number;
};

// Combines per-node shard download progress (local Head + remote Helpers) into a single
// pool-wide progress object with accurate parallel-bottleneck ETA (`eta_s`).
export function aggregateStartProgress(byNode: Record<string, NodeProgress> | null | undefined): AggregatedStartProgress {
  const entries = Object.values(byNode || {}).filter(Boolean);
  if (!entries.length) return { phase: null, progress: null, headProgress: null };
  const activeDownloads = entries.filter(e => e.phase === 'downloading' && (e.total_files > 0 || e.bytes_total > 0));
  const headEntry = byNode?.local ?? null;
  const headProgress = headEntry && headEntry.phase === 'downloading' && (headEntry.total_files > 0 || headEntry.bytes_total > 0)
    ? {
        done_files: Number(headEntry.done_files) || 0,
        total_files: Number(headEntry.total_files) || 0,
        bytes_done: Number(headEntry.bytes_done) || 0,
        bytes_total: Number(headEntry.bytes_total) || 0,
        bps: Number(headEntry.bps) || 0,
        label: headEntry.label || 'Head shards',
      }
    : null;
  if (!activeDownloads.length) {
    return { phase: 'loading', progress: null, headProgress: null };
  }
  const tracked = entries.filter(e => (e.total_files > 0 || e.bytes_total > 0));
  let done_files = 0;
  let total_files = 0;
  let bytes_done = 0;
  let bytes_total = 0;
  let bps = 0;
  let maxEtaSec = 0;
  for (const e of tracked) {
    done_files += Number(e.done_files) || 0;
    total_files += Number(e.total_files) || 0;
    bytes_done += Number(e.bytes_done) || 0;
    bytes_total += Number(e.bytes_total) || 0;
    if (e.phase === 'downloading') {
      const eb = Number(e.bps) || 0;
      bps += eb;
      const rem = Math.max(0, (Number(e.bytes_total) || 0) - (Number(e.bytes_done) || 0));
      if (eb > 0 && rem > 0) {
        maxEtaSec = Math.max(maxEtaSec, Math.ceil(rem / eb));
      }
    }
  }
  const eta_s = maxEtaSec > 0
    ? maxEtaSec
    : (bps > 0 && bytes_total > bytes_done ? Math.ceil((bytes_total - bytes_done) / bps) : 0);
  const label = activeDownloads.length === 1 && activeDownloads[0].label
    ? activeDownloads[0].label
    : headProgress
      ? `Head + ${activeDownloads.length - 1} GPU${activeDownloads.length - 1 === 1 ? '' : 's'}`
      : `${activeDownloads.length} GPU${activeDownloads.length === 1 ? '' : 's'}`;
  return {
    phase: 'downloading',
    progress: {
      done_files,
      total_files,
      bytes_done,
      bytes_total,
      bps,
      eta_s,
      label,
      active_gpus: activeDownloads.length,
    },
    headProgress,
  };
}

// `starting` with its phase, `progress` and `head_progress` worked out again from `progressByNode`
// (unchanged when no node reported any progress yet).
export function withAggregatedProgress(starting) {
  const agg = aggregateStartProgress(starting.progressByNode);
  if (!agg.phase) return starting;
  return {
    ...starting,
    phase: agg.phase,
    progress: agg.progress,
    head_progress: agg.headProgress,
  };
}

// `starting` after helper `peerId` reported `msg` (a `pipeline_progress` of the current attempt):
// its node progress, its phase text and, once ready, its planned stage's status.
export function withHelperProgress(starting, peerId: string, msg: PipelineProgressMessage) {
  const byNode = { ...(starting.progressByNode || {}) };
  const prev = byNode[peerId] || {};
  const label = msg.end_layer > msg.start_layer ? `Layers ${msg.start_layer}–${msg.end_layer}` : 'shards';
  byNode[peerId] = {
    phase: msg.phase,
    label,
    done_files: msg.phase === 'downloading' ? msg.done_files : (msg.total_files || prev.total_files || 0),
    total_files: msg.total_files || prev.total_files || 0,
    bytes_done: msg.phase === 'downloading' ? msg.bytes_done : (msg.bytes_total || prev.bytes_total || prev.bytes_done || 0),
    bytes_total: msg.bytes_total || prev.bytes_total || 0,
    bps: msg.phase === 'downloading' ? msg.bps : 0,
  };
  const hs = { ...(starting.helperStates || {}) };
  let planned = starting.planned_stages;
  if (msg.phase === 'downloading') {
    const pct = msg.bytes_total > 0
      ? Math.min(99, Math.max(1, Math.round((msg.bytes_done / msg.bytes_total) * 100)))
      : (msg.total_files > 0 ? Math.min(99, Math.round((msg.done_files / msg.total_files) * 100)) : 0);
    const gbPart = msg.bytes_total >= 1e9
      ? ` · ${(msg.bytes_done / 1e9).toFixed(1)}/${(msg.bytes_total / 1e9).toFixed(1)} GB`
      : '';
    const mbpsPart = msg.bps >= 1e6 ? ` · ${Math.round(msg.bps / 1e6)} MB/s` : '';
    hs[peerId] = `Downloading ${pct}%${gbPart}${mbpsPart}`;
  } else if (msg.phase === 'loading') {
    hs[peerId] = msg.end_layer > msg.start_layer
      ? `Loading layers ${msg.start_layer}–${msg.end_layer}…`
      : 'Loading onto GPU…';
  } else if (msg.phase === 'ready') {
    hs[peerId] = msg.end_layer > msg.start_layer
      ? `Ready · Layers ${msg.start_layer}–${msg.end_layer}`
      : 'Ready';
    if (Array.isArray(planned)) {
      planned = planned.map(s => ((s.role === 'remote' || s.role === 'remote-head') && s.peer_id === peerId) ? { ...s, status: 'ready' } : s);
    }
  }
  return withAggregatedProgress({
    ...starting,
    progressByNode: byNode,
    helperStates: hs,
    planned_stages: planned,
  });
}

export class StartProgress {
  #attemptId;
  #getStarting;
  #setStarting;
  #emitChanged;

  // `getStarting()` / `setStarting(next)` read and replace the cluster's `starting` (null when not starting).
  constructor({ attemptId, getStarting, setStarting, emitChanged }) {
    this.#attemptId = attemptId;
    this.#getStarting = getStarting;
    this.#setStarting = setStarting;
    this.#emitChanged = emitChanged;
  }

  // Makes this the current attempt, with no helper phases or node progress yet.
  begin() {
    const starting = this.#getStarting();
    if (starting) {
      this.#setStarting({ ...starting, attemptId: this.#attemptId, helperStates: {}, progressByNode: {}, head_progress: null });
    }
  }

  // The head's own shard download progressed (`p` as `ensureStageShards` reports it).
  setLocalDownload(label: string, p: NodeProgress) {
    if (!this.isCurrent()) return;
    const starting = this.#getStarting();
    const byNode = { ...(starting.progressByNode || {}), local: { ...p, phase: 'downloading', label } };
    this.#setStarting(withAggregatedProgress({ ...starting, progressByNode: byNode }));
    this.#emitChanged();
  }

  // The head's shards are all on disk and its layers are loading: its download counts as complete.
  setLocalLoading() {
    if (!this.isCurrent()) return;
    let starting = this.#getStarting();
    const prevLocal = starting.progressByNode?.local;
    const byNode = {
      ...(starting.progressByNode || {}),
      ...(prevLocal ? { local: { ...prevLocal, phase: 'loading', bytes_done: prevLocal.bytes_total || prevLocal.bytes_done, done_files: prevLocal.total_files || prevLocal.done_files, bps: 0 } } : {}),
    };
    starting = withAggregatedProgress({ ...starting, progressByNode: byNode });
    if (!starting.progress) starting = { ...starting, phase: 'loading' };
    this.#setStarting(starting);
    this.#emitChanged();
  }

  isCurrent() {
    const starting = this.#getStarting();
    return Boolean(starting && starting.attemptId === this.#attemptId);
  }

  // Merges `patch` (or what `patch(starting)` returns) into `starting` and emits a change.
  update(patch) {
    if (!this.isCurrent()) return;
    const starting = this.#getStarting();
    this.#setStarting({ ...starting, ...(typeof patch === 'function' ? patch(starting) : patch) });
    this.#emitChanged();
  }

  setHelperPhase(peerId, phaseText) {
    this.update(starting => ({ helperStates: { ...(starting.helperStates || {}), [peerId]: phaseText } }));
  }

  setPlannedStageStatus(predicate, nextStatus) {
    const starting = this.#getStarting();
    if (!this.isCurrent() || !Array.isArray(starting.planned_stages)) return;
    let changed = false;
    const updated = starting.planned_stages.map(s => {
      if (predicate(s) && s.status !== nextStatus) {
        changed = true;
        return { ...s, status: nextStatus };
      }
      return s;
    });
    if (changed) {
      this.#setStarting({ ...starting, planned_stages: updated });
      this.#emitChanged();
    }
  }
}
