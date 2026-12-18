// The models the owner put in the GPU Pool list, kept in this browser only.
import { DISMISSED_POOL_MODELS_KEY, POOL_MODELS_STORAGE_KEY, storage } from './storage.ts';

export interface PoolModelEntry {
  repo: string;
  swarm: string;
  userAdded: boolean;
  helping: boolean;
  warmPeers: number;
  seekingPeers: number;
  seekingNeededGb: number;
  seekingHaveGb: number;
}

export function loadPoolModels() {
  const raw = storage.read(POOL_MODELS_STORAGE_KEY, null);
  if (!Array.isArray(raw)) return [];
  return raw.filter(m => m && typeof m.repo === 'string' && m.repo.trim()).map(m => ({
    repo: m.repo.trim(),
    swarm: typeof m.swarm === 'string' && m.swarm ? m.swarm : 'auto',
  }));
}
export function savePoolModels(list) {
  storage.write(POOL_MODELS_STORAGE_KEY, list);
}

// Peer-advertised or previously configured models the owner explicitly removed from the GPU Pool table.
export function loadDismissedPoolModels(): Set<string> {
  const raw = storage.read(DISMISSED_POOL_MODELS_KEY, null);
  if (!Array.isArray(raw)) return new Set();
  return new Set(raw.filter(v => typeof v === 'string' && v.trim()).map(v => v.trim().toLowerCase()));
}
export function saveDismissedPoolModels(dismissed: Iterable<string>) {
  const normalized = [...new Set([...dismissed].map(v => String(v || '').trim().toLowerCase()).filter(Boolean))];
  storage.write(DISMISSED_POOL_MODELS_KEY, normalized);
}

// Collects all real split-model entries for Library and GPU Pool from node state + browser storage:
// user-added models, active/waiting pipeline, sessions this device helps seed, and peer-warm/seeking splits.
export function collectPoolEntries(node): {
  configuredRepo: string;
  activePipelineRepo: string;
  entries: PoolModelEntry[];
} {
  if (!node) return { configuredRepo: '', activePipelineRepo: '', entries: [] };
  const { settings, pipeline } = node;
  const savedModels = loadPoolModels();
  const dismissedModels = loadDismissedPoolModels();
  const configuredRepo = String(settings?.pipeline_model_dir || '').trim();
  const activePipelineRepo = (pipeline?.status && pipeline.status !== 'stopped' && pipeline.status !== 'failed')
    ? (configuredRepo || pipeline.waiting?.model || pipeline.model || '')
    : '';
  const poolMap = new Map<string, PoolModelEntry>();
  const upsertRow = (
    repo: string,
    swarm: string,
    flags: { userAdded?: boolean; helping?: boolean; warmPeers?: number; seekingPeers?: number; seekingNeededGb?: number; seekingHaveGb?: number } = {},
  ) => {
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
  if (activePipelineRepo) upsertRow(activePipelineRepo, settings?.pipeline_swarm || 'auto', { userAdded: true });
  else if (configuredRepo && !dismissedModels.has(configuredRepo.toLowerCase())) upsertRow(configuredRepo, settings?.pipeline_swarm || 'auto', { userAdded: true });
  for (const h of (pipeline?.helping ?? [])) {
    if (h?.model) upsertRow(h.model, 'auto', { helping: true });
  }
  for (const m of savedModels) upsertRow(m.repo, m.swarm, { userAdded: true });
  const warmCounts = new Map<string, number>();
  for (const p of (node.peers ?? [])) {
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
  return { configuredRepo, activePipelineRepo, entries: [...poolMap.values()] };
}
