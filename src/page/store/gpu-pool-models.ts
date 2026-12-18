// The models the owner put in the GPU Pool list, kept in this browser only.
import { DISMISSED_POOL_MODELS_KEY, POOL_MODELS_STORAGE_KEY, storage } from './storage.ts';

export interface PoolModelEntry {
  repo: string;
  swarm: string;
  userAdded: boolean;
  helping: boolean;
  localCached: boolean;
  warmPeers: number;
  warmMachines: string[];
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
    flags: { userAdded?: boolean; helping?: boolean; localCached?: boolean; warmPeers?: number; warmMachines?: string[]; seekingPeers?: number; seekingNeededGb?: number; seekingHaveGb?: number } = {},
  ) => {
    const clean = String(repo || '').trim();
    if (!clean) return;
    const key = clean.toLowerCase();
    const prev = poolMap.get(key);
    if (prev) {
      if (flags.userAdded) prev.userAdded = true;
      if (flags.helping) prev.helping = true;
      if (flags.localCached) prev.localCached = true;
      if (flags.warmPeers) prev.warmPeers = Math.max(prev.warmPeers || 0, flags.warmPeers);
      if (flags.warmMachines?.length) {
        for (const m of flags.warmMachines) {
          if (m && !prev.warmMachines.includes(m)) prev.warmMachines.push(m);
        }
      }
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
      localCached: Boolean(flags.localCached),
      warmPeers: flags.warmPeers || 0,
      warmMachines: flags.warmMachines ? [...flags.warmMachines] : [],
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
  // Always surface models physically cached on this device's disk so owners immediately see
  // what is taking disk space and ready to boot (never hidden by a browser-side dismiss list).
  for (const r of (pipeline?.cached_models ?? [])) {
    const clean = String(r || '').trim();
    if (!clean) continue;
    upsertRow(clean, settings?.pipeline_swarm || 'auto', { localCached: true });
  }
  const ownSet = new Set<string>(settings?.own_machines ?? []);
  const warmCounts = new Map<string, { repo: string; count: number; machines: string[]; hasOwn: boolean }>();
  for (const p of (node.peers ?? [])) {
    const isOwn = ownSet.has(p.peer_id);
    if (p.gpu_pool?.public || p.gpu_pool?.private || isOwn) {
      const label = (p.nickname && String(p.nickname).trim()) || String(p.peer_id || '').slice(0, 8);
      for (const r of (p.gpu_pool?.cached_models ?? [])) {
        const clean = String(r || '').trim();
        if (!clean) continue;
        const key = clean.toLowerCase();
        const cur = warmCounts.get(key) ?? { repo: clean, count: 0, machines: [], hasOwn: false };
        cur.count++;
        if (isOwn) cur.hasOwn = true;
        if (label && !cur.machines.includes(label)) cur.machines.push(label);
        warmCounts.set(key, cur);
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
  for (const [key, info] of warmCounts) {
    if (!info.hasOwn && dismissedModels.has(key) && !poolMap.has(key)) continue;
    upsertRow(info.repo, 'auto', { warmPeers: info.count, warmMachines: info.machines });
  }
  return { configuredRepo, activePipelineRepo, entries: [...poolMap.values()] };
}
