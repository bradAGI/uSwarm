// The models the owner put in the GPU Pool list, kept in this browser only.
import { DISMISSED_POOL_MODELS_KEY, POOL_MODELS_STORAGE_KEY, storage } from './storage.ts';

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
