// The models the owner put in the GPU Pool list, kept in this browser only.
import { POOL_MODELS_STORAGE_KEY, storage } from './storage.ts';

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
