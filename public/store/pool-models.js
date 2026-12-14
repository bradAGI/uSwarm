// The models the owner put in the GPU Pool list, kept in this browser only.
import { POOL_MODELS_STORAGE_KEY } from './storage.js';

export function loadPoolModels() {
  try {
    const raw = JSON.parse(localStorage.getItem(POOL_MODELS_STORAGE_KEY) || 'null');
    if (Array.isArray(raw)) {
      return raw.filter(m => m && typeof m.repo === 'string' && m.repo.trim()).map(m => ({
        repo: m.repo.trim(),
        swarm: typeof m.swarm === 'string' && m.swarm ? m.swarm : 'auto',
      }));
    }
  } catch {}
  return [];
}
export function savePoolModels(list) {
  try { localStorage.setItem(POOL_MODELS_STORAGE_KEY, JSON.stringify(list)); } catch {}
}
