// The models the owner put in the GPU Pool list, kept in this browser only.
import { DISMISSED_POOL_MODELS_KEY, POOL_MODELS_STORAGE_KEY } from './storage.ts';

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

// Peer-advertised or previously configured models the owner explicitly removed from the GPU Pool table.
export function loadDismissedPoolModels(): Set<string> {
  try {
    const raw = JSON.parse(localStorage.getItem(DISMISSED_POOL_MODELS_KEY) || 'null');
    if (Array.isArray(raw)) {
      return new Set(raw.filter(v => typeof v === 'string' && v.trim()).map(v => v.trim().toLowerCase()));
    }
  } catch {}
  return new Set();
}
export function saveDismissedPoolModels(dismissed: Iterable<string>) {
  try {
    const normalized = [...new Set([...dismissed].map(v => String(v || '').trim().toLowerCase()).filter(Boolean))];
    localStorage.setItem(DISMISSED_POOL_MODELS_KEY, JSON.stringify(normalized));
  } catch {}
}
