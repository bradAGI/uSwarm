// Adding models to the GPU Pool list and taking them off, which also moves the selection.
import { loadDismissedPoolModels, loadPoolModels, saveDismissedPoolModels, savePoolModels } from '../gpu-pool-models.ts';
import { getState, update } from '../store.ts';

export function addPoolModel(repo, swarm = 'auto') {
  const clean = String(repo || '').trim();
  if (!clean) return;
  const key = clean.toLowerCase();
  const dismissed = loadDismissedPoolModels();
  if (dismissed.delete(key)) saveDismissedPoolModels(dismissed);
  const list = loadPoolModels();
  const existing = list.find(m => m.repo.toLowerCase() === key);
  if (existing) {
    existing.repo = clean;
    if (swarm) existing.swarm = swarm;
  } else {
    list.unshift({ repo: clean, swarm: swarm || 'auto' });
  }
  savePoolModels(list);
  update({ selectedPoolRepo: clean });
}
export function removePoolModel(repo) {
  const key = String(repo || '').trim().toLowerCase();
  if (!key) return;
  const list = loadPoolModels().filter(m => m.repo.toLowerCase() !== key);
  savePoolModels(list);
  const dismissed = loadDismissedPoolModels();
  dismissed.add(key);
  saveDismissedPoolModels(dismissed);
  if (String(getState().selectedPoolRepo || '').trim().toLowerCase() === key) {
    update({ selectedPoolRepo: list[0]?.repo || '' });
  }
}
