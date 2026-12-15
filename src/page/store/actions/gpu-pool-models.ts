// Adding models to the GPU Pool list and taking them off, which also moves the selection.
import { loadPoolModels, savePoolModels } from '../gpu-pool-models.ts';
import { getState, update } from '../store.ts';

export function addPoolModel(repo, swarm = 'auto') {
  const clean = String(repo || '').trim();
  if (!clean) return;
  const list = loadPoolModels();
  const existing = list.find(m => m.repo === clean);
  if (existing) {
    if (swarm) existing.swarm = swarm;
  } else {
    list.unshift({ repo: clean, swarm: swarm || 'auto' });
  }
  savePoolModels(list);
  update({ selectedPoolRepo: clean });
}
export function removePoolModel(repo) {
  const list = loadPoolModels().filter(m => m.repo !== repo);
  savePoolModels(list);
  if (getState().selectedPoolRepo === repo) update({ selectedPoolRepo: list[0]?.repo || '' });
}
