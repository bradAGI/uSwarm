// Data derived from the store's state. Each selector takes the state (the store's own by
// default) and draws nothing. The models and rows are worked out once per state the node
// pushes (src/page/store/actions/node.ts); the rest is read from them on demand.
import { plural } from '../lib/format.ts';
import { collectPoolEntries } from './gpu-pool-models.ts';
import { getState } from './store.ts';

// One row per exact model, local ones first. Cached per state push so repeated reads stay cheap.
export const allModels = (state = getState()) => state.models;

export function buildAllModels(node) {
  const byId = new Map();
  for (const engine of node.engines) {
    for (const model of engine.models) {
      if (!byId.has(model.model_id)) byId.set(model.model_id, { ...model.facts, ...model, local: true, source: engine.url, cluster: engine.cluster });
    }
  }
  for (const model of node.seeded_models ?? []) {
    if (!byId.has(model.model_id)) {
      byId.set(model.model_id, {
        ...model.facts, ...model, local: true, seeded_only: true, source: 'models_dir',
        peers: 0, loaded: null, price: { input: 0, output: 0 },
      });
    }
  }
  for (const model of node.network_models) byId.set(model.model_id, { ...model, local: false, source: plural(model.peers, 'peer') });
  for (const model of node.swarm_models ?? []) {
    if (!byId.has(model.model_id)) {
      byId.set(model.model_id, {
        ...model, local: false, swarm_only: true, source: 'swarm',
        peers: model.seeders, offers: [], capabilities: [], loaded: null, price: { input: 0, output: 0 },
      });
    }
  }
  return [...byId.values()];
}

// The models a chat can be had with.
export const chatModels = (state = getState()) => allModels(state).filter(model => (Array.isArray(model.capabilities) ? model.capabilities.includes('chat') : model.capabilities?.chat !== false));

// Whether a Library row represents a multi-GPU split (running locally, starting, waiting, or planned).
export const isSplitRow = row => Boolean(row?.is_split || row?.pool_only || row?.cluster?.mode === 'pipeline');

// Whether a live Library row already serves the exact repo/model of a pool entry (used to avoid duplicates).
function liveRowMatchesRepo(row, repo: string): boolean {
  const clean = String(repo || '').trim().toLowerCase();
  if (!clean || !row) return false;
  const leaf = clean.split('/').pop() || clean;
  for (const copy of copiesOf(row)) {
    const names = [copy.repository, copy.converted_from, copy.name, row.listing?.base, row.listing?.name]
      .filter(Boolean)
      .map(v => String(v).trim().toLowerCase());
    if (names.includes(clean) || names.includes(leaf)) return true;
  }
  return false;
}

// The rows of the Models list: live listings/models plus multi-GPU split entries, with zero duplicates.
export function modelRows(state = getState()) {
  const baseRows = state.rows ?? [];
  const node = state.node;
  if (!node) return baseRows;
  const { configuredRepo, activePipelineRepo, entries } = collectPoolEntries(node);
  const pipeUrl = node.pipeline?.url || '';
  const pipeRunning = node.pipeline?.status === 'running';
  const entryByRepo = new Map(entries.map(e => [e.repo.toLowerCase(), e]));
  const coveredRepos = new Set<string>();

  // Annotate any live local pipeline engine row directly instead of duplicating it.
  const annotated = baseRows.map(row => {
    const isLocalPipeline = Boolean(
      row.local
      && (row.cluster?.mode === 'pipeline' || (pipeRunning && pipeUrl && copiesOf(row).some(c => c.source === pipeUrl))),
    );
    if (!isLocalPipeline) return row;
    const candidateRepos = [
      activePipelineRepo,
      node.pipeline?.model,
      configuredRepo,
      row.repository,
      row.name,
    ].filter(Boolean).map(v => String(v).trim());
    const matchedEntry = candidateRepos.map(r => entryByRepo.get(r.toLowerCase())).find(Boolean) ?? null;
    const poolRepo = matchedEntry?.repo || activePipelineRepo || node.pipeline?.model || configuredRepo || row.repository || row.name;
    if (poolRepo) coveredRepos.add(poolRepo.toLowerCase());
    for (const r of candidateRepos) coveredRepos.add(r.toLowerCase());
    return { ...row, is_split: true, pool_repo: poolRepo, pool_entry: matchedEntry };
  });

  // Append planned, starting, waiting, seeking, or helping split rows not already running locally.
  const splitRows = [];
  for (const entry of entries) {
    const keyLow = entry.repo.toLowerCase();
    if (coveredRepos.has(keyLow)) continue;
    const isActiveEntry = Boolean(activePipelineRepo && (entry.repo === activePipelineRepo || entry.repo === configuredRepo));
    // Never duplicate a peer's live network model just because that peer also advertised it in warm shard cache.
    if (!entry.userAdded && !entry.helping && !entry.seekingPeers && !isActiveEntry && annotated.some(row => liveRowMatchesRepo(row, entry.repo))) {
      continue;
    }
    const isHfRepo = /^[\w.-]+\/[\w.-]+$/.test(entry.repo);
    splitRows.push({
      key: `pool:${entry.repo}`,
      model_id: `pool:${entry.repo}`,
      name: entry.repo,
      repository: isHfRepo ? entry.repo : null,
      local: false,
      pool_only: true,
      is_split: true,
      pool_repo: entry.repo,
      pool_entry: entry,
      source: 'gpu-pool',
      peers: 0,
      offers: [],
      capabilities: [],
      loaded: null,
      price: { input: 0, output: 0 },
      file_bytes: null,
    });
  }
  return [...annotated, ...splitRows];
}

export function buildModelRows(node, models) {
  const byId = new Map(models.map(model => [model.model_id, model]));
  const rowsOf = (listings, local) => listings.map(listing => {
    const copies = listing.copies.map(copy => byId.get(copy.model_id));
    const shared = { price_range: listing.price_range, best_tokens_per_second: local ? null : listing.best_tokens_per_second };
    return copies.length > 1
      ? { key: `${local ? 'local' : 'network'} ${listing.listing_id}`, listing, copies, local, ...shared }
      : { ...copies[0], ...shared };
  });
  const seededRows = (node.seeded_models ?? []).map(m => byId.get(m.model_id)).filter(Boolean);
  const swarmRows = (node.swarm_models ?? []).map(m => byId.get(m.model_id)).filter(m => m?.swarm_only);
  return [...rowsOf(node.local_listings, true), ...seededRows, ...rowsOf(node.network_listings, false), ...swarmRows];
}

export const rowKey = row => row.key ?? row.model_id;
export const copiesOf = row => row.copies ?? [row];

// What a row's "Chat with model" talks to: any copy of a listing of several, else the exact model.
export const chatTargetOf = row => (row.listing ? row.listing.listing_id : row.model_id);

// The listings of several copies a chat can be had with, by the copies that chat, here and on
// the network together: `{ model_id, name, listing: true, local, copies, providers }`, where
// `model_id` is the listing's id and `local` says a copy here answers first.
export function chatListings(state = getState()) {
  const chatting = new Map(chatModels(state).map(model => [model.model_id, model]));
  const byId = new Map();
  for (const listing of [...state.node.local_listings, ...state.node.network_listings]) {
    const target = byId.get(listing.listing_id) ?? { model_id: listing.listing_id, name: listing.name, listing: true, local: false, copies: [], providers: 0 };
    const copies = listing.copies.map(copy => chatting.get(copy.model_id)).filter(Boolean);
    target.copies.push(...copies);
    target.local ||= copies.some(copy => copy.local);
    target.providers += listing.providers ?? 0;
    byId.set(listing.listing_id, target);
  }
  return [...byId.values()].filter(target => target.copies.length > 1);
}

// Everything a chat can talk to: exact models first, so that a conversation with none chosen gets one.
export const chatTargets = (state = getState()) => [...chatModels(state), ...chatListings(state)];
