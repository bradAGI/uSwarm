// Data derived from the store's state. Each selector takes the state (the store's own by
// default) and draws nothing. The models and rows are worked out once per state the node
// pushes (src/page/store/actions/node.ts); the rest is read from them on demand.
import { plural } from '../shared/format.ts';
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

// The rows of the Models list, from the node's listings (src/shared/models/listings.ts). Cached per state push.
export const modelRows = (state = getState()) => state.rows;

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
