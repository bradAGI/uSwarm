// Demand nobody met (`WantedList`): models asked for here or by peers that no one served,
// remembered for a day and told to peers in `wanted` messages.
import { EventEmitter } from 'node:events';

import { MAX_WANTED_MODELS } from '../../shared/protocol/protocol.ts';
import { modelIdOf } from '../engines/engine-registry.ts';
import type { PeerSession } from './peer-session.ts';

// Demand nobody met is forgotten this long after it was last seen, here or in a peer's word.
export const WANTED_TTL_MS = 24 * 60 * 60 * 1000;
// A peer's `wanted` arriving sooner than this after the last one taken from it is dropped.
export const WANTED_MIN_GAP_MS = 5_000;
// This node tells a peer at most this often, so an honest node is never dropped for its pace.
const WANTED_SEND_GAP_MS = 2 * WANTED_MIN_GAP_MS;
// Models asked for here that are remembered at once; past it the one asked for longest ago goes.
const MAX_DEMAND_MODELS = 256;
// Distinct peers remembered per model, and models one peer can put on this node's list.
const MAX_ASKERS_PER_MODEL = 64;
const MAX_MODELS_PER_ASKER = MAX_WANTED_MODELS;
// Peers whose word is kept at once; past it the one heard from longest ago goes.
const MAX_CLAIMING_PEERS = 256;
// Per-peer rate limit on recording unserved `asked` demand to prevent SSE broadcast flooding.
const ASK_WINDOW_MS = 60_000;
const MAX_ASKS_PER_PEER_PER_WINDOW = 32;
const MAX_TRACKED_ASKERS = 512;

const identity = ({ model_id, name = null, fingerprint = null, ollama_tag = null }) => ({ model_id, name, fingerprint, ollama_tag });

// A claimed model whose id does not follow from the fingerprint or name it gives would let a
// peer pass one model off as another, so it is dropped, as in a catalog.
const consistent = ({ model_id, name, fingerprint }) => (!fingerprint && !name) || model_id === modelIdOf(fingerprint, name);

// The commonest non-null value of a field across claims, or null.
function commonest(values) {
  const uses = new Map();
  for (const value of values) if (value !== null) uses.set(JSON.stringify(value), (uses.get(JSON.stringify(value)) ?? 0) + 1);
  const [best] = [...uses].sort(([a, usesA], [b, usesB]) => usesB - usesA || (a < b ? -1 : 1));
  return best ? JSON.parse(best[0]) : null;
}

// Models asked for that nobody served: by this node's owner, by peers that asked this node
// for a model it does not offer, and, by their own word, by peers that say so in a `wanted`
// message. A peer counts once per model however often it asks or claims, its claims replace
// each other, and everything expires. Emits `changed` when the list may look different.
export class WantedList extends EventEmitter {
  #selfId;
  #mayShare;
  #demand = new Map(); // model id -> { model, askers: Map(peer id -> last time), requests, last }
  #claims = new Map(); // peer id -> { at, models }
  #askHits = new Map(); // askerId -> timestamps of recent asked() calls
  #sessions = new Map(); // session -> { shared, at, timer }: what this node last told the peer and when

  constructor(selfId, { mayShare = (_askerId: string, _targetPeerId: string): boolean => true }: { mayShare?: (askerId: string, targetPeerId: string) => boolean } = {}) {
    super();
    this.#selfId = selfId;
    this.#mayShare = mayShare;
  }

  // Notes that `askerId` (this node's own id for its owner) asked for `model` and was not served.
  asked(model, askerId, now = Date.now()) {
    if (askerId !== this.#selfId) {
      const recent = (this.#askHits.get(askerId) ?? []).filter(at => now - at < ASK_WINDOW_MS);
      if (recent.length >= MAX_ASKS_PER_PEER_PER_WINDOW) {
        this.#askHits.set(askerId, recent);
        return;
      }
      recent.push(now);
      this.#askHits.delete(askerId);
      this.#askHits.set(askerId, recent);
      if (this.#askHits.size > MAX_TRACKED_ASKERS) this.#askHits.delete(this.#askHits.keys().next().value);
    }
    this.#expire(now);
    let record = this.#demand.get(model.model_id);
    if (!record) {
      const held = [...this.#demand.values()].filter(other => other.askers.has(askerId)).length;
      if (held >= MAX_MODELS_PER_ASKER) return;
      record = { model: identity(model), askers: new Map(), requests: 0, last: now };
    }
    // Reinserted, so the map stays ordered from the longest ago to the latest.
    this.#demand.delete(model.model_id);
    this.#demand.set(model.model_id, record);
    record.model = { ...record.model, ...Object.fromEntries(Object.entries(identity(model)).filter(([, value]) => value !== null)) };
    record.requests++;
    record.last = now;
    if (record.askers.has(askerId) || record.askers.size < MAX_ASKERS_PER_MODEL) record.askers.set(askerId, now);
    if (this.#demand.size > MAX_DEMAND_MODELS) this.#demand.delete(this.#demand.keys().next().value);
    this.#shareAll();
    this.emit('changed');
  }

  // Takes a peer's `wanted` list in place of what it said before. Returns false when it came too soon after the last.
  claimed(peerId, models, now = Date.now()) {
    const before = this.#claims.get(peerId);
    if (before && now - before.at < WANTED_MIN_GAP_MS) return false;
    this.#claims.delete(peerId);
    this.#claims.set(peerId, { at: now, models: models.filter(consistent).map(identity) });
    if (this.#claims.size > MAX_CLAIMING_PEERS) this.#claims.delete(this.#claims.keys().next().value);
    this.emit('changed');
    return true;
  }

  // What this node tells peers: the models asked for here, latest first, as many as one message holds.
  // When `targetPeerId` is given, only demand from askers in the same circle is included so private-group
  // demand never leaks to public peers.
  summary(now = Date.now(), targetPeerId: string | null = null) {
    this.#expire(now);
    const records = [...this.#demand.values()].reverse();
    const visible = targetPeerId
      ? records.filter(record => [...record.askers.keys()].some(askerId => this.#mayShare(askerId, targetPeerId)))
      : records;
    return visible.slice(0, MAX_WANTED_MODELS).map(record => record.model);
  }

  // Every model wanted, most wanted first: what is known of it, `peers` (distinct peers that
  // asked this node or say they want it), `asked_here` (this node's owner asked), `requests`
  // (asks that reached this node) and `last_asked` (milliseconds).
  list(now = Date.now()) {
    this.#expire(now);
    const byId = new Map();
    const entry = modelId => {
      if (!byId.has(modelId)) byId.set(modelId, { claims: [], wanters: new Set(), asked_here: false, requests: 0, last_asked: 0 });
      return byId.get(modelId);
    };
    for (const [modelId, record] of this.#demand) {
      const wanted = entry(modelId);
      wanted.claims.push(record.model);
      for (const asker of record.askers.keys()) if (asker !== this.#selfId) wanted.wanters.add(asker);
      Object.assign(wanted, { asked_here: record.askers.has(this.#selfId), requests: record.requests, last_asked: record.last });
    }
    for (const [peerId, { at, models }] of this.#claims) {
      for (const model of models) {
        const wanted = entry(model.model_id);
        wanted.claims.push(model);
        wanted.wanters.add(peerId);
        wanted.last_asked = Math.max(wanted.last_asked, at);
      }
    }
    return [...byId].map(([model_id, { claims, wanters, ...counts }]) => ({
      model_id,
      ...Object.fromEntries(['name', 'fingerprint', 'ollama_tag'].map(field => [field, commonest(claims.map(claim => claim[field]))])),
      peers: wanters.size,
      ...counts,
    })).sort((a, b) => b.peers - a.peers || b.last_asked - a.last_asked);
  }

  connected(session) {
    this.#sessions.set(session, { shared: JSON.stringify([]), at: -Infinity, timer: null });
    this.#share(session);
  }

  disconnected(session) {
    clearTimeout(this.#sessions.get(session)?.timer);
    this.#sessions.delete(session);
  }

  close() {
    for (const session of [...this.#sessions.keys()]) this.disconnected(session);
  }

  #shareAll() {
    for (const session of this.#sessions.keys()) this.#share(session);
  }

  // Tells a peer the summary when it differs from what the peer last heard, no sooner than
  // `WANTED_SEND_GAP_MS` after that; a change meanwhile goes out when the gap is over.
  #share(session: PeerSession) {
    const sent = this.#sessions.get(session);
    if (!sent || sent.timer) return;
    const wait = sent.at + WANTED_SEND_GAP_MS - Date.now();
    if (wait > 0) {
      sent.timer = setTimeout(() => {
        sent.timer = null;
        this.#share(session);
      }, wait);
      return;
    }
    const models = this.summary(Date.now(), session.remotePeerId);
    const shared = JSON.stringify(models);
    if (shared === sent.shared) return;
    Object.assign(sent, { shared, at: Date.now() });
    session.send({ type: 'wanted', models });
  }

  #expire(now) {
    const cutoff = now - WANTED_TTL_MS;
    for (const [modelId, record] of this.#demand) if (record.last < cutoff) this.#demand.delete(modelId);
    for (const [peerId, claim] of this.#claims) if (claim.at < cutoff) this.#claims.delete(peerId);
  }
}
