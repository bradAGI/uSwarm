// What this node learned about peers on the network (how each answered, model by model) and the
// demand multipliers of its prices, kept across restarts in `network-memory.json`.
import { readFile, rename, writeFile } from 'node:fs/promises';

import { NO_OBSERVATIONS, RECENT_REQUESTS } from '../../shared/economy/provider-score.ts';
import { log } from '../core/logger.ts';

// Enough for every model of every peer a node deals with in a large network, and a bound on what strangers can make it keep.
export const MAX_OBSERVED_OFFERS = 1024;
// Far more models than one node serves; ids left behind by models since removed or rehashed age out.
export const MAX_PRICED_MODELS = 256;
// A demand multiplier no request has moved for this long is forgotten when the node starts:
// whoever queued for the model then has long since been served elsewhere. It is forgotten only
// at the start, before any peer holds this node's catalog, because a price that changed on its
// own while peers held the old one would have their requests refused.
export const DEMAND_MEMORY_MS = 60 * 60 * 1000;
// Changes within this long of each other go to disk in one write, so a burst of requests is not a burst of writes.
const SAVE_DELAY_MS = 1_000;

const isCount = value => Number.isFinite(value) && value >= 0;
const isRequest = request => typeof request?.ok === 'boolean' && isCount(request.tokens) && isCount(request.ms) && (request.wait === null || isCount(request.wait));
const isObservations = seen =>
  Array.isArray(seen?.recent) && seen.recent.length <= RECENT_REQUESTS && seen.recent.every(isRequest) && Number.isInteger(seen.strikes) && seen.strikes >= 0;
const isDemand = (demand, now) =>
  Number.isFinite(demand?.multiplier) && demand.multiplier > 0 && Number.isFinite(demand.at) && demand.at <= now && now - demand.at <= DEMAND_MEMORY_MS;

// The entries of a stored list that are lists themselves and pass `valid`, in their order.
const validEntries = (entries, valid) => (Array.isArray(entries) ? entries.filter(entry => Array.isArray(entry) && valid(entry)) : []);

// One key per peer and model; JSON keeps any two different pairs apart, whatever their ids hold.
const offerKey = (peerId, modelId) => JSON.stringify([peerId, modelId]);

// Puts `key` last, as the most recently seen, and drops the least recently seen past `limit`.
function touch(map, key, value, limit) {
  map.delete(key);
  map.set(key, value);
  if (map.size > limit) map.delete(map.keys().next().value);
}

// What this node learned on the network that it would otherwise relearn after every restart,
// kept in `network-memory.json` in the data directory, each part ordered from least to most
// recently seen: how each peer answered this node's requests for each exact model
// (src/shared/economy/provider-score.ts), and how far demand moved the price of each of this node's models
// (src/shared/economy/pricing.ts). Answers are kept per model because one peer can serve a large model slowly
// and a small one fast, and an engine can fail for one model while the others answer. It holds
// figures only, never anything a request or a reply said.
export class NetworkMemory {
  #path;
  #observed; // offerKey -> { peerId, modelId, seen: { recent, strikes, cooldownUntil } }
  #demand; // model id -> { multiplier, at }
  #timer = null;
  #saving = Promise.resolve();

  constructor(path, observed, demand) {
    this.#path = path;
    this.#observed = observed;
    this.#demand = demand;
  }

  // A file that cannot be parsed, or entries in it that do not hold up, are what the node
  // would know after a first start anyway, so they are dropped with one line and never stop it.
  static async open(path) {
    let stored: any = {};
    try {
      stored = JSON.parse(await readFile(path, 'utf8'));
    } catch (e) {
      if (e instanceof SyntaxError) log.warn(`[network memory] ${path} could not be read, starting afresh: ${e.message}`);
      else if (e.code !== 'ENOENT') throw e;
    }
    const now = Date.now();
    const observed = validEntries(stored?.observed, ([peerId, modelId, seen]) => typeof peerId === 'string' && typeof modelId === 'string' && isObservations(seen))
      .slice(-MAX_OBSERVED_OFFERS)
      .map(([peerId, modelId, { recent, strikes }]): [string, any] => [offerKey(peerId, modelId), {
        peerId, modelId, seen: { recent: recent.map(({ ok, tokens, ms, wait }) => ({ ok, tokens, ms, wait })), strikes, cooldownUntil: 0 },
      }]);
    const demand = validEntries(stored?.demand, ([modelId, entry]) => typeof modelId === 'string' && isDemand(entry, now)).slice(-MAX_PRICED_MODELS)
      .map(([modelId, { multiplier, at }]): [string, { multiplier: number; at: number }] => [modelId, { multiplier, at }]);
    const dropped = ['observed', 'demand'].reduce((sum, part) => sum + (Array.isArray(stored?.[part]) ? stored[part].length : 0), 0) - observed.length - demand.length;
    if (dropped > 0) log.warn(`[network memory] dropped ${dropped} entries of ${path} that were invalid, stale or over the limit`);
    return new NetworkMemory(path, new Map(observed), new Map(demand));
  }

  // How a peer answered this node's requests for one exact model, or NO_OBSERVATIONS before its first.
  observations(peerId, modelId) {
    return this.#observed.get(offerKey(peerId, modelId))?.seen ?? NO_OBSERVATIONS;
  }

  // How a peer answered this node's requests, one record for each model it was asked for.
  answersOf(peerId) {
    return [...this.#observed.values()].filter(entry => entry.peerId === peerId).map(entry => entry.seen);
  }

  observe(peerId, modelId, observations) {
    touch(this.#observed, offerKey(peerId, modelId), { peerId, modelId, seen: observations }, MAX_OBSERVED_OFFERS);
    this.#changed();
  }

  // The demand multiplier of one of this node's models, or null when demand never moved it.
  multiplier(modelId) {
    return this.#demand.get(modelId)?.multiplier ?? null;
  }

  priced(modelId, multiplier) {
    touch(this.#demand, modelId, { multiplier, at: Date.now() }, MAX_PRICED_MODELS);
    this.#changed();
  }

  // Resolves once everything learned so far is on disk.
  close() {
    if (this.#timer) this.#write();
    return this.#saving.catch(() => {});
  }

  #changed() {
    this.#timer ??= setTimeout(() => this.#write().catch(e => log.error(`[network memory] could not save ${this.#path}:`, e.message)), SAVE_DELAY_MS).unref();
  }

  // Chained so writes land in order, whether the one before succeeded or not, and through a
  // rename so a crash never leaves half a file. A cooldown is counted on this run's clock, so it is not kept.
  #write() {
    clearTimeout(this.#timer);
    this.#timer = null;
    const write = async () => {
      const snapshot = {
        observed: [...this.#observed.values()].map(({ peerId, modelId, seen: { recent, strikes } }) => [peerId, modelId, { recent, strikes }]),
        demand: [...this.#demand],
      };
      await writeFile(`${this.#path}.tmp`, JSON.stringify(snapshot), { flush: true, mode: 0o600 });
      await rename(`${this.#path}.tmp`, this.#path);
    };
    this.#saving = this.#saving.then(write, write);
    return this.#saving;
  }
}
