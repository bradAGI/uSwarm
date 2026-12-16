// The receipts this node holds, its own and others', kept in `receipts.jsonl` within bounds a
// stranger cannot push its own receipts out of.
import { EventEmitter } from 'node:events';
import { appendFile, readFile, rename, writeFile } from 'node:fs/promises';

import { MAX_RECEIPT_IDS, MAX_RECEIPTS_PER_MESSAGE, isOutdatedReceipt, normalizeReceipt, receiptId, verifyReceipt } from '../../shared/economy/receipts.ts';
import { ServedGraph } from '../../shared/economy/standing.ts';
import { log } from '../core/logger.ts';

// How many receipts are kept. Anyone can mint valid receipts between identities of
// their own, so what is kept is decided by how a receipt relates to this node:
//  - Own receipts (this node is a party) are kept per counterparty, the newest
//    `ownPerCounterparty` each. Each one needed this node's signature, and no
//    other receipt can push one out.
//  - Foreign receipts are held to `foreign` in total. One that names a peer this
//    node already holds an own receipt with is "near", filed under that peer;
//    the rest are "far". When there are too many, the oldest far receipt goes
//    first. With none left, the oldest receipt of the fullest near file goes. So
//    whatever is flooded in, the receipts about a peer this node deals with are
//    never cut below an equal share: `foreign` divided by the number of such peers.
// A receipt is filed once, when it arrives.
const DEFAULT_LIMITS = { ownPerCounterparty: 1024, ownTotal: 50_000, foreign: 50_000 };
const OWNER_ONLY = 0o600;

// The file is rewritten once it has grown to twice the receipts held, and never for a small one.
const MIN_LINES_BEFORE_COMPACTION = 1024;
// Half of a summary is kept for receipts this node earned, so relayed ones cannot crowd them out.
const SUMMARY_OWN_IDS = MAX_RECEIPT_IDS / 2;

const older = (a, b) => a.timestamp - b.timestamp || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

// The position of `entry` in a list kept oldest first, or where it belongs.
function positionOf(list, entry) {
  let low = 0;
  let high = list.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if (older(list[middle], entry) < 0) low = middle + 1;
    else high = middle;
  }
  return low;
}

const insert = (list, entry) => list.splice(positionOf(list, entry), 0, entry);
const remove = (list, entry) => list.splice(positionOf(list, entry), 1);
const newestIds = (list, count) => list.slice(-count).reverse().map(entry => entry.id);

// Verified receipts on disk, one JSON line each, and the served graph they add up to.
// The graph always equals the sum of the receipts held: a receipt offered twice is
// counted once, and one that is dropped is taken back out. Emits `changed` the moment
// the receipts held change, before the change is on disk.
export class ReceiptStore extends EventEmitter {
  #path;
  #selfId;
  #limits;
  #receipts = new Map(); // receipt id -> receipt, in order of arrival
  #graph = new ServedGraph();
  #answered = new Map(); // model id -> receipts held for it
  // Each list holds `{ id, timestamp }`, oldest first.
  #own = new Map(); // counterparty -> own receipts with it
  #near = new Map(); // counterparty -> foreign receipts naming it
  #far = [];
  #provided = []; // receipts this node earned
  #relayed = []; // every other receipt
  #ownTotal = 0;
  #foreign = 0;
  #lines = 0;
  #writing = Promise.resolve();
  #arriving = new Set(); // what `add` has yet to resolve

  constructor(path, selfId, limits) {
    super();
    this.#path = path;
    this.#selfId = selfId;
    this.#limits = limits;
  }

  // Signatures were checked before a receipt was written, and the file is as much
  // this node's own as the ledger beside it, so they are not checked again here.
  static async open(path, selfId, limits = DEFAULT_LIMITS) {
    const store = new ReceiptStore(path, selfId, limits);
    let text;
    try {
      text = await readFile(path, 'utf8');
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
      return store;
    }
    const lines = text.split('\n');
    // A crash in the middle of an append leaves a last line without its line feed.
    const torn = lines.pop() !== '';
    // Receipts in an earlier version's format cannot be checked or shown to anyone by this one.
    let outdated = 0;
    for (const line of lines) {
      const raw = JSON.parse(line);
      if (isOutdatedReceipt(raw)) {
        outdated++;
        continue;
      }
      const receipt = normalizeReceipt(raw);
      if (!receipt) throw new Error(`${path} holds a line that is not a receipt`);
      const id = await receiptId(receipt);
      if (!store.#receipts.has(id)) store.#keep(id, receipt);
    }
    store.#lines = lines.length;
    if (outdated) {
      // Preserve a backup copy of the pre-migration file before compacting outdated receipts away.
      let backupPath = `${path}.v3-backup`;
      try {
        await writeFile(backupPath, text, { flag: 'wx', mode: OWNER_ONLY });
      } catch (e) {
        if (e.code === 'EEXIST') {
          backupPath = `${path}.v3-backup-${Date.now()}`;
          await writeFile(backupPath, text, { mode: OWNER_ONLY });
        } else {
          throw e;
        }
      }
      log.warn(`[receipts] backed up pre-migration receipts to ${backupPath} and dropped ${outdated} receipts in an earlier version's format from ${path}`);
    }
    // The fragment has to go, or the next append would be joined to it.
    if (torn || outdated) await store.#compact();
    return store;
  }

  get size() {
    return this.#receipts.size;
  }

  // Who has served whom, summed over the receipts held. Kept current as receipts come and go; not to be modified.
  get graph() {
    return this.#graph;
  }

  has(id) {
    return this.#receipts.has(id);
  }

  // How many receipts held here are for `modelId`: the answers to requests for it that this
  // node knows of, its own and those it learned from peers.
  answered(modelId) {
    return this.#answered.get(modelId) ?? 0;
  }

  get(id) {
    return this.#receipts.get(id);
  }

  // Stores a receipt from anywhere if it verifies at time `now` (milliseconds) and is
  // not already held. Resolves, once it is on disk, to whether it was added.
  async add(raw, now) {
    const adding = this.#add(raw, now);
    this.#arriving.add(adding);
    try {
      return await adding;
    } finally {
      this.#arriving.delete(adding);
    }
  }

  async #add(raw, now) {
    const receipt = normalizeReceipt(raw);
    // A copy of a held receipt is the commonest thing to arrive, so it is turned away before any signature is checked.
    if (!receipt || this.#receipts.has(await receiptId(receipt))) return false;
    const verified = await verifyReceipt(receipt, now);
    if (!verified || this.#receipts.has(verified.id) || !this.#keep(verified.id, verified.receipt)) return false;
    await this.#write(verified.receipt);
    return true;
  }

  // Every receipt this node is a party to, as provider or consumer.
  own() {
    return [...this.#own.values()].flatMap(file => file.map(entry => this.#receipts.get(entry.id)));
  }

  // Receipts this node earned as provider, newest first: what it most wants others to hold.
  offered(limit = MAX_RECEIPTS_PER_MESSAGE) {
    return newestIds(this.#provided, limit).map(id => this.#receipts.get(id));
  }

  // What a node tells a peer it holds: at most `MAX_RECEIPT_IDS` ids, the newest it
  // earned first and then the newest of all others, which is how receipts travel
  // beyond the peers of their provider.
  summary() {
    const own = newestIds(this.#provided, SUMMARY_OWN_IDS);
    return [...own, ...newestIds(this.#relayed, MAX_RECEIPT_IDS - own.length)];
  }

  // The ids from a peer's summary that this node lacks: what to ask that peer for.
  missing(ids) {
    return ids.filter(id => !this.#receipts.has(id));
  }

  // The receipts a peer asked for by id, as many as one message carries. The peer asks again for the rest.
  select(ids) {
    return ids.filter(id => this.#receipts.has(id)).slice(0, MAX_RECEIPTS_PER_MESSAGE).map(id => this.#receipts.get(id));
  }

  #isOwn({ provider, consumer }) {
    return provider === this.#selfId || consumer === this.#selfId;
  }

  // The list a receipt is filed in. For an own receipt it is created when missing; a near
  // list exists only for a counterparty, so a foreign receipt naming none falls through to far.
  #fileOf(receipt) {
    const { provider, consumer } = receipt;
    if (this.#isOwn(receipt)) {
      const counterparty = provider === this.#selfId ? consumer : provider;
      if (!this.#own.has(counterparty)) this.#own.set(counterparty, []);
      return this.#own.get(counterparty);
    }
    const counterparty = [provider, consumer].find(peer => this.#own.has(peer));
    if (counterparty === undefined) return this.#far;
    if (!this.#near.has(counterparty)) this.#near.set(counterparty, []);
    return this.#near.get(counterparty);
  }

  // Files a receipt, then drops whatever the limits no longer allow. Returns whether the receipt itself stayed.
  #keep(id, receipt) {
    const entry = { id, timestamp: receipt.timestamp };
    const own = this.#isOwn(receipt);
    // Reject a far receipt older than the current eviction frontier before mutating state or emitting.
    if (!own && this.#foreign >= this.#limits.foreign && this.#far.length > 0 && ![receipt.provider, receipt.consumer].some(peer => this.#own.has(peer))) {
      if (older(entry, this.#far[0]) < 0) return false;
    }
    const file = this.#fileOf(receipt);
    this.#receipts.set(id, receipt);
    this.#graph.add(receipt.provider, receipt.consumer, receipt.credits);
    this.#count(receipt.model_id, 1);
    insert(file, entry);
    insert(receipt.provider === this.#selfId ? this.#provided : this.#relayed, entry);
    if (own) {
      this.#ownTotal++;
      if (file.length > this.#limits.ownPerCounterparty) this.#dropOldest(file);
      const maxOwn = this.#limits.ownTotal ?? DEFAULT_LIMITS.ownTotal;
      while (this.#ownTotal > maxOwn) this.#dropOldest(this.#fullestOf(this.#own));
    } else {
      this.#foreign++;
      while (this.#foreign > this.#limits.foreign) this.#dropOldest(this.#far.length > 0 ? this.#far : this.#fullestOf(this.#near));
    }
    const stayed = this.#receipts.has(id);
    if (stayed) this.emit('changed');
    return stayed;
  }

  #count(modelId, change) {
    const count = this.answered(modelId) + change;
    if (count) this.#answered.set(modelId, count);
    else this.#answered.delete(modelId);
  }

  #fullestOf(buckets) {
    return [...buckets.values()].reduce((fullest, file) => (file.length > fullest.length ? file : fullest));
  }

  #dropOldest(file) {
    const entry = file.shift();
    const receipt = this.#receipts.get(entry.id);
    this.#receipts.delete(entry.id);
    this.#graph.add(receipt.provider, receipt.consumer, -receipt.credits);
    this.#count(receipt.model_id, -1);
    remove(receipt.provider === this.#selfId ? this.#provided : this.#relayed, entry);
    if (this.#isOwn(receipt)) {
      this.#ownTotal--;
      if (file.length === 0) {
        const counterparty = receipt.provider === this.#selfId ? receipt.consumer : receipt.provider;
        if (this.#own.get(counterparty) === file) this.#own.delete(counterparty);
      }
    } else {
      this.#foreign--;
      if (file.length === 0 && file !== this.#far) {
        for (const [peer, list] of this.#near) {
          if (list === file) {
            this.#near.delete(peer);
            break;
          }
        }
      }
    }
  }

  // Resolves once every receipt that was arriving is on disk or turned away. A receipt is
  // verified before its line is queued, so waiting on the queue alone would miss those still
  // being verified, and a node that exits after closing would lose a receipt its peer holds.
  async close() {
    await Promise.allSettled(this.#arriving);
    await this.#writing.catch(() => {});
  }

  // Appends are chained so lines never interleave, and flushed so a receipt reported as added survives a crash.
  #write(receipt) {
    this.#writing = this.#writing.catch(() => {}).then(async () => {
      await appendFile(this.#path, `${JSON.stringify(receipt)}\n`, { flush: true, mode: OWNER_ONLY });
      this.#lines++;
      if (this.#lines > 2 * Math.max(this.#receipts.size, MIN_LINES_BEFORE_COMPACTION)) await this.#compact();
    });
    return this.#writing;
  }

  // Rewrites the file as the receipts now held, through a rename so a crash never leaves half a file.
  async #compact() {
    const lines = [...this.#receipts.values()].map(receipt => `${JSON.stringify(receipt)}\n`);
    await writeFile(`${this.#path}.tmp`, lines.join(''), { flush: true, mode: OWNER_ONLY });
    await rename(`${this.#path}.tmp`, this.#path);
    this.#lines = lines.length;
  }
}
