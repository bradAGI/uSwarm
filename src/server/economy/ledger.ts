// This node's own dealings with each peer, in base units of credit, kept in `ledger.json`: the
// truth for what it served and was served, from which standing is read.
import { readFile, rename, writeFile } from 'node:fs/promises';
import { log } from '../core/logger.ts';

// What the amounts in the file count: credits in base units (10,000 per credit), under the
// legacy format tag the file was first stored with so existing ledgers are read as they are.
// A ledger from before has no unit and holds credits of another size, so it is dropped rather
// than misread.
export const LEDGER_UNIT = 'microdollar';

// One peer's account as stored, in base units of credit.
export interface StoredAccount {
  served: number;
  used: number;
  payable?: number;
}
// One peer's account as `accounts()` lists it.
export interface LedgerAccount {
  peer_id: string;
  served: number;
  used: number;
  payable: number;
}

// Credits exchanged with each peer, persisted as JSON: what we `served` them
// and what we `used` of theirs. `payable` is the part of `served` that was of models
// their owner may sell, which is all that credit bought with money can pay for; it
// is written only once there is some.
export class Ledger {
  #path: string;
  #accounts: Map<string, StoredAccount>;
  #unchoked: Map<string, number>;
  #trustServedAt: Map<string, number>;
  #saving = Promise.resolve();
  // peer id -> credits held for requests in flight. A restart ends those requests, so this is never saved.
  #reserved = new Map<string, number>();
  #reservationVersion = 0;

  constructor(
    path: string,
    accounts: Map<string, StoredAccount>,
    unchoked: Map<string, number> = new Map(),
    trustServedAt: Map<string, number> = new Map(),
  ) {
    this.#path = path;
    this.#accounts = accounts;
    this.#unchoked = unchoked;
    this.#trustServedAt = trustServedAt;
  }

  static async open(path) {
    let stored;
    try {
      stored = JSON.parse(await readFile(path, 'utf8'));
    } catch (e) {
      if (e.code === 'ENOENT') return new Ledger(path, new Map());
      throw e;
    }
    if (stored.unit === LEDGER_UNIT) {
      const unchoked = new Map<string, number>(
        Object.entries((stored.unchoked ?? {}) as Record<string, number>).filter(([, v]) => typeof v === 'number' && v > 0),
      );
      const trustServedAt = new Map<string, number>(
        Object.entries((stored.trust_served_at ?? {}) as Record<string, number>).filter(([, v]) => typeof v === 'number' && v > 0),
      );
      return new Ledger(path, new Map(Object.entries(stored.accounts as Record<string, StoredAccount>)), unchoked, trustServedAt);
    }
    if (Object.hasOwn(stored, 'unit')) throw new Error(`${path} counts in ${stored.unit}, which this version does not know`);
    log.warn(`[ledger] dropped the dealings with ${Object.keys(stored).length} peers kept in ${path} in credits of an earlier size; the books start again`);
    const ledger = new Ledger(path, new Map());
    await ledger.#save();
    return ledger;
  }

  account(peerId: string): Omit<LedgerAccount, 'peer_id'> {
    const stored = this.#accounts.get(peerId);
    return { served: stored?.served ?? 0, used: stored?.used ?? 0, payable: stored?.payable ?? 0 };
  }

  unchoked(peerId: string): number {
    return this.#unchoked.get(peerId) ?? 0;
  }

  trustServedAt(peerId: string): number {
    return this.#trustServedAt.get(peerId) ?? 0;
  }

  // Holds `credits` for a peer until the returned function is called. `line` is how many
  // credits the peer may still draw going by what is booked. Returns null when `credits`,
  // with everything already held for the peer, would go past it: requests checked one by
  // one against the booked figures alone could overshoot the line together.
  reserve(peerId, credits, line) {
    const held = this.#reserved.get(peerId) ?? 0;
    if (held + credits > line) return null;
    this.#reserved.set(peerId, held + credits);
    this.#reservationVersion++;
    let released = false;
    return () => {
      if (released) return;
      released = true;
      const left = (this.#reserved.get(peerId) ?? 0) - credits;
      if (left > 0) this.#reserved.set(peerId, left);
      else this.#reserved.delete(peerId);
      this.#reservationVersion++;
    };
  }

  // Monotonic counter bumped whenever any reservation is added or released, for caching.
  get reservationVersion() {
    return this.#reservationVersion;
  }

  // Credits held now for a peer's requests in flight.
  held(peerId) {
    return this.#reserved.get(peerId) ?? 0;
  }

  // Every peer with credits currently reserved in flight, as [peerId, held] entries.
  reservedEntries() {
    return [...this.#reserved.entries()];
  }

  get hasReservations() {
    return this.#reserved.size > 0;
  }

  hasOtherReservations(peerId) {
    return this.#reserved.size > (this.#reserved.has(peerId) ? 1 : 0);
  }

  accounts(): LedgerAccount[] {
    return [...this.#accounts.keys()].map(peerId => ({ peer_id: peerId, ...this.account(peerId) }));
  }

  totals() {
    return this.accounts().reduce(
      (sum, { served, used }) => ({ served: sum.served + served, used: sum.used + used }), { served: 0, used: 0 });
  }

  // Adds to one side of a peer's account: record(peer, { served: n }) or record(peer, { used: n }).
  // `payable` says how much of what was served is of a model that may be sold;
  // `unchoked` says how much of what was served was granted under idle seeding (excluded from newcomer trust budget).
  record(peerId, { served = 0, used = 0, payable = 0, unchoked = 0, now = Date.now() }) {
    const stored = this.#accounts.get(peerId);
    const totalServed = (stored?.served ?? 0) + served;
    const totalUsed = (stored?.used ?? 0) + used;
    const sold = (stored?.payable ?? 0) + payable;
    this.#accounts.set(peerId, {
      served: totalServed,
      used: totalUsed,
      ...(sold && { payable: sold }),
    });
    const totalUnchoked = Math.min(totalServed, (this.#unchoked.get(peerId) ?? 0) + unchoked);
    if (totalUnchoked > 0) this.#unchoked.set(peerId, totalUnchoked);
    if (served > unchoked) this.#trustServedAt.set(peerId, now);
    return this.#save();
  }

  // Writes are chained and go through a rename so a crash never leaves half a file.
  #save() {
    this.#saving = this.#saving.catch(() => {}).then(async () => {
      const snapshot = JSON.stringify({
        unit: LEDGER_UNIT,
        accounts: Object.fromEntries(this.#accounts),
        ...(this.#unchoked.size && { unchoked: Object.fromEntries(this.#unchoked) }),
        ...(this.#trustServedAt.size && { trust_served_at: Object.fromEntries(this.#trustServedAt) }),
      }, null, 2);
      await writeFile(`${this.#path}.tmp`, snapshot, { flush: true, mode: 0o600 });
      await rename(`${this.#path}.tmp`, this.#path);
    });
    return this.#saving;
  }

  // Resolves once every booking made so far is on disk, so a node that exits next loses none.
  close() {
    return this.#saving.catch(() => {});
  }
}
