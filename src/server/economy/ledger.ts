// This node's own dealings with each peer, in base units of credit, kept in `ledger.json`: the
// truth for what it served and was served, from which standing is read.
import { readFile, rename, writeFile } from 'node:fs/promises';
import { log } from '../core/logger.ts';

// What the amounts in the file count: credits of the size they have now, a base unit of the
// payment token each, under the name that size was first stored with, so ledgers kept since
// are read as they are. A ledger from before has no unit and holds credits of another size,
// so it is dropped rather than misread.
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
  #saving = Promise.resolve();
  // peer id -> credits held for requests in flight. A restart ends those requests, so this is never saved.
  #reserved = new Map<string, number>();

  constructor(path: string, accounts: Map<string, StoredAccount>) {
    this.#path = path;
    this.#accounts = accounts;
  }

  static async open(path) {
    let stored;
    try {
      stored = JSON.parse(await readFile(path, 'utf8'));
    } catch (e) {
      if (e.code === 'ENOENT') return new Ledger(path, new Map());
      throw e;
    }
    if (stored.unit === LEDGER_UNIT) return new Ledger(path, new Map(Object.entries(stored.accounts as Record<string, StoredAccount>)));
    if (Object.hasOwn(stored, 'unit')) throw new Error(`${path} counts in ${stored.unit}, which this version does not know`);
    log.warn(`[ledger] dropped the dealings with ${Object.keys(stored).length} peers kept in ${path} in credits of an earlier size; the books start again`);
    const ledger = new Ledger(path, new Map());
    await ledger.#save();
    return ledger;
  }

  account(peerId: string): Omit<LedgerAccount, 'peer_id'> {
    return { served: 0, used: 0, payable: 0, ...this.#accounts.get(peerId) };
  }

  // Holds `credits` for a peer until the returned function is called. `line` is how many
  // credits the peer may still draw going by what is booked. Returns null when `credits`,
  // with everything already held for the peer, would go past it: requests checked one by
  // one against the booked figures alone could overshoot the line together.
  reserve(peerId, credits, line) {
    const held = this.#reserved.get(peerId) ?? 0;
    if (held + credits > line) return null;
    this.#reserved.set(peerId, held + credits);
    return () => {
      const left = this.#reserved.get(peerId) - credits;
      if (left) this.#reserved.set(peerId, left);
      else this.#reserved.delete(peerId);
    };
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
  // `payable` says how much of what was served is of a model that may be sold.
  record(peerId, { served = 0, used = 0, payable = 0 }) {
    const account = this.account(peerId);
    const sold = account.payable + payable;
    this.#accounts.set(peerId, { served: account.served + served, used: account.used + used, ...(sold && { payable: sold }) });
    return this.#save();
  }

  // Writes are chained and go through a rename so a crash never leaves half a file.
  #save() {
    this.#saving = this.#saving.catch(() => {}).then(async () => {
      const snapshot = JSON.stringify({ unit: LEDGER_UNIT, accounts: Object.fromEntries(this.#accounts) }, null, 2);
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
