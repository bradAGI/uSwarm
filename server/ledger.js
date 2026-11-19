import { readFile, rename, writeFile } from 'node:fs/promises';

// Credits exchanged with each peer, persisted as JSON: what we `served` them
// and what we `used` of theirs.
export class Ledger {
  #path;
  #accounts;
  #saving = Promise.resolve();
  // peer id -> credits held for requests in flight. A restart ends those requests, so this is never saved.
  #reserved = new Map();

  constructor(path, accounts) {
    this.#path = path;
    this.#accounts = accounts;
  }

  static async open(path) {
    try {
      return new Ledger(path, new Map(Object.entries(JSON.parse(await readFile(path, 'utf8')))));
    } catch (e) {
      if (e.code === 'ENOENT') return new Ledger(path, new Map());
      throw e;
    }
  }

  account(peerId) {
    return { served: 0, used: 0, ...this.#accounts.get(peerId) };
  }

  // A peer's standing with us: what it has given us minus what it has taken.
  balanceOf(peerId) {
    const { served, used } = this.account(peerId);
    return used - served;
  }

  // Holds `credits` against a peer's balance until the returned function is called. Returns
  // null when that, with everything already held for the peer, would take it below `limit`:
  // requests checked one by one against the balance alone could overshoot it together.
  reserve(peerId, credits, limit) {
    const held = this.#reserved.get(peerId) ?? 0;
    if (this.balanceOf(peerId) - held - credits < limit) return null;
    this.#reserved.set(peerId, held + credits);
    return () => {
      const left = this.#reserved.get(peerId) - credits;
      if (left) this.#reserved.set(peerId, left);
      else this.#reserved.delete(peerId);
    };
  }

  accounts() {
    return [...this.#accounts.keys()].map(peerId => ({ peer_id: peerId, ...this.account(peerId) }));
  }

  totals() {
    return this.accounts().reduce(
      (sum, { served, used }) => ({ served: sum.served + served, used: sum.used + used }), { served: 0, used: 0 });
  }

  // Adds to one side of a peer's account: record(peer, { served: n }) or record(peer, { used: n }).
  record(peerId, { served = 0, used = 0 }) {
    const account = this.account(peerId);
    this.#accounts.set(peerId, { served: account.served + served, used: account.used + used });
    // Writes are chained and go through a rename so a crash never leaves half a file.
    this.#saving = this.#saving.then(async () => {
      const snapshot = JSON.stringify(Object.fromEntries(this.#accounts), null, 2);
      await writeFile(`${this.#path}.tmp`, snapshot);
      await rename(`${this.#path}.tmp`, this.#path);
    });
    return this.#saving;
  }
}
