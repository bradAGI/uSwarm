import { readFile, rename, writeFile } from 'node:fs/promises';

// Credits this node has served to each peer, persisted as JSON. The node only
// ever provides, so a peer's balance is the negative of what it has been served.
export class Ledger {
  #path;
  #served;
  #saving = Promise.resolve();

  constructor(path, served) {
    this.#path = path;
    this.#served = served;
  }

  static async open(path) {
    try {
      return new Ledger(path, new Map(Object.entries(JSON.parse(await readFile(path, 'utf8')))));
    } catch (e) {
      if (e.code === 'ENOENT') return new Ledger(path, new Map());
      throw e;
    }
  }

  balanceOf(peerId) {
    return 0 - (this.#served.get(peerId) ?? 0);
  }

  totalServed() {
    return [...this.#served.values()].reduce((sum, credits) => sum + credits, 0);
  }

  recordServed(peerId, credits) {
    this.#served.set(peerId, (this.#served.get(peerId) ?? 0) + credits);
    // Writes are chained and go through a rename so a crash never leaves half a file.
    this.#saving = this.#saving.then(async () => {
      const snapshot = JSON.stringify(Object.fromEntries(this.#served), null, 2);
      await writeFile(`${this.#path}.tmp`, snapshot);
      await rename(`${this.#path}.tmp`, this.#path);
    });
    return this.#saving;
  }
}
