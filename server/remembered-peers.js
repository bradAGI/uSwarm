import { readFile, rename, writeFile } from 'node:fs/promises';

// Enough to find a way back into a large network, and a bound on what strangers can make us keep.
export const MAX_REMEMBERED_PEERS = 256;
// A peer not met for this long has most likely moved or gone.
export const MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000;

// Where the peers this node has connected to were last reached, persisted as JSON
// and kept from least to most recently met. With these a node finds its way back
// into the network when no discovery service answers.
export class RememberedPeers {
  #path;
  #peers; // endpoint id -> { address, peer_id, seen }
  #saving = Promise.resolve();

  constructor(path, peers) {
    this.#path = path;
    this.#peers = peers;
  }

  static async open(path) {
    let stored = {};
    try {
      const parsed = JSON.parse(await readFile(path, 'utf8'));
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) stored = parsed;
      else console.warn(`[p2p] ignoring malformed remembered peers in ${path}`);
    } catch (e) {
      if (e.code === 'ENOENT') stored = {};
      else if (e instanceof SyntaxError) console.warn(`[p2p] ignoring corrupt remembered peers in ${path}: ${e.message}`);
      else throw e;
    }
    const oldest = Date.now() - MAX_AGE_MS;
    const valid = Object.entries(stored).filter(([, peer]) =>
      peer && typeof peer === 'object' && typeof peer.address === 'string' && typeof peer.peer_id === 'string' && Number.isFinite(peer.seen) && peer.seen > oldest);
    return new RememberedPeers(path, new Map(valid));
  }

  list() {
    return [...this.#peers.values()].map(({ address, peer_id }) => ({ address, peer_id }));
  }

  // Call only for a peer that has authenticated on a connection to that endpoint.
  record(endpointId, { address, peer_id }) {
    this.#peers.delete(endpointId);
    this.#peers.set(endpointId, { address, peer_id, seen: Date.now() });
    if (this.#peers.size > MAX_REMEMBERED_PEERS) this.#peers.delete(this.#peers.keys().next().value);
    // Writes are chained and go through a rename so a crash never leaves half a file.
    this.#saving = this.#saving.catch(() => {}).then(async () => {
      const snapshot = JSON.stringify(Object.fromEntries(this.#peers), null, 2);
      await writeFile(`${this.#path}.tmp`, snapshot, { mode: 0o600, flush: true });
      await rename(`${this.#path}.tmp`, this.#path);
    });
    return this.#saving;
  }
}
