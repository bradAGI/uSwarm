// Peers this node reached before, kept in `peers.json` so that it can dial them first on the
// next start.
import { readFile, rename, writeFile } from 'node:fs/promises';
import { log } from '../core/logger.ts';

// Enough to find a way back into a large network, and a bound on what strangers can make us keep.
export const MAX_REMEMBERED_PEERS = 256;
// A peer not met for this long has most likely moved or gone.
export const MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000;

// Where a peer was last reached: its iroh address and its peer id.
export interface PeerAddress {
  address: string;
  peer_id: string;
}

// As stored: when it was last met, in milliseconds since the epoch.
interface RememberedPeer extends PeerAddress {
  seen: number;
}

const isRememberedPeer = (peer: unknown, oldest: number): peer is RememberedPeer => {
  if (!peer || typeof peer !== 'object') return false;
  const p = peer as Partial<RememberedPeer>;
  return typeof p.address === 'string' && typeof p.peer_id === 'string'
    && typeof p.seen === 'number' && Number.isFinite(p.seen) && p.seen > oldest;
};

// Where the peers this node has connected to were last reached, persisted as JSON
// and kept from least to most recently met. With these a node finds its way back
// into the network when no discovery service answers.
export class RememberedPeers {
  #path: string;
  #peers: Map<string, RememberedPeer>; // endpoint id -> where and when
  #saving: Promise<void> = Promise.resolve();

  constructor(path: string, peers: Map<string, RememberedPeer>) {
    this.#path = path;
    this.#peers = peers;
  }

  static async open(path: string): Promise<RememberedPeers> {
    let stored: Record<string, unknown> = {};
    try {
      const parsed: unknown = JSON.parse(await readFile(path, 'utf8'));
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) stored = parsed as Record<string, unknown>;
      else log.warn(`[p2p] ignoring malformed remembered peers in ${path}`);
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code === 'ENOENT') stored = {};
      else if (e instanceof SyntaxError) log.warn(`[p2p] ignoring corrupt remembered peers in ${path}: ${e.message}`);
      else throw e;
    }
    const oldest = Date.now() - MAX_AGE_MS;
    const valid = Object.entries(stored)
      .filter((entry): entry is [string, RememberedPeer] => isRememberedPeer(entry[1], oldest));
    return new RememberedPeers(path, new Map(valid));
  }

  list(): PeerAddress[] {
    return [...this.#peers.values()].map(({ address, peer_id }) => ({ address, peer_id }));
  }

  // Call only for a peer that has authenticated on a connection to that endpoint.
  record(endpointId: string, { address, peer_id }: PeerAddress): Promise<void> {
    this.#peers.delete(endpointId);
    this.#peers.set(endpointId, { address, peer_id, seen: Date.now() });
    if (this.#peers.size > MAX_REMEMBERED_PEERS) {
      const oldestId = this.#peers.keys().next().value;
      if (oldestId !== undefined) this.#peers.delete(oldestId);
    }
    // Writes are chained and go through a rename so a crash never leaves half a file.
    this.#saving = this.#saving.catch(() => {}).then(async () => {
      const snapshot = JSON.stringify(Object.fromEntries(this.#peers), null, 2);
      await writeFile(`${this.#path}.tmp`, snapshot, { mode: 0o600, flush: true });
      await rename(`${this.#path}.tmp`, this.#path);
    });
    return this.#saving;
  }
}
