// Peers this node reached before, kept in `peers.json` so that it can dial them first on the
// next start.
import { readFile, rename, writeFile } from 'node:fs/promises';
import { MAX_NICKNAME_LENGTH } from '../../shared/protocol/protocol.ts';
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

// As stored: when it was last met, in milliseconds since the epoch, and the nickname it last
// announced, when it announced one (files written before nicknames were kept have none).
interface RememberedPeer extends PeerAddress {
  seen: number;
  nickname?: string;
}

// A peer met before, as the page lists it: who, when it was last met, and what it called itself.
export interface SeenPeer {
  peer_id: string;
  seen: number;
  nickname: string;
}

const isRememberedPeer = (peer: unknown, oldest: number): peer is RememberedPeer => {
  if (!peer || typeof peer !== 'object') return false;
  const p = peer as Partial<RememberedPeer>;
  return typeof p.address === 'string' && typeof p.peer_id === 'string'
    && typeof p.seen === 'number' && Number.isFinite(p.seen) && p.seen > oldest
    && (p.nickname === undefined || (typeof p.nickname === 'string' && p.nickname.length <= MAX_NICKNAME_LENGTH));
};

// Where the peers this node has connected to were last reached, persisted as JSON
// and kept from least to most recently met. With these a node finds its way back
// into the network when no discovery service answers.
export class RememberedPeers {
  #path: string;
  #peers: Map<string, RememberedPeer>; // endpoint id -> where and when
  #saving: Promise<void> = Promise.resolve();
  #nicknameSaveTimer: ReturnType<typeof setTimeout> | null = null;
  #lastNicknameChange = new Map<string, number>();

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

  // Every peer remembered, most recently met first, one entry per peer id.
  seen(): SeenPeer[] {
    const byPeer = new Map<string, SeenPeer>();
    for (const { peer_id, seen, nickname = '' } of [...this.#peers.values()].reverse()) {
      if (!byPeer.has(peer_id)) byPeer.set(peer_id, { peer_id, seen, nickname });
    }
    return [...byPeer.values()];
  }

  // Call only for a peer that has authenticated on a connection to that endpoint.
  // When `protect` is provided, eviction prefers unprotected peers first so throwaway identities
  // cannot push out peers with standing or private group members.
  record(endpointId: string, { address, peer_id }: PeerAddress, { protect }: { protect?: (peerId: string) => boolean } = {}): Promise<void> {
    const nickname = this.#peers.get(endpointId)?.nickname;
    this.#peers.delete(endpointId);
    this.#peers.set(endpointId, { address, peer_id, seen: Date.now(), ...(nickname && { nickname }) });
    if (this.#peers.size > MAX_REMEMBERED_PEERS) {
      let evictId: string | undefined;
      if (protect) {
        for (const [id, entry] of this.#peers) {
          if (!protect(entry.peer_id)) {
            evictId = id;
            break;
          }
        }
      }
      if (evictId === undefined) evictId = this.#peers.keys().next().value;
      if (evictId !== undefined) this.#peers.delete(evictId);
    }
    return this.#save();
  }

  // Keeps the nickname a remembered peer announced, so that it is named while it is away.
  // Per-peer throttling prevents alternating nicknames from forcing repeated fsync writes.
  noteNickname(peerId: string, nickname: string): Promise<void> {
    const now = Date.now();
    const last = this.#lastNicknameChange.get(peerId) ?? 0;
    if (now - last < 5_000) return this.#saving;
    let changed = false;
    for (const peer of this.#peers.values()) {
      if (peer.peer_id !== peerId || (peer.nickname ?? '') === nickname) continue;
      if (nickname) peer.nickname = nickname.slice(0, MAX_NICKNAME_LENGTH);
      else delete peer.nickname;
      changed = true;
    }
    if (!changed) return this.#saving;
    this.#lastNicknameChange.set(peerId, now);
    if (this.#lastNicknameChange.size > 512) {
      const oldest = this.#lastNicknameChange.keys().next().value;
      if (oldest !== undefined) this.#lastNicknameChange.delete(oldest);
    }
    if (!this.#nicknameSaveTimer) {
      this.#nicknameSaveTimer = setTimeout(() => {
        this.#nicknameSaveTimer = null;
        this.#save().catch(() => {});
      }, 250);
      this.#nicknameSaveTimer.unref();
    }
    return this.#save();
  }

  #save(): Promise<void> {
    // Writes are chained and go through a rename so a crash never leaves half a file.
    this.#saving = this.#saving.catch(() => {}).then(async () => {
      const snapshot = JSON.stringify(Object.fromEntries(this.#peers), null, 2);
      await writeFile(`${this.#path}.tmp`, snapshot, { mode: 0o600, flush: true });
      await rename(`${this.#path}.tmp`, this.#path);
    });
    return this.#saving;
  }
}
