// Per-model BitTorrent speed caps: `torrent_limits` (upload and download bytes per second, by
// repository, name or infohash) applied to each torrent through speed-limiter ThrottleGroups,
// changed live when the settings change.
// One entry of `torrent_limits`: bytes per second each way.
export interface TorrentLimit {
  upload_bps?: number;
  download_bps?: number;
}

export class TorrentThrottles {
  #getLimits;
  #ThrottleGroupCtor = null;
  #throttles = new Map(); // torrent -> { down, up, keys }

  constructor({ getTorrentLimits }) {
    this.#getLimits = getTorrentLimits;
  }

  limitFor(keys = []) {
    const map: Record<string, TorrentLimit> = this.#getLimits?.() || {};
    const entries = Object.entries(map);
    if (!entries.length) return { upload_bps: null, download_bps: null };
    const cleanKeys = keys.filter(Boolean).map(k => String(k).toLowerCase());
    if (!cleanKeys.length) return { upload_bps: null, download_bps: null };
    for (const [k, v] of entries) {
      if (cleanKeys.includes(String(k).toLowerCase()) && v && typeof v === 'object') {
        return {
          upload_bps: Number.isSafeInteger(v.upload_bps) && v.upload_bps > 0 ? v.upload_bps : null,
          download_bps: Number.isSafeInteger(v.download_bps) && v.download_bps > 0 ? v.download_bps : null,
        };
      }
    }
    return { upload_bps: null, download_bps: null };
  }

  async #loadThrottleGroupCtor() {
    if (this.#ThrottleGroupCtor !== null) return this.#ThrottleGroupCtor;
    try {
      const mod = await import('speed-limiter');
      this.#ThrottleGroupCtor = mod.ThrottleGroup || false;
    } catch {
      this.#ThrottleGroupCtor = false;
    }
    return this.#ThrottleGroupCtor;
  }

  async attach(torrent, keys = []) {
    if (!torrent || this.#throttles.has(torrent)) return;
    const ThrottleGroup = await this.#loadThrottleGroupCtor();
    if (!ThrottleGroup) return;
    const limit = this.limitFor(keys);
    const down = new ThrottleGroup({ rate: limit.download_bps || 0, enabled: Boolean(limit.download_bps) });
    const up = new ThrottleGroup({ rate: limit.upload_bps || 0, enabled: Boolean(limit.upload_bps) });
    const groups = { down, up, keys: [...keys.filter(Boolean)] };
    this.#throttles.set(torrent, groups);

    const bindPeer = peer => {
      if (!peer || peer.destroyed || peer.throttleGroups === groups) return;
      peer.throttleGroups = groups;
      if (peer.connected && peer.wire && peer.conn && typeof peer.clearPipes === 'function' && typeof peer.setThrottlePipes === 'function') {
        try {
          peer.clearPipes();
          peer.setThrottlePipes();
        } catch {}
      }
    };
    if (typeof torrent._registerPeer === 'function' && !torrent._uswarmThrottleWrapped) {
      const origRegister = torrent._registerPeer.bind(torrent);
      torrent._registerPeer = newPeer => {
        bindPeer(newPeer);
        return origRegister(newPeer);
      };
      torrent._uswarmThrottleWrapped = true;
    }
    if (torrent._peers && typeof torrent._peers.values === 'function') {
      for (const peer of torrent._peers.values()) bindPeer(peer);
    }
  }

  apply(torrent, keys = null) {
    const groups = torrent ? this.#throttles.get(torrent) : null;
    if (!groups) return;
    if (keys) groups.keys = [...new Set([...groups.keys, ...keys.filter(Boolean)])];
    const limit = this.limitFor(groups.keys);
    if (limit.download_bps) {
      groups.down.setRate(limit.download_bps);
      groups.down.setEnabled(true);
    } else {
      groups.down.setEnabled(false);
    }
    if (limit.upload_bps) {
      groups.up.setRate(limit.upload_bps);
      groups.up.setEnabled(true);
    } else {
      groups.up.setEnabled(false);
    }
  }

  destroy(torrent) {
    const groups = torrent ? this.#throttles.get(torrent) : null;
    if (!groups) return;
    this.#throttles.delete(torrent);
    try { groups.down.destroy(); } catch {}
    try { groups.up.destroy(); } catch {}
  }

  destroyAll() {
    for (const torrent of [...this.#throttles.keys()]) {
      this.destroy(torrent);
    }
  }
}
