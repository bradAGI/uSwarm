// Seeding verified local models back to the BitTorrent swarm: zero-copy (the model is linked
// into `<dataDir>/pirateface-seeds/<infohash>/`), verify-only (no file is ever downloaded), at
// most MAX_AUTO_SEEDS at once, each started and stopped with the owner's per-model toggle.
import { mkdir, rm, stat, symlink } from 'node:fs/promises';
import { basename, join, resolve } from 'node:path';

import { normalizeInfohash } from './magnet-links.ts';

const MAX_AUTO_SEEDS = 8;

export class TorrentSeeds {
  #seedsRoot;
  #client;
  #throttles;
  #getEntry;
  #lookupRepo;
  #maySeed;
  #isModelUnseeded;
  #isClosed;
  #emitChanged;
  #seeds = new Map(); // infohash -> { infohash, repo, path, torrent, linkDir, upload_bps, peers }

  // `getEntry(repo)` and `lookupRepo(repo)` find a repository in the magnet index.
  constructor({ seedsRoot, client, throttles, getEntry, lookupRepo, maySeed, isModelUnseeded, isClosed, emitChanged }) {
    this.#seedsRoot = seedsRoot;
    this.#client = client;
    this.#throttles = throttles;
    this.#getEntry = getEntry;
    this.#lookupRepo = lookupRepo;
    this.#maySeed = maySeed;
    this.#isModelUnseeded = isModelUnseeded;
    this.#isClosed = isClosed;
    this.#emitChanged = emitChanged;
  }

  get size() {
    return this.#seeds.size;
  }

  // Upload speed and peers summed over every seed.
  totals() {
    let uploadBps = 0;
    let seedPeers = 0;
    for (const s of this.#seeds.values()) {
      uploadBps += s.upload_bps || 0;
      seedPeers += s.peers || 0;
    }
    return { uploadBps, seedPeers };
  }

  syncLimits() {
    for (const rec of this.#seeds.values()) {
      if (rec.torrent) this.#throttles.apply(rec.torrent, [rec.repo, rec.name, rec.infohash]);
    }
  }

  // Zero-copy BitTorrent seeding: links a verified local model folder/file into a seed directory
  // matching the PirateFace torrent layout and attaches it in verify-only mode (all pieces deselected
  // so it ONLY uploads verified pieces and never downloads extra data).
  async seedLocalModel({ repo, name = null, path: localPath, torrentSource = null }: { repo?: string; name?: string | null; path?: string; torrentSource?: any } = {}) {
    if (this.#isClosed() || !this.#maySeed() || !repo || !localPath) return false;
    if (this.#isModelUnseeded({ repo, name, path: localPath })) return false;
    if (this.#seeds.size >= MAX_AUTO_SEEDS) return false;
    const entry = this.#getEntry(repo);
    const info = entry ? { infohash: entry.infohash, magnet: entry.magnet, torrentUrl: null } : await this.#lookupRepo(repo);
    const infohash = normalizeInfohash(info?.infohash);
    if (!infohash || this.#seeds.has(infohash)) return false;

    let source = torrentSource || info?.magnet;
    if (!source) return false;

    let st;
    try {
      st = await stat(localPath);
    } catch {
      return false;
    }

    const linkDir = join(this.#seedsRoot, infohash);
    await mkdir(linkDir, { recursive: true });

    const client = await this.#client.ensure();
    const existing = await client.get(infohash);
    if (existing) return true;

    const seedRec = {
      infohash,
      repo,
      name,
      path: localPath,
      linkDir,
      torrent: null,
      upload_bps: 0,
      peers: 0,
    };
    this.#seeds.set(infohash, seedRec);

    try {
      const torrent = client.add(source, {
        path: linkDir,
        destroyStoreOnDestroy: false,
      });
      seedRec.torrent = torrent;
      await this.#throttles.attach(torrent, [repo, name, infohash]);

      torrent.on('metadata', async () => {
        if (!this.#seeds.has(infohash) || this.#isClosed() || !this.#maySeed()) {
          this.stop(infohash);
          return;
        }
        // Deselect every file immediately so auto-seeding NEVER downloads missing files.
        for (const f of torrent.files || []) f.deselect();
        try {
          if (st.isDirectory() && torrent.name) {
            const targetLink = join(linkDir, basename(torrent.name));
            await rm(targetLink, { recursive: true, force: true }).catch(() => {});
            await symlink(localPath, targetLink, 'dir');
          } else if (st.isFile() && torrent.files?.length === 1) {
            const targetLink = join(linkDir, basename(torrent.files[0].name));
            await rm(targetLink, { force: true }).catch(() => {});
            await symlink(localPath, targetLink, 'file');
          }
        } catch {
          // Non-fatal: e.g. symlink unsupported without Developer Mode on Windows.
        }
        this.#emitChanged();
      });

      let lastSeedEmit = 0;
      torrent.on('upload', () => {
        seedRec.upload_bps = Math.round(torrent.uploadSpeed || 0);
        seedRec.peers = torrent.numPeers || 0;
        const now = Date.now();
        if (now - lastSeedEmit >= 1000) {
          lastSeedEmit = now;
          this.#emitChanged();
        }
      });
      torrent.on('error', () => {
        this.stop(infohash);
      });
      this.#emitChanged();
      return true;
    } catch {
      this.stop(infohash);
      return false;
    }
  }

  stop(infohash) {
    const rec = this.#seeds.get(infohash);
    if (!rec) return;
    this.#seeds.delete(infohash);
    if (rec.torrent && this.#client.current) {
      this.#throttles.destroy(rec.torrent);
      try {
        this.#client.current.remove(rec.torrent, { destroyStore: false });
      } catch {}
    }
    rm(rec.linkDir, { recursive: true, force: true }).catch(() => {});
    this.#emitChanged();
  }

  stopAll() {
    for (const hash of [...this.#seeds.keys()]) this.stop(hash);
  }

  // Stops every seed of a model at or under `norm` (a resolved path).
  stopUnder(norm) {
    for (const [hash, rec] of [...this.#seeds.entries()]) {
      const seedPath = rec.path ? resolve(rec.path) : '';
      if (seedPath === norm || seedPath.startsWith(`${norm}/`) || seedPath.startsWith(`${norm}\\`)) {
        this.stop(hash);
      }
    }
  }

  statusFor(repo, localPath = null) {
    const repoLower = repo ? String(repo).toLowerCase() : '';
    const normPath = localPath ? resolve(localPath) : '';
    for (const rec of this.#seeds.values()) {
      const repoHit = repoLower && rec.repo && rec.repo.toLowerCase() === repoLower;
      const pathHit = normPath && rec.path && resolve(rec.path) === normPath;
      if (repoHit || pathHit) {
        return {
          active: true,
          infohash: rec.infohash,
          upload_bps: rec.upload_bps || 0,
          peers: rec.peers || 0,
        };
      }
    }
    return null;
  }

  // Reconciles active BitTorrent seeds with the local library models that may be seeded.
  sync(localModels = []) {
    const want = new Map();
    for (const m of localModels) {
      if (!m?.repo || !m?.path || m.shareable === false || m.unseeded === true) continue;
      if (this.#isModelUnseeded({ repo: m.repo, path: m.path, name: m.name })) continue;
      const entry = this.#getEntry(m.repo);
      if (!entry) continue;
      if (!want.has(entry.infohash) && want.size < MAX_AUTO_SEEDS) {
        want.set(entry.infohash, { repo: entry.repo, name: m.name || null, path: m.path });
      }
    }
    for (const hash of [...this.#seeds.keys()]) {
      if (!want.has(hash)) this.stop(hash);
    }
    for (const [hash, target] of want) {
      if (!this.#seeds.has(hash)) {
        this.seedLocalModel(target).catch(() => {});
      }
    }
  }
}
