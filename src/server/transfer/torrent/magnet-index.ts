// The PirateFace weekly magnet index: shard files synced over BitTorrent into
// `<dataDir>/pirateface-index/shards/`, loaded into memory, searched, and looked up.
import { mkdir, readdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { basename, join } from 'node:path';

import { isRepoId } from '../../models/hf-snapshot.ts';
import { BOOTSTRAP_INDEX_MAGNET, inferFormatFromRepo, normalizeInfohash, parseMagnetLine, parseRawMagnet } from './magnet-links.ts';

const SHARD_FILE = /^(\d{4}-\d{2}-\d{2})\.txt$/;
const REMOVED_FILE = /^removed-(\d{4}-\d{2}-\d{2})\.txt$/;
const INDEX_SYNC_INTERVAL_MS = 6 * 60 * 60 * 1000;
const INDEX_SYNC_TIMEOUT_MS = 45_000;

// Pure loader: reads all weekly shard files in chronological order and applies `removed-YYYY-MM-DD.txt`.
export async function loadIndexFromDir(shardsDir) {
  let names;
  try {
    names = await readdir(shardsDir);
  } catch {
    return { entries: new Map(), build: null, shardCount: 0 };
  }
  const shardDates = [];
  const removedDates = new Map();
  for (const name of names) {
    const sm = SHARD_FILE.exec(name);
    if (sm) shardDates.push({ date: sm[1], file: name });
    const rmMatch = REMOVED_FILE.exec(name);
    if (rmMatch) removedDates.set(rmMatch[1], name);
  }
  shardDates.sort((a, b) => a.date.localeCompare(b.date));

  const byRepo = new Map();
  const byHash = new Map();
  let latestBuild = null;

  for (const { date, file } of shardDates) {
    latestBuild = date;
    const text = await readFile(join(shardsDir, file), 'utf8').catch(() => '');
    for (const line of text.split(/\r?\n/)) {
      const entry = parseMagnetLine(line, date);
      if (!entry) continue;
      const key = entry.repo.toLowerCase();
      byRepo.set(key, entry);
      byHash.set(entry.infohash, key);
    }
    const remName = removedDates.get(date);
    if (remName) {
      const remText = await readFile(join(shardsDir, remName), 'utf8').catch(() => '');
      for (const line of remText.split(/\r?\n/)) {
        const hash = normalizeInfohash(line);
        if (!hash) continue;
        const repoKey = byHash.get(hash);
        if (repoKey && byRepo.get(repoKey)?.infohash === hash) {
          byRepo.delete(repoKey);
        }
        byHash.delete(hash);
      }
    }
  }
  // Apply any removed-YYYY-MM-DD.txt newer than the last shard file.
  const remainingRemoved = [...removedDates.entries()]
    .filter(([date]) => !latestBuild || date > latestBuild)
    .sort((a, b) => a[0].localeCompare(b[0]));
  for (const [, remName] of remainingRemoved) {
    const remText = await readFile(join(shardsDir, remName), 'utf8').catch(() => '');
    for (const line of remText.split(/\r?\n/)) {
      const hash = normalizeInfohash(line);
      if (!hash) continue;
      const repoKey = byHash.get(hash);
      if (repoKey && byRepo.get(repoKey)?.infohash === hash) {
        byRepo.delete(repoKey);
      }
      byHash.delete(hash);
    }
  }

  return { entries: byRepo, build: latestBuild, shardCount: shardDates.length };
}

export class MagnetIndex {
  #indexDir;
  #client;
  #storedCount;
  #onLoaded;
  #status;
  #isClosed;
  #emitChanged;
  #index = new Map(); // lower(repo) -> Entry
  #indexMeta = {
    status: 'idle', // idle | syncing | ready | error
    count: 0,
    build: null,
    infohash: null,
    synced_at: null,
    error: null,
  };
  #syncingPromise = null;

  // `client` is the shared TorrentClient; `storedCount(infohash)` the swarm's last known count;
  // `onLoaded()` is called whenever a sync replaced the entries; `status()` is the whole
  // TorrentIndex status that a sync answers with.
  constructor({ indexDir, client, storedCount, onLoaded, status, isClosed, emitChanged }) {
    this.#indexDir = indexDir;
    this.#client = client;
    this.#storedCount = storedCount;
    this.#onLoaded = onLoaded;
    this.#status = status;
    this.#isClosed = isClosed;
    this.#emitChanged = emitChanged;
  }

  get meta() {
    return this.#indexMeta;
  }

  entries() {
    return this.#index.values();
  }

  #shardsDir() {
    return join(this.#indexDir, 'shards');
  }

  #stateFile() {
    return join(this.#indexDir, 'state.json');
  }

  // Loads the shards on disk and reads what the last sync saved; `applyRestored` then takes it.
  async restore() {
    const loaded = await loadIndexFromDir(this.#shardsDir());
    this.#index = loaded.entries;
    let saved = {};
    try {
      saved = JSON.parse(await readFile(this.#stateFile(), 'utf8'));
    } catch {}
    return { loaded, saved };
  }

  applyRestored({ loaded, saved }) {
    this.#indexMeta = {
      status: this.#index.size > 0 ? 'ready' : 'idle',
      count: this.#index.size,
      build: loaded.build || saved.build || null,
      infohash: saved.infohash || null,
      synced_at: saved.synced_at || null,
      error: null,
    };
  }

  getEntry(repo) {
    if (!repo) return null;
    return this.#index.get(String(repo).trim().toLowerCase()) ?? null;
  }

  searchPage({ query = '', format = 'all', sort = null, direction = 'desc', limit = 100, offset = 0 } = {}) {
    const q = String(query || '').trim().toLowerCase();
    const fmt = String(format || 'all').toLowerCase();
    const start = Math.max(0, Number(offset) || 0);
    const maxItems = Math.max(1, Number(limit) || 100);
    const globalSort = sort === 'seeders' || sort === 'leechers';

    const toItem = (entry, dht) => ({
      repo: entry.repo,
      name: entry.repo,
      format: inferFormatFromRepo(entry.repo),
      downloads: null,
      likes: null,
      gated: false,
      license: null,
      file_bytes: null,
      last_modified: entry.build || null,
      swarm_peers: 0,
      swarm_downloadable: false,
      swarm_model_id: null,
      pirateface: {
        infohash: entry.infohash,
        magnet: entry.magnet,
        commit: entry.commit,
        build: entry.build,
        seeders: dht?.seeders ?? null,
        leechers: dht?.leechers ?? null,
      },
    });

    if (globalSort) {
      const known = [];
      const unknown = [];
      for (const entry of this.#index.values()) {
        const inferred = inferFormatFromRepo(entry.repo);
        if (fmt !== 'all' && inferred !== fmt && !(fmt === 'safetensors' && inferred === 'mlx')) continue;
        if (q && !entry.repo.toLowerCase().includes(q) && !entry.infohash.includes(q)) continue;
        const dht = this.#storedCount(entry.infohash);
        const primary = dht ? dht[sort] : null;
        if (typeof primary === 'number') {
          known.push({ entry, dht, primary, secondary: (sort === 'seeders' ? dht.leechers : dht.seeders) ?? 0 });
        } else {
          unknown.push(entry);
        }
      }
      const dir = direction === 'asc' ? 1 : -1;
      known.sort((a, b) => {
        if (a.primary !== b.primary) return (a.primary - b.primary) * dir;
        if (a.secondary !== b.secondary) return (a.secondary - b.secondary) * dir;
        return a.entry.repo.localeCompare(b.entry.repo);
      });
      const total = known.length + unknown.length;
      const items = [];
      const end = Math.min(total, start + maxItems);
      for (let i = start; i < end; i++) {
        if (i < known.length) items.push(toItem(known[i].entry, known[i].dht));
        else items.push(toItem(unknown[i - known.length], null));
      }
      return { items, total };
    }

    const items = [];
    let matched = 0;
    for (const entry of this.#index.values()) {
      const inferred = inferFormatFromRepo(entry.repo);
      if (fmt !== 'all' && inferred !== fmt && !(fmt === 'safetensors' && inferred === 'mlx')) continue;
      if (q && !entry.repo.toLowerCase().includes(q) && !entry.infohash.includes(q)) continue;
      if (matched >= start && items.length < maxItems) {
        items.push(toItem(entry, this.#storedCount(entry.infohash)));
      }
      matched++;
    }
    return { items, total: matched };
  }

  search({ query = '', format = 'all', limit = 40, offset = 0 } = {}) {
    return this.searchPage({ query, format, limit, offset }).items;
  }

  // 100% local + P2P lookup: reads strictly from the BitTorrent-synced magnet index and
  // in-memory Mainline DHT BEP-33 scrape cache. Never makes HTTP requests to pirateface.co.
  async lookupRepo(repo) {
    const clean = String(repo || '').trim();
    if (!isRepoId(clean)) return null;
    const local = this.#index.get(clean.toLowerCase());
    if (!local) return null;
    const dht = this.#storedCount(local.infohash);
    return {
      repo: local.repo,
      revision: local.commit,
      seeders: dht?.seeders ?? null,
      leechers: dht?.leechers ?? null,
      infohash: local.infohash,
      magnet: local.magnet,
      files: [],
      quants: [],
      hf: true,
      from_cache: true,
    };
  }

  // Syncs the weekly magnet-index torrent directly over BitTorrent Mainline DHT into
  // `<dataDir>/pirateface-index/shards/` with zero HTTP API calls.
  async sync({ force = false, magnet = null } = {}) {
    if (this.#isClosed()) return this.#status();
    if (this.#syncingPromise) return this.#syncingPromise;
    if (
      !force
      && !magnet
      && this.#index.size > 0
      && this.#indexMeta.synced_at
      && Date.now() - this.#indexMeta.synced_at < INDEX_SYNC_INTERVAL_MS
    ) {
      return this.#status();
    }

    this.#syncingPromise = (async () => {
      this.#indexMeta = { ...this.#indexMeta, status: 'syncing', error: null };
      this.#emitChanged();

      const sourceInput = typeof magnet === 'string' && magnet.trim().startsWith('magnet:?')
        ? magnet.trim()
        : BOOTSTRAP_INDEX_MAGNET;
      const targetHash = parseRawMagnet(sourceInput)?.infohash
        || normalizeInfohash('32326f2d578e4915df0b2e3efcc9ad57f6999917');

      const tmpDir = join(this.#indexDir, `tmp-${Date.now()}`);
      await mkdir(tmpDir, { recursive: true });
      let torrent = null;
      try {
        const client = await this.#client.ensure();
        const existing = targetHash ? await client.get(targetHash) : null;
        torrent = await new Promise((resolvePromise, reject) => {
          const timer = setTimeout(() => reject(new Error('PirateFace magnet-index sync timed out')), INDEX_SYNC_TIMEOUT_MS);
          const done = (err, t?) => {
            clearTimeout(timer);
            if (err) reject(err);
            else resolvePromise(t);
          };
          if (existing) {
            if (existing.done) return done(null, existing);
            existing.once('done', () => done(null, existing));
            existing.once('error', err => done(err));
            return;
          }
          const t = client.add(sourceInput, { path: tmpDir, destroyStoreOnDestroy: false });
          t.once('done', () => done(null, t));
          t.once('error', err => done(err));
        });

        // Copy only verified shard text files (`shards/YYYY-MM-DD.txt` & `shards/removed-YYYY-MM-DD.txt`) atomically.
        const stagingShards = join(this.#indexDir, `shards-next-${Date.now()}`);
        await mkdir(stagingShards, { recursive: true });
        let copied = 0;
        for (const file of torrent.files) {
          const norm = String(file.path || '').replace(/\\/g, '/');
          const base = basename(norm);
          if (SHARD_FILE.test(base) || REMOVED_FILE.test(base)) {
            const content = await readFile(join(tmpDir, file.path));
            await writeFile(join(stagingShards, base), content);
            copied++;
          }
        }
        if (copied === 0) throw new Error('No shard files found in magnet-index torrent');

        const liveShards = this.#shardsDir();
        const backupShards = join(this.#indexDir, `shards-old-${Date.now()}`);
        let hadOld = false;
        try {
          await stat(liveShards);
          await rename(liveShards, backupShards);
          hadOld = true;
        } catch {}
        await rename(stagingShards, liveShards);
        if (hadOld) await rm(backupShards, { recursive: true, force: true }).catch(() => {});

        const loaded = await loadIndexFromDir(liveShards);
        this.#index = loaded.entries;
        this.#onLoaded();
        this.#indexMeta = {
          status: 'ready',
          count: this.#index.size,
          build: loaded.build,
          infohash: torrent.infoHash || targetHash,
          synced_at: Date.now(),
          error: null,
        };
        await writeFile(this.#stateFile(), JSON.stringify({
          build: this.#indexMeta.build,
          infohash: this.#indexMeta.infohash,
          synced_at: this.#indexMeta.synced_at,
        }, null, 2));
        this.#emitChanged();
        return this.#status();
      } catch (err) {
        this.#indexMeta = {
          ...this.#indexMeta,
          status: this.#index.size > 0 ? 'ready' : 'error',
          error: err?.message || String(err),
        };
        this.#emitChanged();
        return this.#status();
      } finally {
        if (torrent && this.#client.current) {
          try {
            this.#client.current.remove(torrent, { destroyStore: true });
          } catch {}
        }
        await rm(tmpDir, { recursive: true, force: true }).catch(() => {});
      }
    })().finally(() => {
      this.#syncingPromise = null;
    });

    return this.#syncingPromise;
  }
}
