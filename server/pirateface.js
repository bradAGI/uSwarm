// Native BitTorrent + PirateFace magnet index integration for Sidecar.
//
// Syncs PirateFace's public weekly magnet index (`pirateface/magnet-index`) directly over
// BitTorrent (zero external CLI or Python required), caches all verified magnets locally so
// discovery keeps working even if pirateface.co is unreachable, and downloads/seeds models
// via native WebTorrent (BitTorrent DHT + trackers + BEP-19 web-seeds) straight into Sidecar's
// `models_dir` with strict static-file safety and SHA-256 verification.

import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { createReadStream } from 'node:fs';
import { mkdir, readdir, readFile, rename, rm, stat, symlink, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { basename, join, resolve } from 'node:path';

import { HUB_URL } from './hf-hub.js';
import { isRepoId } from './hf-snapshot.js';
import { isSafeBundleFileName, isSafeGgufPartName, safeModelDirName, safeModelFileName } from './model-transfer.js';

export const PIRATEFACE_API = 'https://pirateface.co';
export const INDEX_REPO = 'pirateface/magnet-index';
export const PIRATEFACE_TRACKERS = [
  'udp://tracker.pirateface.co:6969/announce',
  'http://tracker.pirateface.co:6969/announce',
];
// Fallback bootstrap magnet if pirateface.co is unreachable before the first sync.
export const BOOTSTRAP_INDEX_MAGNET =
  'magnet:?xt=urn:btih:32326f2d578e4915df0b2e3efcc9ad57f6999917'
  + '&xt=urn:btmh:1220d8072590a58042d254583f7474f3053fa58a83de32de73ad793897fb4f94789f'
  + '&tr=udp%3A%2F%2Ftracker.pirateface.co%3A6969%2Fannounce'
  + '&tr=http%3A%2F%2Ftracker.pirateface.co%3A6969%2Fannounce';

const WS_HOSTS = new Set(['pirateface.co']);
const HEX_40 = /^[0-9a-f]{40}$/i;
const BASE32_32 = /^[A-Z2-7]{32}$/i;
const BTMH_HEX = /^1220[0-9a-f]{64}$/i;
const SHARD_FILE = /^(\d{4}-\d{2}-\d{2})\.txt$/;
const REMOVED_FILE = /^removed-(\d{4}-\d{2}-\d{2})\.txt$/;
const SHA256_HEX = /^[0-9a-f]{64}$/i;
const INDEX_SYNC_INTERVAL_MS = 6 * 60 * 60 * 1000;
const INDEX_SYNC_TIMEOUT_MS = 45_000;
const LOOKUP_TTL_MS = 5 * 60 * 1000;
const PROGRESS_EMIT_MS = 250;
const MAX_AUTO_SEEDS = 8;

function encodePathSegments(relPath) {
  return String(relPath || '')
    .replace(/\\/g, '/')
    .split('/')
    .filter(Boolean)
    .map(seg => encodeURIComponent(seg))
    .join('/');
}

// Computes the direct Hugging Face HTTP web-seed URL (BEP-19) for a BitTorrent torrent.
// - Single-file torrents: points straight to `<hubUrl>/<repo>/resolve/<rev>/<file>` (no proxy).
// - Multi-file torrents with a leading `<torrent.name>/` folder: routes through our localhost 302
//   redirector that strips `<torrent.name>/` and redirects HTTP Range requests straight to HF CDN.
export function hfWebSeedUrl({ hubUrl = HUB_URL, repo, revision = 'main', files = [], torrentName = '', proxyOrigin = null }) {
  if (!repo || !isRepoId(repo)) return null;
  const base = String(hubUrl || HUB_URL).replace(/\/$/, '');
  const rev = revision && HEX_40.test(revision) ? revision.toLowerCase() : 'main';
  if (files.length === 1) {
    const rel = String(files[0].path || files[0].name || '').replace(/\\/g, '/');
    const stripped = torrentName && rel.startsWith(`${torrentName}/`) ? rel.slice(torrentName.length + 1) : rel;
    return `${base}/${repo}/resolve/${encodeURIComponent(rev)}/${encodePathSegments(stripped)}`;
  }
  const hasRootPrefix = Boolean(
    torrentName
    && files.length > 0
    && files.every(f => String(f.path || '').replace(/\\/g, '/').startsWith(`${torrentName}/`))
  );
  if (!hasRootPrefix) {
    return `${base}/${repo}/resolve/${encodeURIComponent(rev)}/`;
  }
  if (!proxyOrigin) return null;
  const [owner, name] = repo.split('/');
  return `${proxyOrigin}/hf/${encodeURIComponent(owner)}/${encodeURIComponent(name)}/${encodeURIComponent(rev)}/strip/${encodeURIComponent(torrentName)}/`;
}

function base32ToHex(b32) {
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ234567';
  const clean = b32.toUpperCase();
  let bits = 0;
  let value = 0;
  const bytes = [];
  for (const ch of clean) {
    const idx = alphabet.indexOf(ch);
    if (idx === -1) return null;
    value = (value << 5) | idx;
    bits += 5;
    if (bits >= 8) {
      bytes.push((value >>> (bits - 8)) & 0xff);
      bits -= 8;
    }
  }
  return Buffer.from(bytes).toString('hex');
}

export function normalizeInfohash(raw) {
  if (typeof raw !== 'string') return null;
  const s = raw.trim();
  if (HEX_40.test(s)) return s.toLowerCase();
  if (BASE32_32.test(s)) return base32ToHex(s);
  return null;
}

// Parses any user-pasted `magnet:?xt=urn:btih:...` URI and extracts normalized infohash, display name, and trackers.
export function parseRawMagnet(uri) {
  if (typeof uri !== 'string') return null;
  const trimmed = uri.trim();
  if (!trimmed.toLowerCase().startsWith('magnet:?')) return null;
  let params;
  try {
    params = new URLSearchParams(trimmed.slice('magnet:?'.length));
  } catch {
    return null;
  }
  const xts = params.getAll('xt');
  let infohash = null;
  let btmh = null;
  for (const xt of xts) {
    const low = xt.toLowerCase();
    if (low.startsWith('urn:btih:')) {
      infohash = normalizeInfohash(xt.slice('urn:btih:'.length));
    } else if (low.startsWith('urn:btmh:')) {
      const digest = xt.slice('urn:btmh:'.length);
      if (BTMH_HEX.test(digest)) btmh = digest.toLowerCase();
    }
  }
  if (!infohash) return null;
  const dn = (params.get('dn') || '').trim();
  const trackers = params.getAll('tr').filter(tr => /^(?:udp|http|https):\/\//i.test(tr));
  const wsList = params.getAll('ws').filter(ws => /^https?:\/\//i.test(ws));
  return {
    infohash,
    btmh,
    name: dn || `magnet-${infohash.slice(0, 12)}`,
    trackers,
    wsList,
    magnet: trimmed,
  };
}

// Strictly parses one line of a PirateFace weekly magnet-index shard (`shards/YYYY-MM-DD.txt`).
// Mirrors PirateFace's own trust rules: accepts only a single `ws=` pointing to `pirateface.co/api/ws/<org>/<repo>[/<commit>]`
// and rebuilds a clean magnet with validated hashes, web-seed, and PirateFace trackers only.
export function parseMagnetLine(line, build = '') {
  if (typeof line !== 'string') return null;
  const trimmed = line.trim();
  if (!trimmed || !trimmed.startsWith('magnet:?')) return null;
  const parsed = parseRawMagnet(trimmed);
  if (!parsed || parsed.wsList.length !== 1) return null;

  let wsUrl;
  try {
    wsUrl = new URL(parsed.wsList[0]);
  } catch {
    return null;
  }
  if ((wsUrl.protocol !== 'https:' && wsUrl.protocol !== 'http:') || !WS_HOSTS.has(wsUrl.hostname.toLowerCase())) {
    return null;
  }
  const parts = wsUrl.pathname.split('/').filter(Boolean);
  if (parts.length < 4 || parts[0] !== 'api' || parts[1] !== 'ws') return null;
  const repo = `${parts[2]}/${parts[3]}`;
  if (!isRepoId(repo)) return null;
  const commit = parts.length > 4 && HEX_40.test(parts[4]) ? parts[4].toLowerCase() : null;

  const magnetParts = [`xt=urn:btih:${parsed.infohash}`];
  if (parsed.btmh) magnetParts.push(`xt=urn:btmh:${parsed.btmh}`);
  magnetParts.push(`ws=${encodeURIComponent(wsUrl.toString())}`);
  for (const tr of PIRATEFACE_TRACKERS) magnetParts.push(`tr=${encodeURIComponent(tr)}`);

  return {
    repo,
    commit,
    infohash: parsed.infohash,
    btmh: parsed.btmh,
    build,
    ws: wsUrl.toString(),
    magnet: `magnet:?${magnetParts.join('&')}`,
  };
}

export function inferFormatFromRepo(repo) {
  const low = String(repo || '').toLowerCase();
  if (low.includes('gguf')) return 'gguf';
  if (low.startsWith('mlx-community/') || low.includes('-mlx')) return 'mlx';
  if (low.includes('lora')) return 'lora';
  return 'safetensors';
}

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

export function isSafeTorrentModelFile(relPath) {
  if (typeof relPath !== 'string' || !relPath) return false;
  const parts = relPath.split(/[\\/]/).filter(Boolean);
  if (parts.length === 0 || parts.some(p => p === '.' || p === '..')) return false;
  const name = parts[parts.length - 1];
  if (/\.gguf$/i.test(name)) {
    return isSafeGgufPartName(name) || /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.gguf$/i.test(name);
  }
  if (/\.rad$/i.test(name)) return /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.rad$/i.test(name);
  return isSafeBundleFileName(name);
}

async function sha256File(filePath) {
  return new Promise((resolvePromise, reject) => {
    const hash = createHash('sha256');
    const stream = createReadStream(filePath);
    stream.on('data', chunk => hash.update(chunk));
    stream.on('error', reject);
    stream.on('end', () => resolvePromise(hash.digest('hex')));
  });
}

export class PirateFaceManager extends EventEmitter {
  #dataDir;
  #modelsDirFn;
  #onModelReady;
  #maySeed;
  #fetch;
  #createClient;
  #apiUrl;
  #hubUrl;
  #client = null;
  #clientPromise = null;
  #proxyServer = null;
  #proxyOrigin = null;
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
  #lookupCache = new Map(); // lower(repo) -> { at, data }
  #downloads = new Map(); // id -> job
  #seeds = new Map(); // infohash -> { infohash, repo, path, torrent, linkDir, upload_bps, peers }
  #closed = false;

  constructor({
    dataDir,
    modelsDir,
    onModelReady = null,
    maySeed = () => false,
    fetchFn = fetch,
    createClient = null,
    apiUrl = PIRATEFACE_API,
    hubUrl = HUB_URL,
  }) {
    super();
    this.#dataDir = resolve(dataDir);
    this.#modelsDirFn = typeof modelsDir === 'function' ? modelsDir : () => resolve(modelsDir);
    this.#onModelReady = onModelReady;
    this.#maySeed = maySeed;
    this.#fetch = fetchFn;
    this.#createClient = createClient;
    this.#apiUrl = apiUrl.replace(/\/$/, '');
    this.#hubUrl = String(hubUrl || HUB_URL).replace(/\/$/, '');
  }

  #seedsRootDir() {
    return join(this.#dataDir, 'pirateface-seeds');
  }

  async #ensureWebSeedProxy() {
    if (this.#proxyOrigin) return this.#proxyOrigin;
    const hub = this.#hubUrl;
    const server = createServer((req, res) => {
      if (req.method !== 'GET' && req.method !== 'HEAD') {
        res.writeHead(405).end();
        return;
      }
      // Route: /hf/<owner>/<name>/<rev>/strip/<prefix>/<filePath...>
      const rawPath = (req.url || '').split('?')[0];
      const parts = rawPath.split('/').filter(Boolean);
      if (parts.length < 7 || parts[0] !== 'hf' || parts[4] !== 'strip') {
        res.writeHead(404).end();
        return;
      }
      const owner = decodeURIComponent(parts[1]);
      const name = decodeURIComponent(parts[2]);
      const rev = decodeURIComponent(parts[3]);
      const stripPrefix = decodeURIComponent(parts[5]);
      const repo = `${owner}/${name}`;
      if (!isRepoId(repo) || (rev !== 'main' && !HEX_40.test(rev))) {
        res.writeHead(400).end();
        return;
      }
      let fileParts = parts.slice(6).map(p => decodeURIComponent(p));
      if (fileParts[0] === stripPrefix) fileParts = fileParts.slice(1);
      if (!fileParts.length || fileParts.some(p => p === '.' || p === '..' || p.includes('\\'))) {
        res.writeHead(400).end();
        return;
      }
      const location = `${hub}/${repo}/resolve/${encodeURIComponent(rev)}/${fileParts.map(encodeURIComponent).join('/')}`;
      res.writeHead(302, { Location: location, 'Cache-Control': 'no-store' });
      res.end();
    });
    await new Promise((resolvePromise, reject) => {
      server.once('error', reject);
      server.listen(0, '127.0.0.1', () => {
        server.off('error', reject);
        resolvePromise();
      });
    });
    server.unref?.();
    this.#proxyServer = server;
    const { port } = server.address();
    this.#proxyOrigin = `http://127.0.0.1:${port}`;
    return this.#proxyOrigin;
  }

  #indexDir() {
    return join(this.#dataDir, 'pirateface-index');
  }

  #shardsDir() {
    return join(this.#indexDir(), 'shards');
  }

  #stateFile() {
    return join(this.#indexDir(), 'state.json');
  }

  async #ensureClient() {
    if (this.#closed) throw new Error('PirateFace manager is closed');
    if (this.#client) return this.#client;
    if (!this.#clientPromise) {
      this.#clientPromise = (async () => {
        if (this.#createClient) {
          this.#client = await this.#createClient();
        } else {
          const { default: WebTorrent } = await import('webtorrent');
          this.#client = new WebTorrent({
            dht: true,
            lsd: true,
            utp: false,
            webSeeds: true,
          });
          this.#client.on('error', err => {
            console.warn('[pirateface] BitTorrent client warning:', err?.message || err);
          });
        }
        return this.#client;
      })();
    }
    return this.#clientPromise;
  }

  async init() {
    const loaded = await loadIndexFromDir(this.#shardsDir());
    this.#index = loaded.entries;
    let saved = {};
    try {
      saved = JSON.parse(await readFile(this.#stateFile(), 'utf8'));
    } catch {}
    this.#indexMeta = {
      status: this.#index.size > 0 ? 'ready' : 'idle',
      count: this.#index.size,
      build: loaded.build || saved.build || null,
      infohash: saved.infohash || null,
      synced_at: saved.synced_at || null,
      error: null,
    };
    this.emit('changed');
    return this.indexStatus();
  }

  indexStatus() {
    let uploadBps = 0;
    let seedPeers = 0;
    for (const s of this.#seeds.values()) {
      uploadBps += s.upload_bps || 0;
      seedPeers += s.peers || 0;
    }
    return {
      ...this.#indexMeta,
      seeding_count: this.#seeds.size,
      upload_bps: uploadBps,
      seed_peers: seedPeers,
    };
  }

  listDownloads() {
    return [...this.#downloads.values()].map(job => ({
      model_id: job.id,
      name: job.name,
      repo: job.repo,
      infohash: job.infohash,
      magnet: job.magnet,
      source: 'pirateface',
      status: job.status === 'done' ? 'completed' : job.status === 'metadata' ? 'downloading' : job.status,
      phase: job.status,
      total_bytes: job.total_bytes,
      downloaded_bytes: job.received_bytes,
      bytes_per_second: job.rate_bps,
      upload_bps: job.upload_bps,
      peers: job.peers,
      seeders: job.seeders ?? null,
      leechers: job.leechers ?? null,
      files_done: job.files_done,
      files_total: job.files_total,
      path: job.saved_path,
      error: job.error,
      started_at: job.started_at,
    }));
  }

  getEntry(repo) {
    if (!repo) return null;
    return this.#index.get(String(repo).trim().toLowerCase()) ?? null;
  }

  getCachedCounts(repo) {
    if (!repo) return null;
    const cached = this.#lookupCache.get(String(repo).trim().toLowerCase());
    if (!cached || Date.now() - cached.at >= LOOKUP_TTL_MS || !cached.data) return null;
    return {
      seeders: typeof cached.data.seeders === 'number' ? cached.data.seeders : null,
      leechers: typeof cached.data.leechers === 'number' ? cached.data.leechers : null,
      infohash: cached.data.infohash ?? null,
      magnet: cached.data.magnet ?? null,
      revision: cached.data.revision ?? null,
    };
  }

  #hasFreshLookup(key) {
    const cached = this.#lookupCache.get(key);
    return Boolean(cached && Date.now() - cached.at < LOOKUP_TTL_MS);
  }

  // Concurrently enriches live BitTorrent seeders & leechers from pirateface.co for a batch of repos.
  // Cached hits (and cached 404 misses) resolve immediately; uncached repos run with bounded
  // concurrency under a soft timeout so catalog searches stay responsive.
  async enrichCounts(repos, { concurrency = 12, timeoutMs = 4_500, maxFetch = 100, signal = null } = {}) {
    const out = new Map();
    if (!Array.isArray(repos) || repos.length === 0 || this.#closed) return out;

    const toFetch = [];
    const seen = new Set();
    for (const raw of repos) {
      const clean = typeof raw === 'string' ? raw.trim() : '';
      if (!isRepoId(clean)) continue;
      const key = clean.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      if (this.#hasFreshLookup(key)) {
        const cached = this.getCachedCounts(clean);
        if (cached) out.set(key, cached);
      } else if (toFetch.length < maxFetch) {
        toFetch.push({ key, repo: clean });
      }
    }
    if (toFetch.length === 0) return out;

    const timeoutSignal = timeoutMs > 0 ? AbortSignal.timeout(timeoutMs) : null;
    const effectiveSignal = signal && timeoutSignal
      ? AbortSignal.any([signal, timeoutSignal])
      : (signal || timeoutSignal);

    let cursor = 0;
    const workerCount = Math.min(Math.max(1, concurrency), toFetch.length);
    const workers = Array.from({ length: workerCount }, async () => {
      while (cursor < toFetch.length) {
        if (effectiveSignal?.aborted || this.#closed) break;
        const { key, repo } = toFetch[cursor++];
        try {
          const info = await this.lookupRepo(repo, { signal: effectiveSignal });
          if (info && !info.from_cache && typeof info.seeders === 'number') {
            out.set(key, {
              seeders: info.seeders,
              leechers: typeof info.leechers === 'number' ? info.leechers : 0,
              infohash: info.infohash ?? null,
              magnet: info.magnet ?? null,
              revision: info.revision ?? null,
            });
          }
        } catch {
          // Soft timeout or unreachable — keep whatever we already collected.
        }
      }
    });
    await Promise.all(workers);
    return out;
  }

  search({ query = '', format = 'all', limit = 40 } = {}) {
    const q = String(query || '').trim().toLowerCase();
    const fmt = String(format || 'all').toLowerCase();
    const results = [];
    for (const entry of this.#index.values()) {
      const inferred = inferFormatFromRepo(entry.repo);
      if (fmt !== 'all' && inferred !== fmt && !(fmt === 'safetensors' && inferred === 'mlx')) continue;
      if (q && !entry.repo.toLowerCase().includes(q) && !entry.infohash.includes(q)) continue;
      results.push({
        repo: entry.repo,
        name: entry.repo,
        format: inferred,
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
          seeders: null,
          leechers: null,
        },
      });
      if (results.length >= limit) break;
    }
    return results;
  }

  async lookupRepo(repo, { signal = null } = {}) {
    const clean = String(repo || '').trim();
    if (!isRepoId(clean)) return null;
    const key = clean.toLowerCase();
    const cached = this.#lookupCache.get(key);
    if (cached && Date.now() - cached.at < LOOKUP_TTL_MS) return cached.data;

    try {
      const url = `${this.#apiUrl}/api/torrents?repo=${encodeURIComponent(clean)}`;
      const res = await this.#fetch(url, { headers: { 'user-agent': 'Sidecar/3.1' }, signal });
      if (res.ok) {
        const data = await res.json();
        if (data && typeof data === 'object' && data.infohash) {
          const normalized = {
            repo: data.repoId || clean,
            revision: data.revision || null,
            seeders: Number(data.seeders) || 0,
            leechers: Number(data.leechers) || 0,
            infohash: normalizeInfohash(data.infohash) || data.infohash,
            magnet: data.magnet || null,
            torrentUrl: data.torrent ? `${this.#apiUrl}${data.torrent}` : null,
            files: Array.isArray(data.files) ? data.files : [],
            quants: Array.isArray(data.quants) ? data.quants : [],
            hf: data.hf !== false,
          };
          this.#lookupCache.set(key, { at: Date.now(), data: normalized });
          return normalized;
        }
      } else if (res.status === 404) {
        this.#lookupCache.set(key, { at: Date.now(), data: null });
      }
    } catch {
      // Offline or unreachable — fall back to cached local magnet index below.
    }

    const local = this.#index.get(key);
    if (!local) return null;
    return {
      repo: local.repo,
      revision: local.commit,
      seeders: null,
      leechers: null,
      infohash: local.infohash,
      magnet: local.magnet,
      torrentUrl: null,
      files: [],
      quants: [],
      hf: true,
      from_cache: true,
    };
  }

  // Syncs the weekly PirateFace magnet-index torrent into `<dataDir>/pirateface-index/shards/`.
  async syncIndex({ force = false } = {}) {
    if (this.#closed) return this.indexStatus();
    if (this.#syncingPromise) return this.#syncingPromise;
    if (
      !force
      && this.#index.size > 0
      && this.#indexMeta.synced_at
      && Date.now() - this.#indexMeta.synced_at < INDEX_SYNC_INTERVAL_MS
    ) {
      return this.indexStatus();
    }

    this.#syncingPromise = (async () => {
      this.#indexMeta = { ...this.#indexMeta, status: 'syncing', error: null };
      this.emit('changed');

      let sourceInput = BOOTSTRAP_INDEX_MAGNET;
      let targetHash = normalizeInfohash('32326f2d578e4915df0b2e3efcc9ad57f6999917');
      try {
        const res = await this.#fetch(`${this.#apiUrl}/api/torrents?repo=${encodeURIComponent(INDEX_REPO)}`, {
          headers: { 'user-agent': 'Sidecar/3.1' },
          signal: AbortSignal.timeout(10_000),
        });
        if (res.ok) {
          const info = await res.json();
          if (info?.infohash) targetHash = normalizeInfohash(info.infohash) || targetHash;
          if (!force && this.#index.size > 0 && targetHash && this.#indexMeta.infohash === targetHash) {
            this.#indexMeta = { ...this.#indexMeta, status: 'ready', synced_at: Date.now(), error: null };
            await mkdir(this.#indexDir(), { recursive: true });
            await writeFile(this.#stateFile(), JSON.stringify({
              build: this.#indexMeta.build,
              infohash: targetHash,
              synced_at: this.#indexMeta.synced_at,
            }, null, 2));
            this.emit('changed');
            return this.indexStatus();
          }
          if (info?.torrent) {
            const trRes = await this.#fetch(`${this.#apiUrl}${info.torrent}`, {
              headers: { 'user-agent': 'Sidecar/3.1' },
              signal: AbortSignal.timeout(10_000),
            });
            if (trRes.ok) {
              sourceInput = Buffer.from(await trRes.arrayBuffer());
            } else if (info.magnet) {
              sourceInput = info.magnet;
            }
          } else if (info?.magnet) {
            sourceInput = info.magnet;
          }
        }
      } catch {
        // Fallback to BOOTSTRAP_INDEX_MAGNET over BitTorrent DHT/trackers if pirateface.co is down.
      }

      const tmpDir = join(this.#indexDir(), `tmp-${Date.now()}`);
      await mkdir(tmpDir, { recursive: true });
      let torrent = null;
      try {
        const client = await this.#ensureClient();
        const existing = targetHash ? await client.get(targetHash) : null;
        torrent = await new Promise((resolvePromise, reject) => {
          const timer = setTimeout(() => reject(new Error('PirateFace magnet-index sync timed out')), INDEX_SYNC_TIMEOUT_MS);
          const done = (err, t) => {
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
        const stagingShards = join(this.#indexDir(), `shards-next-${Date.now()}`);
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
        const backupShards = join(this.#indexDir(), `shards-old-${Date.now()}`);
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
        this.emit('changed');
        return this.indexStatus();
      } catch (err) {
        this.#indexMeta = {
          ...this.#indexMeta,
          status: this.#index.size > 0 ? 'ready' : 'error',
          error: err?.message || String(err),
        };
        this.emit('changed');
        return this.indexStatus();
      } finally {
        if (torrent && this.#client) {
          try {
            this.#client.remove(torrent, { destroyStore: true });
          } catch {}
        }
        await rm(tmpDir, { recursive: true, force: true }).catch(() => {});
      }
    })().finally(() => {
      this.#syncingPromise = null;
    });

    return this.#syncingPromise;
  }

  // Downloads a PirateFace model (by `repo`) OR any raw `magnet:?` URI via native BitTorrent
  // directly into `models_dir`, verifies SHA-256 checksums, and seeds it automatically.
  async download({ repo = null, magnet = null, filename = null } = {}) {
    if (this.#closed) throw new Error('PirateFace manager is closed');
    let sourceInput = null;
    let infohash = null;
    let displayName = null;
    let resolvedRepo = null;
    let resolvedRevision = 'main';
    let expectedSha = new Map();
    let initialSeeders = null;
    let initialLeechers = null;

    if (magnet) {
      const parsed = parseRawMagnet(magnet);
      if (!parsed) throw new Error('Invalid magnet link — must start with magnet:?xt=urn:btih:...');
      sourceInput = parsed.magnet;
      infohash = parsed.infohash;
      displayName = repo || parsed.name;
      if (repo && isRepoId(repo)) resolvedRepo = repo;
    } else if (repo) {
      const clean = String(repo).trim();
      if (!isRepoId(clean)) throw new Error(`Invalid repository id: ${clean}`);
      resolvedRepo = clean;
      displayName = clean;
      const info = await this.lookupRepo(clean);
      if (!info || (!info.magnet && !info.torrentUrl)) {
        throw new Error(`${clean} is not listed on PirateFace`);
      }
      if (info.revision && HEX_40.test(info.revision)) resolvedRevision = info.revision.toLowerCase();
      if (typeof info.seeders === 'number') initialSeeders = info.seeders;
      if (typeof info.leechers === 'number') initialLeechers = info.leechers;
      infohash = normalizeInfohash(info.infohash) || parseRawMagnet(info.magnet || '')?.infohash;
      for (const f of info.files || []) {
        if (f?.path && f?.sha256 && SHA256_HEX.test(f.sha256)) {
          expectedSha.set(String(f.path).replace(/\\/g, '/'), f.sha256.toLowerCase());
        }
      }
      if (info.torrentUrl) {
        try {
          const trRes = await this.#fetch(info.torrentUrl, {
            headers: { 'user-agent': 'Sidecar/3.1' },
            signal: AbortSignal.timeout(15_000),
          });
          if (trRes.ok) sourceInput = Buffer.from(await trRes.arrayBuffer());
        } catch {}
      }
      if (!sourceInput) sourceInput = info.magnet;
    } else {
      throw new Error('Provide either a PirateFace repository id or a magnet:? link');
    }

    const jobId = `pf:${infohash || displayName}`;
    const existingJob = this.#downloads.get(jobId);
    if (existingJob && ['metadata', 'downloading', 'verifying', 'seeding'].includes(existingJob.status)) {
      return this.listDownloads().find(d => d.model_id === jobId);
    }

    const modelsDir = this.#modelsDirFn();
    await mkdir(modelsDir, { recursive: true });
    const stageDir = join(modelsDir, '.pirateface-staging', safeModelDirName(resolvedRepo || displayName || infohash, infohash || 'magnet'));
    await mkdir(stageDir, { recursive: true });

    const job = {
      id: jobId,
      repo: resolvedRepo,
      name: filename ? `${displayName} (${filename})` : displayName,
      infohash,
      magnet: typeof sourceInput === 'string' ? sourceInput : (magnet || null),
      status: 'metadata',
      total_bytes: 0,
      received_bytes: 0,
      rate_bps: 0,
      upload_bps: 0,
      peers: 0,
      seeders: initialSeeders,
      leechers: initialLeechers,
      files_done: 0,
      files_total: 0,
      saved_path: null,
      error: null,
      started_at: Date.now(),
      stageDir,
      torrent: null,
      lastEmit: 0,
    };
    this.#downloads.set(jobId, job);
    this.emit('changed');

    const emitThrottled = (force = false) => {
      const now = Date.now();
      if (force || now - job.lastEmit >= PROGRESS_EMIT_MS) {
        job.lastEmit = now;
        this.emit('changed');
      }
    };

    const client = await this.#ensureClient();
    const proxyOrigin = resolvedRepo ? await this.#ensureWebSeedProxy().catch(() => null) : null;
    const torrent = client.add(sourceInput, {
      path: stageDir,
      destroyStoreOnDestroy: false,
    });
    job.torrent = torrent;

    torrent.on('metadata', () => {
      if (job.status === 'canceled') return;
      job.infohash = torrent.infoHash || job.infohash;
      if (!job.magnet && torrent.magnetURI) job.magnet = torrent.magnetURI;
      if (!resolvedRepo && torrent.name && job.name.startsWith('magnet-')) job.name = torrent.name;

      // Attach Hugging Face directly as a BEP-19 HTTP web-seed so downloads pull from BOTH
      // BitTorrent peers AND Hugging Face CDN simultaneously (even if pirateface.co is down!).
      if (resolvedRepo && typeof torrent.addWebSeed === 'function') {
        const hfWs = hfWebSeedUrl({
          hubUrl: this.#hubUrl,
          repo: resolvedRepo,
          revision: resolvedRevision,
          files: torrent.files || [],
          torrentName: torrent.name || '',
          proxyOrigin,
        });
        if (hfWs) {
          try {
            torrent.addWebSeed(hfWs);
            job.hf_webseed = hfWs;
          } catch {}
        }
      }

      // Apply strict static-file safety allowlist (+ optional specific filename filter).
      const safeFiles = [];
      for (const file of torrent.files) {
        const rel = String(file.path || '').replace(/\\/g, '/');
        const base = basename(rel);
        const matchesWanted = !filename || base === filename || rel.endsWith(`/${filename}`);
        if (isSafeTorrentModelFile(rel) && matchesWanted) {
          safeFiles.push(file);
        } else {
          file.deselect();
        }
      }
      if (safeFiles.length === 0) {
        job.status = 'failed';
        job.error = filename
          ? `File "${filename}" not found or disallowed in this torrent`
          : 'No safe model weight files (.gguf, .safetensors, .rad, configs) found in this torrent';
        try { client.remove(torrent, { destroyStore: true }); } catch {}
        emitThrottled(true);
        return;
      }
      job.status = 'downloading';
      job.files_total = safeFiles.length;
      job.total_bytes = safeFiles.reduce((sum, f) => sum + (f.length || 0), 0);
      job.selectedFiles = safeFiles;
      emitThrottled(true);
    });

    const updateProgress = () => {
      if (job.status !== 'downloading' && job.status !== 'seeding') return;
      const files = job.selectedFiles || torrent.files || [];
      job.received_bytes = files.reduce((sum, f) => sum + (f.downloaded || 0), 0);
      job.files_done = files.filter(f => f.done).length;
      job.rate_bps = Math.round(torrent.downloadSpeed || 0);
      job.upload_bps = Math.round(torrent.uploadSpeed || 0);
      job.peers = torrent.numPeers || 0;
      emitThrottled(false);
    };
    torrent.on('download', updateProgress);
    torrent.on('upload', updateProgress);

    torrent.on('done', async () => {
      if (job.status === 'canceled' || job.status === 'failed') return;
      try {
        job.status = 'verifying';
        job.rate_bps = 0;
        const files = job.selectedFiles || torrent.files || [];
        job.received_bytes = job.total_bytes || files.reduce((sum, f) => sum + (f.length || 0), 0);
        job.files_done = files.length;
        emitThrottled(true);

        // Verify SHA-256 for any file listed with a digest from PirateFace.
        for (const f of files) {
          const full = join(stageDir, f.path);
          const norm = String(f.path || '').replace(/\\/g, '/');
          const expected = expectedSha.get(norm) || expectedSha.get(basename(norm));
          if (expected) {
            const actual = await sha256File(full);
            if (actual !== expected) {
              throw new Error(`Checksum mismatch on ${basename(norm)} (expected ${expected.slice(0, 12)}…, got ${actual.slice(0, 12)}…)`);
            }
          }
        }

        // Move verified model into `models_dir` so Sidecar's ModelLibrary & engines pick it up immediately.
        let savedPath;
        if (files.length === 1 && /\.(?:gguf|rad)$/i.test(files[0].name)) {
          const fmt = /\.rad$/i.test(files[0].name) ? 'rad' : 'gguf';
          const targetName = safeModelFileName(files[0].name, job.infohash || '00000000', fmt);
          savedPath = join(modelsDir, targetName);
          await rename(join(stageDir, files[0].path), savedPath);
          await rm(stageDir, { recursive: true, force: true }).catch(() => {});
          try { client.remove(torrent, { destroyStore: false }); } catch {}
          job.torrent = null;
          job.status = 'done';
        } else {
          const folderName = safeModelDirName(resolvedRepo || torrent.name || infohash, job.infohash || 'snapshot');
          const targetDir = join(modelsDir, folderName);
          await mkdir(targetDir, { recursive: true });
          for (const f of files) {
            const base = basename(f.path);
            await rename(join(stageDir, f.path), join(targetDir, base));
          }
          savedPath = targetDir;
          await rm(stageDir, { recursive: true, force: true }).catch(() => {});
          try { client.remove(torrent, { destroyStore: false }); } catch {}
          job.torrent = null;
          job.status = 'done';
        }

        job.saved_path = savedPath;
        job.peers = 0;
        emitThrottled(true);
        if (this.#maySeed() && resolvedRepo) {
          this.seedLocalModel({ repo: resolvedRepo, path: savedPath, torrentSource: sourceInput }).catch(() => {});
        }
        if (this.#onModelReady) {
          Promise.resolve(this.#onModelReady({ model_id: job.id, path: savedPath, repo: resolvedRepo })).catch(err => {
            console.warn('[pirateface] post-download library scan failed:', err?.message || err);
          });
        }
      } catch (err) {
        job.status = 'failed';
        job.error = err?.message || String(err);
        try { client.remove(torrent, { destroyStore: true }); } catch {}
        job.torrent = null;
        await rm(stageDir, { recursive: true, force: true }).catch(() => {});
        emitThrottled(true);
      }
    });

    torrent.on('error', err => {
      if (job.status === 'canceled') return;
      job.status = 'failed';
      job.error = err?.message || String(err);
      job.torrent = null;
      emitThrottled(true);
    });

    return this.listDownloads().find(d => d.model_id === jobId);
  }

  cancel(id) {
    const job = this.#downloads.get(id);
    if (!job) return false;
    job.status = 'canceled';
    job.rate_bps = 0;
    job.upload_bps = 0;
    if (job.torrent && this.#client) {
      try {
        this.#client.remove(job.torrent, { destroyStore: true });
      } catch {}
      job.torrent = null;
    }
    if (job.stageDir) {
      rm(job.stageDir, { recursive: true, force: true }).catch(() => {});
    }
    this.emit('changed');
    return true;
  }

  dismiss(id) {
    const job = this.#downloads.get(id);
    if (!job) return false;
    if (['metadata', 'downloading', 'verifying', 'seeding'].includes(job.status)) {
      this.cancel(id);
    }
    this.#downloads.delete(id);
    this.emit('changed');
    return true;
  }

  // Zero-copy BitTorrent seeding: links a verified local model folder/file into a seed directory
  // matching the PirateFace torrent layout and attaches it in verify-only mode (all pieces deselected
  // so it ONLY uploads verified pieces and never downloads extra data).
  async seedLocalModel({ repo, path: localPath, torrentSource = null } = {}) {
    if (this.#closed || !this.#maySeed() || !repo || !localPath) return false;
    if (this.#seeds.size >= MAX_AUTO_SEEDS) return false;
    const entry = this.getEntry(repo);
    const info = entry ? { infohash: entry.infohash, magnet: entry.magnet, torrentUrl: null } : await this.lookupRepo(repo);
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

    const linkDir = join(this.#seedsRootDir(), infohash);
    await mkdir(linkDir, { recursive: true });

    const client = await this.#ensureClient();
    const existing = await client.get(infohash);
    if (existing) return true;

    const seedRec = {
      infohash,
      repo,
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

      torrent.on('metadata', async () => {
        if (!this.#seeds.has(infohash) || this.#closed || !this.#maySeed()) {
          this.#stopSeed(infohash);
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
        this.emit('changed');
      });

      let lastSeedEmit = 0;
      torrent.on('upload', () => {
        seedRec.upload_bps = Math.round(torrent.uploadSpeed || 0);
        seedRec.peers = torrent.numPeers || 0;
        const now = Date.now();
        if (now - lastSeedEmit >= 1000) {
          lastSeedEmit = now;
          this.emit('changed');
        }
      });
      torrent.on('error', () => {
        this.#stopSeed(infohash);
      });
      this.emit('changed');
      return true;
    } catch {
      this.#stopSeed(infohash);
      return false;
    }
  }

  #stopSeed(infohash) {
    const rec = this.#seeds.get(infohash);
    if (!rec) return;
    this.#seeds.delete(infohash);
    if (rec.torrent && this.#client) {
      try {
        this.#client.remove(rec.torrent, { destroyStore: false });
      } catch {}
    }
    rm(rec.linkDir, { recursive: true, force: true }).catch(() => {});
    this.emit('changed');
  }

  #stopAllSeeds() {
    for (const hash of [...this.#seeds.keys()]) this.#stopSeed(hash);
  }

  // Reconciles active BitTorrent seeds with current sharing/privacy settings & local library models.
  async syncSeeding(localModels = []) {
    if (this.#closed || !this.#maySeed()) {
      this.#stopAllSeeds();
      return;
    }
    const want = new Map();
    for (const m of localModels) {
      if (!m?.repo || !m?.path || m.shareable === false) continue;
      const entry = this.getEntry(m.repo);
      if (!entry) continue;
      if (!want.has(entry.infohash) && want.size < MAX_AUTO_SEEDS) {
        want.set(entry.infohash, { repo: entry.repo, path: m.path });
      }
    }
    for (const hash of [...this.#seeds.keys()]) {
      if (!want.has(hash)) this.#stopSeed(hash);
    }
    for (const [hash, target] of want) {
      if (!this.#seeds.has(hash)) {
        this.seedLocalModel(target).catch(() => {});
      }
    }
  }

  async close() {
    this.#closed = true;
    this.#stopAllSeeds();
    for (const job of this.#downloads.values()) {
      if (job.torrent && this.#client) {
        try { this.#client.remove(job.torrent, { destroyStore: false }); } catch {}
      }
      job.torrent = null;
    }
    if (this.#proxyServer) {
      const srv = this.#proxyServer;
      this.#proxyServer = null;
      this.#proxyOrigin = null;
      await new Promise(resolvePromise => srv.close(() => resolvePromise()));
    }
    if (this.#client) {
      const client = this.#client;
      this.#client = null;
      await new Promise(resolvePromise => {
        const timer = setTimeout(resolvePromise, 2000);
        client.destroy(() => {
          clearTimeout(timer);
          resolvePromise();
        });
      });
    }
  }
}
