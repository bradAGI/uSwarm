// Native 100% P2P BitTorrent + PirateFace magnet index integration for Sidecar.
//
// Syncs the weekly magnet index directly over BitTorrent Mainline DHT (zero external CLI,
// zero Python, and zero HTTP calls to pirateface.co), discovers live seeders & leechers
// purely via BitTorrent Mainline DHT BEP-33 (`get_peers` bloom-filter scrape), and
// downloads/seeds models via native WebTorrent + direct Hugging Face HTTP web-seeds (BEP-19)
// straight into Sidecar's `models_dir` with strict static-file safety and SHA-256 verification.

import { createHash } from 'node:crypto';
import dgram from 'node:dgram';
import { lookup as dnsLookup } from 'node:dns/promises';
import { EventEmitter } from 'node:events';
import { createReadStream } from 'node:fs';
import { mkdir, readdir, readFile, rename, rm, stat, symlink, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { basename, join, resolve } from 'node:path';

import { HUB_URL } from '../models/hf-hub.js';
import { isRepoId } from '../models/hf-snapshot.js';
import { isSafeBundleFileName, isSafeGgufPartName, safeModelDirName, safeModelFileName } from './model-transfers.js';

export const INDEX_REPO = 'pirateface/magnet-index';
export const UDP_TRACKER_HOST = 'tracker.pirateface.co';
export const UDP_TRACKER_PORT = 6969;
export const UDP_TRACKER_URL = `udp://${UDP_TRACKER_HOST}:${UDP_TRACKER_PORT}/announce`;
// Pure BitTorrent bootstrap magnet for the weekly 139K-model magnet index (UDP tracker + Mainline DHT).
export const BOOTSTRAP_INDEX_MAGNET =
  'magnet:?xt=urn:btih:32326f2d578e4915df0b2e3efcc9ad57f6999917'
  + '&xt=urn:btmh:1220d8072590a58042d254583f7474f3053fa58a83de32de73ad793897fb4f94789f'
  + `&tr=${encodeURIComponent(UDP_TRACKER_URL)}`;

const WS_HOSTS = new Set(['pirateface.co']);
const HEX_40 = /^[0-9a-f]{40}$/i;
const BASE32_32 = /^[A-Z2-7]{32}$/i;
const BTMH_HEX = /^1220[0-9a-f]{64}$/i;
const SHARD_FILE = /^(\d{4}-\d{2}-\d{2})\.txt$/;
const REMOVED_FILE = /^removed-(\d{4}-\d{2}-\d{2})\.txt$/;
const SHA256_HEX = /^[0-9a-f]{64}$/i;
const INDEX_SYNC_INTERVAL_MS = 6 * 60 * 60 * 1000;
const INDEX_SYNC_TIMEOUT_MS = 45_000;
const DHT_SCRAPE_TTL_MS = 10 * 60 * 1000;
const DHT_STORED_MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000;
const DHT_SCRAPE_TIMEOUT_MS = 4_500;
const DHT_SCRAPE_CONCURRENCY = 5;
const DHT_BG_CONCURRENCY = 3;
const UDP_SCRAPE_BATCH_SIZE = 74; // BEP-15 spec max (16 + 74*20 = 1496 bytes < 1500 MTU)
const UDP_SCRAPE_TIMEOUT_MS = 2_500;
const UDP_CONN_TTL_MS = 50_000;
const UDP_BACKOFF_MS = 60_000;
const UDP_BG_PACE_MS = 220; // polite ~4.5 UDP packets/sec (~330 hashes/sec -> all 139K in ~7 min)
const DHT_CACHE_MAX = 150_000;
const DHT_SNAPSHOT_MAX = 1_000;
const DHT_EMIT_COALESCE_MS = 300;
const DHT_SAVE_DEBOUNCE_MS = 8_000;
const PROGRESS_EMIT_MS = 250;
const MAX_AUTO_SEEDS = 8;
const PRIORITY_REPO_RE = /^(?:unsloth|qwen|deepseek-ai|meta-llama|mistralai|google|openai|openai-community|nvidia|mlx-community|bartowski|lmstudio-community|ggml-org|moonshotai|zai-org|liquidai)\/|gguf|mlx/i;

// Standard BEP-15 BitTorrent UDP tracker batch scraper (up to 74 infohashes per UDP packet).
// Automatically detects DNS sinkholes (0.0.0.0 / loopback) or blocked UDP and backs off cleanly
// so PirateFaceManager seamlessly falls back to trackerless BEP-33 Mainline DHT.
class UdpTrackerScraper {
  #host;
  #port;
  #sock = null;
  #ip = null;
  #ipAt = 0;
  #connId = null;
  #connAt = 0;
  #backoffUntil = 0;
  #connecting = null;
  #pending = new Map(); // txId -> { resolve, reject, timer }
  #closed = false;

  constructor(host = UDP_TRACKER_HOST, port = UDP_TRACKER_PORT) {
    this.#host = host;
    this.#port = port;
  }

  available() {
    return !this.#closed && Date.now() >= this.#backoffUntil;
  }

  #ensureSocket() {
    if (this.#sock) return this.#sock;
    const sock = dgram.createSocket('udp4');
    sock.on('message', msg => {
      if (!Buffer.isBuffer(msg) || msg.length < 8) return;
      const txId = msg.readUInt32BE(4);
      const entry = this.#pending.get(txId);
      if (!entry) return;
      clearTimeout(entry.timer);
      this.#pending.delete(txId);
      entry.resolve(msg);
    });
    sock.on('error', () => {
      this.#markFailed();
    });
    sock.unref?.();
    this.#sock = sock;
    return sock;
  }

  #markFailed() {
    this.#connId = null;
    this.#connAt = 0;
    this.#backoffUntil = Date.now() + UDP_BACKOFF_MS;
  }

  #sendRecv(buf, txId, timeoutMs = UDP_SCRAPE_TIMEOUT_MS) {
    return new Promise((resolvePromise, reject) => {
      if (this.#closed) return reject(new Error('UDP scraper closed'));
      const sock = this.#ensureSocket();
      const timer = setTimeout(() => {
        this.#pending.delete(txId);
        reject(new Error('UDP tracker timeout'));
      }, timeoutMs);
      timer.unref?.();
      this.#pending.set(txId, { resolve: resolvePromise, reject, timer });
      sock.send(buf, this.#port, this.#ip, err => {
        if (err) {
          clearTimeout(timer);
          this.#pending.delete(txId);
          reject(err);
        }
      });
    });
  }

  async #resolveIp() {
    if (this.#ip && Date.now() - this.#ipAt < 10 * 60 * 1000) return this.#ip;
    const res = await dnsLookup(this.#host, { family: 4 });
    const ip = res?.address;
    if (!ip || ip === '0.0.0.0' || ip.startsWith('127.')) {
      throw new Error(`Tracker DNS sinkholed (${ip || 'none'})`);
    }
    this.#ip = ip;
    this.#ipAt = Date.now();
    return ip;
  }

  async #ensureConnected() {
    if (this.#connId && Date.now() - this.#connAt < UDP_CONN_TTL_MS) return this.#connId;
    if (!this.#connecting) {
      this.#connecting = (async () => {
        await this.#resolveIp();
        const txId = (Math.random() * 0xffffffff) >>> 0;
        const req = Buffer.alloc(16);
        req.writeUInt32BE(0x00000417, 0);
        req.writeUInt32BE(0x27101980, 4);
        req.writeUInt32BE(0, 8); // connect
        req.writeUInt32BE(txId, 12);
        const res = await this.#sendRecv(req, txId);
        if (res.length < 16 || res.readUInt32BE(0) !== 0) {
          throw new Error('Invalid BEP-15 connect reply');
        }
        this.#connId = Buffer.from(res.subarray(8, 16));
        this.#connAt = Date.now();
        return this.#connId;
      })().finally(() => {
        this.#connecting = null;
      });
    }
    return this.#connecting;
  }

  async scrapeBatch(hashes) {
    const out = new Map();
    if (!this.available() || !Array.isArray(hashes) || hashes.length === 0) return out;
    const batch = hashes.slice(0, UDP_SCRAPE_BATCH_SIZE);
    try {
      const connId = await this.#ensureConnected();
      const txId = (Math.random() * 0xffffffff) >>> 0;
      const req = Buffer.alloc(16 + batch.length * 20);
      connId.copy(req, 0);
      req.writeUInt32BE(2, 8); // BEP-15 scrape
      req.writeUInt32BE(txId, 12);
      for (let i = 0; i < batch.length; i++) {
        Buffer.from(batch[i], 'hex').copy(req, 16 + i * 20);
      }
      const res = await this.#sendRecv(req, txId);
      if (res.length < 8 || res.readUInt32BE(0) !== 2) {
        throw new Error('Invalid BEP-15 scrape reply');
      }
      const count = Math.min(batch.length, Math.floor((res.length - 8) / 12));
      for (let i = 0; i < count; i++) {
        const seeders = res.readUInt32BE(8 + i * 12);
        const completed = res.readUInt32BE(8 + i * 12 + 4);
        const leechers = res.readUInt32BE(8 + i * 12 + 8);
        out.set(batch[i], { seeders, leechers, completed });
      }
      return out;
    } catch {
      this.#markFailed();
      return out;
    }
  }

  close() {
    this.#closed = true;
    for (const entry of this.#pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(new Error('UDP scraper closed'));
    }
    this.#pending.clear();
    if (this.#sock) {
      try { this.#sock.close(); } catch {}
      this.#sock = null;
    }
  }
}

function popcount256(buf) {
  let c = 0;
  for (let i = 0; i < buf.length; i++) {
    let v = buf[i];
    v -= (v >> 1) & 0x55;
    v = (v & 0x33) + ((v >> 2) & 0x33);
    c += (v + (v >> 4)) & 0x0f;
  }
  return c;
}

function mergeBloom256(target, src) {
  if (!src || src.length !== 256) return false;
  for (let i = 0; i < 256; i++) target[i] |= src[i];
  return true;
}

// BEP-33 bloom-filter cardinality estimator (m = 2048 bits, k = 2 hashes).
export function estimateBloom(buf) {
  if (!buf || buf.length !== 256) return 0;
  const m = 256 * 8;
  const setBits = popcount256(buf);
  if (setBits === 0) return 0;
  const zeroBits = Math.max(1, m - setBits);
  return Math.max(1, Math.round(Math.log(zeroBits / m) / (2 * Math.log(1 - 1 / m))));
}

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

  // Emit a 100% BitTorrent P2P magnet (UDP tracker + Mainline DHT; direct Hugging Face HTTP web-seed attached at download).
  // Never calls back to pirateface.co HTTP API endpoints.
  const magnetParts = [`xt=urn:btih:${parsed.infohash}`];
  if (parsed.btmh) magnetParts.push(`xt=urn:btmh:${parsed.btmh}`);
  magnetParts.push(`tr=${encodeURIComponent(UDP_TRACKER_URL)}`);

  return {
    repo,
    commit,
    infohash: parsed.infohash,
    btmh: parsed.btmh,
    build,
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
  #isModelUnseeded;
  #isPrivacyRelayOnly;
  #getTorrentLimits;
  #ThrottleGroupCtor = null;
  #torrentThrottles = new Map(); // torrent -> { down, up, keys }
  #createClient;
  #createDht;
  #udpScraper;
  #hubUrl;
  #client = null;
  #clientPromise = null;
  #dht = null;
  #dhtPromise = null;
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
  #dhtCounts = new Map(); // infohash -> { seeders, leechers, rawPeers, bep33, at }
  #dhtPending = new Set(); // infohashes queued or in-flight
  #dhtInFlight = new Set(); // infohashes actively mid-walk on DHT
  #dhtWatched = new Set(); // infohashes on the currently viewed page
  #dhtRetries = new Map(); // infohash -> retry count for 0-reply walks
  #dhtQueue = []; // prioritized infohashes waiting to scrape
  #dhtActive = 0;
  #dhtEmitTimer = null;
  #dhtSaveTimer = null;
  #dhtDirty = false;
  #bgRunning = false;
  #bgCursor = 0;
  #bgOrder = [];
  #bgTimer = null;
  #downloads = new Map(); // id -> job
  #seeds = new Map(); // infohash -> { infohash, repo, path, torrent, linkDir, upload_bps, peers }
  #closed = false;

  constructor({
    dataDir,
    modelsDir,
    onModelReady = null,
    maySeed = () => false,
    isModelUnseeded = () => false,
    isPrivacyRelayOnly = () => false,
    getTorrentLimits = () => ({}),
    createClient = null,
    createDht = null,
    udpScraper = null,
    hubUrl = HUB_URL,
  }) {
    super();
    this.#dataDir = resolve(dataDir);
    this.#modelsDirFn = typeof modelsDir === 'function' ? modelsDir : () => resolve(modelsDir);
    this.#onModelReady = onModelReady;
    this.#maySeed = maySeed;
    this.#isModelUnseeded = isModelUnseeded;
    this.#isPrivacyRelayOnly = isPrivacyRelayOnly;
    this.#getTorrentLimits = getTorrentLimits;
    this.#createClient = createClient;
    this.#createDht = createDht;
    // In offline tests injecting createDht, disable real UDP tracker unless explicitly provided.
    this.#udpScraper = udpScraper ?? (createDht ? { available: () => false, async scrapeBatch() { return new Map(); }, close() {} } : new UdpTrackerScraper());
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
    await new Promise(/** @param {(value?: void) => void} resolvePromise */ (resolvePromise, reject) => {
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

  #dhtCacheFile() {
    return join(this.#indexDir(), 'dht-counts.json');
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
    // Restore persisted BEP-33 DHT counts so global Seeds/Leechers sorting works immediately on restart.
    try {
      const rawCache = JSON.parse(await readFile(this.#dhtCacheFile(), 'utf8'));
      if (rawCache && typeof rawCache === 'object') {
        const now = Date.now();
        for (const [hash, val] of Object.entries(rawCache)) {
          if (!HEX_40.test(hash) || !Array.isArray(val) || val.length < 3) continue;
          const [seeders, leechers, at] = val;
          if (typeof at !== 'number' || now - at > DHT_STORED_MAX_AGE_MS) continue;
          this.#dhtCounts.set(hash.toLowerCase(), {
            seeders: typeof seeders === 'number' ? seeders : null,
            leechers: typeof leechers === 'number' ? leechers : null,
            rawPeers: 0,
            bep33: true,
            at,
          });
        }
      }
    } catch {}
    this.#rebuildBgOrder();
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
      dht_indexed_count: this.#dhtCounts.size,
      seeding_count: this.#seeds.size,
      upload_bps: uploadBps,
      seed_peers: seedPeers,
    };
  }

  #limitForKeys(keys = []) {
    const map = this.#getTorrentLimits?.() || {};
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

  async #attachPerTorrentThrottle(torrent, keys = []) {
    if (!torrent || this.#torrentThrottles.has(torrent)) return;
    const ThrottleGroup = await this.#loadThrottleGroupCtor();
    if (!ThrottleGroup) return;
    const limit = this.#limitForKeys(keys);
    const down = new ThrottleGroup({ rate: limit.download_bps || 0, enabled: Boolean(limit.download_bps) });
    const up = new ThrottleGroup({ rate: limit.upload_bps || 0, enabled: Boolean(limit.upload_bps) });
    const groups = { down, up, keys: [...keys.filter(Boolean)] };
    this.#torrentThrottles.set(torrent, groups);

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

  #applyTorrentThrottle(torrent, keys = null) {
    const groups = torrent ? this.#torrentThrottles.get(torrent) : null;
    if (!groups) return;
    if (keys) groups.keys = [...new Set([...groups.keys, ...keys.filter(Boolean)])];
    const limit = this.#limitForKeys(groups.keys);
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

  #destroyTorrentThrottle(torrent) {
    const groups = torrent ? this.#torrentThrottles.get(torrent) : null;
    if (!groups) return;
    this.#torrentThrottles.delete(torrent);
    try { groups.down.destroy(); } catch {}
    try { groups.up.destroy(); } catch {}
  }

  syncTorrentLimits() {
    for (const job of this.#downloads.values()) {
      if (job.torrent) this.#applyTorrentThrottle(job.torrent, [job.repo, job.name, job.infohash]);
    }
    for (const rec of this.#seeds.values()) {
      if (rec.torrent) this.#applyTorrentThrottle(rec.torrent, [rec.repo, rec.name, rec.infohash]);
    }
    this.emit('changed');
  }

  listDownloads() {
    return [...this.#downloads.values()].map(job => {
      const limit = this.#limitForKeys([job.repo, job.name, job.infohash]);
      return {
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
        upload_limit_bps: limit.upload_bps,
        download_limit_bps: limit.download_bps,
        peers: job.peers,
        seeders: job.seeders ?? null,
        leechers: job.leechers ?? null,
        files_done: job.files_done,
        files_total: job.files_total,
        path: job.saved_path,
        error: job.error,
        started_at: job.started_at,
      };
    });
  }

  async #ensureDht() {
    if (this.#closed) throw new Error('PirateFace manager is closed');
    if (this.#dht) return this.#dht;
    if (!this.#dhtPromise) {
      this.#dhtPromise = (async () => {
        let dht;
        if (this.#createDht) {
          dht = await this.#createDht();
        } else {
          const { default: DHT } = await import('bittorrent-dht');
          dht = new DHT({ concurrency: 128 });
          dht.on('error', err => {
            console.warn('[pirateface] Mainline DHT warning:', err?.message || err);
          });
          await new Promise(/** @param {(value?: void) => void} resolvePromise */ resolvePromise => {
            const timer = setTimeout(resolvePromise, 4_000);
            dht.once('ready', () => {
              clearTimeout(timer);
              resolvePromise();
            });
            dht.listen(0);
          });
        }
        if (this.#closed) {
          try { dht.destroy?.(); } catch {}
          throw new Error('PirateFace manager is closed');
        }
        this.#dht = dht;
        return dht;
      })().catch(err => {
        this.#dhtPromise = null;
        throw err;
      });
    }
    return this.#dhtPromise;
  }

  // Pre-warms the Mainline BitTorrent DHT routing table at startup so BEP-33 scrapes return fast.
  async warmDht() {
    if (this.#closed) return false;
    try {
      await this.#ensureDht();
      return true;
    } catch {
      return false;
    }
  }

  #scheduleCountsEmit() {
    if (this.#dhtEmitTimer || this.#closed) return;
    this.#dhtEmitTimer = setTimeout(() => {
      this.#dhtEmitTimer = null;
      if (!this.#closed) this.emit('changed');
    }, DHT_EMIT_COALESCE_MS);
    this.#dhtEmitTimer.unref?.();
  }

  #scheduleCacheSave() {
    this.#dhtDirty = true;
    if (this.#dhtSaveTimer || this.#closed) return;
    this.#dhtSaveTimer = setTimeout(() => {
      this.#dhtSaveTimer = null;
      this.#flushDhtCache().catch(() => {});
    }, DHT_SAVE_DEBOUNCE_MS);
    this.#dhtSaveTimer.unref?.();
  }

  async #flushDhtCache() {
    if (!this.#dhtDirty) return;
    this.#dhtDirty = false;
    const obj = {};
    for (const [hash, rec] of this.#dhtCounts) {
      obj[hash] = [rec.seeders, rec.leechers, rec.at];
    }
    await mkdir(this.#indexDir(), { recursive: true });
    await writeFile(this.#dhtCacheFile(), JSON.stringify(obj));
  }

  #rebuildBgOrder() {
    const priority = [];
    const rest = [];
    for (const entry of this.#index.values()) {
      if (PRIORITY_REPO_RE.test(entry.repo)) priority.push(entry.infohash);
      else rest.push(entry.infohash);
    }
    this.#bgOrder = [...priority, ...rest];
    if (this.#bgCursor >= this.#bgOrder.length) this.#bgCursor = 0;
  }

  #recordCount(hash, { seeders, leechers, rawPeers = 0, bep33 = false }) {
    if (seeders === null && leechers === null) return;
    const rec = { seeders, leechers, rawPeers, bep33, at: Date.now() };
    this.#dhtCounts.delete(hash);
    this.#dhtCounts.set(hash, rec);
    while (this.#dhtCounts.size > DHT_CACHE_MAX) {
      const oldest = this.#dhtCounts.keys().next().value;
      this.#dhtCounts.delete(oldest);
    }
    this.#scheduleCacheSave();
    for (const job of this.#downloads.values()) {
      if (job.infohash === hash) {
        job.seeders = seeders;
        job.leechers = leechers;
      }
    }
  }

  // Fast BEP-15 UDP batch scrape (74 hashes per packet); returns array of any hashes not answered.
  async #scrapeViaUdpTracker(hashes) {
    if (!this.#udpScraper?.available() || hashes.length === 0 || this.#closed) return hashes;
    const missed = [];
    for (let i = 0; i < hashes.length; i += UDP_SCRAPE_BATCH_SIZE) {
      if (this.#closed || !this.#udpScraper.available()) {
        missed.push(...hashes.slice(i));
        break;
      }
      const batch = hashes.slice(i, i + UDP_SCRAPE_BATCH_SIZE);
      const map = await this.#udpScraper.scrapeBatch(batch);
      if (map.size === 0) {
        missed.push(...hashes.slice(i));
        break;
      }
      for (const hash of batch) {
        const hit = map.get(hash);
        if (hit) {
          this.#recordCount(hash, { seeders: hit.seeders, leechers: hit.leechers, bep33: false });
          this.#dhtPending.delete(hash);
        } else {
          missed.push(hash);
        }
      }
      this.#scheduleCountsEmit();
    }
    return missed;
  }

  // Starts a polite background BitTorrent swarm indexer across all 138,887 magnets:
  // - Uses BEP-15 UDP batch scrape (74 hashes/packet @ ~4.5 pkts/sec -> full 139K index in ~7 min)
  // - Automatically falls back to trackerless BEP-33 Mainline DHT if UDP tracker is blocked/offline
  // - Always yields to foreground user search scrapes and persists counts to disk.
  stopBackgroundCrawl() {
    this.#bgRunning = false;
    if (this.#bgTimer) {
      clearTimeout(this.#bgTimer);
      this.#bgTimer = null;
    }
    this.#dhtQueue = [];
    this.#dhtPending.clear();
  }

  startBackgroundCrawl() {
    if (this.#closed || this.#bgRunning || this.#isPrivacyRelayOnly()) return;
    this.#bgRunning = true;
    if (this.#bgOrder.length === 0) this.#rebuildBgOrder();

    const pickBatch = maxCount => {
      const batch = [];
      const maxScan = Math.min(this.#bgOrder.length, 4_000);
      for (let i = 0; i < maxScan && batch.length < maxCount; i++) {
        const hash = this.#bgOrder[this.#bgCursor % this.#bgOrder.length];
        this.#bgCursor = (this.#bgCursor + 1) % this.#bgOrder.length;
        if (!this.getDhtCount(hash) && !this.#dhtInFlight.has(hash)) {
          batch.push(hash);
        }
      }
      return batch;
    };

    const step = () => {
      if (this.#closed || !this.#bgRunning) return;
      if (this.#dhtQueue.length > 0 || this.#bgOrder.length === 0) {
        this.#bgTimer = setTimeout(step, 1_000);
        this.#bgTimer.unref?.();
        return;
      }
      // Fast path: BEP-15 UDP tracker batch (74 infohashes in ONE packet!)
      if (this.#udpScraper?.available()) {
        const batch = pickBatch(UDP_SCRAPE_BATCH_SIZE);
        if (batch.length === 0) {
          this.#bgTimer = setTimeout(step, 15_000);
          this.#bgTimer.unref?.();
          return;
        }
        this.#scrapeViaUdpTracker(batch)
          .catch(() => {})
          .finally(() => {
            if (!this.#closed && this.#bgRunning) {
              this.#bgTimer = setTimeout(step, UDP_BG_PACE_MS);
              this.#bgTimer.unref?.();
            }
          });
        return;
      }
      // Fallback path: pure trackerless BEP-33 Mainline DHT
      if (this.#dhtActive >= DHT_BG_CONCURRENCY) {
        this.#bgTimer = setTimeout(step, 1_000);
        this.#bgTimer.unref?.();
        return;
      }
      const [picked] = pickBatch(1);
      if (!picked) {
        this.#bgTimer = setTimeout(step, 10_000);
        this.#bgTimer.unref?.();
        return;
      }
      this.#dhtActive++;
      this.#dhtInFlight.add(picked);
      this.scrapeDhtInfohash(picked, { timeoutMs: DHT_SCRAPE_TIMEOUT_MS })
        .catch(() => null)
        .finally(() => {
          this.#dhtActive--;
          this.#dhtInFlight.delete(picked);
          if (!this.#closed && this.#bgRunning) {
            this.#bgTimer = setTimeout(step, 150);
            this.#bgTimer.unref?.();
          }
        });
      if (this.#dhtActive < DHT_BG_CONCURRENCY && this.#dhtQueue.length === 0) {
        setImmediate(step);
      }
    };

    this.warmDht().catch(() => {});
    step();
  }

  getDhtCount(infohash) {
    const hash = normalizeInfohash(infohash);
    if (!hash) return null;
    const rec = this.#dhtCounts.get(hash);
    if (!rec || Date.now() - rec.at >= DHT_SCRAPE_TTL_MS) return null;
    return rec;
  }

  // Returns any non-expired persisted count (up to 7 days old) for global ranking & instant display.
  getStoredDhtCount(infohash) {
    const hash = normalizeInfohash(infohash);
    if (!hash) return null;
    const rec = this.#dhtCounts.get(hash);
    if (!rec || Date.now() - rec.at >= DHT_STORED_MAX_AGE_MS) return null;
    return rec;
  }

  isDhtPending(infohash) {
    const hash = normalizeInfohash(infohash);
    return Boolean(hash && this.#dhtPending.has(hash));
  }

  // Compact snapshot for SSE `/api/events` so the UI streams live P2P Seeds & Leechers in real time.
  dhtCountsSnapshot() {
    const counts = {};
    const now = Date.now();
    // Always include every watched hash on the current page first, then most recent cached entries.
    for (const hash of this.#dhtWatched) {
      const rec = this.#dhtCounts.get(hash);
      if (rec && now - rec.at < DHT_STORED_MAX_AGE_MS) counts[hash] = [rec.seeders, rec.leechers];
    }
    const entries = [...this.#dhtCounts.entries()].slice(-DHT_SNAPSHOT_MAX);
    for (const [hash, rec] of entries) {
      if (now - rec.at >= DHT_STORED_MAX_AGE_MS || hash in counts) continue;
      counts[hash] = [rec.seeders, rec.leechers];
    }
    return {
      counts,
      pending: [...this.#dhtPending],
    };
  }

  // Pure P2P BEP-33 Mainline BitTorrent DHT scrape (`get_peers` with `scrape: 1`, merging 256-byte
  // `BFsd` seeder & `BFpe` leecher bloom filters across the closest Kademlia nodes).
  async scrapeDhtInfohash(infohash, { timeoutMs = DHT_SCRAPE_TIMEOUT_MS } = {}) {
    const hash = normalizeInfohash(infohash);
    if (!hash || this.#closed) return null;
    const cached = this.getDhtCount(hash);
    if (cached) return cached;

    const dht = await this.#ensureDht();
    if (!dht?._rpc || typeof dht._rpc.closest !== 'function') return null;

    const target = Buffer.from(hash, 'hex');
    const bfsd = Buffer.alloc(256);
    const bfpe = Buffer.alloc(256);
    let hasBfsd = false;
    let hasBfpe = false;
    let replies = 0;
    const rawPeers = new Set();

    const result = await new Promise(resolvePromise => {
      let finished = false;
      const finish = () => {
        if (finished) return;
        finished = true;
        const seeders = hasBfsd
          ? estimateBloom(bfsd)
          : rawPeers.size > 0
            ? rawPeers.size
            : replies > 0
              ? 0
              : null;
        const leechers = hasBfpe
          ? estimateBloom(bfpe)
          : replies > 0
            ? 0
            : null;
        resolvePromise({
          seeders,
          leechers,
          rawPeers: rawPeers.size,
          bep33: hasBfsd || hasBfpe,
          at: Date.now(),
        });
      };
      const timer = setTimeout(finish, timeoutMs);
      timer.unref?.();
      try {
        dht._rpc.closest(
          target,
          { q: 'get_peers', a: { id: dht.nodeId, info_hash: target, scrape: 1 } },
          message => {
            replies++;
            const r = message?.r;
            if (!r) return;
            if (r.BFsd && mergeBloom256(bfsd, r.BFsd)) hasBfsd = true;
            if (r.BFpe && mergeBloom256(bfpe, r.BFpe)) hasBfpe = true;
            if (Array.isArray(r.values)) {
              for (const v of r.values) {
                if (v && v.length === 6) {
                  rawPeers.add(`${v[0]}.${v[1]}.${v[2]}.${v[3]}:${(v[4] << 8) | v[5]}`);
                }
              }
            }
          },
          () => {
            clearTimeout(timer);
            finish();
          },
        );
      } catch {
        clearTimeout(timer);
        finish();
      }
    });

    if (result.seeders !== null || result.leechers !== null) {
      this.#recordCount(hash, result);
    }
    return result;
  }

  // Non-blocking background BitTorrent swarm scrape queue for visible infohashes:
  // tries fast BEP-15 UDP batch scrape first (74 hashes/packet, ~250ms for 100 rows),
  // and seamlessly falls back to trackerless BEP-33 Mainline DHT for any unanswered hashes.
  // - `replace: true`: new search page — resets watched set & yields stale queued hashes.
  // - `append: true`: "Load more" pagination — adds to watched set & appends to queue tail.
  // - default (`replace: false, append: false`): single-row inspection — jumps to front without wiping.
  queueDhtScrape(infohashes, { replace = false, append = false, concurrency = DHT_SCRAPE_CONCURRENCY, timeoutMs = DHT_SCRAPE_TIMEOUT_MS } = {}) {
    if (this.#closed || this.#isPrivacyRelayOnly() || !Array.isArray(infohashes) || infohashes.length === 0) return;
    const normalized = [];
    const seen = new Set();
    for (const raw of infohashes) {
      const hash = normalizeInfohash(raw);
      if (!hash || seen.has(hash)) continue;
      seen.add(hash);
      normalized.push(hash);
    }
    if (replace) {
      this.#dhtWatched = new Set(normalized);
      this.#dhtRetries.clear();
    } else {
      for (const hash of normalized) this.#dhtWatched.add(hash);
    }

    const incoming = normalized.filter(hash => !this.getDhtCount(hash) && !this.#dhtInFlight.has(hash));
    if (incoming.length === 0) return;

    const enqueueDhtFallback = hashes => {
      const stillNeeded = hashes.filter(hash => !this.getDhtCount(hash) && !this.#dhtInFlight.has(hash));
      if (stillNeeded.length === 0) return;
      if (replace) {
        const neededSet = new Set(stillNeeded);
        for (const stale of this.#dhtQueue) {
          if (!neededSet.has(stale) && !this.#dhtInFlight.has(stale)) this.#dhtPending.delete(stale);
        }
        this.#dhtQueue = stillNeeded;
      } else if (append) {
        const queued = new Set(this.#dhtQueue);
        for (const hash of stillNeeded) {
          if (!queued.has(hash)) this.#dhtQueue.push(hash);
        }
      } else {
        const neededSet = new Set(stillNeeded);
        const kept = this.#dhtQueue.filter(hash => !neededSet.has(hash));
        this.#dhtQueue = [...stillNeeded, ...kept];
      }
      for (const hash of stillNeeded) this.#dhtPending.add(hash);
      this.#scheduleCountsEmit();

      const pump = () => {
        while (!this.#closed && this.#dhtActive < concurrency && this.#dhtQueue.length > 0) {
          const hash = this.#dhtQueue.shift();
          if (this.getDhtCount(hash) || this.#dhtInFlight.has(hash)) {
            if (!this.#dhtInFlight.has(hash)) this.#dhtPending.delete(hash);
            continue;
          }
          this.#dhtActive++;
          this.#dhtInFlight.add(hash);
          this.scrapeDhtInfohash(hash, { timeoutMs })
            .then(res => {
              if (!this.#closed && res && res.seeders === null && res.leechers === null) {
                const tries = this.#dhtRetries.get(hash) ?? 0;
                if (tries < 1 && this.#dhtWatched.has(hash)) {
                  this.#dhtRetries.set(hash, tries + 1);
                  this.#dhtQueue.push(hash);
                  this.#dhtPending.add(hash);
                  return true;
                }
              }
              return false;
            })
            .catch(() => false)
            .then(requeued => {
              this.#dhtActive--;
              this.#dhtInFlight.delete(hash);
              if (!requeued) this.#dhtPending.delete(hash);
              this.#scheduleCountsEmit();
              pump();
            });
        }
      };
      pump();
    };

    if (this.#udpScraper?.available()) {
      for (const hash of incoming) this.#dhtPending.add(hash);
      this.#scheduleCountsEmit();
      this.#scrapeViaUdpTracker(incoming)
        .then(missed => {
          if (!this.#closed && missed.length > 0) enqueueDhtFallback(missed);
        })
        .catch(() => {
          if (!this.#closed) enqueueDhtFallback(incoming);
        });
      return;
    }

    enqueueDhtFallback(incoming);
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
        const dht = this.getStoredDhtCount(entry.infohash);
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
        items.push(toItem(entry, this.getStoredDhtCount(entry.infohash)));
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
    const dht = this.getStoredDhtCount(local.infohash);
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
  async syncIndex({ force = false, magnet = null } = {}) {
    if (this.#closed) return this.indexStatus();
    if (this.#syncingPromise) return this.#syncingPromise;
    if (
      !force
      && !magnet
      && this.#index.size > 0
      && this.#indexMeta.synced_at
      && Date.now() - this.#indexMeta.synced_at < INDEX_SYNC_INTERVAL_MS
    ) {
      return this.indexStatus();
    }

    this.#syncingPromise = (async () => {
      this.#indexMeta = { ...this.#indexMeta, status: 'syncing', error: null };
      this.emit('changed');

      const sourceInput = typeof magnet === 'string' && magnet.trim().startsWith('magnet:?')
        ? magnet.trim()
        : BOOTSTRAP_INDEX_MAGNET;
      const targetHash = parseRawMagnet(sourceInput)?.infohash
        || normalizeInfohash('32326f2d578e4915df0b2e3efcc9ad57f6999917');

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
        this.#rebuildBgOrder();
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
    if (this.#isPrivacyRelayOnly()) {
      throw new Error('BitTorrent downloads are disabled in Relay-Only privacy mode (BitTorrent exposes your IP to swarm peers). Disable Relay-Only mode in Settings → Privacy to download via BitTorrent.');
    }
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
      if (!info || !info.magnet) {
        throw new Error(`${clean} is not in the local BitTorrent magnet index`);
      }
      if (info.revision && HEX_40.test(info.revision)) resolvedRevision = info.revision.toLowerCase();
      if (typeof info.seeders === 'number') initialSeeders = info.seeders;
      if (typeof info.leechers === 'number') initialLeechers = info.leechers;
      infohash = normalizeInfohash(info.infohash) || parseRawMagnet(info.magnet || '')?.infohash;
      sourceInput = info.magnet;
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
    await this.#attachPerTorrentThrottle(torrent, [resolvedRepo, job.name, infohash]);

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

        // Strict path containment: verify every staged torrent file stays strictly inside `stageDir`
        // (prevents zip-slip / `../../` / symlink-escape payloads from escaping `models_dir`).
        const resolvedStage = resolve(stageDir);
        const resolvedModels = resolve(modelsDir);
        const safeStageFile = relPath => {
          const full = resolve(resolvedStage, String(relPath || ''));
          if (!full.startsWith(`${resolvedStage}/`) && !full.startsWith(`${resolvedStage}\\`)) {
            throw new Error(`Unsafe torrent file path rejected: ${relPath}`);
          }
          return full;
        };
        const safeDestPath = dest => {
          const full = resolve(dest);
          if (!full.startsWith(`${resolvedModels}/`) && !full.startsWith(`${resolvedModels}\\`)) {
            throw new Error(`Unsafe destination path rejected: ${dest}`);
          }
          return full;
        };

        // Verify SHA-256 for any file listed with a digest from PirateFace.
        for (const f of files) {
          const full = safeStageFile(f.path);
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
          savedPath = safeDestPath(join(modelsDir, targetName));
          await rename(safeStageFile(files[0].path), savedPath);
          await rm(stageDir, { recursive: true, force: true }).catch(() => {});
          try { client.remove(torrent, { destroyStore: false }); } catch {}
          job.torrent = null;
          job.status = 'done';
        } else {
          const folderName = safeModelDirName(resolvedRepo || torrent.name || infohash, job.infohash || 'snapshot');
          const targetDir = safeDestPath(join(modelsDir, folderName));
          await mkdir(targetDir, { recursive: true });
          for (const f of files) {
            const base = basename(f.path);
            await rename(safeStageFile(f.path), safeDestPath(join(targetDir, base)));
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
      this.#destroyTorrentThrottle(job.torrent);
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
  async seedLocalModel({ repo, name = null, path: localPath, torrentSource = null } = {}) {
    if (this.#closed || !this.#maySeed() || !repo || !localPath) return false;
    if (this.#isModelUnseeded({ repo, name, path: localPath })) return false;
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
      await this.#attachPerTorrentThrottle(torrent, [repo, name, infohash]);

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
      this.#destroyTorrentThrottle(rec.torrent);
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

  stopSeedByPath(targetPath) {
    if (!targetPath) return;
    const norm = resolve(targetPath);
    for (const [hash, rec] of [...this.#seeds.entries()]) {
      const seedPath = rec.path ? resolve(rec.path) : '';
      if (seedPath === norm || seedPath.startsWith(`${norm}/`) || seedPath.startsWith(`${norm}\\`)) {
        this.#stopSeed(hash);
      }
    }
    for (const [id, job] of [...this.#downloads.entries()]) {
      const saved = job.saved_path ? resolve(job.saved_path) : '';
      if (saved === norm || saved.startsWith(`${norm}/`) || saved.startsWith(`${norm}\\`)) {
        this.dismiss(id);
      }
    }
  }

  seedStatusFor(repo, localPath = null) {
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

  // Reconciles active BitTorrent seeds with current sharing/privacy settings & local library models.
  async syncSeeding(localModels = []) {
    if (this.#closed || !this.#maySeed()) {
      for (const torrent of [...this.#torrentThrottles.keys()]) {
      this.#destroyTorrentThrottle(torrent);
    }
    this.#stopAllSeeds();
      return;
    }
    const want = new Map();
    for (const m of localModels) {
      if (!m?.repo || !m?.path || m.shareable === false || m.unseeded === true) continue;
      if (this.#isModelUnseeded({ repo: m.repo, path: m.path, name: m.name })) continue;
      const entry = this.getEntry(m.repo);
      if (!entry) continue;
      if (!want.has(entry.infohash) && want.size < MAX_AUTO_SEEDS) {
        want.set(entry.infohash, { repo: entry.repo, name: m.name || null, path: m.path });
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
    this.#bgRunning = false;
    if (this.#bgTimer) {
      clearTimeout(this.#bgTimer);
      this.#bgTimer = null;
    }
    if (this.#dhtEmitTimer) {
      clearTimeout(this.#dhtEmitTimer);
      this.#dhtEmitTimer = null;
    }
    if (this.#dhtSaveTimer) {
      clearTimeout(this.#dhtSaveTimer);
      this.#dhtSaveTimer = null;
    }
    await this.#flushDhtCache().catch(() => {});
    this.#udpScraper?.close?.();
    this.#dhtQueue = [];
    this.#dhtPending.clear();
    this.#dhtInFlight.clear();
    this.#dhtWatched.clear();
    this.#dhtRetries.clear();
    for (const torrent of [...this.#torrentThrottles.keys()]) {
      this.#destroyTorrentThrottle(torrent);
    }
    this.#stopAllSeeds();
    for (const job of this.#downloads.values()) {
      if (job.torrent && this.#client) {
        try { this.#client.remove(job.torrent, { destroyStore: false }); } catch {}
      }
      job.torrent = null;
    }
    if (this.#dht) {
      const dht = this.#dht;
      this.#dht = null;
      this.#dhtPromise = null;
      await new Promise(/** @param {(value?: void) => void} resolvePromise */ resolvePromise => {
        const timer = setTimeout(resolvePromise, 1500);
        try {
          dht.destroy(() => {
            clearTimeout(timer);
            resolvePromise();
          });
        } catch {
          clearTimeout(timer);
          resolvePromise();
        }
      });
    }
    if (this.#proxyServer) {
      const srv = this.#proxyServer;
      this.#proxyServer = null;
      this.#proxyOrigin = null;
      await new Promise(/** @param {(value?: void) => void} resolvePromise */ resolvePromise => srv.close(() => resolvePromise()));
    }
    if (this.#client) {
      const client = this.#client;
      this.#client = null;
      await new Promise(/** @param {(value?: void) => void} resolvePromise */ resolvePromise => {
        const timer = setTimeout(resolvePromise, 2000);
        client.destroy(() => {
          clearTimeout(timer);
          resolvePromise();
        });
      });
    }
  }
}
