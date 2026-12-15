// Live seeders and leechers of the index's torrents, scraped without any HTTP: BEP-15 UDP
// tracker batch scrapes first, trackerless BEP-33 Mainline DHT scrapes (`get_peers` with
// `scrape: 1`) for whatever the tracker did not answer. Counts are kept in memory, persisted to
// `dht-counts.json` in the index folder, and crawled politely in the background.
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { estimateBloom, mergeBloom256 } from './bep33-bloom.ts';
import { HEX_40, normalizeInfohash } from './magnet-links.ts';
import { UDP_SCRAPE_BATCH_SIZE, UdpTrackerScraper } from './udp-tracker-scraper.ts';
import { log } from '../../core/logger.ts';

const DHT_SCRAPE_TTL_MS = 10 * 60 * 1000;
const DHT_STORED_MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000;
const DHT_SCRAPE_TIMEOUT_MS = 4_500;
const DHT_SCRAPE_CONCURRENCY = 5;
const DHT_BG_CONCURRENCY = 3;
const UDP_BG_PACE_MS = 220; // polite ~4.5 UDP packets/sec (~330 hashes/sec -> all 139K in ~7 min)
const DHT_CACHE_MAX = 150_000;
const DHT_SNAPSHOT_MAX = 1_000;
const DHT_EMIT_COALESCE_MS = 300;
const DHT_SAVE_DEBOUNCE_MS = 8_000;
const PRIORITY_REPO_RE = /^(?:unsloth|qwen|deepseek-ai|meta-llama|mistralai|google|openai|openai-community|nvidia|mlx-community|bartowski|lmstudio-community|ggml-org|moonshotai|zai-org|liquidai)\/|gguf|mlx/i;

// A torrent's swarm as a DHT scrape counted it.
export interface DhtCount {
  seeders: number | null;
  leechers: number | null;
  rawPeers?: number;
  bep33?: boolean;
  at?: number;
}

export class SwarmScrape {
  #indexDir;
  #createDht;
  #udpScraper;
  #entries;
  #onCount;
  #isClosed;
  #isPrivacyRelayOnly;
  #emitChanged;
  #dht = null;
  #dhtPromise = null;
  #dhtCounts = new Map<string, DhtCount>(); // infohash -> { seeders, leechers, rawPeers, bep33, at }
  #dhtPending = new Set(); // infohashes queued or in-flight
  #dhtInFlight = new Set(); // infohashes actively mid-walk on DHT
  #dhtWatched = new Set<string>(); // infohashes on the currently viewed page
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

  // `entries()` iterates the magnet index's entries; `onCount(infohash, seeders, leechers)` is
  // told of every count recorded.
  constructor({ indexDir, createDht, udpScraper, entries, onCount, isClosed, isPrivacyRelayOnly, emitChanged }) {
    this.#indexDir = indexDir;
    this.#createDht = createDht;
    // In offline tests injecting createDht, disable real UDP tracker unless explicitly provided.
    this.#udpScraper = udpScraper ?? (createDht ? { available: () => false, async scrapeBatch() { return new Map(); }, close() {} } : new UdpTrackerScraper());
    this.#entries = entries;
    this.#onCount = onCount;
    this.#isClosed = isClosed;
    this.#isPrivacyRelayOnly = isPrivacyRelayOnly;
    this.#emitChanged = emitChanged;
  }

  get size() {
    return this.#dhtCounts.size;
  }

  #dhtCacheFile() {
    return join(this.#indexDir, 'dht-counts.json');
  }

  // Restores persisted BEP-33 DHT counts so global Seeds/Leechers sorting works immediately on restart.
  async restoreCounts() {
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
  }

  async #ensureDht() {
    if (this.#isClosed()) throw new Error('PirateFace manager is closed');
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
            log.warn('[pirateface] Mainline DHT warning:', err?.message || err);
          });
          await new Promise<void>(resolvePromise => {
            const timer = setTimeout(resolvePromise, 4_000);
            dht.once('ready', () => {
              clearTimeout(timer);
              resolvePromise();
            });
            dht.listen(0);
          });
        }
        if (this.#isClosed()) {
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
    if (this.#isClosed()) return false;
    try {
      await this.#ensureDht();
      return true;
    } catch {
      return false;
    }
  }

  #scheduleCountsEmit() {
    if (this.#dhtEmitTimer || this.#isClosed()) return;
    this.#dhtEmitTimer = setTimeout(() => {
      this.#dhtEmitTimer = null;
      if (!this.#isClosed()) this.#emitChanged();
    }, DHT_EMIT_COALESCE_MS);
    this.#dhtEmitTimer.unref?.();
  }

  #scheduleCacheSave() {
    this.#dhtDirty = true;
    if (this.#dhtSaveTimer || this.#isClosed()) return;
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
    await mkdir(this.#indexDir, { recursive: true });
    await writeFile(this.#dhtCacheFile(), JSON.stringify(obj));
  }

  rebuildBgOrder() {
    const priority = [];
    const rest = [];
    for (const entry of this.#entries()) {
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
    this.#onCount(hash, seeders, leechers);
  }

  // Fast BEP-15 UDP batch scrape (74 hashes per packet); returns array of any hashes not answered.
  async #scrapeViaUdpTracker(hashes) {
    if (!this.#udpScraper?.available() || hashes.length === 0 || this.#isClosed()) return hashes;
    const missed = [];
    for (let i = 0; i < hashes.length; i += UDP_SCRAPE_BATCH_SIZE) {
      if (this.#isClosed() || !this.#udpScraper.available()) {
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
    if (this.#isClosed() || this.#bgRunning || this.#isPrivacyRelayOnly()) return;
    this.#bgRunning = true;
    if (this.#bgOrder.length === 0) this.rebuildBgOrder();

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
      if (this.#isClosed() || !this.#bgRunning) return;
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
            if (!this.#isClosed() && this.#bgRunning) {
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
          if (!this.#isClosed() && this.#bgRunning) {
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
    if (!hash || this.#isClosed()) return null;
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

    const result = await new Promise<DhtCount>(resolvePromise => {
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
    if (this.#isClosed() || this.#isPrivacyRelayOnly() || !Array.isArray(infohashes) || infohashes.length === 0) return;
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
        while (!this.#isClosed() && this.#dhtActive < concurrency && this.#dhtQueue.length > 0) {
          const hash = this.#dhtQueue.shift();
          if (this.getDhtCount(hash) || this.#dhtInFlight.has(hash)) {
            if (!this.#dhtInFlight.has(hash)) this.#dhtPending.delete(hash);
            continue;
          }
          this.#dhtActive++;
          this.#dhtInFlight.add(hash);
          this.scrapeDhtInfohash(hash, { timeoutMs })
            .then(res => {
              if (!this.#isClosed() && res && res.seeders === null && res.leechers === null) {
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
          if (!this.#isClosed() && missed.length > 0) enqueueDhtFallback(missed);
        })
        .catch(() => {
          if (!this.#isClosed()) enqueueDhtFallback(incoming);
        });
      return;
    }

    enqueueDhtFallback(incoming);
  }

  // Stops crawling and scraping, and writes the counts out, when the index closes.
  async stop() {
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
  }

  async destroyDht() {
    if (this.#dht) {
      const dht = this.#dht;
      this.#dht = null;
      this.#dhtPromise = null;
      await new Promise<void>(resolvePromise => {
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
  }
}
