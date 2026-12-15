// Native 100% P2P BitTorrent + PirateFace magnet index integration for Sidecar.
//
// Syncs the weekly magnet index directly over BitTorrent Mainline DHT (zero external CLI,
// zero Python, and zero HTTP calls to pirateface.co), discovers live seeders & leechers
// purely via BitTorrent Mainline DHT BEP-33 (`get_peers` bloom-filter scrape), and
// downloads/seeds models via native WebTorrent + direct Hugging Face HTTP web-seeds (BEP-19)
// straight into Sidecar's `models_dir` with strict static-file safety and SHA-256 verification.
//
// TorrentIndex is the facade the node uses; each part lives in `torrent/`: the index
// (`magnet-index.ts`, `magnet-links.ts`), live swarm counts (`swarm-scrape.ts`,
// `udp-tracker-scraper.ts`, `bep33-bloom.ts`), the WebTorrent client (`torrent-client.ts`),
// speed caps (`torrent-throttles.ts`), Hugging Face web-seeds (`web-seed.ts`), downloads
// (`torrent-downloads.ts`) and seeds (`torrent-seeds.ts`). The file rules are `file-safety.ts`.
import { EventEmitter } from 'node:events';
import { join, resolve } from 'node:path';

import { HUB_URL } from '../models/hf-hub.ts';
import { MagnetIndex } from './torrent/magnet-index.ts';
import { SwarmScrape } from './torrent/swarm-scrape.ts';
import { TorrentClient } from './torrent/torrent-client.ts';
import { TorrentDownloads } from './torrent/torrent-downloads.ts';
import { TorrentSeeds } from './torrent/torrent-seeds.ts';
import { TorrentThrottles } from './torrent/torrent-throttles.ts';
import { WebSeedProxy } from './torrent/web-seed.ts';

export { isSafeTorrentModelFile } from './file-safety.ts';
export { estimateBloom } from './torrent/bep33-bloom.ts';
export { loadIndexFromDir } from './torrent/magnet-index.ts';
export {
  BOOTSTRAP_INDEX_MAGNET,
  INDEX_REPO,
  UDP_TRACKER_HOST,
  UDP_TRACKER_PORT,
  UDP_TRACKER_URL,
  inferFormatFromRepo,
  normalizeInfohash,
  parseMagnetLine,
  parseRawMagnet,
} from './torrent/magnet-links.ts';
export { hfWebSeedUrl } from './torrent/web-seed.ts';

export class TorrentIndex extends EventEmitter {
  #maySeed;
  #client;
  #throttles;
  #webSeed;
  #magnets;
  #swarm;
  #downloads;
  #seeds;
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
    // What the hub says a repository holds (listHfFileDigests by default); tests give their own.
    fileDigests = undefined,
  }) {
    super();
    const root = resolve(dataDir);
    const indexDir = join(root, 'pirateface-index');
    const isClosed = () => this.#closed;
    const emitChanged = () => this.emit('changed');
    const lookupRepo = repo => this.lookupRepo(repo);
    this.#maySeed = maySeed;
    this.#client = new TorrentClient({ createClient, isClosed });
    this.#throttles = new TorrentThrottles({ getTorrentLimits });
    const cleanHubUrl = String(hubUrl || HUB_URL).replace(/\/$/, '');
    this.#webSeed = new WebSeedProxy({ hubUrl: cleanHubUrl });
    this.#magnets = new MagnetIndex({
      indexDir,
      client: this.#client,
      storedCount: infohash => this.getStoredDhtCount(infohash),
      onLoaded: () => this.#swarm.rebuildBgOrder(),
      status: () => this.indexStatus(),
      isClosed,
      emitChanged,
    });
    this.#swarm = new SwarmScrape({
      indexDir,
      createDht,
      udpScraper,
      entries: () => this.#magnets.entries(),
      onCount: (infohash, seeders, leechers) => this.#downloads.noteCount(infohash, seeders, leechers),
      isClosed,
      isPrivacyRelayOnly,
      emitChanged,
    });
    this.#downloads = new TorrentDownloads({
      modelsDir: typeof modelsDir === 'function' ? modelsDir : () => resolve(modelsDir),
      client: this.#client,
      throttles: this.#throttles,
      webSeed: this.#webSeed,
      hubUrl: cleanHubUrl,
      lookupRepo,
      maySeed,
      seed: target => this.seedLocalModel(target),
      onModelReady,
      isPrivacyRelayOnly,
      isClosed,
      emitChanged,
      fileDigests,
    });
    this.#seeds = new TorrentSeeds({
      seedsRoot: join(root, 'pirateface-seeds'),
      client: this.#client,
      throttles: this.#throttles,
      getEntry: repo => this.getEntry(repo),
      lookupRepo,
      maySeed,
      isModelUnseeded,
      isClosed,
      emitChanged,
    });
  }

  async init() {
    const restored = await this.#magnets.restore();
    // Restore persisted BEP-33 DHT counts so global Seeds/Leechers sorting works immediately on restart.
    await this.#swarm.restoreCounts();
    this.#swarm.rebuildBgOrder();
    this.#magnets.applyRestored(restored);
    this.emit('changed');
    return this.indexStatus();
  }

  indexStatus() {
    const { uploadBps, seedPeers } = this.#seeds.totals();
    return {
      ...this.#magnets.meta,
      dht_indexed_count: this.#swarm.size,
      seeding_count: this.#seeds.size,
      upload_bps: uploadBps,
      seed_peers: seedPeers,
    };
  }

  syncTorrentLimits() {
    this.#downloads.syncLimits();
    this.#seeds.syncLimits();
    this.emit('changed');
  }

  listDownloads() {
    return this.#downloads.list();
  }

  // Pre-warms the Mainline BitTorrent DHT routing table at startup so BEP-33 scrapes return fast.
  warmDht() {
    return this.#swarm.warmDht();
  }

  // Starts a polite background BitTorrent swarm indexer across all 138,887 magnets:
  // - Uses BEP-15 UDP batch scrape (74 hashes/packet @ ~4.5 pkts/sec -> full 139K index in ~7 min)
  // - Automatically falls back to trackerless BEP-33 Mainline DHT if UDP tracker is blocked/offline
  // - Always yields to foreground user search scrapes and persists counts to disk.
  stopBackgroundCrawl() {
    this.#swarm.stopBackgroundCrawl();
  }

  startBackgroundCrawl() {
    this.#swarm.startBackgroundCrawl();
  }

  getDhtCount(infohash) {
    return this.#swarm.getDhtCount(infohash);
  }

  // Returns any non-expired persisted count (up to 7 days old) for global ranking & instant display.
  getStoredDhtCount(infohash) {
    return this.#swarm.getStoredDhtCount(infohash);
  }

  isDhtPending(infohash) {
    return this.#swarm.isDhtPending(infohash);
  }

  // Compact snapshot for SSE `/api/events` so the UI streams live P2P Seeds & Leechers in real time.
  dhtCountsSnapshot() {
    return this.#swarm.dhtCountsSnapshot();
  }

  // Pure P2P BEP-33 Mainline BitTorrent DHT scrape (`get_peers` with `scrape: 1`, merging 256-byte
  // `BFsd` seeder & `BFpe` leecher bloom filters across the closest Kademlia nodes).
  scrapeDhtInfohash(infohash, options = undefined) {
    return this.#swarm.scrapeDhtInfohash(infohash, options);
  }

  // Non-blocking background BitTorrent swarm scrape queue for visible infohashes
  // (see SwarmScrape.queueDhtScrape for `replace` and `append`).
  queueDhtScrape(infohashes, options = undefined) {
    this.#swarm.queueDhtScrape(infohashes, options);
  }

  getEntry(repo) {
    return this.#magnets.getEntry(repo);
  }

  searchPage(options = undefined) {
    return this.#magnets.searchPage(options);
  }

  search(options = undefined) {
    return this.#magnets.search(options);
  }

  // 100% local + P2P lookup: reads strictly from the BitTorrent-synced magnet index and
  // in-memory Mainline DHT BEP-33 scrape cache. Never makes HTTP requests to pirateface.co.
  lookupRepo(repo) {
    return this.#magnets.lookupRepo(repo);
  }

  // Syncs the weekly magnet-index torrent directly over BitTorrent Mainline DHT into
  // `<dataDir>/pirateface-index/shards/` with zero HTTP API calls.
  syncIndex(options = undefined) {
    return this.#magnets.sync(options);
  }

  // Downloads a PirateFace model (by `repo`) OR any raw `magnet:?` URI via native BitTorrent
  // directly into `models_dir`, verifies SHA-256 checksums, and seeds it automatically.
  download(options = undefined) {
    return this.#downloads.download(options);
  }

  cancel(id) {
    return this.#downloads.cancel(id);
  }

  dismiss(id) {
    return this.#downloads.dismiss(id);
  }

  // Zero-copy BitTorrent seeding of a verified local model (see TorrentSeeds.seedLocalModel).
  seedLocalModel(target = undefined) {
    return this.#seeds.seedLocalModel(target);
  }

  stopSeedByPath(targetPath) {
    if (!targetPath) return;
    const norm = resolve(targetPath);
    this.#seeds.stopUnder(norm);
    this.#downloads.dismissUnder(norm);
  }

  seedStatusFor(repo, localPath = null) {
    return this.#seeds.statusFor(repo, localPath);
  }

  // Reconciles active BitTorrent seeds with current sharing/privacy settings & local library models.
  async syncSeeding(localModels = []) {
    if (this.#closed || !this.#maySeed()) {
      this.#throttles.destroyAll();
      this.#seeds.stopAll();
      return;
    }
    this.#seeds.sync(localModels);
  }

  async close() {
    this.#closed = true;
    await this.#swarm.stop();
    this.#throttles.destroyAll();
    this.#seeds.stopAll();
    this.#downloads.releaseAll();
    await this.#swarm.destroyDht();
    await this.#webSeed.close();
    await this.#client.destroy();
  }
}
