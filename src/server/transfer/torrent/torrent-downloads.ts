// Downloading a model over BitTorrent (a repository of the magnet index, or any pasted magnet)
// into `models_dir`: Hugging Face attached as a web-seed, only allowlisted static files selected,
// staged under `.pirateface-staging/`, contained, and moved into place when complete.
import { mkdir, rename, rm } from 'node:fs/promises';
import { basename, join, resolve } from 'node:path';

import { isRepoId } from '../../models/hf-snapshot.ts';
import { isSafeTorrentModelFile, safeModelDirName, safeModelFileName } from '../file-safety.ts';
import { hubDigestsFor, verifyAgainstHub } from './hub-verification.ts';
import { HEX_40, normalizeInfohash, parseRawMagnet } from './magnet-links.ts';
import { hfWebSeedUrl } from './web-seed.ts';
import { log } from '../../core/logger.ts';

const PROGRESS_EMIT_MS = 250;

// A BitTorrent download of a model, as it is kept while it runs.
export interface TorrentJob {
  id: string;
  repo: string | null;
  name: string;
  infohash: string | null;
  magnet: string | null;
  status: string;
  total_bytes: number;
  received_bytes: number;
  rate_bps: number;
  upload_bps: number;
  peers: number;
  seeders: number | null;
  leechers: number | null;
  files_done: number;
  files_total: number;
  saved_path: string | null;
  error: string | null;
  started_at: number;
  stageDir: string;
  torrent: any;
  lastEmit: number;
  // The Hugging Face web seed added to the torrent, when there is one.
  hf_webseed?: string;
  // The torrent's files that are downloaded, once its metadata named them.
  selectedFiles?: any[];
  // 'huggingface' once every file matched the hub's digests.
  verified?: string;
}

export class TorrentDownloads {
  #modelsDirFn;
  #client;
  #throttles;
  #webSeed;
  #hubUrl;
  #lookupRepo;
  #maySeed;
  #seed;
  #onModelReady;
  #isPrivacyRelayOnly;
  #isClosed;
  #emitChanged;
  #fileDigests;
  #downloads = new Map<string, TorrentJob>(); // id -> job

  // `lookupRepo(repo)` finds a repository in the magnet index; `seed(target)` starts seeding a
  // finished download; `onModelReady({ model_id, path, repo })` is told of every model saved.
  // `fileDigests(repo, { revision, hubUrl })` is what the hub says the repository holds
  // (`listHfFileDigests`), which every download naming a repository is checked against.
  constructor({ modelsDir, client, throttles, webSeed, hubUrl, lookupRepo, maySeed, seed, onModelReady, isPrivacyRelayOnly, isClosed, emitChanged, fileDigests }) {
    this.#modelsDirFn = modelsDir;
    this.#client = client;
    this.#throttles = throttles;
    this.#webSeed = webSeed;
    this.#hubUrl = hubUrl;
    this.#lookupRepo = lookupRepo;
    this.#maySeed = maySeed;
    this.#seed = seed;
    this.#onModelReady = onModelReady;
    this.#isPrivacyRelayOnly = isPrivacyRelayOnly;
    this.#isClosed = isClosed;
    this.#emitChanged = emitChanged;
    this.#fileDigests = fileDigests;
  }

  list() {
    return [...this.#downloads.values()].map(job => {
      const limit = this.#throttles.limitFor([job.repo, job.name, job.infohash]);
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
        // 'huggingface' once every file matched the hub's digests; null when only BitTorrent's
        // piece hashes checked it (a magnet that names no repository).
        verified: job.verified ?? null,
        error: job.error,
        started_at: job.started_at,
      };
    });
  }

  // A download's job learns the swarm's latest count of its torrent.
  noteCount(infohash, seeders, leechers) {
    for (const job of this.#downloads.values()) {
      if (job.infohash === infohash) {
        job.seeders = seeders;
        job.leechers = leechers;
      }
    }
  }

  syncLimits() {
    for (const job of this.#downloads.values()) {
      if (job.torrent) this.#throttles.apply(job.torrent, [job.repo, job.name, job.infohash]);
    }
  }

  // Downloads a PirateFace model (by `repo`) OR any raw `magnet:?` URI via native BitTorrent
  // directly into `models_dir`, and seeds it automatically. A download that names a repository is
  // checked file by file against Hugging Face's digests at the commit the index pins
  // (hub-verification.ts); a pasted magnet alone is only checked by BitTorrent's piece hashes.
  async download({ repo = null, magnet = null, filename = null } = {}) {
    if (this.#isClosed()) throw new Error('PirateFace manager is closed');
    if (this.#isPrivacyRelayOnly()) {
      throw new Error('BitTorrent downloads are disabled in Relay-Only privacy mode (BitTorrent exposes your IP to swarm peers). Disable Relay-Only mode in Settings → Privacy to download via BitTorrent.');
    }
    let sourceInput = null;
    let infohash = null;
    let displayName = null;
    let resolvedRepo = null;
    let resolvedRevision = 'main';
    let initialSeeders = null;
    let initialLeechers = null;

    if (magnet) {
      const parsed = parseRawMagnet(magnet);
      if (!parsed) throw new Error('Invalid magnet link — must start with magnet:?xt=urn:btih:...');
      sourceInput = parsed.magnet;
      infohash = parsed.infohash;
      displayName = repo || parsed.name;
      if (repo && isRepoId(repo)) {
        resolvedRepo = repo;
        // The commit to verify against is the one the index pins for this very torrent.
        const info = await this.#lookupRepo(repo);
        const indexed = info && (normalizeInfohash(info.infohash) || parseRawMagnet(info.magnet || '')?.infohash);
        if (indexed === infohash && info.revision && HEX_40.test(info.revision)) resolvedRevision = info.revision.toLowerCase();
      }
    } else if (repo) {
      const clean = String(repo).trim();
      if (!isRepoId(clean)) throw new Error(`Invalid repository id: ${clean}`);
      resolvedRepo = clean;
      displayName = clean;
      const info = await this.#lookupRepo(clean);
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
      return this.list().find(d => d.model_id === jobId);
    }

    // Asked before anything is downloaded: a repository the hub cannot vouch for is not fetched.
    const digests = resolvedRepo
      ? await hubDigestsFor(resolvedRepo, resolvedRevision, { hubUrl: this.#hubUrl, fileDigests: this.#fileDigests })
      : null;

    const modelsDir = this.#modelsDirFn();
    await mkdir(modelsDir, { recursive: true });
    const stageDir = join(modelsDir, '.pirateface-staging', safeModelDirName(resolvedRepo || displayName || infohash, infohash || 'magnet'));
    await mkdir(stageDir, { recursive: true });

    const job: TorrentJob = {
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
    this.#emitChanged();

    const emitThrottled = (force = false) => {
      const now = Date.now();
      if (force || now - job.lastEmit >= PROGRESS_EMIT_MS) {
        job.lastEmit = now;
        this.#emitChanged();
      }
    };

    const client = await this.#client.ensure();
    const proxyOrigin = resolvedRepo ? await this.#webSeed.ensure().catch(() => null) : null;
    const torrent = client.add(sourceInput, {
      path: stageDir,
      destroyStoreOnDestroy: false,
    });
    job.torrent = torrent;
    await this.#throttles.attach(torrent, [resolvedRepo, job.name, infohash]);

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
        // (prevents zip-slip / `../../../../server/` / symlink-escape payloads from escaping `models_dir`).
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

        // Every file against the hub's digests, when the download names a repository.
        if (digests) {
          await verifyAgainstHub(files, {
            digests,
            repo: resolvedRepo,
            torrentName: torrent.name,
            stagedPathOf: f => safeStageFile(f.path),
          });
          job.verified = 'huggingface';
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
          this.#seed({ repo: resolvedRepo, path: savedPath, torrentSource: sourceInput }).catch(() => {});
        }
        if (this.#onModelReady) {
          Promise.resolve(this.#onModelReady({ model_id: job.id, path: savedPath, repo: resolvedRepo })).catch(err => {
            log.warn('[pirateface] post-download library scan failed:', err?.message || err);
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

    return this.list().find(d => d.model_id === jobId);
  }

  cancel(id) {
    const job = this.#downloads.get(id);
    if (!job) return false;
    job.status = 'canceled';
    job.rate_bps = 0;
    job.upload_bps = 0;
    if (job.torrent && this.#client.current) {
      this.#throttles.destroy(job.torrent);
      try {
        this.#client.current.remove(job.torrent, { destroyStore: true });
      } catch {}
      job.torrent = null;
    }
    if (job.stageDir) {
      rm(job.stageDir, { recursive: true, force: true }).catch(() => {});
    }
    this.#emitChanged();
    return true;
  }

  dismiss(id) {
    const job = this.#downloads.get(id);
    if (!job) return false;
    if (['metadata', 'downloading', 'verifying', 'seeding'].includes(job.status)) {
      this.cancel(id);
    }
    this.#downloads.delete(id);
    this.#emitChanged();
    return true;
  }

  // Dismisses every download saved at or under `norm` (a resolved path).
  dismissUnder(norm) {
    for (const [id, job] of [...this.#downloads.entries()]) {
      const saved = job.saved_path ? resolve(job.saved_path) : '';
      if (saved === norm || saved.startsWith(`${norm}/`) || saved.startsWith(`${norm}\\`)) {
        this.dismiss(id);
      }
    }
  }

  // Lets go of every download's torrent when the index closes.
  releaseAll() {
    for (const job of this.#downloads.values()) {
      if (job.torrent && this.#client.current) {
        try { this.#client.current.remove(job.torrent, { destroyStore: false }); } catch {}
      }
      job.torrent = null;
    }
  }
}
