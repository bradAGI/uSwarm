// The model files this node holds and fetches: downloads from peers, BitTorrent and Hugging Face,
// the local models found on disk, and deleting what lies in the models folder.
import { readdir, realpath, rm } from 'node:fs/promises';
import { basename, isAbsolute, join, relative, resolve, sep } from 'node:path';

import { listHfRepoFiles, validateRevision } from '../../models/hf-download.ts';
import { isRepoId } from '../../models/hf-snapshot.ts';
import { allowsSharing } from '../../models/licenses.ts';
import { TransferError } from '../../transfer/model-transfers.ts';
import { discoverLocalModels } from '../../models/local-models.ts';
import { MODEL_ID_PATTERN } from '../model-id-pattern.ts';
import { allowsLiveDht } from '../../transfer/torrent/allows-live-dht.ts';
import { log } from '../../core/logger.ts';

// The model files this node holds and fetches: P2P downloads from peers over iroh QUIC, Hugging
// Face pulls (swarm first, then BitTorrent with a web seed, then HTTPS), BitTorrent downloads
// through `torrentIndex`, starting a GGUF once it is downloaded when asked to, and deleting what
// lies in the models folder. `state`, `refreshEngines`, `updateSettings` and
// `startManagedEngine` are the node's own; `changed` tells the page.
export class ModelLibraryService {
  #settings;
  #registry;
  #network;
  #licenses;
  #transfers;
  #library;
  #torrentIndex;
  #managedEngine;
  #hubUrl;
  #state;
  #refreshEngines;
  #updateSettings;
  #startManagedEngine;
  #changed;
  #autoStartDownloads = new Map();

  constructor({
    settings, registry, network, licenses, transfers, library, torrentIndex, managedEngine, hubUrl, state, refreshEngines, updateSettings, startManagedEngine, changed,
  }) {
    this.#settings = settings;
    this.#registry = registry;
    this.#network = network;
    this.#licenses = licenses;
    this.#transfers = transfers;
    this.#library = library;
    this.#torrentIndex = torrentIndex;
    this.#managedEngine = managedEngine;
    this.#hubUrl = hubUrl;
    this.#state = state;
    this.#refreshEngines = refreshEngines;
    this.#updateSettings = updateSettings;
    this.#startManagedEngine = startManagedEngine;
    this.#changed = changed;
  }

  async localModels() {
    return discoverLocalModels({ modelsDir: this.#transfers?.modelsDir() ?? null });
  }

  // Starts a verified multi-peer P2P download of a network model file over iroh QUIC.
  // When `allowHfFallback` is true and no Sidecar peer is sharing the files yet, falls back to
  // pulling the Hugging Face repository directly over HTTPS and seeding it to the swarm.
  async downloadModel(modelId, { allowHfFallback = false } = {}) {
    if (!this.#transfers) throw new TransferError(409, 'P2P model downloads are not enabled');
    if (typeof modelId !== 'string' || !MODEL_ID_PATTERN.test(modelId)) {
      throw new TransferError(400, 'model_id must be a 64-character hexadecimal model id');
    }
    let model = this.#network.models().find(candidate => candidate.model_id === modelId);
    const swarmCandidate = this.#network.swarmModels().find(candidate => candidate.model_id === modelId);
    if (!model && !swarmCandidate) throw new TransferError(404, 'No peer on the swarm advertises this model');

    // If no currently connected peer shares this model file yet, dial discovered swarm seeders / query DHT on demand.
    if (!this.#network.downloadPeers(modelId).length) {
      const { dialed, dht_queried: dhtQueried } = this.#network.dialSeedersFor(modelId);
      if (dialed > 0 || dhtQueried) {
        await this.#waitForDownloadPeer(modelId, 10_000);
        model = this.#network.models().find(candidate => candidate.model_id === modelId) ?? model;
      }
    }

    const chosen = model ?? swarmCandidate;
    if (!this.#network.downloadPeers(modelId).length && allowHfFallback) {
      let hfRepo = null;
      let hfRev = 'main';
      if (chosen.fingerprint?.kind === 'hf-revision' && typeof chosen.fingerprint.value === 'string') {
        const at = chosen.fingerprint.value.lastIndexOf('@');
        if (at > 0) {
          hfRepo = chosen.fingerprint.value.slice(0, at);
          hfRev = chosen.fingerprint.value.slice(at + 1);
        }
      } else if (isRepoId(chosen.repository)) {
        hfRepo = chosen.repository;
      }
      if (hfRepo) {
        await this.#transfers.startHfDownload({
          id: modelId,
          repo: hfRepo,
          revision: hfRev,
          hubUrl: this.#hubUrl,
          name: chosen.repository ?? chosen.declared_name ?? chosen.name,
        });
        return this.#state();
      }
    }

    if (!chosen.fingerprint?.kind) {
      throw new TransferError(400, 'Only verified models (.gguf, split .gguf, .rad, .safetensors, MLX snapshots, or LoRA adapters) can be downloaded P2P');
    }
    this.#transfers.startDownload({
      modelId: chosen.model_id,
      name: chosen.repository ?? chosen.declared_name ?? chosen.converted_from ?? chosen.name,
      format: chosen.format,
      fingerprint: chosen.fingerprint,
      fileBytes: chosen.file_bytes,
      getPeers: () => this.#network.downloadPeers(modelId),
    });
    return this.#state();
  }

  // Lists safe downloadable files in a Hugging Face repository for inspection / quantization selection,
  // enriched with live PirateFace BitTorrent availability when listed.
  async listHfFiles(repo, revision = 'main', { signal }: { signal?: AbortSignal } = {}) {
    const [hf, pf] = await Promise.all([
      listHfRepoFiles(repo, { revision, hubUrl: this.#hubUrl, signal }),
      this.#torrentIndex ? this.#torrentIndex.lookupRepo(repo).catch(() => null) : Promise.resolve(null),
    ]);
    if (pf?.infohash && allowsLiveDht(this.#settings, this.#torrentIndex)) {
      this.#torrentIndex.queueDhtScrape([pf.infohash]);
    }
    return { ...hf, pirateface: pf };
  }

  // Swarm-first Hugging Face pull: downloads over iroh QUIC P2P if a Sidecar peer already seeds this
  // repository/revision, otherwise pulls directly from Hugging Face over HTTPS into `models_dir`
  // (where ModelLibrary immediately hashes and seeds it P2P to the swarm).
  async pullFromHuggingFace({ repo, revision = 'main', file = null, autoStart = false, autoShare = false }: { repo?: string; revision?: string; file?: string | null; autoStart?: boolean; autoShare?: boolean } = {}) {
    if (!this.#transfers) throw new TransferError(409, 'Model downloads are not enabled');
    if (typeof repo !== 'string' || !isRepoId(repo.trim())) {
      throw new TransferError(400, 'Enter a Hugging Face repository id like org/model-name');
    }
    const cleanRepo = repo.trim();
    const cleanRev = validateRevision(revision);
    const cleanFile = typeof file === 'string' && file.trim() ? file.trim() : null;

    // Try Sidecar P2P swarm first whenever pulling a full bundle (or exact hf-revision).
    if (!cleanFile) {
      const lowerRepo = cleanRepo.toLowerCase();
      const exactRev = cleanRev !== 'main' ? `${lowerRepo}@${cleanRev}` : null;
      const matches = candidate => (exactRev
        ? candidate.fingerprint?.kind === 'hf-revision' && candidate.fingerprint.value === exactRev
        : candidate.repository?.toLowerCase() === lowerRepo);
      const connectedMatch = this.#network.models().find(m => m.downloadable && matches(m));
      const swarmMatch = connectedMatch ?? this.#network.swarmModels().find(matches);
      if (swarmMatch) {
        if (!this.#network.downloadPeers(swarmMatch.model_id).length) {
          const { dialed, dht_queried: dhtQueried } = this.#network.dialSeedersFor(swarmMatch.model_id);
          if (dialed > 0 || dhtQueried) await this.#waitForDownloadPeer(swarmMatch.model_id, 4_000);
        }
        if (this.#network.downloadPeers(swarmMatch.model_id).length && swarmMatch.fingerprint?.kind) {
          if (autoStart) this.#autoStartDownloads.set(swarmMatch.model_id, { share: Boolean(autoShare) });
          this.#transfers.startDownload({
            modelId: swarmMatch.model_id,
            name: swarmMatch.repository ?? swarmMatch.declared_name ?? cleanRepo,
            format: swarmMatch.format,
            fingerprint: swarmMatch.fingerprint,
            fileBytes: swarmMatch.file_bytes,
            getPeers: () => this.#network.downloadPeers(swarmMatch.model_id),
          });
          return { source: 'p2p', model_id: swarmMatch.model_id, state: this.#state() };
        }
      }
    }

    // Hybrid Public Default: when not in Relay-only privacy mode and the model is in PirateFace's
    // BitTorrent magnet index, pull via BitTorrent + direct Hugging Face HTTP web-seed (BEP-19)
    // so downloads swarm from BOTH BitTorrent peers and Hugging Face CDN, then auto-seed back!
    if (this.#torrentIndex && !this.#settings.get('privacy_relay_only') && cleanRev === 'main' && this.#torrentIndex.getEntry(cleanRepo)) {
      try {
        const dl = await this.#torrentIndex.download({ repo: cleanRepo, filename: cleanFile });
        if (autoStart && dl?.model_id) this.#autoStartDownloads.set(dl.model_id, { share: Boolean(autoShare) });
        return { source: 'pirateface', model_id: dl.model_id, state: this.#state() };
      } catch {
        // Fall through to direct Hugging Face HTTPS if magnet lookup fails.
      }
    }

    const id = `hf:${cleanRepo.toLowerCase()}@${cleanRev}${cleanFile ? `/${cleanFile}` : ''}`;
    if (autoStart) this.#autoStartDownloads.set(id, { share: Boolean(autoShare) });
    await this.#transfers.startHfDownload({
      id,
      repo: cleanRepo,
      revision: cleanRev,
      file: cleanFile,
      hubUrl: this.#hubUrl,
    });
    return { source: 'huggingface', model_id: id, state: this.#state() };
  }

  // Called when a download finishes: if the user asked for "Download & Run" on a GGUF, installs
  // llama-server if needed, starts the downloaded model, and shares it if its license allows.
  async onDownloadCompleted(dl) {
    const opts = this.#autoStartDownloads.get(dl?.model_id);
    if (!opts) return;
    this.#autoStartDownloads.delete(dl.model_id);
    if (!this.#managedEngine || typeof dl?.path !== 'string' || !dl.path.toLowerCase().endsWith('.gguf')) return;
    try {
      await this.#managedEngine.refresh();
      if (!this.#managedEngine.state().installed) {
        await this.#managedEngine.install();
      }
      await this.#startManagedEngine(dl.path);
      if (opts.share) {
        const runningUrl = this.#managedEngine.state().url;
        const models = this.#registry.models().filter(m => m.engine === runningUrl);
        const allow = models.filter(m => allowsSharing(this.#licenses(m))).map(m => m.name);
        if (allow.length) {
          const shared = [...new Set([...this.#settings.get('shared_models'), ...allow])];
          await this.#updateSettings({ shared_models: shared });
        }
      }
    } catch (err) {
      log.error('[managed-engine] auto-start after download failed:', err?.message || err);
    }
  }

  #waitForDownloadPeer(modelId, timeoutMs) {
    if (this.#network.downloadPeers(modelId).length) return Promise.resolve(true);
    return new Promise(resolve => {
      const done = found => {
        clearTimeout(timer);
        this.#network.off('changed', check);
        resolve(found);
      };
      const check = () => {
        if (this.#network.downloadPeers(modelId).length) done(true);
      };
      const timer = setTimeout(() => done(false), timeoutMs);
      timer.unref();
      this.#network.on('changed', check);
      check();
    });
  }

  findModel(query) {
    if (typeof query !== 'string' || !query.trim() || query.trim().length > 128) {
      throw new TransferError(400, 'Enter a model id or repository name to search for on the swarm');
    }
    const result = this.#network.findModel(query.trim());
    return { ...result, state: this.#state() };
  }

  // Returns the top-level file/folder inside `models_dir` that owns `model`'s weights, or null
  // for models served from external engines/folders outside Sidecar's managed `models_dir`.
  managedPathOf(model) {
    const modelsDir = this.#library?.modelsDir() ?? this.#transfers?.modelsDir() ?? null;
    if (!modelsDir || !model) return null;
    const root = resolve(modelsDir);
    const managed = this.#managedEngine?.state();
    const libEntry = model.model_id ? this.#library?.find(model.model_id) : null;
    const candidates = [
      typeof model.facts?.source === 'object' ? model.facts.source?.path : null,
      typeof model.facts?.source === 'object' ? model.facts.source?.paths?.[0] : null,
      model.facts?.path,
      typeof model.name === 'string' && isAbsolute(model.name) ? model.name : null,
      managed?.url && model.engine === managed.url ? managed.model_path : null,
      libEntry?.name ? join(root, libEntry.name) : null,
      model.seeded_only && model.name ? join(root, model.name) : null,
    ].filter(p => typeof p === 'string' && p.trim());
    for (const raw of candidates) {
      const abs = resolve(raw);
      const rel = relative(root, abs);
      if (!rel || rel.startsWith('..') || isAbsolute(rel)) continue;
      const top = rel.split(sep)[0];
      if (!top || top.startsWith('.')) continue;
      return join(root, top);
    }
    return null;
  }

  // Permanently deletes a downloaded/local model file or folder strictly inside `models_dir`.
  // Stops the built-in engine if it is serving that file, stops BitTorrent seeding, dismisses
  // matching download records, removes sibling split-GGUF shards if any, and rescans the library.
  async deleteLocalModel({ modelId = null, path = null } = {}) {
    const modelsDir = this.#library?.modelsDir() ?? this.#transfers?.modelsDir() ?? null;
    if (!modelsDir) throw new TransferError(409, 'Models folder is not configured');

    let candidatePath = typeof path === 'string' && path.trim() ? path.trim() : null;
    if (!candidatePath && typeof modelId === 'string' && modelId.trim()) {
      const id = modelId.trim();
      const found = this.#registry.models().find(m => m.model_id === id)
        ?? this.#library?.find(id)
        ?? null;
      if (found) candidatePath = this.managedPathOf(found);
      if (!candidatePath) {
        const dl = [...(this.#transfers?.list() ?? []), ...(this.#torrentIndex?.listDownloads() ?? [])]
          .find(d => d.model_id === id && d.path);
        if (dl?.path) candidatePath = dl.path;
      }
    }
    if (!candidatePath) {
      throw new TransferError(400, 'Only models saved inside µSwarm\'s models folder can be deleted here');
    }

    let realRoot;
    let realTarget;
    try {
      realRoot = await realpath(modelsDir);
      realTarget = await realpath(candidatePath);
    } catch {
      throw new TransferError(404, 'Model files were not found on disk');
    }

    const rel = relative(realRoot, realTarget);
    if (!rel || rel.startsWith('..') || isAbsolute(rel)) {
      throw new TransferError(403, 'Refused to delete files outside µSwarm\'s models folder');
    }
    const topSeg = rel.split(sep)[0];
    if (!topSeg || topSeg.startsWith('.')) {
      throw new TransferError(403, 'Refused to delete internal folder');
    }
    const deleteTarget = join(realRoot, topSeg);

    // Stop built-in llama-server first if it has this model file open.
    const runningPath = this.#managedEngine?.state()?.model_path;
    if (runningPath) {
      try {
        const realRunning = await realpath(runningPath);
        if (realRunning === deleteTarget || realRunning.startsWith(`${deleteTarget}${sep}`)) {
          await this.#managedEngine.stop();
        }
      } catch {
        if (resolve(runningPath) === deleteTarget || resolve(runningPath).startsWith(`${deleteTarget}${sep}`)) {
          await this.#managedEngine.stop();
        }
      }
    }

    this.#torrentIndex?.stopSeedByPath?.(deleteTarget);

    for (const dl of this.#transfers?.list() ?? []) {
      const dlPath = dl.path ? resolve(dl.path) : '';
      if ((modelId && dl.model_id === modelId) || dlPath === deleteTarget || dlPath.startsWith(`${deleteTarget}${sep}`)) {
        this.#transfers.dismiss(dl.model_id);
      }
    }

    // If deleting a split-GGUF shard sitting directly in models_dir, remove all sibling shards too.
    const shardMatch = /^(.+)-\d{5}-of-(\d{5})\.gguf$/i.exec(topSeg);
    if (shardMatch) {
      const prefix = shardMatch[1];
      const total = shardMatch[2];
      try {
        const siblings = await readdir(realRoot);
        const re = new RegExp(`^${prefix.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}-\\d{5}-of-${total}\\.gguf$`, 'i');
        for (const name of siblings) {
          if (re.test(name)) await rm(join(realRoot, name), { force: true });
        }
      } catch {}
    }

    await rm(deleteTarget, { recursive: true, force: true });

    await Promise.allSettled([
      this.#library?.scan(),
      this.#managedEngine?.refresh(),
      this.#refreshEngines(),
    ]);
    this.#changed();
    return { deleted: basename(deleteTarget), path: deleteTarget, state: this.#state() };
  }

  async syncPirateFace({ force = true } = {}) {
    if (!this.#torrentIndex) throw new TransferError(409, 'The BitTorrent engine is not enabled');
    const status = await this.#torrentIndex.syncIndex({ force });
    return { pirateface: status, state: this.#state() };
  }

  async downloadPirateFace({ repo = null, magnet = null, filename = null } = {}) {
    if (!this.#torrentIndex) throw new TransferError(409, 'The BitTorrent engine is not enabled');
    try {
      const download = await this.#torrentIndex.download({ repo, magnet, filename });
      return { source: 'pirateface', download, state: this.#state() };
    } catch (err) {
      throw new TransferError(400, err?.message || String(err));
    }
  }

  async cancelDownload(modelId) {
    if (typeof modelId !== 'string') throw new TransferError(400, 'model_id must be a string');
    if (modelId.startsWith('pf:') && this.#torrentIndex) {
      this.#torrentIndex.cancel(modelId);
      return this.#state();
    }
    if (!this.#transfers) throw new TransferError(409, 'P2P model downloads are not enabled');
    await this.#transfers.cancel(modelId);
    return this.#state();
  }

  dismissDownload(modelId) {
    if (typeof modelId !== 'string') throw new TransferError(400, 'model_id must be a string');
    if (modelId.startsWith('pf:') && this.#torrentIndex) {
      this.#torrentIndex.dismiss(modelId);
      return this.#state();
    }
    if (!this.#transfers) throw new TransferError(409, 'P2P model downloads are not enabled');
    this.#transfers.dismiss(modelId);
    return this.#state();
  }
}
