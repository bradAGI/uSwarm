// Direct peer-to-peer model downloads over secondary iroh QUIC streams.
//
// Supports both:
//   - Single-file verified models (`sha256` fingerprint: `.gguf`, `.rad`), and
//   - Multi-file Hugging Face / MLX safetensors snapshot folders (`hf-revision` fingerprint).
//
// Files travel in fixed-size raw binary pieces (2-8 MiB) on dedicated bidirectional QUIC
// streams opened on already-authenticated peer links, so bulk weight transfers never block
// chat inference on the control stream. Every piece is verified against its SHA-256 hash
// before being written, every file is verified whole before finalizing, and snapshot folders
// enforce a strict static-file allowlist (never executable scripts or pickle checkpoints).
//
// This class keeps the download records and their events. The stream framing is
// `src/server/transfer/peer/transfer-protocol.ts`, manifests `src/server/transfer/peer/transfer-manifests.ts`, serving peers
// `src/server/transfer/peer/transfer-server.ts`, asking them `src/server/transfer/peer/transfer-client.ts`, the downloads
// `src/server/transfer/peer/file-download.ts` and `src/server/transfer/peer/snapshot-transfer.ts`, and the file rules `file-safety.ts`.
import { EventEmitter } from 'node:events';
import { rm, unlink } from 'node:fs/promises';

import { PAUSED, executeHfDownload, listHfRepoFiles, planHfDownload } from '../models/hf-download.ts';
import { runFileDownload } from './peer/file-download.ts';
import { progressTracker } from './peer/peer-workers.ts';
import { runBundleDownload } from './peer/snapshot-transfer.ts';
import { TransferServer } from './peer/transfer-server.ts';
import { SHA256_HEX } from './peer/transfer-manifests.ts';
import { TransferError } from './transfer-error.ts';

export { isSafeBundleFileName, isSafeGgufPartName, safeModelDirName, safeModelFileName } from './file-safety.ts';
export { MAX_PIECE_BYTES, pieceSizeFor } from './peer/transfer-manifests.ts';
export { TransferError } from './transfer-error.ts';

const HF_REVISION = /^[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?(?:\/[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?)?@[0-9a-f]{40}$/;

// What a download stopped by its controller ends as: `paused` (its partial files kept, to go on
// from) when it was paused, `canceled` otherwise.
const stoppedStatus = record => (record.controller.signal.reason === PAUSED ? 'paused' : 'canceled');
const isRunning = record => record.status === 'downloading' || record.status === 'verifying';

// Emits `changed` whenever a download starts, progresses, finishes, is paused, or is dismissed.
export class ModelTransfers extends EventEmitter {
  #defaultDir;
  #settings;
  #downloads = new Map(); // modelId -> internal download record
  #server = new TransferServer();

  constructor({ defaultDir, settings }) {
    super();
    this.#defaultDir = defaultDir;
    this.#settings = settings;
  }

  // Where P2P-downloaded model files and snapshot folders are saved on this machine.
  modelsDir() {
    return this.#settings.get('models_dir') || this.#defaultDir;
  }

  // Public state snapshot for `/api/state` and SSE pushes.
  list() {
    return [...this.#downloads.values()].map(d => ({
      model_id: d.modelId,
      name: d.name,
      kind: d.kind,
      source: d.source ?? 'p2p',
      sha256: d.sha256,
      revision: d.revision,
      format: d.format,
      status: d.status,
      downloaded_bytes: d.downloadedBytes,
      total_bytes: d.totalBytes,
      pieces_done: d.piecesDone,
      pieces_total: d.piecesTotal,
      files_total: d.filesTotal,
      peers: d.activePeers,
      bytes_per_second: d.bytesPerSecond,
      path: d.path,
      error: d.error,
      started_at: d.startedAt,
    }));
  }

  // Handles one inbound secondary QUIC stream from an authenticated peer asking for a
  // manifest or a raw binary piece of a shared local model file or HF/MLX snapshot folder.
  // `resolveSource(modelId)` returns `{ kind: 'file', filePath, sha256 }` or `{ kind: 'dir', dirPath, revision }` or null.
  serveStream(stream, resolveSource, firstHeader = null) {
    return this.#server.serveStream(stream, resolveSource, firstHeader);
  }

  // Immediately stops any in-flight model file upload streams.
  abortAll() {
    this.#server.abortAll();
  }

  // Starts (or resumes) a verified multi-peer P2P download for `modelId` over iroh QUIC.
  // Accepts `fingerprint: { kind: 'sha256' | 'sha256-parts' | 'hf-revision', value }` or legacy `sha256`.
  startDownload({ modelId, name, format, fingerprint = null, sha256 = null, fileBytes = null, expectedHfDigests = null, getPeers }) {
    const fp = fingerprint ?? (sha256 ? { kind: 'sha256', value: sha256 } : null);
    let kind;
    let fileSha = null;
    let revision = null;
    if (fp?.kind === 'sha256' && SHA256_HEX.test(fp.value ?? '')) {
      kind = 'file';
      fileSha = fp.value;
    } else if (fp?.kind === 'sha256-parts' && SHA256_HEX.test(fp.value ?? '')) {
      kind = 'parts';
      fileSha = fp.value;
    } else if (fp?.kind === 'hf-revision' && HF_REVISION.test(fp.value ?? '')) {
      kind = 'dir';
      revision = fp.value;
    } else {
      throw new TransferError(400, 'Only verified models (SHA-256, split parts, or Hugging Face revision) can be downloaded P2P');
    }

    const existing = this.#downloads.get(modelId);
    if (existing && isRunning(existing)) {
      throw new TransferError(409, 'This model is already downloading');
    }
    const peers = getPeers();
    if (!peers.length) {
      throw new TransferError(409, 'No connected peer is sharing this model for download');
    }
    const record = {
      modelId,
      name: name || modelId.slice(0, 12),
      kind,
      source: 'p2p',
      format: format || (kind === 'dir' ? 'safetensors' : 'gguf'),
      sha256: fileSha,
      revision,
      status: 'downloading',
      downloadedBytes: 0,
      totalBytes: fileBytes || 0,
      piecesDone: 0,
      piecesTotal: 0,
      filesTotal: kind === 'file' ? 1 : 0,
      activePeers: peers.length,
      bytesPerSecond: 0,
      path: null,
      error: null,
      startedAt: Date.now(),
      controller: new AbortController(),
      done: null,
      partPath: null,
      metaPath: null,
      expectedHfDigests,
      // How to start it again after a pause: the peer download goes on from the pieces it saved.
      restart: () => this.startDownload({ modelId, name, format, fingerprint, sha256, fileBytes, expectedHfDigests, getPeers }),
    };
    this.#downloads.set(modelId, record);
    this.emit('changed');
    const runner = kind === 'file'
      ? runFileDownload(record, fileBytes, getPeers, this.#downloadContext())
      : runBundleDownload(record, getPeers, this.#downloadContext());
    record.done = runner.catch(e => {
      if (record.controller.signal.aborted) {
        record.status = stoppedStatus(record);
        record.error = null;
      } else {
        record.status = 'failed';
        record.error = e.message;
      }
      record.activePeers = 0;
      record.bytesPerSecond = 0;
      this.emit('changed');
    });
    return this.list();
  }

  // Starts a zero-dependency verified HTTPS pull from Hugging Face into `models_dir`.
  // Validates repository/files synchronously so 400/403/404/409 errors surface immediately.
  // `token` is the owner's Hugging Face token, sent to the hub only, or null.
  async startHfDownload({ id, repo, revision = 'main', file = null, hubUrl, name = null, token = null }) {
    const existing = this.#downloads.get(id);
    if (existing && isRunning(existing)) {
      throw new TransferError(409, 'This model is already downloading');
    }
    const listing = await listHfRepoFiles(repo, { revision, hubUrl, token });
    const plan = planHfDownload(listing, file);
    const totalBytes = plan.files.reduce((sum, f) => sum + f.size, 0);

    const record = {
      modelId: id,
      name: name || (file ? `${repo}/${file}` : repo),
      kind: plan.mode,
      source: 'huggingface',
      format: plan.format,
      sha256: plan.mode === 'file' ? plan.files[0].sha256 : null,
      revision: listing.commit ? `${repo.toLowerCase()}@${listing.commit}` : null,
      status: 'downloading',
      downloadedBytes: 0,
      totalBytes,
      piecesDone: 0,
      piecesTotal: plan.files.length,
      filesTotal: plan.files.length,
      activePeers: 1,
      bytesPerSecond: 0,
      path: null,
      error: null,
      startedAt: Date.now(),
      controller: new AbortController(),
      done: null,
      partPath: null,
      metaPath: null,
      // How to start it again after a pause, at the same commit, with the token in force then:
      // the files go on from the bytes they hold.
      restart: ({ token: nextToken = token } = {}) => this.startHfDownload({ id, repo, revision: listing.commit ?? revision, file, hubUrl, name: record.name, token: nextToken }),
    };
    this.#downloads.set(id, record);
    this.emit('changed');

    const emitProgress = progressTracker(record, () => this.emit('changed'));
    record.done = executeHfDownload({
      repo,
      revision: listing.revision,
      selectedFile: file,
      listing,
      plan,
      modelsDir: this.modelsDir(),
      hubUrl,
      token,
      signal: record.controller.signal,
      onMeta: meta => {
        record.format = meta.format;
        record.kind = meta.kind;
        record.totalBytes = meta.totalBytes;
        record.filesTotal = meta.filesTotal;
        record.piecesTotal = meta.filesTotal;
        record.revision = meta.revision ?? record.revision;
        record.partPath = meta.partPath;
        this.emit('changed');
      },
      onProgress: bytes => {
        record.downloadedBytes += bytes;
        emitProgress(bytes);
      },
      // Bytes a paused download already held: counted as done, but not as speed.
      onResumed: bytes => {
        record.downloadedBytes += bytes;
        this.emit('changed');
      },
      onStage: stage => {
        record.status = stage;
        record.activePeers = 0;
        record.bytesPerSecond = 0;
        this.emit('changed');
      },
    }).then(dest => {
      record.status = 'completed';
      record.path = dest;
      record.piecesDone = record.filesTotal;
      if (record.totalBytes > 0) record.downloadedBytes = Math.max(record.downloadedBytes, record.totalBytes);
      record.activePeers = 0;
      record.bytesPerSecond = 0;
      this.emit('changed');
    }).catch(e => {
      if (record.controller.signal.aborted) {
        record.status = stoppedStatus(record);
        record.error = null;
      } else {
        record.status = 'failed';
        record.error = e.message;
      }
      record.activePeers = 0;
      record.bytesPerSecond = 0;
      this.emit('changed');
    });
    return this.list();
  }

  // Stops a download that is fetching and keeps what arrived (`paused`), for `resume`. One that is
  // already verifying is left to finish.
  async pause(modelId) {
    const record = this.#downloads.get(modelId);
    if (!record || record.status !== 'downloading') throw new TransferError(404, 'No download is fetching this model');
    record.controller.abort(PAUSED);
    await record.done;
    return this.list();
  }

  // Starts a paused download again from what it holds. `token` replaces the Hugging Face token it
  // was started with, so that one set meanwhile is used.
  async resume(modelId, { token = null } = {}) {
    const record = this.#downloads.get(modelId);
    if (!record || record.status !== 'paused') throw new TransferError(404, 'No paused download for this model');
    await record.restart({ token });
    return this.list();
  }

  async cancel(modelId) {
    const record = this.#downloads.get(modelId);
    if (!record || (!isRunning(record) && record.status !== 'paused')) {
      throw new TransferError(404, 'No active download for this model');
    }
    if (isRunning(record)) {
      record.controller.abort();
      await record.done;
      record.status = 'canceled';
    } else {
      record.status = 'canceled';
      this.emit('changed');
    }
    // Clean up partial files/folders on explicit user cancellation.
    if (record.partPath) await rm(record.partPath, { recursive: true, force: true }).catch(() => {});
    if (record.metaPath) await unlink(record.metaPath).catch(() => {});
    return this.list();
  }

  dismiss(modelId) {
    const record = this.#downloads.get(modelId);
    if (!record) return this.list();
    if (isRunning(record)) {
      throw new TransferError(409, 'Cancel the download before dismissing it');
    }
    this.#downloads.delete(modelId);
    this.emit('changed');
    return this.list();
  }

  // Downloads under way are paused, so that their partial files are there to go on from.
  async close() {
    const active = [...this.#downloads.values()].filter(isRunning);
    for (const d of active) d.controller.abort(PAUSED);
    await Promise.allSettled(active.map(d => d.done));
  }

  // What a peer download needs of this object: where models are saved, and how to say it changed.
  #downloadContext() {
    return { modelsDir: this.modelsDir(), emitChanged: () => this.emit('changed') };
  }
}
