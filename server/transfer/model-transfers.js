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
import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { constants as fsConstants, createReadStream } from 'node:fs';
import { mkdir, open, readdir, readFile, rename, rm, stat, unlink, writeFile } from 'node:fs/promises';
import { basename, isAbsolute, join, relative, sep } from 'node:path';

import { executeHfDownload, listHfRepoFiles, planHfDownload } from '../models/hf-download.js';

const LENGTH_BYTES = 4;
const STATUS_OK = 0;
const STATUS_ERROR = 1;
const MAX_REQUEST_BYTES = 4096;
const MAX_MANIFEST_BYTES = 4 * 1024 * 1024;
const MAX_ERROR_BYTES = 512;
const MIB = 1024 * 1024;
export const MAX_PIECE_BYTES = 8 * MIB;
const MAX_PIECES = 16_384;
const MAX_BUNDLE_FILES = 256;
const MAX_METADATA_FILE_BYTES = 64 * MIB;
const MAX_SAFETENSORS_HEADER_BYTES = 16 * MIB;
const MAX_CACHED_MANIFESTS = 32;
const MAX_CONCURRENT_UPLOADS = 8;
const MAX_WORKERS_PER_PEER = 2;
const MAX_TOTAL_WORKERS = 6;
const STREAM_TIMEOUT_MS = 30_000;
const PROGRESS_EMIT_MS = 150;
const SHA256_HEX = /^[0-9a-f]{64}$/;
const HF_REVISION = /^[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?(?:\/[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?)?@[0-9a-f]{40}$/;
const OPEN_READ_FLAGS = fsConstants.O_RDONLY | (fsConstants.O_NONBLOCK ?? 0);

// Strict allowlist for MLX / HF safetensors snapshot files: weights, configs, tokenizers, cards, licenses only.
// Explicitly excludes executable code (.py, .sh, .so, .dylib) and pickle weights (.bin, .pt, .pth, .pkl).
const SAFE_BUNDLE_EXT = /\.(?:safetensors|json|txt|model|tiktoken|spm|jinja)$/i;
const SAFE_BUNDLE_DOC = /^(?:README\.md|LICENSE(?:\.[A-Za-z0-9]+)?|NOTICE(?:\.[A-Za-z0-9]+)?)$/;
const SAFE_FILENAME_CHARS = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

export function isSafeBundleFileName(name) {
  if (typeof name !== 'string' || !SAFE_FILENAME_CHARS.test(name)) return false;
  if (name.includes('..') || name.includes('/') || name.includes('\\')) return false;
  return SAFE_BUNDLE_EXT.test(name) || SAFE_BUNDLE_DOC.test(name);
}

export function isSafeGgufPartName(name) {
  if (typeof name !== 'string' || !SAFE_FILENAME_CHARS.test(name)) return false;
  if (name.includes('..') || name.includes('/') || name.includes('\\')) return false;
  return /\.gguf$/i.test(name);
}

export class TransferError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

const toBytes = buffer => Array.from(buffer);
const sha256Hex = buffer => createHash('sha256').update(buffer).digest('hex');

export function pieceSizeFor(size) {
  if (size <= 8 * 1024 * MIB) return 2 * MIB;
  if (size <= 16 * 1024 * MIB) return 4 * MIB;
  return MAX_PIECE_BYTES;
}

// A safe filename inside `modelsDir`, derived from the display name, fingerprint prefix, and format.
export function safeModelFileName(name, sha256, format) {
  const ext = format === 'rad' ? 'rad' : format === 'safetensors' ? 'safetensors' : 'gguf';
  const stripped = String(name || 'model')
    .replace(/\.(?:gguf|rad|safetensors)$/i, '')
    .replace(/[^A-Za-z0-9._-]+/g, '-')
    .replace(/^[.-]+|[.-]+$/g, '')
    .slice(0, 64) || 'model';
  return `${stripped}-${sha256.slice(0, 8)}.${ext}`;
}

// A safe directory name inside `modelsDir` for an MLX/HF snapshot, split GGUF, or local safetensors/LoRA bundle.
export function safeModelDirName(name, revision) {
  const commit = String(revision || '').split('@')[1]?.slice(0, 8) || String(revision || '').slice(0, 8) || 'snapshot';
  const stripped = String(name || 'model')
    .replace(/\.(?:gguf|rad|safetensors)$/i, '')
    .replace(/[^A-Za-z0-9._-]+/g, '-')
    .replace(/^[.-]+|[.-]+$/g, '')
    .slice(0, 64) || 'model';
  return `${stripped}-${commit}`;
}

function treeHashOf(files) {
  const hash = createHash('sha256');
  for (const file of files) hash.update(`${file.name}\0${file.size}\0${file.sha256}\n`);
  return hash.digest('hex');
}

// Exact same multi-file digest as ModelFacts.#fingerprintOf (`sha256-parts`).
function partsHashOf(files) {
  return createHash('sha256').update(files.map(f => f.sha256).join('\n')).digest('hex');
}

async function validateGgufMagic(path) {
  const file = await open(path, OPEN_READ_FLAGS);
  try {
    const buf = Buffer.alloc(4);
    const { bytesRead } = await file.read(buf, 0, 4, 0);
    if (bytesRead !== 4 || buf.toString('ascii') !== 'GGUF') {
      throw new Error('Downloaded GGUF shard does not start with GGUF magic');
    }
  } finally {
    await file.close();
  }
}

function assertInside(filePath, dir) {
  const rel = relative(dir, filePath);
  if (!rel || rel.split(sep)[0] === '..' || isAbsolute(rel)) {
    throw new TransferError(400, 'Destination path escapes the models folder');
  }
}

function withTimeout(promise, ms, signal, label) {
  if (signal?.aborted) return Promise.reject(new TransferError(499, 'Download canceled'));
  let timer;
  let onAbort;
  const race = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`${label} timed out`)), ms);
    timer.unref();
    if (signal) {
      onAbort = () => reject(new TransferError(499, 'Download canceled'));
      signal.addEventListener('abort', onAbort, { once: true });
    }
  });
  return Promise.race([promise, race]).finally(() => {
    clearTimeout(timer);
    if (signal && onAbort) signal.removeEventListener('abort', onAbort);
  });
}

async function readExact(recv, length, signal, label) {
  return Buffer.from(await withTimeout(recv.readExact(length), STREAM_TIMEOUT_MS, signal, label));
}

async function writeFrame(send, payload, signal) {
  const body = Buffer.isBuffer(payload) ? payload : Buffer.from(payload);
  const header = Buffer.alloc(LENGTH_BYTES);
  header.writeUInt32BE(body.length);
  await withTimeout(send.writeAll(toBytes(Buffer.concat([header, body]))), STREAM_TIMEOUT_MS, signal, 'stream write');
}

async function writeReply(send, status, payload) {
  const body = Buffer.isBuffer(payload) ? payload : Buffer.from(payload);
  const header = Buffer.alloc(1 + LENGTH_BYTES);
  header.writeUInt8(status, 0);
  header.writeUInt32BE(body.length, 1);
  await withTimeout(send.writeAll(toBytes(Buffer.concat([header, body]))), STREAM_TIMEOUT_MS, null, 'reply write');
  await send.finish().catch(() => {});
}

async function readReply(recv, maxBytes, signal) {
  const head = await readExact(recv, 1 + LENGTH_BYTES, signal, 'reply header');
  const status = head.readUInt8(0);
  const length = head.readUInt32BE(1);
  const limit = status === STATUS_OK ? maxBytes : MAX_ERROR_BYTES;
  if (length > limit) throw new Error(`Peer reply of ${length} bytes exceeds limit`);
  const body = length ? await readExact(recv, length, signal, 'reply body') : Buffer.alloc(0);
  if (status !== STATUS_OK) throw new Error(body.toString('utf8') || 'Peer refused file request');
  return body;
}

async function hashFile(path, signal) {
  return new Promise((resolve, reject) => {
    const hash = createHash('sha256');
    const stream = createReadStream(path);
    const onAbort = () => {
      stream.destroy();
      reject(new TransferError(499, 'Download canceled'));
    };
    if (signal?.aborted) return onAbort();
    signal?.addEventListener('abort', onAbort, { once: true });
    const cleanup = () => signal?.removeEventListener('abort', onAbort);
    stream.on('data', chunk => hash.update(chunk));
    stream.on('error', e => { cleanup(); reject(e); });
    stream.on('end', () => { cleanup(); resolve(hash.digest('hex')); });
  });
}

async function fileMatchesSha(path, expectedSha256) {
  try {
    const info = await stat(path);
    if (!info.isFile()) return false;
    return (await hashFile(path, null)) === expectedSha256;
  } catch (e) {
    if (e.code === 'ENOENT') return false;
    throw e;
  }
}

async function validateSafetensorsHeader(path, fileSize) {
  if (fileSize < 8) throw new Error('Invalid safetensors file (too short)');
  const file = await open(path, OPEN_READ_FLAGS);
  try {
    const lenBuf = Buffer.alloc(8);
    const { bytesRead } = await file.read(lenBuf, 0, 8, 0);
    if (bytesRead !== 8) throw new Error('Could not read safetensors header length');
    const headerLen = Number(lenBuf.readBigUInt64LE(0));
    if (!Number.isSafeInteger(headerLen) || headerLen <= 1 || headerLen > MAX_SAFETENSORS_HEADER_BYTES || 8 + headerLen > fileSize) {
      throw new Error('Invalid safetensors header length');
    }
    const headerBuf = Buffer.alloc(headerLen);
    let filled = 0;
    while (filled < headerLen) {
      const res = await file.read(headerBuf, filled, headerLen - filled, 8 + filled);
      if (res.bytesRead === 0) throw new Error('Unexpected end of safetensors header');
      filled += res.bytesRead;
    }
    const parsed = JSON.parse(headerBuf.toString('utf8'));
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error('Safetensors header is not a JSON object');
    }
  } finally {
    await file.close();
  }
}

// Emits `changed` whenever a download starts, progresses, finishes, or is dismissed.
export class ModelTransfers extends EventEmitter {
  #defaultDir;
  #settings;
  #manifests = new Map(); // filePath or dirPath -> cached manifest
  #downloads = new Map(); // modelId -> internal download record
  #uploads = 0;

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
  async serveStream(stream, resolveSource, firstHeader = null) {
    if (this.#uploads >= MAX_CONCURRENT_UPLOADS) {
      await writeReply(stream.send, STATUS_ERROR, 'Too many model file transfers in progress').catch(() => {});
      return;
    }
    this.#uploads++;
    try {
      const lenBuf = firstHeader ?? await readExact(stream.recv, LENGTH_BYTES, null, 'request header');
      const length = lenBuf.readUInt32BE(0);
      if (!length || length > MAX_REQUEST_BYTES) {
        await writeReply(stream.send, STATUS_ERROR, 'Invalid transfer request');
        return;
      }
      let req;
      try {
        req = JSON.parse((await readExact(stream.recv, length, null, 'request body')).toString('utf8'));
      } catch {
        await writeReply(stream.send, STATUS_ERROR, 'Malformed transfer request');
        return;
      }
      if (!req || typeof req !== 'object' || typeof req.model_id !== 'string') {
        await writeReply(stream.send, STATUS_ERROR, 'Missing model_id');
        return;
      }
      const served = resolveSource(req.model_id);
      if (!served) {
        await writeReply(stream.send, STATUS_ERROR, 'Model file is not shared here');
        return;
      }
      if (served.kind === 'dir') {
        await this.#serveDirRequest(stream, req, served);
        return;
      }
      if (served.kind === 'parts') {
        await this.#servePartsRequest(stream, req, served);
        return;
      }
      await this.#serveFileRequest(stream, req, served);
    } catch {
      await writeReply(stream.send, STATUS_ERROR, 'Transfer failed').catch(() => {});
    } finally {
      this.#uploads--;
      stream.recv.stop(0n).catch(() => {});
    }
  }

  async #serveFileRequest(stream, req, served) {
    if (req.op === 'manifest') {
      const manifest = await this.#fileManifestOf(served.filePath, served.sha256);
      await writeReply(stream.send, STATUS_OK, JSON.stringify({
        kind: 'file',
        sha256: manifest.sha256,
        size: manifest.size,
        piece_size: manifest.piece_size,
        pieces: manifest.pieces,
      }));
      return;
    }
    if (req.op === 'piece') {
      const manifest = await this.#fileManifestOf(served.filePath, served.sha256);
      const index = req.index;
      if (!Number.isInteger(index) || index < 0 || index >= manifest.pieces.length) {
        await writeReply(stream.send, STATUS_ERROR, 'Piece index out of range');
        return;
      }
      const offset = index * manifest.piece_size;
      const wanted = Math.min(manifest.piece_size, manifest.size - offset);
      const data = await this.#readPiece(served.filePath, offset, wanted);
      await writeReply(stream.send, STATUS_OK, data);
      return;
    }
    await writeReply(stream.send, STATUS_ERROR, 'Unknown transfer operation');
  }

  async #serveDirRequest(stream, req, served) {
    if (req.op === 'manifest') {
      const manifest = await this.#dirManifestOf(served.dirPath, served.revision);
      await writeReply(stream.send, STATUS_OK, JSON.stringify({
        kind: 'dir',
        revision: manifest.revision,
        tree_sha256: manifest.tree_sha256,
        total_size: manifest.total_size,
        piece_size: manifest.piece_size,
        files: manifest.files,
      }));
      return;
    }
    if (req.op === 'piece') {
      const manifest = await this.#dirManifestOf(served.dirPath, served.revision);
      if (typeof req.file !== 'string' || !isSafeBundleFileName(req.file)) {
        await writeReply(stream.send, STATUS_ERROR, 'Invalid snapshot file name');
        return;
      }
      const entry = manifest.byName.get(req.file);
      const index = req.index;
      if (!entry || !Number.isInteger(index) || index < 0 || index >= entry.pieces.length) {
        await writeReply(stream.send, STATUS_ERROR, 'Snapshot piece out of range');
        return;
      }
      const targetPath = join(served.dirPath, entry.name);
      assertInside(targetPath, served.dirPath);
      const offset = index * manifest.piece_size;
      const wanted = Math.min(manifest.piece_size, entry.size - offset);
      const data = wanted ? await this.#readPiece(targetPath, offset, wanted) : Buffer.alloc(0);
      await writeReply(stream.send, STATUS_OK, data);
      return;
    }
    await writeReply(stream.send, STATUS_ERROR, 'Unknown transfer operation');
  }

  async #servePartsRequest(stream, req, served) {
    if (req.op === 'manifest') {
      const manifest = await this.#partsManifestOf(served);
      await writeReply(stream.send, STATUS_OK, JSON.stringify({
        kind: 'parts',
        format: manifest.format,
        parts_sha256: manifest.parts_sha256,
        total_size: manifest.total_size,
        piece_size: manifest.piece_size,
        files: manifest.files,
      }));
      return;
    }
    if (req.op === 'piece') {
      const manifest = await this.#partsManifestOf(served);
      const validName = manifest.format === 'gguf' ? isSafeGgufPartName : isSafeBundleFileName;
      if (typeof req.file !== 'string' || !validName(req.file)) {
        await writeReply(stream.send, STATUS_ERROR, 'Invalid part file name');
        return;
      }
      const entry = manifest.byName.get(req.file);
      const index = req.index;
      if (!entry || !Number.isInteger(index) || index < 0 || index >= entry.pieces.length) {
        await writeReply(stream.send, STATUS_ERROR, 'Part piece out of range');
        return;
      }
      const offset = index * manifest.piece_size;
      const wanted = Math.min(manifest.piece_size, entry.size - offset);
      const data = wanted ? await this.#readPiece(entry.path, offset, wanted) : Buffer.alloc(0);
      await writeReply(stream.send, STATUS_OK, data);
      return;
    }
    await writeReply(stream.send, STATUS_ERROR, 'Unknown transfer operation');
  }

  // Starts (or resumes) a verified multi-peer P2P download for `modelId` over iroh QUIC.
  // Accepts `fingerprint: { kind: 'sha256' | 'sha256-parts' | 'hf-revision', value }` or legacy `sha256`.
  startDownload({ modelId, name, format, fingerprint = null, sha256 = null, fileBytes = null, getPeers }) {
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
    if (existing && (existing.status === 'downloading' || existing.status === 'verifying')) {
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
    };
    this.#downloads.set(modelId, record);
    this.emit('changed');
    const runner = kind === 'file'
      ? this.#runFileDownload(record, fileBytes, getPeers)
      : this.#runBundleDownload(record, getPeers);
    record.done = runner.catch(e => {
      if (record.controller.signal.aborted) {
        record.status = 'canceled';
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
  async startHfDownload({ id, repo, revision = 'main', file = null, hubUrl, name = null }) {
    const existing = this.#downloads.get(id);
    if (existing && (existing.status === 'downloading' || existing.status === 'verifying')) {
      throw new TransferError(409, 'This model is already downloading');
    }
    const listing = await listHfRepoFiles(repo, { revision, hubUrl });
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
    };
    this.#downloads.set(id, record);
    this.emit('changed');

    const emitProgress = this.#progressTracker(record);
    record.done = executeHfDownload({
      repo,
      revision: listing.revision,
      selectedFile: file,
      listing,
      plan,
      modelsDir: this.modelsDir(),
      hubUrl,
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
        record.status = 'canceled';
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

  async cancel(modelId) {
    const record = this.#downloads.get(modelId);
    if (!record || (record.status !== 'downloading' && record.status !== 'verifying')) {
      throw new TransferError(404, 'No active download for this model');
    }
    record.controller.abort();
    await record.done;
    // Clean up partial files/folders on explicit user cancellation.
    if (record.partPath) await rm(record.partPath, { recursive: true, force: true }).catch(() => {});
    if (record.metaPath) await unlink(record.metaPath).catch(() => {});
    return this.list();
  }

  dismiss(modelId) {
    const record = this.#downloads.get(modelId);
    if (!record) return this.list();
    if (record.status === 'downloading' || record.status === 'verifying') {
      throw new TransferError(409, 'Cancel the download before dismissing it');
    }
    this.#downloads.delete(modelId);
    this.emit('changed');
    return this.list();
  }

  async close() {
    const active = [...this.#downloads.values()].filter(d => d.status === 'downloading' || d.status === 'verifying');
    for (const d of active) d.controller.abort();
    await Promise.allSettled(active.map(d => d.done));
  }

  // ---- Single-file download (.gguf / .rad) ----

  async #runFileDownload(record, expectedFileBytes, getPeers) {
    const { signal } = record.controller;
    const dir = this.modelsDir();
    await mkdir(dir, { recursive: true });
    const dest = join(dir, safeModelFileName(record.name, record.sha256, record.format));
    assertInside(dest, dir);
    const partPath = `${dest}.part`;
    const metaPath = `${dest}.part.json`;
    record.partPath = partPath;
    record.metaPath = metaPath;

    if (await fileMatchesSha(dest, record.sha256)) {
      const info = await stat(dest);
      record.downloadedBytes = info.size;
      record.totalBytes = info.size;
      record.status = 'completed';
      record.path = dest;
      record.activePeers = 0;
      record.bytesPerSecond = 0;
      this.emit('changed');
      return;
    }

    const badPeers = new Set();
    const manifest = await this.#fetchFileManifest(record.modelId, record.sha256, expectedFileBytes, getPeers, badPeers, signal);
    record.totalBytes = manifest.size;
    record.piecesTotal = manifest.pieces.length;

    const completed = new Set();
    try {
      const saved = JSON.parse(await readFile(metaPath, 'utf8'));
      const partStat = await stat(partPath);
      if (saved.sha256 === manifest.sha256 && saved.size === manifest.size
        && saved.piece_size === manifest.piece_size && Array.isArray(saved.done)
        && partStat.isFile() && partStat.size <= manifest.size) {
        for (const idx of saved.done) {
          if (Number.isInteger(idx) && idx >= 0 && idx < manifest.pieces.length) completed.add(idx);
        }
      }
    } catch {
      // Fresh download.
    }

    const pending = [];
    let resumedBytes = 0;
    for (let i = 0; i < manifest.pieces.length; i++) {
      if (completed.has(i)) resumedBytes += Math.min(manifest.piece_size, manifest.size - i * manifest.piece_size);
      else pending.push(i);
    }
    record.piecesDone = completed.size;
    record.downloadedBytes = resumedBytes;
    this.emit('changed');

    const file = await open(partPath, completed.size ? 'r+' : 'w', 0o644);
    const emitProgress = this.#progressTracker(record);
    const saveMeta = () => writeFile(metaPath, JSON.stringify({
      sha256: manifest.sha256,
      size: manifest.size,
      piece_size: manifest.piece_size,
      done: [...completed],
    }), { mode: 0o600 }).catch(() => {});

    try {
      await this.#runWorkers({
        record,
        pending,
        getPeers,
        badPeers,
        signal,
        worker: async (peer, index) => {
          const expectedSize = Math.min(manifest.piece_size, manifest.size - index * manifest.piece_size);
          const bytes = await this.#fetchPiece(peer, { op: 'piece', model_id: record.modelId, index }, expectedSize, signal);
          if (sha256Hex(bytes) !== manifest.pieces[index]) {
            badPeers.add(peer.remotePeerId);
            throw new Error(`Peer ${peer.remotePeerId.slice(0, 8)} sent a corrupted piece`);
          }
          await file.write(bytes, 0, bytes.length, index * manifest.piece_size);
          completed.add(index);
          record.piecesDone = completed.size;
          record.downloadedBytes += bytes.length;
          if (completed.size % 8 === 0) await saveMeta();
          emitProgress(bytes.length);
        },
      });
      await file.sync();
    } finally {
      await file.close();
      if (!signal.aborted && completed.size < manifest.pieces.length) await saveMeta();
    }

    record.status = 'verifying';
    record.activePeers = 0;
    record.bytesPerSecond = 0;
    this.emit('changed');
    const actualSha = await hashFile(partPath, signal);
    if (actualSha !== record.sha256) {
      await unlink(partPath).catch(() => {});
      await unlink(metaPath).catch(() => {});
      throw new Error('Downloaded file hash did not match the model fingerprint');
    }
    if (record.format === 'safetensors') {
      await validateSafetensorsHeader(partPath, manifest.size);
    }
    await rename(partPath, dest);
    await unlink(metaPath).catch(() => {});
    record.status = 'completed';
    record.path = dest;
    this.emit('changed');
  }

  // ---- Multi-file bundle download (HF/MLX/LoRA snapshots, split GGUFs, local safetensors/LoRA folders) ----

  async #runBundleDownload(record, getPeers) {
    const { signal } = record.controller;
    const baseDir = this.modelsDir();
    await mkdir(baseDir, { recursive: true });
    const dirId = record.kind === 'dir' ? record.revision : record.sha256;
    const destDir = join(baseDir, safeModelDirName(record.name, dirId));
    assertInside(destDir, baseDir);
    const partDir = `${destDir}.part`;
    const metaPath = `${destDir}.part.json`;
    record.partPath = partDir;
    record.metaPath = metaPath;

    const badPeers = new Set();
    const manifest = record.kind === 'dir'
      ? await this.#fetchDirManifest(record.modelId, record.revision, getPeers, badPeers, signal)
      : await this.#fetchPartsManifest(record.modelId, record.sha256, getPeers, badPeers, signal);
    const bundleDigest = record.kind === 'dir' ? manifest.tree_sha256 : manifest.parts_sha256;
    record.totalBytes = manifest.total_size;
    record.filesTotal = manifest.files.length;
    record.piecesTotal = manifest.files.reduce((sum, f) => sum + f.pieces.length, 0);

    // Already downloaded and verified on disk.
    if (await this.#dirMatchesManifest(destDir, manifest, signal)) {
      record.downloadedBytes = manifest.total_size;
      record.piecesDone = record.piecesTotal;
      record.status = 'completed';
      record.path = destDir;
      record.activePeers = 0;
      record.bytesPerSecond = 0;
      this.emit('changed');
      return;
    }

    await mkdir(partDir, { recursive: true });

    const completed = new Set(); // "fileIdx:pieceIdx"
    try {
      const saved = JSON.parse(await readFile(metaPath, 'utf8'));
      if (saved.kind === record.kind && saved.digest === bundleDigest
        && saved.piece_size === manifest.piece_size && Array.isArray(saved.done)) {
        for (const key of saved.done) {
          if (typeof key === 'string') completed.add(key);
        }
      }
    } catch {
      // Fresh bundle download.
    }

    const pending = [];
    let resumedBytes = 0;
    for (let fIdx = 0; fIdx < manifest.files.length; fIdx++) {
      const f = manifest.files[fIdx];
      const fPath = join(partDir, f.name);
      assertInside(fPath, partDir);
      // Verify file exists if resuming pieces for it; otherwise drop stale resume keys for this file.
      let exists = false;
      try {
        exists = (await stat(fPath)).isFile();
      } catch {
        exists = false;
      }
      for (let pIdx = 0; pIdx < f.pieces.length; pIdx++) {
        const key = `${fIdx}:${pIdx}`;
        const pieceBytes = Math.min(manifest.piece_size, f.size - pIdx * manifest.piece_size);
        if (exists && completed.has(key)) {
          resumedBytes += pieceBytes;
        } else {
          completed.delete(key);
          pending.push({ fIdx, pIdx, key, file: f, pieceBytes });
        }
      }
    }
    record.piecesDone = completed.size;
    record.downloadedBytes = resumedBytes;
    this.emit('changed');

    // Open handles on demand per file and close all in finally.
    const handles = new Map();
    const handleFor = async (fIdx, fName) => {
      let h = handles.get(fIdx);
      if (h) return h;
      const target = join(partDir, fName);
      assertInside(target, partDir);
      let exists = false;
      try { exists = (await stat(target)).isFile(); } catch { exists = false; }
      h = await open(target, exists ? 'r+' : 'w', 0o644);
      handles.set(fIdx, h);
      return h;
    };

    const emitProgress = this.#progressTracker(record);
    const saveMeta = () => writeFile(metaPath, JSON.stringify({
      kind: record.kind,
      digest: bundleDigest,
      piece_size: manifest.piece_size,
      done: [...completed],
    }), { mode: 0o600 }).catch(() => {});

    try {
      await this.#runWorkers({
        record,
        pending,
        getPeers,
        badPeers,
        signal,
        worker: async (peer, task) => {
          const { fIdx, pIdx, key, file: entry, pieceBytes } = task;
          const bytes = pieceBytes === 0
            ? Buffer.alloc(0)
            : await this.#fetchPiece(peer, { op: 'piece', model_id: record.modelId, file: entry.name, index: pIdx }, pieceBytes, signal);
          if (sha256Hex(bytes) !== entry.pieces[pIdx]) {
            badPeers.add(peer.remotePeerId);
            throw new Error(`Peer ${peer.remotePeerId.slice(0, 8)} sent a corrupted snapshot piece`);
          }
          const h = await handleFor(fIdx, entry.name);
          if (bytes.length > 0) await h.write(bytes, 0, bytes.length, pIdx * manifest.piece_size);
          completed.add(key);
          record.piecesDone = completed.size;
          record.downloadedBytes += bytes.length;
          if (completed.size % 8 === 0) await saveMeta();
          emitProgress(bytes.length);
        },
      });
      for (const h of handles.values()) await h.sync();
    } finally {
      for (const h of handles.values()) await h.close().catch(() => {});
      if (!signal.aborted && completed.size < record.piecesTotal) await saveMeta();
    }

    // Verify every file's SHA-256, config.json syntax, and safetensors headers before promoting the folder.
    record.status = 'verifying';
    record.activePeers = 0;
    record.bytesPerSecond = 0;
    this.emit('changed');

    for (const entry of manifest.files) {
      const target = join(partDir, entry.name);
      assertInside(target, partDir);
      const info = await stat(target);
      if (!info.isFile() || info.size !== entry.size || (await hashFile(target, signal)) !== entry.sha256) {
        await rm(partDir, { recursive: true, force: true }).catch(() => {});
        await unlink(metaPath).catch(() => {});
        throw new Error(`Downloaded snapshot file ${entry.name} failed SHA-256 verification`);
      }
      if (entry.name === 'config.json' || entry.name === 'adapter_config.json') {
        const parsed = JSON.parse(await readFile(target, 'utf8'));
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          throw new Error(`Downloaded ${entry.name} is not a valid JSON object`);
        }
      } else if (entry.name.endsWith('.safetensors')) {
        await validateSafetensorsHeader(target, entry.size);
      } else if (entry.name.toLowerCase().endsWith('.gguf')) {
        await validateGgufMagic(target);
      }
    }

    // Replace any stale directory at destDir atomically.
    await rm(destDir, { recursive: true, force: true }).catch(() => {});
    await rename(partDir, destDir);
    await unlink(metaPath).catch(() => {});
    record.status = 'completed';
    record.path = destDir;
    this.emit('changed');
  }

  async #dirMatchesManifest(destDir, manifest, signal) {
    try {
      const info = await stat(destDir);
      if (!info.isDirectory()) return false;
      for (const entry of manifest.files) {
        const target = join(destDir, entry.name);
        assertInside(target, destDir);
        const fStat = await stat(target);
        if (!fStat.isFile() || fStat.size !== entry.size) return false;
        if ((await hashFile(target, signal)) !== entry.sha256) return false;
      }
      return true;
    } catch (e) {
      if (e.code === 'ENOENT' || e.code === 'ENOTDIR') return false;
      throw e;
    }
  }

  // ---- Shared parallel multi-peer worker loop ----

  #progressTracker(record) {
    let lastEmit = 0;
    let bytesWindow = 0;
    let windowStart = performance.now();
    return deltaBytes => {
      bytesWindow += deltaBytes;
      const now = performance.now();
      if (now - lastEmit < PROGRESS_EMIT_MS) return;
      const elapsedSec = Math.max(0.05, (now - windowStart) / 1000);
      record.bytesPerSecond = Math.round(bytesWindow / elapsedSec);
      if (now - windowStart > 2000) {
        bytesWindow = 0;
        windowStart = now;
      }
      lastEmit = now;
      this.emit('changed');
    };
  }

  async #runWorkers({ record, pending, getPeers, badPeers, signal, worker }) {
    let lastError = null;
    const peerLoad = new Map();
    const peerFailures = new Map();

    const pickPeer = () => {
      const candidates = getPeers().filter(p => !badPeers.has(p.remotePeerId) && (peerLoad.get(p.remotePeerId) ?? 0) < MAX_WORKERS_PER_PEER);
      if (!candidates.length) return null;
      candidates.sort((a, b) => (peerLoad.get(a.remotePeerId) ?? 0) - (peerLoad.get(b.remotePeerId) ?? 0));
      return candidates[0];
    };

    const activeWorkers = new Set();
    const schedule = () => {
      while (activeWorkers.size < MAX_TOTAL_WORKERS && pending.length > 0 && !signal.aborted) {
        const peer = pickPeer();
        if (!peer) break;
        const item = pending.shift();
        const pid = peer.remotePeerId;
        peerLoad.set(pid, (peerLoad.get(pid) ?? 0) + 1);
        record.activePeers = new Set([...peerLoad.entries()].filter(([, n]) => n > 0).map(([id]) => id)).size;
        const work = (async () => {
          try {
            await worker(peer, item);
            peerFailures.delete(pid);
          } catch (e) {
            if (signal.aborted) return;
            lastError = e;
            const fails = (peerFailures.get(pid) ?? 0) + 1;
            peerFailures.set(pid, fails);
            if (fails >= 3) badPeers.add(pid);
            pending.unshift(item);
          } finally {
            peerLoad.set(pid, Math.max(0, (peerLoad.get(pid) ?? 1) - 1));
            record.activePeers = new Set([...peerLoad.entries()].filter(([, n]) => n > 0).map(([id]) => id)).size;
            activeWorkers.delete(work);
          }
        })();
        activeWorkers.add(work);
      }
    };

    while ((pending.length > 0 || activeWorkers.size > 0) && !signal.aborted) {
      schedule();
      if (!activeWorkers.size) {
        throw lastError ?? new Error('All peers stopped serving this model');
      }
      await Promise.race(activeWorkers);
    }
    if (signal.aborted) throw new TransferError(499, 'Download canceled');
  }

  // ---- Manifest & piece RPC helpers ----

  async #fetchFileManifest(modelId, expectedSha256, expectedFileBytes, getPeers, badPeers, signal) {
    let lastError = null;
    for (const peer of getPeers()) {
      if (signal.aborted) throw new TransferError(499, 'Download canceled');
      if (badPeers.has(peer.remotePeerId)) continue;
      let stream = null;
      try {
        stream = await withTimeout(peer.link.openStream(), STREAM_TIMEOUT_MS, signal, 'open stream');
        await writeFrame(stream.send, JSON.stringify({ op: 'manifest', model_id: modelId }), signal);
        await stream.send.finish().catch(() => {});
        const body = await readReply(stream.recv, MAX_MANIFEST_BYTES, signal);
        const manifest = JSON.parse(body.toString('utf8'));
        const valid = manifest && typeof manifest === 'object'
          && (manifest.kind === undefined || manifest.kind === 'file')
          && manifest.sha256 === expectedSha256
          && Number.isSafeInteger(manifest.size) && manifest.size > 0
          && (!expectedFileBytes || manifest.size === expectedFileBytes)
          && Number.isSafeInteger(manifest.piece_size) && manifest.piece_size > 0 && manifest.piece_size <= MAX_PIECE_BYTES
          && Array.isArray(manifest.pieces)
          && manifest.pieces.length === Math.ceil(manifest.size / manifest.piece_size)
          && manifest.pieces.length <= MAX_PIECES
          && manifest.pieces.every(h => typeof h === 'string' && SHA256_HEX.test(h));
        if (!valid) {
          badPeers.add(peer.remotePeerId);
          throw new Error('Peer sent an invalid file manifest');
        }
        return manifest;
      } catch (e) {
        lastError = e;
        if (signal.aborted) throw e;
      } finally {
        stream?.recv.stop(0n).catch(() => {});
      }
    }
    throw lastError ?? new Error('No peer provided a valid file manifest');
  }

  async #fetchDirManifest(modelId, expectedRevision, getPeers, badPeers, signal) {
    let lastError = null;
    for (const peer of getPeers()) {
      if (signal.aborted) throw new TransferError(499, 'Download canceled');
      if (badPeers.has(peer.remotePeerId)) continue;
      let stream = null;
      try {
        stream = await withTimeout(peer.link.openStream(), STREAM_TIMEOUT_MS, signal, 'open stream');
        await writeFrame(stream.send, JSON.stringify({ op: 'manifest', model_id: modelId }), signal);
        await stream.send.finish().catch(() => {});
        const body = await readReply(stream.recv, MAX_MANIFEST_BYTES, signal);
        const manifest = JSON.parse(body.toString('utf8'));
        if (!this.#isValidDirManifest(manifest, expectedRevision)) {
          badPeers.add(peer.remotePeerId);
          throw new Error('Peer sent an invalid snapshot manifest');
        }
        return manifest;
      } catch (e) {
        lastError = e;
        if (signal.aborted) throw e;
      } finally {
        stream?.recv.stop(0n).catch(() => {});
      }
    }
    throw lastError ?? new Error('No peer provided a valid snapshot manifest');
  }

  #isValidDirManifest(manifest, expectedRevision) {
    if (!manifest || typeof manifest !== 'object' || manifest.kind !== 'dir') return false;
    if (manifest.revision !== expectedRevision) return false;
    if (!Number.isSafeInteger(manifest.piece_size) || manifest.piece_size <= 0 || manifest.piece_size > MAX_PIECE_BYTES) return false;
    if (!Array.isArray(manifest.files) || manifest.files.length === 0 || manifest.files.length > MAX_BUNDLE_FILES) return false;

    const seen = new Set();
    let totalSize = 0;
    let totalPieces = 0;
    let hasConfig = false;
    let hasWeights = false;

    for (const file of manifest.files) {
      if (!file || typeof file !== 'object') return false;
      if (!isSafeBundleFileName(file.name) || seen.has(file.name)) return false;
      seen.add(file.name);
      if (!Number.isSafeInteger(file.size) || file.size < 0) return false;
      if (!file.name.endsWith('.safetensors') && file.size > MAX_METADATA_FILE_BYTES) return false;
      if (typeof file.sha256 !== 'string' || !SHA256_HEX.test(file.sha256)) return false;
      const expectedPieces = file.size === 0 ? 1 : Math.ceil(file.size / manifest.piece_size);
      if (!Array.isArray(file.pieces) || file.pieces.length !== expectedPieces) return false;
      if (!file.pieces.every(h => typeof h === 'string' && SHA256_HEX.test(h))) return false;
      totalSize += file.size;
      totalPieces += file.pieces.length;
      if (file.name === 'config.json' || file.name === 'adapter_config.json') hasConfig = true;
      if (file.name.endsWith('.safetensors') && file.size > 0) hasWeights = true;
    }

    if (!hasConfig || !hasWeights || totalSize <= 0 || totalSize !== manifest.total_size || totalPieces > MAX_PIECES) return false;
    // Enforce sorted canonical order so tree_sha256 is deterministic across peers.
    const sorted = [...manifest.files].sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    for (let i = 0; i < sorted.length; i++) if (sorted[i] !== manifest.files[i]) return false;
    if (manifest.tree_sha256 !== treeHashOf(manifest.files)) return false;
    return true;
  }

  async #fetchPartsManifest(modelId, expectedPartsSha, getPeers, badPeers, signal) {
    let lastError = null;
    for (const peer of getPeers()) {
      if (signal.aborted) throw new TransferError(499, 'Download canceled');
      if (badPeers.has(peer.remotePeerId)) continue;
      let stream = null;
      try {
        stream = await withTimeout(peer.link.openStream(), STREAM_TIMEOUT_MS, signal, 'open stream');
        await writeFrame(stream.send, JSON.stringify({ op: 'manifest', model_id: modelId }), signal);
        await stream.send.finish().catch(() => {});
        const body = await readReply(stream.recv, MAX_MANIFEST_BYTES, signal);
        const manifest = JSON.parse(body.toString('utf8'));
        if (!this.#isValidPartsManifest(manifest, expectedPartsSha)) {
          badPeers.add(peer.remotePeerId);
          throw new Error('Peer sent an invalid multi-part manifest');
        }
        return manifest;
      } catch (e) {
        lastError = e;
        if (signal.aborted) throw e;
      } finally {
        stream?.recv.stop(0n).catch(() => {});
      }
    }
    throw lastError ?? new Error('No peer provided a valid multi-part manifest');
  }

  #isValidPartsManifest(manifest, expectedPartsSha) {
    if (!manifest || typeof manifest !== 'object' || manifest.kind !== 'parts') return false;
    if (manifest.format !== 'gguf' && manifest.format !== 'safetensors') return false;
    if (manifest.parts_sha256 !== expectedPartsSha) return false;
    if (!Number.isSafeInteger(manifest.piece_size) || manifest.piece_size <= 0 || manifest.piece_size > MAX_PIECE_BYTES) return false;
    if (!Array.isArray(manifest.files) || manifest.files.length < 2 || manifest.files.length > MAX_BUNDLE_FILES) return false;

    const validName = manifest.format === 'gguf' ? isSafeGgufPartName : isSafeBundleFileName;
    const seen = new Set();
    let totalSize = 0;
    let totalPieces = 0;
    let hasConfig = false;
    let hasWeights = false;

    for (const file of manifest.files) {
      if (!file || typeof file !== 'object') return false;
      if (!validName(file.name) || seen.has(file.name)) return false;
      seen.add(file.name);
      if (!Number.isSafeInteger(file.size) || file.size < 0) return false;
      if (manifest.format === 'gguf' && file.size <= 0) return false;
      if (manifest.format === 'safetensors' && !file.name.endsWith('.safetensors') && file.size > MAX_METADATA_FILE_BYTES) return false;
      if (typeof file.sha256 !== 'string' || !SHA256_HEX.test(file.sha256)) return false;
      const expectedPieces = file.size === 0 ? 1 : Math.ceil(file.size / manifest.piece_size);
      if (!Array.isArray(file.pieces) || file.pieces.length !== expectedPieces) return false;
      if (!file.pieces.every(h => typeof h === 'string' && SHA256_HEX.test(h))) return false;
      totalSize += file.size;
      totalPieces += file.pieces.length;
      if (file.name === 'config.json' || file.name === 'adapter_config.json') hasConfig = true;
      if (file.name.endsWith('.safetensors') && file.size > 0) hasWeights = true;
    }

    if (manifest.format === 'safetensors' && (!hasConfig || !hasWeights)) return false;
    if (totalSize <= 0 || totalSize !== manifest.total_size || totalPieces > MAX_PIECES) return false;
    if (partsHashOf(manifest.files) !== expectedPartsSha) return false;
    return true;
  }

  async #fetchPiece(peer, request, expectedSize, signal) {
    let stream = null;
    try {
      stream = await withTimeout(peer.link.openStream(), STREAM_TIMEOUT_MS, signal, 'open stream');
      await writeFrame(stream.send, JSON.stringify(request), signal);
      await stream.send.finish().catch(() => {});
      const data = await readReply(stream.recv, expectedSize, signal);
      if (data.length !== expectedSize) throw new Error(`Expected ${expectedSize} bytes, got ${data.length}`);
      return data;
    } finally {
      stream?.recv.stop(0n).catch(() => {});
    }
  }

  // ---- Seeder-side manifest building & disk reads ----

  async #hashFilePieces(filePath, size, pieceSize) {
    if (size === 0) {
      const empty = sha256Hex(Buffer.alloc(0));
      return { sha256: empty, pieces: [empty] };
    }
    const pieces = [];
    const whole = createHash('sha256');
    const file = await open(filePath, OPEN_READ_FLAGS);
    try {
      const buf = Buffer.allocUnsafe(Math.min(pieceSize, size));
      let offset = 0;
      while (offset < size) {
        const want = Math.min(pieceSize, size - offset);
        let filled = 0;
        while (filled < want) {
          const { bytesRead } = await file.read(buf, filled, want - filled, offset + filled);
          if (bytesRead === 0) throw new Error('Model file changed during read');
          filled += bytesRead;
        }
        const slice = buf.subarray(0, want);
        pieces.push(sha256Hex(slice));
        whole.update(slice);
        offset += want;
      }
    } finally {
      await file.close();
    }
    return { sha256: whole.digest('hex'), pieces };
  }

  async #fileManifestOf(filePath, expectedSha256) {
    const info = await stat(filePath);
    if (!info.isFile() || info.size <= 0) throw new Error('Model file is unreadable');
    const cached = this.#manifests.get(filePath);
    if (cached?.kind === 'file' && cached.size === info.size && cached.mtimeMs === info.mtimeMs && cached.sha256 === expectedSha256) {
      return cached;
    }
    const pieceSize = pieceSizeFor(info.size);
    const totalPieces = Math.ceil(info.size / pieceSize);
    if (totalPieces > MAX_PIECES) throw new Error('Model file exceeds maximum piece count');
    const { sha256, pieces } = await this.#hashFilePieces(filePath, info.size, pieceSize);
    if (sha256 !== expectedSha256) throw new Error('Local model file no longer matches its fingerprint');
    const manifest = { kind: 'file', size: info.size, mtimeMs: info.mtimeMs, sha256: expectedSha256, piece_size: pieceSize, pieces };
    this.#cacheManifest(filePath, manifest);
    return manifest;
  }

  async #dirManifestOf(dirPath, revision) {
    const entries = await readdir(dirPath);
    const candidates = [];
    for (const name of entries.sort()) {
      if (!isSafeBundleFileName(name)) continue;
      const target = join(dirPath, name);
      assertInside(target, dirPath);
      let info;
      try {
        info = await stat(target);
      } catch {
        continue;
      }
      if (!info.isFile()) continue;
      if (!name.endsWith('.safetensors') && info.size > MAX_METADATA_FILE_BYTES) continue;
      candidates.push({ name, target, size: info.size, mtimeMs: info.mtimeMs });
      if (candidates.length > MAX_BUNDLE_FILES) throw new Error('Snapshot exceeds maximum file count');
    }

    const hasConfig = candidates.some(c => c.name === 'config.json' || c.name === 'adapter_config.json');
    const hasWeights = candidates.some(c => c.name.endsWith('.safetensors') && c.size > 0);
    if (!hasConfig || !hasWeights) throw new Error('Snapshot folder is missing config.json/adapter_config.json or safetensors weights');

    const signature = candidates.map(c => `${c.name}:${c.size}:${c.mtimeMs}`).join('|');
    const cached = this.#manifests.get(dirPath);
    if (cached?.kind === 'dir' && cached.revision === revision && cached.signature === signature) {
      return cached;
    }

    const totalSize = candidates.reduce((sum, c) => sum + c.size, 0);
    const pieceSize = pieceSizeFor(totalSize);
    const totalPieces = candidates.reduce((sum, c) => sum + (c.size === 0 ? 1 : Math.ceil(c.size / pieceSize)), 0);
    if (totalPieces > MAX_PIECES) throw new Error('Snapshot exceeds maximum piece count');

    const files = [];
    const byName = new Map();
    for (const c of candidates) {
      const { sha256, pieces } = await this.#hashFilePieces(c.target, c.size, pieceSize);
      const item = { name: c.name, size: c.size, sha256, pieces };
      files.push(item);
      byName.set(c.name, item);
    }

    const manifest = {
      kind: 'dir',
      revision,
      signature,
      tree_sha256: treeHashOf(files),
      total_size: totalSize,
      piece_size: pieceSize,
      files,
      byName,
    };
    this.#cacheManifest(dirPath, manifest);
    return manifest;
  }

  async #partsManifestOf({ files: paths, format, partsSha256 }) {
    const validName = format === 'gguf' ? isSafeGgufPartName : isSafeBundleFileName;
    const candidates = [];
    const seen = new Set();
    for (const filePath of paths) {
      const name = basename(filePath);
      if (!validName(name) || seen.has(name)) throw new Error('Invalid or duplicate part filename');
      seen.add(name);
      const info = await stat(filePath);
      if (!info.isFile()) throw new Error('Part is not a regular file');
      if (format === 'safetensors' && !name.endsWith('.safetensors') && info.size > MAX_METADATA_FILE_BYTES) {
        throw new Error('Metadata file exceeds size limit');
      }
      candidates.push({ name, path: filePath, size: info.size, mtimeMs: info.mtimeMs });
      if (candidates.length > MAX_BUNDLE_FILES) throw new Error('Multi-part model exceeds maximum file count');
    }

    const signature = candidates.map(c => `${c.name}:${c.size}:${c.mtimeMs}`).join('|');
    const cacheKey = `parts:${partsSha256}`;
    const cached = this.#manifests.get(cacheKey);
    if (cached?.kind === 'parts' && cached.parts_sha256 === partsSha256 && cached.signature === signature) {
      return cached;
    }

    const totalSize = candidates.reduce((sum, c) => sum + c.size, 0);
    const pieceSize = pieceSizeFor(totalSize);
    const totalPieces = candidates.reduce((sum, c) => sum + (c.size === 0 ? 1 : Math.ceil(c.size / pieceSize)), 0);
    if (totalPieces > MAX_PIECES) throw new Error('Multi-part model exceeds maximum piece count');

    const files = [];
    const byName = new Map();
    for (const c of candidates) {
      const { sha256, pieces } = await this.#hashFilePieces(c.path, c.size, pieceSize);
      const item = { name: c.name, size: c.size, sha256, pieces };
      files.push(item);
      byName.set(c.name, { ...item, path: c.path });
    }
    if (partsHashOf(files) !== partsSha256) {
      throw new Error('Local multi-part model no longer matches its fingerprint');
    }

    const manifest = {
      kind: 'parts',
      format,
      parts_sha256: partsSha256,
      signature,
      total_size: totalSize,
      piece_size: pieceSize,
      files,
      byName,
    };
    this.#cacheManifest(cacheKey, manifest);
    return manifest;
  }

  #cacheManifest(key, manifest) {
    this.#manifests.delete(key);
    this.#manifests.set(key, manifest);
    if (this.#manifests.size > MAX_CACHED_MANIFESTS) this.#manifests.delete(this.#manifests.keys().next().value);
  }

  async #readPiece(filePath, offset, length) {
    const file = await open(filePath, OPEN_READ_FLAGS);
    try {
      const info = await file.stat();
      if (!info.isFile() || offset + length > info.size) throw new Error('Piece out of bounds');
      const buf = Buffer.allocUnsafe(length);
      let filled = 0;
      while (filled < length) {
        const { bytesRead } = await file.read(buf, filled, length - filled, offset + filled);
        if (bytesRead === 0) throw new Error('Unexpected end of model file');
        filled += bytesRead;
      }
      return buf;
    } finally {
      await file.close();
    }
  }
}
