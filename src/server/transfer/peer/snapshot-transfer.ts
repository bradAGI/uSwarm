// Downloading a multi-file model from peers into a folder of `modelsDir`: an HF/MLX/LoRA
// snapshot (`hf-revision`, kind `dir`), or a split GGUF or local safetensors/LoRA folder
// (`sha256-parts`, kind `parts`). Resumable through `<folder>.part/` and `<folder>.part.json`;
// the folder is promoted only once every file is verified.
import { mkdir, open, readFile, rename, stat, unlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { safeModelDirName } from '../file-safety.ts';
import { assertInside, refuseToReplace } from './disk-access.ts';
import { dirMatchesManifest, verifyBundleFiles } from './download-verification.ts';
import { progressTracker, runPeerWorkers } from './peer-workers.ts';
import { fetchDirManifest, fetchPartsManifest, fetchPiece } from './transfer-client.ts';
import { sha256Hex } from './transfer-manifests.ts';

// Runs the download of `record` (a ModelTransfers download record), calling `emitChanged`
// whenever the record changes.
export async function runBundleDownload(record, getPeers, { modelsDir: baseDir, emitChanged }) {
  const { signal } = record.controller;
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
    ? await fetchDirManifest(record.modelId, record.revision, getPeers, badPeers, signal, record.expectedHfDigests ?? null)
    : await fetchPartsManifest(record.modelId, record.sha256, getPeers, badPeers, signal);
  const bundleDigest = record.kind === 'dir' ? manifest.tree_sha256 : manifest.parts_sha256;
  record.totalBytes = manifest.total_size;
  record.filesTotal = manifest.files.length;
  record.piecesTotal = manifest.files.reduce((sum, f) => sum + f.pieces.length, 0);

  // Already downloaded and verified on disk.
  if (await dirMatchesManifest(destDir, manifest, signal)) {
    record.downloadedBytes = manifest.total_size;
    record.piecesDone = record.piecesTotal;
    record.status = 'completed';
    record.path = destDir;
    record.activePeers = 0;
    record.bytesPerSecond = 0;
    emitChanged();
    return;
  }
  // The name is made from what peers claim, so another download, or a folder of the owner's own,
  // can hold it already: what is there and differs is never replaced.
  await refuseToReplace(destDir);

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
  emitChanged();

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

  const emitProgress = progressTracker(record, emitChanged);
  const saveMeta = () => writeFile(metaPath, JSON.stringify({
    kind: record.kind,
    digest: bundleDigest,
    piece_size: manifest.piece_size,
    done: [...completed],
  }), { mode: 0o600 }).catch(() => {});

  try {
    await runPeerWorkers({
      record,
      pending,
      getPeers,
      badPeers,
      signal,
      worker: async (peer, task) => {
        const { fIdx, pIdx, key, file: entry, pieceBytes } = task;
        const bytes = pieceBytes === 0
          ? Buffer.alloc(0)
          : await fetchPiece(peer, { op: 'piece', model_id: record.modelId, file: entry.name, index: pIdx }, pieceBytes, signal);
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
  emitChanged();

  await verifyBundleFiles(manifest.files, partDir, metaPath, signal, record.expectedHfDigests ?? null);

  await refuseToReplace(destDir);
  await rename(partDir, destDir);
  await unlink(metaPath).catch(() => {});
  record.status = 'completed';
  record.path = destDir;
  emitChanged();
}
