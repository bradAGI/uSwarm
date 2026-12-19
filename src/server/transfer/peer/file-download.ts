// Downloading one verified model file (.gguf / .rad / .safetensors, `sha256` fingerprint) from
// peers into `modelsDir`, resumable through `<file>.part` and `<file>.part.json`.
import { mkdir, open, readFile, rename, stat, unlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { safeModelFileName, sha256File } from '../file-safety.ts';
import { assertInside, refuseToReplace } from './disk-access.ts';
import { fileMatchesSha, validateSafetensorsHeader } from './download-verification.ts';
import { progressTracker, runPeerWorkers } from './peer-workers.ts';
import { fetchFileManifest, fetchPiece } from './transfer-client.ts';
import { sha256Hex } from './transfer-manifests.ts';

// Runs the download of `record` (a ModelTransfers download record), calling `emitChanged`
// whenever the record changes.
export async function runFileDownload(record, expectedFileBytes, getPeers, { modelsDir: dir, emitChanged }) {
  const { signal } = record.controller;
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
    emitChanged();
    return;
  }

  // The name is made from what peers claim, so a file of the owner's own can hold it already:
  // what is there and differs is never replaced.
  await refuseToReplace(dest);

  const badPeers = new Set();
  const manifest = await fetchFileManifest(record.modelId, record.sha256, expectedFileBytes, getPeers, badPeers, signal);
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
  emitChanged();

  const file = await open(partPath, completed.size ? 'r+' : 'w', 0o644);
  const emitProgress = progressTracker(record, emitChanged);
  const saveMeta = () => writeFile(metaPath, JSON.stringify({
    sha256: manifest.sha256,
    size: manifest.size,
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
      worker: async (peer, index) => {
        const expectedSize = Math.min(manifest.piece_size, manifest.size - index * manifest.piece_size);
        const bytes = await fetchPiece(peer, { op: 'piece', model_id: record.modelId, index }, expectedSize, signal);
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
  emitChanged();
  const actualSha = await sha256File(partPath, signal);
  if (actualSha !== record.sha256) {
    await unlink(partPath).catch(() => {});
    await unlink(metaPath).catch(() => {});
    throw new Error('Downloaded file hash did not match the model fingerprint');
  }
  if (record.format === 'safetensors') {
    await validateSafetensorsHeader(partPath, manifest.size);
  }
  await refuseToReplace(dest);
  await rename(partPath, dest);
  await unlink(metaPath).catch(() => {});
  record.status = 'completed';
  record.path = dest;
  emitChanged();
}
