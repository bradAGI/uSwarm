// The seeder's side of a model transfer: answers one inbound secondary QUIC stream from an
// authenticated peer asking for a manifest or a raw binary piece of a shared local model file,
// HF/MLX snapshot folder or multi-part model.
import { join } from 'node:path';

import { isSafeBundleFileName, isSafeGgufPartName } from '../file-safety.ts';
import { assertInside, readPiece } from './disk-access.ts';
import { ManifestBuilder } from './manifest-builder.ts';
import { LENGTH_BYTES, MAX_TRANSFER_REQUEST_BYTES, STATUS_ERROR, STATUS_OK, readExact, writeReply } from './transfer-protocol.ts';

const MAX_CONCURRENT_UPLOADS = 8;

export class TransferServer {
  #manifests = new ManifestBuilder();
  #uploads = 0;
  #activeStreams = new Set<any>();

  // Immediately stops any in-flight model file upload streams (e.g. when sharing pauses or
  // `share_model_files` is turned off).
  abortAll() {
    for (const stream of this.#activeStreams) {
      stream.recv?.stop?.(0n)?.catch?.(() => {});
      stream.send?.reset?.(0n)?.catch?.(() => {});
    }
    this.#activeStreams.clear();
  }

  // `resolveSource(modelId)` returns `{ kind: 'file', filePath, sha256 }` or `{ kind: 'dir', dirPath, revision }`
  // or `{ kind: 'parts', files, format, partsSha256 }` or null.
  async serveStream(stream, resolveSource, firstHeader = null) {
    if (this.#uploads >= MAX_CONCURRENT_UPLOADS) {
      await writeReply(stream.send, STATUS_ERROR, 'Too many model file transfers in progress').catch(() => {});
      return;
    }
    this.#uploads++;
    this.#activeStreams.add(stream);
    try {
      const lenBuf = firstHeader ?? await readExact(stream.recv, LENGTH_BYTES, null, 'request header');
      const length = lenBuf.readUInt32BE(0);
      if (!length || length > MAX_TRANSFER_REQUEST_BYTES) {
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
      this.#activeStreams.delete(stream);
      stream.recv.stop(0n).catch(() => {});
    }
  }

  async #serveFileRequest(stream, req, served) {
    if (req.op === 'manifest') {
      const manifest = await this.#manifests.fileManifestOf(served.filePath, served.sha256);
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
      const manifest = await this.#manifests.fileManifestOf(served.filePath, served.sha256);
      const index = req.index;
      if (!Number.isInteger(index) || index < 0 || index >= manifest.pieces.length) {
        await writeReply(stream.send, STATUS_ERROR, 'Piece index out of range');
        return;
      }
      const offset = index * manifest.piece_size;
      const wanted = Math.min(manifest.piece_size, manifest.size - offset);
      const data = await readPiece(served.filePath, offset, wanted);
      await writeReply(stream.send, STATUS_OK, data);
      return;
    }
    await writeReply(stream.send, STATUS_ERROR, 'Unknown transfer operation');
  }

  async #serveDirRequest(stream, req, served) {
    if (req.op === 'manifest') {
      const manifest = await this.#manifests.dirManifestOf(served.dirPath, served.revision);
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
      const manifest = await this.#manifests.dirManifestOf(served.dirPath, served.revision);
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
      const data = wanted ? await readPiece(targetPath, offset, wanted) : Buffer.alloc(0);
      await writeReply(stream.send, STATUS_OK, data);
      return;
    }
    await writeReply(stream.send, STATUS_ERROR, 'Unknown transfer operation');
  }

  async #servePartsRequest(stream, req, served) {
    if (req.op === 'manifest') {
      const manifest = await this.#manifests.partsManifestOf(served);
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
      const manifest = await this.#manifests.partsManifestOf(served);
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
      const data = wanted ? await readPiece(entry.path, offset, wanted) : Buffer.alloc(0);
      await writeReply(stream.send, STATUS_OK, data);
      return;
    }
    await writeReply(stream.send, STATUS_ERROR, 'Unknown transfer operation');
  }
}
