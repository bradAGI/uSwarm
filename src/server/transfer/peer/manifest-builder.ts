// The seeder's side of a manifest: building the manifest of a shared file, snapshot folder or
// multi-part model from disk, checked against its fingerprint, and caching the most recent ones.
import { readdir, stat } from 'node:fs/promises';
import { basename, join } from 'node:path';

import { isSafeBundleFileName, isSafeGgufPartName } from '../file-safety.ts';
import { assertInside, hashFilePieces } from './disk-access.ts';
import { MAX_BUNDLE_FILES, MAX_METADATA_FILE_BYTES, MAX_PIECES, partsHashOf, pieceSizeFor, treeHashOf } from './transfer-manifests.ts';

const MAX_CACHED_MANIFESTS = 32;

export class ManifestBuilder {
  #manifests = new Map(); // filePath or dirPath -> cached manifest
  #inFlight = new Map<string, Promise<any>>(); // deduplicates concurrent manifest hashing

  #dedup(key: string, build: () => Promise<any>) {
    const existing = this.#inFlight.get(key);
    if (existing) return existing;
    const promise = build().finally(() => this.#inFlight.delete(key));
    this.#inFlight.set(key, promise);
    return promise;
  }

  async fileManifestOf(filePath, expectedSha256) {
    const info = await stat(filePath);
    if (!info.isFile() || info.size <= 0) throw new Error('Model file is unreadable');
    const cached = this.#manifests.get(filePath);
    if (cached?.kind === 'file' && cached.size === info.size && cached.mtimeMs === info.mtimeMs && cached.sha256 === expectedSha256) {
      return cached;
    }
    return this.#dedup(`file:${filePath}:${info.size}:${info.mtimeMs}:${expectedSha256}`, async () => {
      const pieceSize = pieceSizeFor(info.size);
      const totalPieces = Math.ceil(info.size / pieceSize);
      if (totalPieces > MAX_PIECES) throw new Error('Model file exceeds maximum piece count');
      const { sha256, pieces } = await hashFilePieces(filePath, info.size, pieceSize);
      if (sha256 !== expectedSha256) throw new Error('Local model file no longer matches its fingerprint');
      const manifest = { kind: 'file', size: info.size, mtimeMs: info.mtimeMs, sha256: expectedSha256, piece_size: pieceSize, pieces };
      this.#cacheManifest(filePath, manifest);
      return manifest;
    });
  }

  async dirManifestOf(dirPath, revision) {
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

    return this.#dedup(`dir:${dirPath}:${revision}:${signature}`, async () => {
      const totalSize = candidates.reduce((sum, c) => sum + c.size, 0);
      const pieceSize = pieceSizeFor(totalSize);
      const totalPieces = candidates.reduce((sum, c) => sum + (c.size === 0 ? 1 : Math.ceil(c.size / pieceSize)), 0);
      if (totalPieces > MAX_PIECES) throw new Error('Snapshot exceeds maximum file count');

      const files = [];
      const byName = new Map();
      for (const c of candidates) {
        const { sha256, pieces } = await hashFilePieces(c.target, c.size, pieceSize);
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
    });
  }

  async partsManifestOf({ files: paths, format, partsSha256 }) {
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
      const { sha256, pieces } = await hashFilePieces(c.path, c.size, pieceSize);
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
}
