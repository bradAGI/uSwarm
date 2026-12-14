// What a transfer manifest is: its limits, its piece size, its digests, and the checks an
// asker runs on a manifest a peer sent before fetching a single piece of it.
//
// A manifest is one of three kinds:
//   - `file`:  one verified `.gguf` / `.rad` / `.safetensors` file (`sha256` fingerprint),
//   - `dir`:   a Hugging Face / MLX snapshot folder (`hf-revision` fingerprint), and
//   - `parts`: a split GGUF or multi-file safetensors model (`sha256-parts` fingerprint).
import { createHash } from 'node:crypto';

import { isSafeBundleFileName, isSafeGgufPartName } from '../file-safety.js';

const MIB = 1024 * 1024;
export const MAX_PIECE_BYTES = 8 * MIB;
export const MAX_PIECES = 16_384;
export const MAX_BUNDLE_FILES = 256;
export const MAX_METADATA_FILE_BYTES = 64 * MIB;
export const SHA256_HEX = /^[0-9a-f]{64}$/;

export const sha256Hex = buffer => createHash('sha256').update(buffer).digest('hex');

export function pieceSizeFor(size) {
  if (size <= 8 * 1024 * MIB) return 2 * MIB;
  if (size <= 16 * 1024 * MIB) return 4 * MIB;
  return MAX_PIECE_BYTES;
}

export function treeHashOf(files) {
  const hash = createHash('sha256');
  for (const file of files) hash.update(`${file.name}\0${file.size}\0${file.sha256}\n`);
  return hash.digest('hex');
}

// Exact same multi-file digest as ModelFacts.#fingerprintOf (`sha256-parts`).
export function partsHashOf(files) {
  return createHash('sha256').update(files.map(f => f.sha256).join('\n')).digest('hex');
}

export function isValidFileManifest(manifest, expectedSha256, expectedFileBytes) {
  return manifest && typeof manifest === 'object'
    && (manifest.kind === undefined || manifest.kind === 'file')
    && manifest.sha256 === expectedSha256
    && Number.isSafeInteger(manifest.size) && manifest.size > 0
    && (!expectedFileBytes || manifest.size === expectedFileBytes)
    && Number.isSafeInteger(manifest.piece_size) && manifest.piece_size > 0 && manifest.piece_size <= MAX_PIECE_BYTES
    && Array.isArray(manifest.pieces)
    && manifest.pieces.length === Math.ceil(manifest.size / manifest.piece_size)
    && manifest.pieces.length <= MAX_PIECES
    && manifest.pieces.every(h => typeof h === 'string' && SHA256_HEX.test(h));
}

export function isValidDirManifest(manifest, expectedRevision) {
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

export function isValidPartsManifest(manifest, expectedPartsSha) {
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
