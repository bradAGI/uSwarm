// The static-file rules every model download into `models_dir` follows, whatever brought the
// file (a peer over iroh QUIC, BitTorrent, or Hugging Face HTTPS): which file names may be
// written, the names files and folders are saved under, and the SHA-256 of a file on disk.
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';

import { TransferError } from './transfer-error.ts';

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

// A file inside a torrent that may be written to `models_dir`: the bundle allowlist above,
// plus `.gguf` and `.rad` weights.
export function isSafeTorrentModelFile(relPath) {
  if (typeof relPath !== 'string' || !relPath) return false;
  const parts = relPath.split(/[\\/]/).filter(Boolean);
  if (parts.length === 0 || parts.some(p => p === '.' || p === '..')) return false;
  const name = parts[parts.length - 1];
  if (/\.gguf$/i.test(name)) {
    return isSafeGgufPartName(name) || /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.gguf$/i.test(name);
  }
  if (/\.rad$/i.test(name)) return /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.rad$/i.test(name);
  return isSafeBundleFileName(name);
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

// The SHA-256 of a whole file, read as a stream. An abort `signal`, when given, stops the read
// with a 499 TransferError.
export async function sha256File(path: string, signal: AbortSignal | null = null): Promise<string> {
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

// The git blob id of a file on disk, as git and the Hugging Face hub name a file's content: the
// SHA-1 of "blob <size>\0" followed by the content. How a file the hub does not keep in LFS
// (a config, a tokenizer) is checked against what the hub says it holds.
export async function gitBlobSha1File(path) {
  const { size } = await stat(path);
  const hash = createHash('sha1').update(`blob ${size}\0`);
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest('hex');
}
