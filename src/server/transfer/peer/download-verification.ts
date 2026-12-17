// Checks a downloaded model on disk before it is promoted into `models_dir`: every file's
// SHA-256 and size against the manifest, config files that parse as JSON objects,
// safetensors headers, and GGUF magic.
import { open, readFile, rm, stat, unlink } from 'node:fs/promises';
import { join } from 'node:path';

import { gitBlobSha1File, sha256File } from '../file-safety.ts';
import { OPEN_READ_FLAGS, assertInside } from './disk-access.ts';

const MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024;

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

export async function validateSafetensorsHeader(path, fileSize) {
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

export async function fileMatchesSha(path, expectedSha256) {
  try {
    const info = await stat(path);
    if (!info.isFile()) return false;
    return (await sha256File(path, null)) === expectedSha256;
  } catch (e) {
    if (e.code === 'ENOENT') return false;
    throw e;
  }
}

// Whether `destDir` already holds every file of the manifest, verified.
export async function dirMatchesManifest(destDir, manifest, signal) {
  try {
    const info = await stat(destDir);
    if (!info.isDirectory()) return false;
    for (const entry of manifest.files) {
      const target = join(destDir, entry.name);
      assertInside(target, destDir);
      const fStat = await stat(target);
      if (!fStat.isFile() || fStat.size !== entry.size) return false;
      if ((await sha256File(target, signal)) !== entry.sha256) return false;
    }
    return true;
  } catch (e) {
    if (e.code === 'ENOENT' || e.code === 'ENOTDIR') return false;
    throw e;
  }
}

// Verifies every file of a downloaded bundle in `partDir`. A file that fails its SHA-256,
// Hugging Face git blob digest (when pulling a HF repository via peers), or size removes `partDir`
// and the resume file at `metaPath` before throwing.
export async function verifyBundleFiles(files, partDir, metaPath, signal, expectedHfDigests = null) {
  for (const entry of files) {
    const target = join(partDir, entry.name);
    assertInside(target, partDir);
    const info = await stat(target);
    if (!info.isFile() || info.size !== entry.size || (await sha256File(target, signal)) !== entry.sha256) {
      await rm(partDir, { recursive: true, force: true }).catch(() => {});
      await unlink(metaPath).catch(() => {});
      throw new Error(`Downloaded snapshot file ${entry.name} failed SHA-256 verification`);
    }
    if (expectedHfDigests) {
      const listed = expectedHfDigests.get(entry.name);
      if (!listed || (listed.size !== null && info.size !== listed.size) || (listed.sha256 && entry.sha256 !== listed.sha256)) {
        await rm(partDir, { recursive: true, force: true }).catch(() => {});
        await unlink(metaPath).catch(() => {});
        throw new Error(`Downloaded snapshot file ${entry.name} did not match Hugging Face digests`);
      }
      if (!listed.sha256) {
        if (!listed.git_oid || (await gitBlobSha1File(target)) !== listed.git_oid) {
          await rm(partDir, { recursive: true, force: true }).catch(() => {});
          await unlink(metaPath).catch(() => {});
          throw new Error(`Downloaded snapshot file ${entry.name} failed Hugging Face git blob verification`);
        }
      }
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
}
