// Reading model files for transfer: staying inside a folder, reading one piece, and hashing a
// file piece by piece.
import { createHash } from 'node:crypto';
import { constants as fsConstants } from 'node:fs';
import { lstat, open } from 'node:fs/promises';
import { isAbsolute, relative, sep } from 'node:path';

import { TransferError } from '../transfer-error.ts';
import { sha256Hex } from './transfer-manifests.ts';

export const OPEN_READ_FLAGS = fsConstants.O_RDONLY | (fsConstants.O_NONBLOCK ?? 0);

// Refuses when anything already lies at `path`: a download is put where nothing is, never over
// what the owner has, whatever name peers' claims gave it.
export async function refuseToReplace(path) {
  const there = await lstat(path).then(() => true, e => (e.code === 'ENOENT' ? false : Promise.reject(e)));
  if (there) throw new TransferError(409, `${path} already exists and holds something else, so the download is not saved over it`);
}

export function assertInside(filePath, dir) {
  const rel = relative(dir, filePath);
  if (!rel || rel.split(sep)[0] === '..' || isAbsolute(rel)) {
    throw new TransferError(400, 'Destination path escapes the models folder');
  }
}

export async function readPiece(filePath, offset, length) {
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

// The SHA-256 of each `pieceSize` piece of a file and of the whole file, in one read.
export async function hashFilePieces(filePath, size, pieceSize) {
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
