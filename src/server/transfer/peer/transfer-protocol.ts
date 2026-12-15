// The framing of a model transfer on a secondary iroh QUIC stream.
//
// The asker writes one request: a 4-byte big-endian length, then that many bytes of JSON
// (`{ op: 'manifest' | 'piece', model_id, file?, index? }`). The seeder answers once: a status
// byte (0 ok, 1 error), a 4-byte big-endian length, then the body (JSON manifest, raw piece
// bytes, or UTF-8 error text).
import { TransferError } from '../transfer-error.ts';

export const LENGTH_BYTES = 4;
export const STATUS_OK = 0;
export const STATUS_ERROR = 1;
// The largest request a peer may send for a file transfer: a model and file name, never a prompt.
export const MAX_TRANSFER_REQUEST_BYTES = 4096;
export const MAX_MANIFEST_BYTES = 4 * 1024 * 1024;
const MAX_ERROR_BYTES = 512;
export const STREAM_TIMEOUT_MS = 30_000;

const toBytes = buffer => Array.from(buffer);

export function withTimeout(promise, ms, signal, label) {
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

export async function readExact(recv, length, signal, label) {
  return Buffer.from(await withTimeout(recv.readExact(length), STREAM_TIMEOUT_MS, signal, label));
}

export async function writeFrame(send, payload, signal) {
  const body = Buffer.isBuffer(payload) ? payload : Buffer.from(payload);
  const header = Buffer.alloc(LENGTH_BYTES);
  header.writeUInt32BE(body.length);
  await withTimeout(send.writeAll(toBytes(Buffer.concat([header, body]))), STREAM_TIMEOUT_MS, signal, 'stream write');
}

export async function writeReply(send, status, payload) {
  const body = Buffer.isBuffer(payload) ? payload : Buffer.from(payload);
  const header = Buffer.alloc(1 + LENGTH_BYTES);
  header.writeUInt8(status, 0);
  header.writeUInt32BE(body.length, 1);
  await withTimeout(send.writeAll(toBytes(Buffer.concat([header, body]))), STREAM_TIMEOUT_MS, null, 'reply write');
  await send.finish().catch(() => {});
}

export async function readReply(recv, maxBytes, signal) {
  const head = await readExact(recv, 1 + LENGTH_BYTES, signal, 'reply header');
  const status = head.readUInt8(0);
  const length = head.readUInt32BE(1);
  const limit = status === STATUS_OK ? maxBytes : MAX_ERROR_BYTES;
  if (length > limit) throw new Error(`Peer reply of ${length} bytes exceeds limit`);
  const body = length ? await readExact(recv, length, signal, 'reply body') : Buffer.alloc(0);
  if (status !== STATUS_OK) throw new Error(body.toString('utf8') || 'Peer refused file request');
  return body;
}
