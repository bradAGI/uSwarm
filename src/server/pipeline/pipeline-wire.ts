// Binary wire protocol for µSwarm's multi-peer pipeline-parallel inference transport.
// Used identically over secondary iroh QUIC streams (between peers) and local Unix domain sockets
// (between µSwarm and a local MLX / PyTorch / native stage worker).
//
// Frame layout (big-endian):
//   [op: uint8] [flags: uint8] [meta_len: uint32BE] [payload_len: uint32BE] [meta: utf8 JSON] [payload: raw bytes]
//
// Every secondary iroh QUIC stream for pipeline traffic starts with the 4-byte magic "SP01".
// Model file transfer streams start with a 4-byte uint32BE JSON length (<= 4096, top byte 0x00),
// so "SP01" (0x53503031) cleanly discriminates pipeline streams on the very first read with zero
// extra handshake overhead.

export const PIPELINE_MAGIC = Buffer.from('SP01', 'ascii');
// Secondary iroh QUIC stream magic for Symmetric Co-op Chat (helpers automatically get access to
// chat with the pooled model they contribute layers to).
export const COOP_MAGIC = Buffer.from('SP02', 'ascii');

export const OP_INFO = 1;
export const OP_OPEN = 2;
export const OP_FORWARD = 3;
export const OP_TRUNCATE = 4;
export const OP_CLOSE = 5;
export const OP_FORWARD_BATCH = 6;
export const OP_OK = 0x80;
export const OP_ERROR = 0xff;

const FRAME_HEADER_BYTES = 10; // 1 op + 1 flags + 4 meta_len + 4 payload_len
export const MAX_META_BYTES = 256 * 1024;
const MAX_PAYLOAD_BYTES = 64 * 1024 * 1024;

// Empirically tuned for @number0/iroh 1.2.0's Array<number> N-API bridge:
// 64 KB chunks achieve peak 22.6 MB/s while keeping Node.js event-loop stalls at ~2 ms
// (versus 53 ms at 1 MB chunks). Once upstream iroh-ffi ships Uint8Array APIs, this cap
// remains safe and zero-overhead.
export const IROH_CHUNK_BYTES = 64 * 1024;

// Pre-allocated for-loop conversion is ~10x faster than Array.from(buf) in V8 for >=64 KB chunks.
export function toByteArray(buf) {
  const n = buf.length;
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = buf[i];
  return out;
}

export function encodeFrame(op, meta = {}, payload = null, flags = 0) {
  const metaStr = meta && Object.keys(meta).length ? JSON.stringify(meta) : '';
  const metaLen = metaStr ? Buffer.byteLength(metaStr, 'utf8') : 0;
  if (metaLen > MAX_META_BYTES) {
    throw new Error(`Pipeline frame metadata exceeds ${MAX_META_BYTES} bytes`);
  }
  const payloadBuf = payload ? (Buffer.isBuffer(payload) ? payload : Buffer.from(payload.buffer, payload.byteOffset, payload.byteLength)) : null;
  const payloadLen = payloadBuf ? payloadBuf.length : 0;
  if (payloadLen > MAX_PAYLOAD_BYTES) {
    throw new Error(`Pipeline frame payload exceeds ${MAX_PAYLOAD_BYTES} bytes`);
  }
  // Single contiguous allocation — zero Buffer.concat copies on the hot decode path.
  const out = Buffer.allocUnsafe(FRAME_HEADER_BYTES + metaLen + payloadLen);
  out.writeUInt8(op & 0xff, 0);
  out.writeUInt8(flags & 0xff, 1);
  out.writeUInt32BE(metaLen, 2);
  out.writeUInt32BE(payloadLen, 6);
  if (metaLen) out.write(metaStr, FRAME_HEADER_BYTES, metaLen, 'utf8');
  if (payloadLen) payloadBuf.copy(out, FRAME_HEADER_BYTES + metaLen);
  return out;
}

// Writes `buf` to an iroh SendStream in bounded chunks so the JS event loop never stalls.
export async function writeIrohChunked(send, buf, chunkBytes = IROH_CHUNK_BYTES) {
  const data = Buffer.isBuffer(buf) ? buf : Buffer.from(buf);
  for (let offset = 0; offset < data.length; offset += chunkBytes) {
    const slice = data.subarray(offset, Math.min(offset + chunkBytes, data.length));
    await send.writeAll(toByteArray(slice));
  }
}

// Reads exactly `length` bytes from an iroh RecvStream in bounded chunks.
async function readIrohExact(recv, length, chunkBytes = IROH_CHUNK_BYTES) {
  if (length === 0) return Buffer.alloc(0);
  if (length <= chunkBytes) {
    const arr = await recv.readExact(length);
    return Buffer.from(arr);
  }
  const out = Buffer.allocUnsafe(length);
  let offset = 0;
  while (offset < length) {
    const take = Math.min(chunkBytes, length - offset);
    const chunk = await recv.readExact(take);
    for (let i = 0; i < take; i++) out[offset + i] = chunk[i];
    offset += take;
  }
  return out;
}

export async function writeIrohFrame(send, op, meta = {}, payload = null, flags = 0) {
  await writeIrohChunked(send, encodeFrame(op, meta, payload, flags));
}

// A frame's metadata: JSON written by a peer or a stage worker, read field by field.
export type FrameMeta = Record<string, any>;

// One decoded frame: its op (OP_*), flags, metadata and raw payload.
export interface PipelineFrame {
  op: number;
  flags: number;
  meta: FrameMeta;
  payload: Buffer;
}

export async function readIrohFrame(recv): Promise<PipelineFrame> {
  const header = await readIrohExact(recv, FRAME_HEADER_BYTES);
  const op = header.readUInt8(0);
  const flags = header.readUInt8(1);
  const metaLen = header.readUInt32BE(2);
  const payloadLen = header.readUInt32BE(6);
  if (metaLen > MAX_META_BYTES) throw new Error(`Pipeline frame metadata too large (${metaLen})`);
  if (payloadLen > MAX_PAYLOAD_BYTES) throw new Error(`Pipeline frame payload too large (${payloadLen})`);
  // Coalesce meta + payload into ONE readIrohExact call (cuts N-API async wakeups by 33% per hop!).
  const bodyLen = metaLen + payloadLen;
  const body = bodyLen ? await readIrohExact(recv, bodyLen) : Buffer.alloc(0);
  let meta: FrameMeta = {};
  if (metaLen) {
    try {
      meta = JSON.parse(body.toString('utf8', 0, metaLen));
    } catch {
      throw new Error('Malformed pipeline frame metadata JSON');
    }
  }
  const payload = payloadLen ? body.subarray(metaLen, bodyLen) : Buffer.alloc(0);
  return { op, flags, meta, payload };
}

interface PendingRequest {
  resolve: (frame: PipelineFrame) => void;
  reject: (err: unknown) => void;
}

// Incremental frame reader for Node.js net.Socket (Unix domain sockets / loopback TCP).
// Supports multi-in-flight request pipelining (writes serialized in strict FIFO framing order,
// replies matched 1-to-1 in FIFO order) and O(N) chunked reassembly without quadratic Buffer.concat.
export class SocketFrameClient {
  #socket;
  #chunks: (Buffer | null)[] = [];
  #chunkHead = 0;
  #chunkOffset = 0;
  #bufferedBytes = 0;
  #hdrScratch = Buffer.allocUnsafe(FRAME_HEADER_BYTES);
  #pending: PendingRequest[] = [];
  #frames: PipelineFrame[] = [];
  #closedError = null;

  constructor(socket, { closeMessage = null } = {}) {
    this.#socket = socket;
    socket.on('data', chunk => this.#onData(chunk));
    socket.on('error', err => this.#fail(err));
    socket.on('close', () => {
      const msg = typeof closeMessage === 'function' ? closeMessage() : null;
      this.#fail(new Error(msg || 'Stage worker socket closed'));
    });
  }

  get closed() {
    return this.#closedError !== null || this.#socket.destroyed;
  }

  close() {
    this.#socket.destroy();
  }

  // Pipelined request/response RPC call over the binary socket.
  // Frames are written immediately in strict FIFO call order (allowing Request N+1's payload
  // to stream over the socket while Request N executes on GPU) and replies are matched 1-to-1
  // in exact FIFO order.
  request(op, meta = {}, payload = null, flags = 0): Promise<PipelineFrame> {
    if (this.#closedError) return Promise.reject(this.#closedError);
    let frame: Buffer;
    try {
      frame = encodeFrame(op, meta, payload, flags);
    } catch (err) {
      return Promise.reject(err);
    }
    return new Promise<PipelineFrame>((resolve, reject) => {
      const entry: PendingRequest = { resolve, reject };
      if (this.#frames.length) {
        this.#writeFrame(frame);
        if (this.#closedError) {
          reject(this.#closedError);
          return;
        }
        this.#settle(entry, this.#frames.shift()!);
        return;
      }
      this.#pending.push(entry);
      this.#writeFrame(frame);
    });
  }

  #writeFrame(frame: Buffer) {
    try {
      this.#socket.write(frame, err => {
        if (err) {
          this.#fail(err);
          this.#socket.destroy();
        }
      });
    } catch (err) {
      this.#fail(err);
      this.#socket.destroy();
    }
  }

  #settle(entry: PendingRequest, reply: PipelineFrame) {
    if (reply.op === OP_ERROR) {
      entry.reject(new Error(reply.meta?.error || 'Stage worker error'));
    } else {
      entry.resolve(reply);
    }
  }

  #peekHeader(out: Buffer) {
    let need = FRAME_HEADER_BYTES;
    let dst = 0;
    let idx = this.#chunkHead;
    let srcOff = this.#chunkOffset;
    while (need > 0) {
      const c = this.#chunks[idx++]!;
      const take = Math.min(need, c.length - srcOff);
      c.copy(out, dst, srcOff, srcOff + take);
      dst += take;
      need -= take;
      srcOff = 0;
    }
  }

  #consumeBytes(length: number, dest: Buffer | null) {
    let remaining = length;
    let dstOff = 0;
    while (remaining > 0) {
      const head = this.#chunks[this.#chunkHead]!;
      const avail = head.length - this.#chunkOffset;
      const take = Math.min(remaining, avail);
      if (dest) {
        head.copy(dest, dstOff, this.#chunkOffset, this.#chunkOffset + take);
        dstOff += take;
      }
      this.#chunkOffset += take;
      this.#bufferedBytes -= take;
      remaining -= take;
      if (this.#chunkOffset === head.length) {
        this.#chunks[this.#chunkHead] = null;
        this.#chunkHead++;
        this.#chunkOffset = 0;
      }
    }
    this.#compactChunks();
  }

  #compactChunks() {
    if (this.#chunkHead === this.#chunks.length) {
      this.#chunks.length = 0;
      this.#chunkHead = 0;
    } else if (this.#chunkHead >= 64 && this.#chunkHead * 2 >= this.#chunks.length) {
      this.#chunks = this.#chunks.slice(this.#chunkHead);
      this.#chunkHead = 0;
    }
  }

  #onData(chunk) {
    if (this.#closedError || !chunk || !chunk.length) return;
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    this.#chunks.push(buf);
    this.#bufferedBytes += buf.length;

    while (this.#bufferedBytes >= FRAME_HEADER_BYTES) {
      const first = this.#chunks[this.#chunkHead]!;
      const firstAvail = first.length - this.#chunkOffset;
      let op: number;
      let flags: number;
      let metaLen: number;
      let payloadLen: number;
      if (firstAvail >= FRAME_HEADER_BYTES) {
        const off = this.#chunkOffset;
        op = first.readUInt8(off);
        flags = first.readUInt8(off + 1);
        metaLen = first.readUInt32BE(off + 2);
        payloadLen = first.readUInt32BE(off + 6);
      } else {
        this.#peekHeader(this.#hdrScratch);
        op = this.#hdrScratch.readUInt8(0);
        flags = this.#hdrScratch.readUInt8(1);
        metaLen = this.#hdrScratch.readUInt32BE(2);
        payloadLen = this.#hdrScratch.readUInt32BE(6);
      }
      if (metaLen > MAX_META_BYTES || payloadLen > MAX_PAYLOAD_BYTES) {
        this.#fail(new Error(`Invalid stage worker frame size (${metaLen}, ${payloadLen})`));
        this.#socket.destroy();
        return;
      }
      const total = FRAME_HEADER_BYTES + metaLen + payloadLen;
      if (this.#bufferedBytes < total) break;

      let metaStr = '';
      let payload: Buffer;
      if (firstAvail >= total) {
        // Fast path: entire frame is already contiguous inside the head chunk.
        const metaStart = this.#chunkOffset + FRAME_HEADER_BYTES;
        const payloadStart = metaStart + metaLen;
        if (metaLen) metaStr = first.toString('utf8', metaStart, payloadStart);
        payload = payloadLen ? Buffer.from(first.subarray(payloadStart, payloadStart + payloadLen)) : Buffer.alloc(0);
        this.#chunkOffset += total;
        this.#bufferedBytes -= total;
        if (this.#chunkOffset === first.length) {
          this.#chunks[this.#chunkHead] = null;
          this.#chunkHead++;
          this.#chunkOffset = 0;
          this.#compactChunks();
        }
      } else {
        // Multi-chunk path: skip header, assemble meta & payload directly into exact-sized buffers.
        this.#consumeBytes(FRAME_HEADER_BYTES, null);
        if (metaLen) {
          const cur = this.#chunks[this.#chunkHead]!;
          if (cur.length - this.#chunkOffset >= metaLen) {
            metaStr = cur.toString('utf8', this.#chunkOffset, this.#chunkOffset + metaLen);
            this.#consumeBytes(metaLen, null);
          } else {
            const metaBuf = Buffer.allocUnsafe(metaLen);
            this.#consumeBytes(metaLen, metaBuf);
            metaStr = metaBuf.toString('utf8');
          }
        }
        if (payloadLen) {
          payload = Buffer.allocUnsafe(payloadLen);
          this.#consumeBytes(payloadLen, payload);
        } else {
          payload = Buffer.alloc(0);
        }
      }

      let meta: FrameMeta = {};
      if (metaLen) {
        try {
          meta = JSON.parse(metaStr);
        } catch {
          this.#fail(new Error('Malformed stage worker metadata JSON'));
          this.#socket.destroy();
          return;
        }
      }
      const frame: PipelineFrame = { op, flags, meta, payload };
      const waiter = this.#pending.shift();
      if (waiter) this.#settle(waiter, frame);
      else this.#frames.push(frame);
    }
  }

  #fail(err) {
    if (this.#closedError) return;
    this.#closedError = err;
    this.#chunks.length = 0;
    this.#chunkHead = 0;
    this.#chunkOffset = 0;
    this.#bufferedBytes = 0;
    this.#frames.length = 0;
    while (this.#pending.length) this.#pending.shift()!.reject(err);
  }
}
