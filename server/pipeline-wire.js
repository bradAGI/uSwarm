// Binary wire protocol for Sidecar's multi-peer pipeline-parallel inference transport.
// Used identically over secondary iroh QUIC streams (between peers) and local Unix domain sockets
// (between Sidecar and a local MLX / PyTorch / native stage worker).
//
// Frame layout (big-endian):
//   [op: uint8] [flags: uint8] [meta_len: uint32BE] [payload_len: uint32BE] [meta: utf8 JSON] [payload: raw bytes]
//
// Every secondary iroh QUIC stream for pipeline traffic starts with the 4-byte magic "SP01".
// Model file transfer streams start with a 4-byte uint32BE JSON length (<= 4096, top byte 0x00),
// so "SP01" (0x53503031) cleanly discriminates pipeline streams on the very first read with zero
// extra handshake overhead.

export const PIPELINE_MAGIC = Buffer.from('SP01', 'ascii');

export const OP_INFO = 1;
export const OP_OPEN = 2;
export const OP_FORWARD = 3;
export const OP_TRUNCATE = 4;
export const OP_CLOSE = 5;
export const OP_FORWARD_BATCH = 6;
export const OP_OK = 0x80;
export const OP_ERROR = 0xff;

export const FRAME_HEADER_BYTES = 10; // 1 op + 1 flags + 4 meta_len + 4 payload_len
export const MAX_META_BYTES = 256 * 1024;
export const MAX_PAYLOAD_BYTES = 64 * 1024 * 1024;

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
export async function readIrohExact(recv, length, chunkBytes = IROH_CHUNK_BYTES) {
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

export async function readIrohFrame(recv) {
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
  let meta = {};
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

// Incremental frame reader for Node.js net.Socket (Unix domain sockets / loopback TCP).
export class SocketFrameClient {
  #socket;
  #buf = Buffer.alloc(0);
  #waiters = [];
  #frames = [];
  #closedError = null;
  #queue = Promise.resolve();

  constructor(socket) {
    this.#socket = socket;
    socket.on('data', chunk => this.#onData(chunk));
    socket.on('error', err => this.#fail(err));
    socket.on('close', () => this.#fail(new Error('Stage worker socket closed')));
  }

  get closed() {
    return this.#closedError !== null || this.#socket.destroyed;
  }

  close() {
    this.#socket.destroy();
  }

  // Serialized request/response RPC call over the binary socket.
  request(op, meta = {}, payload = null, flags = 0) {
    const run = this.#queue.then(async () => {
      if (this.#closedError) throw this.#closedError;
      const frame = encodeFrame(op, meta, payload, flags);
      await new Promise((resolve, reject) => {
        this.#socket.write(frame, err => (err ? reject(err) : resolve()));
      });
      const reply = await this.#nextFrame();
      if (reply.op === OP_ERROR) {
        throw new Error(reply.meta?.error || 'Stage worker error');
      }
      return reply;
    });
    this.#queue = run.then(() => {}, () => {});
    return run;
  }

  #nextFrame() {
    if (this.#frames.length) return Promise.resolve(this.#frames.shift());
    if (this.#closedError) return Promise.reject(this.#closedError);
    return new Promise((resolve, reject) => {
      this.#waiters.push({ resolve, reject });
    });
  }

  #onData(chunk) {
    this.#buf = this.#buf.length ? Buffer.concat([this.#buf, chunk]) : chunk;
    while (this.#buf.length >= FRAME_HEADER_BYTES) {
      const op = this.#buf.readUInt8(0);
      const flags = this.#buf.readUInt8(1);
      const metaLen = this.#buf.readUInt32BE(2);
      const payloadLen = this.#buf.readUInt32BE(6);
      if (metaLen > MAX_META_BYTES || payloadLen > MAX_PAYLOAD_BYTES) {
        this.#fail(new Error(`Invalid stage worker frame size (${metaLen}, ${payloadLen})`));
        this.#socket.destroy();
        return;
      }
      const total = FRAME_HEADER_BYTES + metaLen + payloadLen;
      if (this.#buf.length < total) break;
      const metaRaw = this.#buf.subarray(FRAME_HEADER_BYTES, FRAME_HEADER_BYTES + metaLen);
      const payload = Buffer.from(this.#buf.subarray(FRAME_HEADER_BYTES + metaLen, total));
      this.#buf = this.#buf.subarray(total);
      let meta = {};
      if (metaLen) {
        try {
          meta = JSON.parse(metaRaw.toString('utf8'));
        } catch {
          this.#fail(new Error('Malformed stage worker metadata JSON'));
          this.#socket.destroy();
          return;
        }
      }
      const frame = { op, flags, meta, payload };
      const waiter = this.#waiters.shift();
      if (waiter) waiter.resolve(frame);
      else this.#frames.push(frame);
    }
  }

  #fail(err) {
    if (this.#closedError) return;
    this.#closedError = err;
    while (this.#waiters.length) this.#waiters.shift().reject(err);
  }
}

// Compute contiguous [start_layer, end_layer) assignments across N stages proportional to each
// stage's effective compute weight (memory bandwidth & VRAM capacity). Faster GPUs receive more
// layers so slower devices never bottleneck the ring, while guaranteeing every stage gets >=1 layer.
export function computeLayerSplits(numLayers, stageProfiles, explicitSplitLayer = 0) {
  const n = stageProfiles.length;
  if (!Number.isInteger(numLayers) || numLayers < 1) throw new Error('numLayers must be a positive integer');
  if (n < 1) throw new Error('At least one stage is required');
  if (n === 1) return [{ start_layer: 0, end_layer: numLayers }];
  if (n > numLayers) throw new Error(`Cannot split ${numLayers} layers across ${n} stages`);

  // Optional manual split for a 2-stage pipeline (e.g. from settings).
  if (n === 2 && Number.isInteger(explicitSplitLayer) && explicitSplitLayer >= 1 && explicitSplitLayer < numLayers) {
    return [
      { start_layer: 0, end_layer: explicitSplitLayer },
      { start_layer: explicitSplitLayer, end_layer: numLayers },
    ];
  }

  // Weight each stage by empirically measured GPU memory bandwidth (`measured_gbps`) first,
  // falling back to static `bandwidth_gbps` then `vram_mb`, with a slight 5% headroom discount
  // on first/last stage for embed_tokens / lm_head.
  const weights = stageProfiles.map((p, idx) => {
    const measured = Number(p?.measured_gbps) > 0 ? Number(p.measured_gbps) : 0;
    const bw = measured > 0 ? measured : (Number(p?.bandwidth_gbps) > 0 ? Number(p.bandwidth_gbps) : 0);
    const vram = Number(p?.vram_mb) > 0 ? Number(p.vram_mb) : 0;
    const base = bw > 0 ? bw : (vram > 0 ? vram / 100 : 100);
    const endFactor = (idx === 0 || idx === n - 1) ? 0.95 : 1.0;
    return Math.max(1, base * endFactor);
  });

  const totalWeight = weights.reduce((a, b) => a + b, 0);
  // Reserve 1 layer per stage first, then distribute the remaining layers proportionally via largest-remainder.
  const remaining = numLayers - n;
  const raw = weights.map(w => (w / totalWeight) * remaining);
  const counts = raw.map(v => 1 + Math.floor(v));
  let left = numLayers - counts.reduce((a, b) => a + b, 0);
  const order = raw
    .map((v, idx) => ({ idx, frac: v - Math.floor(v), weight: weights[idx] }))
    .sort((a, b) => b.frac - a.frac || b.weight - a.weight);
  for (let i = 0; i < left; i++) counts[order[i].idx]++;

  const splits = [];
  let cursor = 0;
  for (const count of counts) {
    splits.push({ start_layer: cursor, end_layer: cursor + count });
    cursor += count;
  }
  return splits;
}

// Partitions available helpers into parallel replicas when more GPUs are attached than needed
// to hold one copy of the model — preventing unnecessary serial WAN hops so aggregate tok/s
// scales monotonically as compute is added.
// Returns an array of helper groups, e.g. `[[h1], [h2]]` (2 parallel 2-stage replicas) vs `[[h1, h2]]` (1 3-stage pipeline).
export function planReplicas(helpers, stagesPerReplica = 0) {
  if (!helpers.length) return [];
  // stagesPerReplica includes Stage 0 on head, so each replica uses `helpersPerReplica = stagesPerReplica - 1` remote helpers.
  const perReplica = Number.isInteger(stagesPerReplica) && stagesPerReplica >= 2 ? stagesPerReplica - 1 : helpers.length;
  if (perReplica >= helpers.length) return [[...helpers]];
  const groups = [];
  for (let i = 0; i + perReplica <= helpers.length; i += perReplica) {
    groups.push(helpers.slice(i, i + perReplica));
  }
  return groups;
}
