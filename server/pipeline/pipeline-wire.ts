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

// Incremental frame reader for Node.js net.Socket (Unix domain sockets / loopback TCP).
export class SocketFrameClient {
  #socket;
  #buf = Buffer.alloc(0);
  #waiters = [];
  #frames = [];
  #closedError = null;
  #queue = Promise.resolve();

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

  // Serialized request/response RPC call over the binary socket.
  request(op, meta = {}, payload = null, flags = 0): Promise<PipelineFrame> {
    const run = this.#queue.then(async () => {
      if (this.#closedError) throw this.#closedError;
      const frame = encodeFrame(op, meta, payload, flags);
      await new Promise<void>((resolve, reject) => {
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

  #nextFrame(): Promise<PipelineFrame> {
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
      let meta: FrameMeta = {};
      if (metaLen) {
        try {
          meta = JSON.parse(metaRaw.toString('utf8'));
        } catch {
          this.#fail(new Error('Malformed stage worker metadata JSON'));
          this.#socket.destroy();
          return;
        }
      }
      const frame: PipelineFrame = { op, flags, meta, payload };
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
// stage's effective compute weight (memory bandwidth), while strictly respecting per-GPU VRAM caps
// whenever `modelBytes` is known so a fast 24 GB GPU (e.g. RTX 3090) never OOMs next to a 128 GB Mac!
export function computeLayerSplits(numLayers, stageProfiles, explicitSplitLayer = 0, { modelBytes = 0 } = {}) {
  const n = stageProfiles.length;
  if (!Number.isInteger(numLayers) || numLayers < 1) throw new Error('numLayers must be a positive integer');
  if (n < 1) throw new Error('At least one stage is required');
  if (n === 1) return [{ start_layer: 0, end_layer: numLayers }];
  if (n > numLayers) throw new Error(`Cannot split ${numLayers} layers across ${n} stages`);

  // Optional manual split for Stage 0 (works for 2-stage and multi-helper swarms alike).
  if (Number.isInteger(explicitSplitLayer) && explicitSplitLayer >= 1 && explicitSplitLayer <= numLayers - (n - 1)) {
    if (n === 2) {
      return [
        { start_layer: 0, end_layer: explicitSplitLayer },
        { start_layer: explicitSplitLayer, end_layer: numLayers },
      ];
    }
    const remLayers = numLayers - explicitSplitLayer;
    const remBytes = modelBytes > 0 ? Math.round(modelBytes * (remLayers / numLayers)) : 0;
    const rest = computeLayerSplits(remLayers, stageProfiles.slice(1), 0, { modelBytes: remBytes });
    return [
      { start_layer: 0, end_layer: explicitSplitLayer },
      ...rest.map(r => ({ start_layer: r.start_layer + explicitSplitLayer, end_layer: r.end_layer + explicitSplitLayer })),
    ];
  }

  // Weight each stage by empirically measured GPU memory bandwidth (`measured_gbps`) first,
  // falling back to static `bandwidth_gbps` then `vram_mb`, with headroom discounts for
  // Stage 0 (embed_tokens) and the final stage (lm_head + optional MTP/EAGLE-3 head).
  const weights = stageProfiles.map((p, idx) => {
    const measured = Number(p?.measured_gbps) > 0 ? Number(p.measured_gbps) : 0;
    const bw = measured > 0 ? measured : (Number(p?.bandwidth_gbps) > 0 ? Number(p.bandwidth_gbps) : 0);
    const vram = Number(p?.vram_mb) > 0 ? Number(p.vram_mb) : 0;
    const base = bw > 0 ? bw : (vram > 0 ? vram / 100 : 100);
    const endFactor = idx === n - 1 ? 0.88 : (idx === 0 ? 0.95 : 1.0);
    return Math.max(1, base * endFactor);
  });

  // Optional VRAM-safe per-stage layer caps (keeping 15% headroom for KV cache & activations,
  // plus extra headroom on the final stage for lm_head + MTP head + cuBLAS workspaces).
  const bytesPerLayer = modelBytes > 0 ? modelBytes / numLayers : 0;
  let caps = stageProfiles.map(() => numLayers);
  if (bytesPerLayer > 0 && stageProfiles.every(p => Number(p?.vram_mb) > 0)) {
    const strictCaps = stageProfiles.map((p, idx) => {
      const usableFrac = idx === n - 1 ? 0.78 : 0.85;
      return Math.max(1, Math.floor((Number(p.vram_mb) * usableFrac * 1024 * 1024) / bytesPerLayer));
    });
    const baseCaps = stageProfiles.map(p => Math.max(1, Math.floor((Number(p.vram_mb) * 0.85 * 1024 * 1024) / bytesPerLayer)));
    if (strictCaps.reduce((a, b) => a + b, 0) >= numLayers) {
      caps = strictCaps;
    } else if (baseCaps.reduce((a, b) => a + b, 0) >= numLayers) {
      caps = baseCaps;
    }
  }

  // Water-filling: reserve 1 layer per stage first, then allocate remaining layers by bandwidth
  // without exceeding any GPU's VRAM cap.
  const counts = new Array(n).fill(1);
  let left = numLayers - n;
  while (left > 0) {
    const eligible = [];
    for (let i = 0; i < n; i++) {
      if (counts[i] < caps[i]) eligible.push(i);
    }
    if (!eligible.length) break;
    const wSum = eligible.reduce((s, i) => s + weights[i], 0);
    let added = 0;
    const remainders = [];
    for (const i of eligible) {
      const share = (weights[i] / wSum) * left;
      const room = caps[i] - counts[i];
      const give = Math.min(room, Math.floor(share));
      counts[i] += give;
      added += give;
      if (counts[i] < caps[i]) remainders.push({ idx: i, frac: share - Math.floor(share), weight: weights[i] });
    }
    left -= added;
    if (left > 0 && added === 0) {
      remainders.sort((a, b) => b.frac - a.frac || b.weight - a.weight);
      for (const r of remainders) {
        if (left <= 0) break;
        if (counts[r.idx] < caps[r.idx]) {
          counts[r.idx]++;
          left--;
        }
      }
    }
  }

  const splits = [];
  let cursor = 0;
  for (const count of counts) {
    splits.push({ start_layer: cursor, end_layer: cursor + count });
    cursor += count;
  }
  return splits;
}

// Head-and-Tail Shielded layer split: keeps BOTH the opening layers + embed_tokens AND the closing
// layers + lm_head + sampling on the requester's local Head device, while remote helpers only run
// middle transformer layers (so remote peers NEVER receive plaintext prompts or output tokens!).
// Returns `{ head: { start_layer, end_layer }, middles: [{ start_layer, end_layer }...], tail: { start_layer, end_layer } }`.
export interface ShieldedSplitOptions {
  minHeadLayers?: number;
  minTailLayers?: number;
  maxLocalLayers?: number;
  modelBytes?: number;
}

export function computeShieldedLayerSplits(numLayers, stageProfiles, opts: ShieldedSplitOptions = {}) {
  const n = stageProfiles.length;
  if (!Number.isInteger(numLayers) || numLayers < 3) {
    throw new Error('Shielded Head-and-Tail mode requires at least 3 layers');
  }
  if (n < 2) throw new Error('Shielded mode requires Head plus at least 1 remote helper');
  if (n + 1 > numLayers) {
    throw new Error(`Cannot shield-split ${numLayers} layers across Head+Tail and ${n - 1} helpers`);
  }

  // First compute total layer budget per machine using empirical bandwidth + VRAM-safe caps.
  const baseSplits = computeLayerSplits(numLayers, stageProfiles, 0, opts);
  const counts = baseSplits.map(s => s.end_layer - s.start_layer);
  // Ensure Head has at least `minHead + minTail` layers (default 1+1; deeper 4+2 / 6+3 in Enhanced/Maximum shield)
  // whenever total layers and donors permit, keeping shallow easily-inverted embeddings strictly local.
  const minHeadReq = Math.max(1, Number(opts.minHeadLayers) || 1);
  const minTailReq = Math.max(1, Number(opts.minTailLayers) || 1);
  const maxHeadPossible = Math.max(2, numLayers - (n - 1));
  const targetLocalMin = Math.min(maxHeadPossible, minHeadReq + minTailReq);
  while (counts[0] < targetLocalMin) {
    let donor = -1;
    let bestSpare = 1;
    for (let i = 1; i < n; i++) {
      if (counts[i] > bestSpare) {
        bestSpare = counts[i];
        donor = i;
      }
    }
    if (donor < 0) break;
    counts[donor] -= 1;
    counts[0] += 1;
  }
  // When Head is downloading shards remotely over a residential WAN (`maxLocalLayers`), keep Head+Tail
  // lean at the privacy shield floor whenever remote helpers have VRAM headroom to absorb the rest.
  const maxLocalReq = Number(opts.maxLocalLayers) || 0;
  if (maxLocalReq > 0 && counts[0] > Math.max(targetLocalMin, maxLocalReq)) {
    const modelBytes = Number(opts.modelBytes) || 0;
    const bytesPerLayer = modelBytes > 0 ? modelBytes / numLayers : 0;
    const remoteCaps = stageProfiles.map((p, i) => {
      if (i === 0) return counts[0];
      const vramMb = Number(p?.vram_mb) || 0;
      if (bytesPerLayer > 0 && vramMb > 0) {
        return Math.max(1, Math.floor((vramMb * 1024 * 1024 * 0.85) / bytesPerLayer));
      }
      return numLayers;
    });
    const targetMax = Math.max(targetLocalMin, maxLocalReq);
    while (counts[0] > targetMax) {
      let receiver = -1;
      let mostHeadroom = 0;
      for (let i = 1; i < n; i++) {
        const headroom = remoteCaps[i] - counts[i];
        if (headroom > mostHeadroom) {
          mostHeadroom = headroom;
          receiver = i;
        }
      }
      if (receiver < 0) break;
      counts[0] -= 1;
      counts[receiver] += 1;
    }
  }
  const headCount = Math.min(counts[0] - 1, Math.max(minHeadReq, Math.floor(counts[0] / 2)));
  const tailCount = counts[0] - headCount;

  const head = { start_layer: 0, end_layer: headCount };
  const middles = [];
  let cursor = headCount;
  for (let i = 1; i < n; i++) {
    middles.push({ start_layer: cursor, end_layer: cursor + counts[i] });
    cursor += counts[i];
  }
  const tail = { start_layer: cursor, end_layer: cursor + tailCount };
  return { head, middles, tail };
}

// Exact layer × speed swarm ratio split across all peers hosting layers of a pipeline.
// Combines multiple stages owned by the same peer (e.g. Head + Tail in shielded mode), weights
// each stage by `layers * clamp(sqrt(speed_gbps / mean_speed), 0.5, 2.0)` when speeds are known,
// and guarantees `sum(share_bps) === 10000` (100.00%) with zero rounding drift.
export function computePayoutShares(stages) {
  const valid = [];
  for (const s of stages) {
    const layers = Math.max(0, Number(s.end_layer) - Number(s.start_layer));
    if (!layers || !s.peer_id) continue;
    const speed = Number(s.measured_gbps || s.bandwidth_gbps || 0);
    valid.push({ peer_id: s.peer_id, layers, speed: Number.isFinite(speed) && speed > 0 ? speed : 0 });
  }
  if (!valid.length) return [];
  const allHaveSpeed = valid.every(v => v.speed > 0);
  const meanSpeed = allHaveSpeed ? valid.reduce((sum, v) => sum + v.speed, 0) / valid.length : 0;

  const byPeer = new Map();
  let totalWeight = 0;
  for (const v of valid) {
    const speedFactor = allHaveSpeed && meanSpeed > 0
      ? Math.max(0.5, Math.min(2.0, Math.sqrt(v.speed / meanSpeed)))
      : 1;
    const weight = v.layers * speedFactor;
    const cur = byPeer.get(v.peer_id) ?? { layers: 0, weight: 0, speedSum: 0, speedCount: 0 };
    cur.layers += v.layers;
    cur.weight += weight;
    if (v.speed > 0) {
      cur.speedSum += v.speed;
      cur.speedCount += 1;
    }
    byPeer.set(v.peer_id, cur);
    totalWeight += weight;
  }
  if (!totalWeight) return [];
  const entries = [...byPeer.entries()].map(([peer_id, info]) => {
    const exact = (info.weight * 10000) / totalWeight;
    return {
      peer_id,
      layers: info.layers,
      speed_gbps: info.speedCount ? Number((info.speedSum / info.speedCount).toFixed(1)) : 0,
      bps: Math.floor(exact),
      frac: exact - Math.floor(exact),
    };
  });
  let rem = 10000 - entries.reduce((sum, e) => sum + e.bps, 0);
  const byRem = [...entries].sort((a, b) => b.frac - a.frac || b.layers - a.layers);
  for (let i = 0; i < rem; i++) byRem[i].bps += 1;
  return entries.map(({ peer_id, layers, speed_gbps, bps }) => ({
    peer_id,
    layers,
    speed_gbps,
    share_bps: bps,
    share_pct: Number((bps / 100).toFixed(2)),
  }));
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
