// Multi-peer pipeline-parallel inference cluster (Apple MLX + NVIDIA CUDA + AMD ROCm)
// over Sidecar's authenticated secondary iroh QUIC streams ("SP01").
//
// - Own paired machines (`own_machines`) only for Slice 1.
// - Helper side: accepts "SP01" binary QUIC streams from paired peers, verifies the requested
//   model revision exists locally inside allowed folders, spawns a local stage worker on a
//   private Unix socket, and pumps OP_INFO / OP_OPEN / OP_FORWARD / OP_TRUNCATE / OP_CLOSE frames.
// - Head side: probes each paired helper's GPU profile (`OP_INFO`), splits layers proportionally
//   to memory bandwidth/VRAM (`computeLayerSplits`), spawns Stage 0 locally, opens secondary QUIC
//   streams to each remote stage, and exposes a standard local OpenAI-compatible HTTP server
//   (`/v1/models`, `/v1/chat/completions`) that Sidecar's EngineRegistry lists and fingerprints
//   like any other local engine.
// - Designed for monotonic compute scaling:
//   * Multi-stage weighted layer sharding (faster GPUs take more layers).
//   * Head-node speculative drafting + shared-seed local sampling on the final stage + piggybacked
//     `truncate_to` + MXFP8 multi-position wire compression.
//   * Replica-aware pool: when multiple independent pipelines/replicas are active, concurrent
//     requests are routed least-in-flight so total tok/s scales linearly with added GPUs.

import { spawn } from 'node:child_process';
import { randomBytes, randomInt, randomUUID } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { access, constants, mkdtemp, readdir, readFile, realpath, rm, stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import { connect as connectSocket } from 'node:net';
import { homedir, tmpdir, totalmem } from 'node:os';
import { basename, dirname, isAbsolute, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { generateEphemeralTlsCert } from '../lib/ephemeral-tls.js';
import { ClusterError } from './cluster-programs.js';
import {
  COOP_MAGIC,
  OP_CLOSE,
  OP_ERROR,
  OP_FORWARD,
  OP_FORWARD_BATCH,
  OP_INFO,
  OP_OK,
  OP_OPEN,
  OP_TRUNCATE,
  PIPELINE_MAGIC,
  SocketFrameClient,
  computeLayerSplits,
  computePayoutShares,
  computeShieldedLayerSplits,
  planReplicas,
  readIrohFrame,
  writeIrohChunked,
  writeIrohFrame,
} from './pipeline-wire.js';
import { PipelineAutoTuner, orderHelpersByRtt, orderHelpersByRingTsp, planHybridTopology, recommendedMicrobatchDepth, ringCycleRttMs, selectMinHopHelpers } from './pipeline-tuner.js';

// Ultra-fast zero-VRAM suffix matcher in JS (<0.02 ms) used to propose 1-3 token continuations
// for async double-buffered WAN lookahead while the previous speculative frame is still in flight.
function proposeLookaheadNgram(history, k = 3, minGram = 2, maxGram = 4) {
  const n = history.length;
  if (k <= 0 || n < minGram + 1) return [];
  const winStart = Math.max(0, n - 2048);
  for (let g = Math.min(maxGram, n - 1); g >= minGram; g--) {
    const limit = n - g - 1;
    outer: for (let pos = limit; pos >= winStart; pos--) {
      for (let j = 0; j < g; j++) {
        if (history[pos + j] !== history[n - g + j]) continue outer;
      }
      const start = pos + g;
      const end = Math.min(start + k, n);
      if (end > start) return history.slice(start, end);
    }
  }
  return [];
}
import { enforceShardDiskCap, ensureModelMetadata, ensureStageShards, listCachedShardRepos } from './pipeline-shards.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const RAW_STAGE_SERVER = resolve(HERE, '../workers/pipeline/stage_server.py');
export const DEFAULT_STAGE_SERVER = RAW_STAGE_SERVER.replace(/app\.asar([\\/])/, 'app.asar.unpacked$1');

const STATUS = { stopped: 'stopped', waiting: 'waiting', starting: 'starting', running: 'running', failed: 'failed' };
const WORKER_READY_TIMEOUT_MS = 60_000;
const MAX_HTTP_BODY_BYTES = 10 * 1024 * 1024;
const DEFAULT_SPECULATIVE_K = 5;
const MAX_DECODE_BATCH = 16;
const BATCH_COALESCE_MS = 2;
const PREFIX_CACHE_MAX_ENTRIES = 12;
const PREFIX_CACHE_MIN_TOKENS = 16;
const NOT_OWN = 'This machine helps only machines its owner paired with it';

// Finds the longest cached KV prefix matching `promptIds` (strictly shorter than `promptIds.length`
// so at least 1 new suffix token runs to sample the first token). When `exactOnly` is true (hybrid
// linear-attention stages without O(1) recurrent trim), matches only at exact saved snapshot boundaries.
export function findBestPrefixMatch(prefixMap, promptIds, { minLen = PREFIX_CACHE_MIN_TOKENS, exactOnly = false } = {}) {
  if (!prefixMap || !prefixMap.size || !Array.isArray(promptIds) || promptIds.length <= minLen) return null;
  let best = null;
  for (const [prefixId, entry] of prefixMap.entries()) {
    const cached = entry?.tokenIds;
    if (!Array.isArray(cached) || cached.length < minLen) continue;
    if (exactOnly || entry.exactOnly) {
      if (cached.length >= promptIds.length) continue;
      let eq = true;
      for (let i = 0; i < cached.length; i++) {
        if (cached[i] !== promptIds[i]) { eq = false; break; }
      }
      if (eq && (!best || cached.length > best.len)) {
        best = { prefixId, len: cached.length };
      }
      continue;
    }
    const maxCheck = Math.min(cached.length, promptIds.length - 1);
    if (maxCheck < minLen || (best && maxCheck <= best.len)) continue;
    let m = 0;
    while (m < maxCheck && cached[m] === promptIds[m]) m++;
    if (m >= minLen && (!best || m > best.len)) {
      best = { prefixId, len: m };
    }
  }
  return best;
}

function extractHost(address) {
  if (!address || typeof address !== 'string') return null;
  if (address.startsWith('[')) {
    const end = address.indexOf(']');
    return end > 1 ? address.slice(1, end) : null;
  }
  const colon = address.lastIndexOf(':');
  return colon > 0 ? address.slice(0, colon) : address;
}

// Extracts `{ repo, revision }` if `dirPath` is inside a standard Hugging Face cache snapshot
// (`.../models--org--repo/snapshots/<rev>`), else derives a clean local repo id + dir name.
export async function describeModelDir(dirPath) {
  const real = await realpath(dirPath);
  const configPath = join(real, 'config.json');
  const rawConfig = JSON.parse(await readFile(configPath, 'utf8'));
  const config = rawConfig.text_config && typeof rawConfig.text_config === 'object' ? rawConfig.text_config : rawConfig;
  const numLayers = Number(config.num_hidden_layers ?? config.n_layer ?? config.num_layers);
  if (!Number.isInteger(numLayers) || numLayers < 1) {
    throw new ClusterError(400, `Model config at ${dirPath} is missing a valid layer count (num_hidden_layers / n_layer)`);
  }
  let repo = null;
  let revision = null;
  const parts = real.split(/[\\/]/);
  const snapIdx = parts.lastIndexOf('snapshots');
  if (snapIdx >= 1 && snapIdx + 1 < parts.length && parts[snapIdx - 1].startsWith('models--')) {
    repo = parts[snapIdx - 1].slice('models--'.length).replace(/--/g, '/');
    revision = parts[snapIdx + 1];
  }
  let totalBytes = 0;
  try {
    const idx = JSON.parse(await readFile(join(real, 'model.safetensors.index.json'), 'utf8'));
    if (Number(idx?.metadata?.total_size) > 0) totalBytes = Number(idx.metadata.total_size);
  } catch {}
  if (!totalBytes) {
    try {
      const files = await readdir(real);
      for (const f of files) {
        if (f.endsWith('.safetensors')) totalBytes += (await stat(join(real, f))).size;
      }
    } catch {}
  }
  const modelName = repo || basename(real);
  return { dir: real, repo, revision, modelName, numLayers, hiddenSize: Number(config.hidden_size) || 0, totalBytes, config, rawConfig };
}

function diskWeightBits(config, rawConfig) {
  const mlxBits = Number(rawConfig?.quantization?.bits || config?.quantization?.bits);
  if (mlxBits > 0 && mlxBits <= 8) return mlxBits;
  const qcfg = rawConfig?.quantization_config || config?.quantization_config;
  if (qcfg && typeof qcfg === 'object') {
    const method = String(qcfg.quant_method || '').toLowerCase();
    if (method === 'fp8') return 8;
    if (method === 'compressed-tensors') {
      const g0 = qcfg.config_groups && Object.values(qcfg.config_groups)[0];
      const bits = Number(g0?.weights?.num_bits);
      return bits > 0 ? bits : 4;
    }
    const bits = Number(qcfg.bits);
    if (bits > 0 && bits <= 8) return bits;
  }
  return 16;
}

function effectiveModelBytes(modelInfo, quantizeBits) {
  const total = Number(modelInfo?.totalBytes) || 0;
  if (!total) return 0;
  const onDisk = diskWeightBits(modelInfo.config, modelInfo.rawConfig);
  const target = Number(quantizeBits) || 0;
  if (target > 0 && target < onDisk) {
    return Math.round(total * (target / onDisk) * 1.08);
  }
  return total;
}

// Safely resolves a remote helper's local model directory for `{ repo, revision }`.
// Never accepts arbitrary paths from a peer: checks only explicitly allowed local roots.
async function resolveHelperModelDir({ repo, revision, configuredDir, modelsDir, hfCacheDir }) {
  const candidates = [];
  if (configuredDir) candidates.push(configuredDir);
  if (repo && revision && /^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(repo) && /^[A-Za-z0-9._-]+$/.test(revision)) {
    const safeRepoDir = `models--${repo.replace('/', '--')}`;
    if (hfCacheDir) candidates.push(join(hfCacheDir, safeRepoDir, 'snapshots', revision));
    if (modelsDir) {
      candidates.push(join(modelsDir, safeRepoDir, 'snapshots', revision));
      candidates.push(join(modelsDir, repo.replace('/', '--')));
      candidates.push(join(modelsDir, basename(repo)));
    }
  }
  for (const cand of candidates) {
    try {
      const info = await describeModelDir(cand);
      if (repo && info.repo && info.repo !== repo) continue;
      if (revision && info.revision && info.revision !== revision) continue;
      return info;
    } catch {}
  }
  throw new ClusterError(404, `Matching model snapshot (${repo ?? 'local'}${revision ? `@${revision.slice(0, 8)}` : ''}) not found on this helper`);
}

// Builds a 1-click distributed Tensor Parallel launcher command (`torchrun` for local multi-GPU
// CUDA NCCL, or `mlx.launch` for local Thunderbolt 5 JACCL RDMA / Ring) when `tpSize > 1`.
export function buildLocalTpWorkerCommand({
  command,
  backend = 'auto',
  tpSize = 1,
  tpHostfile = null,
  tpIbvDevices = null,
}) {
  const n = Math.max(1, Math.min(8, Math.floor(Number(tpSize) || 1)));
  if (n <= 1 || !Array.isArray(command) || !command.length) {
    return { command, env: {} };
  }
  const [pyBin, ...rest] = command;
  if (backend === 'mlx') {
    const isJaccl = Boolean(tpIbvDevices);
    const mlxBackend = isJaccl ? 'jaccl' : 'ring';
    const launchArgs = ['-m', 'mlx.distributed_run', '--backend', mlxBackend];
    if (tpHostfile) launchArgs.push('--hostfile', String(tpHostfile));
    else launchArgs.push('-n', String(n));
    launchArgs.push('--', pyBin, ...rest);
    return {
      command: [pyBin, ...launchArgs],
      env: {
        SIDECAR_MLX_TP_BACKEND: mlxBackend,
        ...(isJaccl ? { MLX_IBV_DEVICES: String(tpIbvDevices), MLX_METAL_FAST_SYNCH: '1' } : {}),
        ...(tpHostfile ? { MLX_HOSTFILE: String(tpHostfile) } : {}),
      },
    };
  }
  // PyTorch local multi-GPU NCCL via `python -m torch.distributed.run` (works across venvs without PATH).
  return {
    command: [pyBin, '-m', 'torch.distributed.run', '--standalone', `--nproc_per_node=${n}`, ...rest],
    env: {},
  };
}

// Spawns a stage worker subprocess on a fresh private Unix domain socket (POSIX) or authenticated
// loopback TCP port (Windows) and resolves to a connected SocketFrameClient.
export async function spawnStageWorker({
  command,
  backend = 'auto',
  device = 'auto',
  tpSize = 1,
  tpHostfile = null,
  tpIbvDevices = null,
  maxVramMb = 0,
  timeoutMs = WORKER_READY_TIMEOUT_MS,
  useTcpIpc = process.platform === 'win32',
}) {
  const dir = useTcpIpc ? null : await mkdtemp(join(tmpdir(), 'sidecar-stage-'));
  const socketPath = dir ? join(dir, 'stage.sock') : null;
  const ipcToken = useTcpIpc ? randomBytes(32) : null;
  const tlsCreds = generateEphemeralTlsCert('sidecar-tensor');
  const launched = buildLocalTpWorkerCommand({ command, backend, tpSize, tpHostfile, tpIbvDevices });
  const [bin, ...baseArgs] = launched.command;
  const ipcArgs = useTcpIpc ? ['--tcp-port', '0'] : ['--socket', socketPath];
  // Per-GPU OS process isolation: when targeting a specific `cuda:N` (with tpSize=1), pin CUDA_VISIBLE_DEVICES
  // to that GPU and run `--device cuda:0` inside its own Python process so multi-GPU hosts never suffer GIL contention.
  let effectiveDevice = device;
  let cudaVisibleOverride = null;
  const cudaIdxMatch = Number(tpSize) <= 1 ? /^cuda:(\d+)$/.exec(String(device || '')) : null;
  if (cudaIdxMatch) {
    const reqIdx = Number(cudaIdxMatch[1]);
    const existing = process.env.CUDA_VISIBLE_DEVICES ? process.env.CUDA_VISIBLE_DEVICES.split(',').map(s => s.trim()).filter(Boolean) : null;
    cudaVisibleOverride = existing && reqIdx < existing.length ? existing[reqIdx] : String(reqIdx);
    effectiveDevice = 'cuda:0';
  }
  const args = [...baseArgs, ...ipcArgs, '--backend', backend, '--device', effectiveDevice];
  const env = {
    ...process.env,
    ...launched.env,
    SIDECAR_TLS_CERT_PEM: tlsCreds.certPem,
    SIDECAR_TLS_KEY_PEM: tlsCreds.keyPem,
    ...(cudaVisibleOverride !== null
      ? {
          CUDA_VISIBLE_DEVICES: cudaVisibleOverride,
          HIP_VISIBLE_DEVICES: cudaVisibleOverride,
          ROCR_VISIBLE_DEVICES: cudaVisibleOverride,
        }
      : {}),
    ...(ipcToken ? { SIDECAR_IPC_TOKEN: ipcToken.toString('hex') } : {}),
    ...(maxVramMb > 0 ? { SIDECAR_MAX_VRAM_MB: String(Math.round(maxVramMb)) } : {}),
  };
  const child = spawn(bin, args, { stdio: ['ignore', 'pipe', 'pipe'], env });

  let stderrTail = '';
  child.stderr.on('data', chunk => {
    stderrTail = (stderrTail + chunk.toString('utf8')).slice(-4000);
  });

  const readyInfo = await new Promise((resolveReady, rejectReady) => {
    let stdoutBuf = '';
    const timer = setTimeout(() => {
      cleanup().catch(() => {});
      rejectReady(new ClusterError(504, `Stage worker did not become ready within ${timeoutMs}ms${stderrTail ? `: ${stderrTail.trim()}` : ''}`));
    }, timeoutMs);
    timer.unref();

    const onExit = (code, signal) => {
      clearTimeout(timer);
      rejectReady(new ClusterError(500, `Stage worker exited early (${signal ?? code})${stderrTail ? `: ${stderrTail.trim()}` : ''}`));
    };
    child.once('exit', onExit);
    child.once('error', err => {
      clearTimeout(timer);
      rejectReady(new ClusterError(500, `Could not start stage worker (${bin}): ${err.message}`));
    });
    child.stdout.on('data', chunk => {
      stdoutBuf += chunk.toString('utf8');
      const nl = stdoutBuf.indexOf('\n');
      if (nl === -1) return;
      const line = stdoutBuf.slice(0, nl).trim();
      clearTimeout(timer);
      child.off('exit', onExit);
      try {
        const parsed = JSON.parse(line);
        if (!parsed.ready) throw new Error('Missing ready flag');
        resolveReady(parsed);
      } catch (err) {
        rejectReady(new ClusterError(500, `Unexpected stage worker banner: ${line}`));
      }
    });
  });

  const socket = await new Promise((resolveSock, rejectSock) => {
    const s = useTcpIpc
      ? connectSocket({ host: '127.0.0.1', port: Number(readyInfo.tcp_port) })
      : connectSocket(socketPath);
    s.once('connect', () => {
      if (useTcpIpc) {
        s.setNoDelay(true);
        if (ipcToken) s.write(ipcToken);
      }
      resolveSock(s);
    });
    s.once('error', rejectSock);
  });
  const client = new SocketFrameClient(socket);

  async function cleanup() {
    client.close();
    if (child.exitCode === null && !child.killed) {
      child.kill(process.platform === 'win32' ? undefined : 'SIGTERM');
      await new Promise(r => {
        const t = setTimeout(() => {
          if (child.exitCode === null) child.kill(process.platform === 'win32' ? undefined : 'SIGKILL');
          r();
        }, 2500);
        t.unref();
        child.once('exit', () => { clearTimeout(t); r(); });
      });
    }
    if (dir) await rm(dir, { recursive: true, force: true }).catch(() => {});
  }

  return { child, client, info: readyInfo, stop: cleanup };
}

// Wraps a remote stage reachable over a secondary iroh QUIC binary stream with the exact same
// `.request(op, meta, payload)` interface as a local `SocketFrameClient`.
class RemoteStageClient {
  #stream;
  #queue = Promise.resolve();
  #closed = false;

  constructor(stream) {
    this.#stream = stream;
  }

  get closed() {
    return this.#closed;
  }

  async init() {
    await writeIrohChunked(this.#stream.send, PIPELINE_MAGIC);
  }

  request(op, meta = {}, payload = null) {
    const run = this.#queue.then(async () => {
      if (this.#closed) throw new Error('Remote stage stream is closed');
      await writeIrohFrame(this.#stream.send, op, meta, payload);
      const reply = await readIrohFrame(this.#stream.recv);
      if (reply.op === OP_ERROR) {
        throw new Error(reply.meta?.error || 'Remote pipeline stage error');
      }
      return reply;
    });
    this.#queue = run.then(() => {}, () => {});
    return run;
  }

  close() {
    if (this.#closed) return;
    this.#closed = true;
    this.#stream.send.finish().catch(() => {});
    this.#stream.recv.stop(0n).catch(() => {});
  }
}

// One active N-stage pipeline replica: Stage 0 (local) + Stages 1..N-1 (remote over iroh QUIC,
// either direct stage-to-stage chained ring or star-routed). Supports true continuous GPU
// micro-batching (OP_FORWARD_BATCH), RTT/bandwidth auto-tuning (PipelineAutoTuner), and
// adaptive fused speculative decoding.
class PipelineReplica {
  #headWorker;
  #stages; // [{ role: 'local' | 'remote' | 'local-tail', peerId, client, start_layer, end_layer, info }]
  #execStages; // Active RPC stages (when direct TLS 1.3 or ring chaining is active, this is [Stage 0] or [Stage 0, Stage 1, ...])
  #ringChained;
  #directTransport;
  #shielded;
  #modelInfo;
  #wireDtype;
  #speculativeMode;
  #eosIds;
  #hasDraft;
  #hasEagle3;
  #needsPleIds;
  #supportsBatch;
  #supportsPrefixCache;
  #prefixExactOnly;
  #prefixCache = new Map();
  #prefixHits = 0;
  #prefixSavedTokens = 0;
  #tuner;
  #inFlight = 0;
  #decodeInFlight = 0;
  #batchQueue = [];
  #batchTimer = null;
  #batchRunning = 0;
  #onStats;

  constructor({
    headWorker,
    stages,
    execStages = null,
    ringChained = false,
    directTransport = false,
    shielded = false,
    modelInfo,
    wireDtype = 'auto',
    speculativeMode = 'auto',
    eosIds = [],
    hasDraft = false,
    initialRttMs = 1,
    initialLinkMbps = 180,
    onStats = null,
  }) {
    this.#headWorker = headWorker;
    this.#stages = stages;
    this.#execStages = execStages ?? stages;
    this.#ringChained = ringChained;
    this.#directTransport = directTransport;
    this.#shielded = shielded;
    this.#modelInfo = modelInfo;
    this.#wireDtype = wireDtype;
    this.#speculativeMode = speculativeMode;
    this.#eosIds = new Set(eosIds);
    this.#hasDraft = hasDraft;
    this.#hasEagle3 = Boolean(stages.at(-1)?.info?.eagle3 || stages.at(-1)?.info?.mtp_head);
    // In shielded mode, never send raw token_ids to remote stages.
    this.#needsPleIds = !shielded && (stages.some(s => Boolean(s.info?.needs_ple_ids)) || Boolean(modelInfo.config?.ple_layer_ids?.length));
    this.#supportsBatch = stages.every(s => s.info?.supports_batch !== false);
    this.#supportsPrefixCache = stages.length > 0 && stages.every(s => s.info?.supports_prefix_cache === true);
    this.#prefixExactOnly = stages.some(s => s.info?.prefix_cache_exact_only === true);
    this.#tuner = new PipelineAutoTuner({ initialRttMs, initialLinkMbps });
    this.#onStats = onStats;
  }

  get inFlight() {
    return this.#inFlight;
  }

  describe() {
    const snap = this.#tuner.snapshot();
    const stageDesc = this.#stages.map(s => ({
      role: s.role,
      peer_id: s.peerId,
      start_layer: s.start_layer,
      end_layer: s.end_layer,
      backend: s.info?.backend ?? 'unknown',
      device: s.info?.device ?? 'unknown',
      vram_mb: s.info?.vram_mb ?? 0,
      bandwidth_gbps: s.info?.bandwidth_gbps ?? 0,
      measured_gbps: s.info?.measured_gbps ?? null,
      quantized_bits: s.info?.quantized_bits ?? 0,
      quant_backend: s.info?.quant_backend ?? null,
      tp_size: s.info?.tp_size ?? 1,
      active_mb: s.info?.active_mb ?? 0,
    }));
    const payoutShares = computePayoutShares(stageDesc);
    const shareByPeer = new Map(payoutShares.map(p => [p.peer_id, p.share_pct]));
    for (const s of stageDesc) s.share_pct = shareByPeer.get(s.peer_id) ?? 0;
    return {
      model: this.#modelInfo.modelName,
      repo: this.#modelInfo.repo,
      revision: this.#modelInfo.revision,
      num_layers: this.#modelInfo.numLayers,
      speculative: this.#hasEagle3 || this.#hasDraft || this.#speculativeMode === 'ngram' || this.#speculativeMode === 'tree',
      speculative_mode: this.#stages.at(-1)?.info?.mtp_head ? 'mtp' : (this.#stages.at(-1)?.info?.eagle3 ? 'eagle3' : (this.#hasDraft ? 'draft' : this.#speculativeMode)),
      ring_chained: this.#ringChained,
      direct_transport: this.#directTransport,
      shielded: this.#shielded,
      payout_shares: payoutShares,
      ring_rtt_ms: snap.ring_rtt_ms,
      wire_dtype: this.#wireDtype,
      batched: this.#supportsBatch,
      prefix_cache: {
        enabled: this.#supportsPrefixCache,
        entries: this.#prefixCache.size,
        hits: this.#prefixHits,
        saved_tokens: this.#prefixSavedTokens,
      },
      tuner: snap,
      stages: stageDesc,
    };
  }

  #wireForSeqLen(seqLen) {
    const hidden = this.#stages[0]?.info?.hidden_size || this.#modelInfo.hiddenSize || 1024;
    const allSupportInt8 = this.#stages.length > 0 && this.#stages.every(s => Array.isArray(s.info?.wire_dtypes) && s.info.wire_dtypes.includes('int8'));
    const allSupportInt4 = this.#stages.length > 0 && this.#stages.every(s => Array.isArray(s.info?.wire_dtypes) && s.info.wire_dtypes.includes('int4'));
    const hasTorchStage = this.#stages.some(s => s.info?.backend === 'torch');
    return this.#tuner.chooseWireDtype(this.#wireDtype, seqLen, hidden, {
      preferInt8: allSupportInt8 && hasTorchStage,
      allowInt4: allSupportInt4,
    });
  }

  async #forwardAllStages(sessionId, { tokenIds, truncateTo = null, compactTree = null, treeParents = null, treeTokens = null, draftIds = null, decodePrevIds = null, temperature = 0, topP = 1, seed = null, eagle3K = 0, eagle3LookaheadK = 0, eagle3Tree = null, eagle3PromptTail = null, lookahead = false, expectKvLen = null, prefixRestore = null, savePrefixId = null, prefillOnly = false, onDecodedDelta = null }) {
    const seqLen = tokenIds.length;
    const wire = this.#wireForSeqLen(seqLen);
    const samplingFields = prefillOnly
      ? { prefill_only: true }
      : {
          ...(temperature > 0 ? { temperature } : {}),
          ...(topP < 1 ? { top_p: topP } : {}),
          ...(temperature > 0 && seed !== null ? { seed } : {}),
          ...(draftIds ? { draft_ids: draftIds } : {}),
          ...(treeTokens ? { tree_tokens: treeTokens } : {}),
          ...(treeParents ? { tree_parents: treeParents } : {}),
          ...(eagle3Tree ? { eagle3_tree: eagle3Tree, eos_token_ids: [...this.#eosIds] } : {}),
          ...(eagle3K > 0 ? { eagle3_k: eagle3K, eos_token_ids: [...this.#eosIds] } : {}),
          ...(eagle3LookaheadK > 0 ? { eagle3_lookahead_k: eagle3LookaheadK } : {}),
          ...(eagle3PromptTail ? { eagle3_prompt_tail: eagle3PromptTail } : {}),
        };
    let currentMeta = {
      session_id: sessionId,
      token_ids: tokenIds,
      out_wire_dtype: wire,
      ...(truncateTo !== null ? { truncate_to: truncateTo } : {}),
      ...(compactTree ? { compact_tree: compactTree } : {}),
      ...(treeParents ? { tree_parents: treeParents } : {}),
      ...(decodePrevIds?.length ? { decode_prev_ids: decodePrevIds } : {}),
      ...(lookahead ? { lookahead: true, ...(expectKvLen !== null ? { expect_kv_len: expectKvLen } : {}) } : {}),
      ...(prefixRestore ? { prefix_restore: prefixRestore } : {}),
      ...(savePrefixId ? { save_prefix_id: savePrefixId } : {}),
      ...(prefillOnly ? { prefill_only: true } : {}),
    };
    let currentPayload = null;

    const t0 = performance.now();
    let wireBytes = 0;
    for (let i = 0; i < this.#execStages.length; i++) {
      const stage = this.#execStages[i];
      const isFirst = i === 0;
      const isLast = i === this.#execStages.length - 1;
      const isTail = stage.role === 'local-tail';
      const reqMeta = isFirst
        ? { ...currentMeta, ...(isLast ? samplingFields : {}) }
        : {
            ...(isTail ? { helper: 'tail_forward' } : {}),
            session_id: sessionId,
            seq_len: currentMeta.seq_len,
            wire_dtype: currentMeta.wire_dtype,
            ...(currentMeta.main_bytes !== undefined ? { main_bytes: currentMeta.main_bytes, aux_taps: currentMeta.aux_taps } : {}),
            ...(this.#needsPleIds && !isTail ? { token_ids: tokenIds } : {}),
            ...(truncateTo !== null ? { truncate_to: truncateTo } : {}),
            ...(compactTree ? { compact_tree: compactTree } : {}),
            ...(treeParents ? { tree_parents: treeParents } : {}),
            ...(lookahead ? { lookahead: true, ...(expectKvLen !== null ? { expect_kv_len: expectKvLen } : {}) } : {}),
            ...(prefixRestore ? { prefix_restore: prefixRestore } : {}),
            ...(savePrefixId ? { save_prefix_id: savePrefixId } : {}),
            ...(isLast ? samplingFields : { out_wire_dtype: wire }),
          };
      if (!isFirst && currentPayload) wireBytes += currentPayload.length;
      const reply = await stage.client.request(OP_FORWARD, reqMeta, isFirst ? null : currentPayload);
      if (isFirst && reply.meta.decoded_delta && onDecodedDelta) {
        onDecodedDelta(reply.meta.decoded_delta);
      }
      currentMeta = reply.meta;
      currentPayload = reply.payload;
      if (currentMeta.skipped_lookahead || currentMeta.prefix_miss) break;
    }
    if (!draftIds && !treeTokens && !lookahead && seqLen === 1) {
      this.#tuner.recordPlainStep({ totalMs: performance.now() - t0, payloadBytes: wireBytes });
    }
    return currentMeta;
  }

  async #forwardFromStage1(sessionId, stage0Meta, stage0Payload, { tokenIds, truncateTo = null, compactTree = null, treeParents = null, treeTokens = null, draftIds = null, temperature = 0, topP = 1, seed = null }) {
    // When Stage 0 already chained directly over pinned TLS 1.3 all the way to the final stage, we're done!
    if (stage0Meta.direct_chained || stage0Meta.sampled) return stage0Meta;
    const wire = this.#wireForSeqLen(stage0Meta.seq_len);
    const samplingFields = {
      ...(temperature > 0 ? { temperature } : {}),
      ...(topP < 1 ? { top_p: topP } : {}),
      ...(temperature > 0 && seed !== null ? { seed } : {}),
      ...(draftIds ? { draft_ids: draftIds } : {}),
      ...(treeTokens ? { tree_tokens: treeTokens } : {}),
      ...(treeParents ? { tree_parents: treeParents } : {}),
    };
    let currentMeta = stage0Meta;
    let currentPayload = stage0Payload;
    for (let i = 1; i < this.#execStages.length; i++) {
      const stage = this.#execStages[i];
      const isLast = i === this.#execStages.length - 1;
      const isTail = stage.role === 'local-tail';
      const reqMeta = {
        ...(isTail ? { helper: 'tail_forward' } : {}),
        session_id: sessionId,
        seq_len: currentMeta.seq_len,
        wire_dtype: currentMeta.wire_dtype,
        ...(this.#needsPleIds && !isTail ? { token_ids: tokenIds } : {}),
        ...(truncateTo !== null ? { truncate_to: truncateTo } : {}),
        ...(compactTree ? { compact_tree: compactTree } : {}),
        ...(treeParents ? { tree_parents: treeParents } : {}),
        ...(isLast ? samplingFields : { out_wire_dtype: wire }),
      };
      const reply = await stage.client.request(OP_FORWARD, reqMeta, currentPayload);
      currentMeta = reply.meta;
      currentPayload = reply.payload;
    }
    return currentMeta;
  }

  // Continuous-batching micro-batch pipeline scheduler:
  // - For 1-3 active sessions: runs 1 lock-step batch (0 ms overhead, zero cache thrashing).
  // - For >=4 active sessions across 2+ stages: splits into 2 overlapping micro-batches in flight
  //   simultaneously (up to 3 on >=8 ms WAN links) so Stage 0 computes Micro-Batch B while Stage 1
  //   computes Micro-Batch A — pushing multi-GPU utilization toward ~90-95% on BOTH LAN and WAN!
  #enqueueBatchedDecode(item) {
    return new Promise((resolve, reject) => {
      this.#batchQueue.push({ ...item, resolve, reject });
      this.#maybeDispatchBatch();
    });
  }

  #pipelineBatchPlan() {
    const active = Math.max(1, this.#decodeInFlight);
    const stageCount = this.#stages.length;
    const maxInFlight = this.#tuner.chooseMicrobatchDepth(active, stageCount);
    if (maxInFlight <= 1) {
      return { maxInFlight: 1, microSize: Math.min(active, MAX_DECODE_BATCH) };
    }
    const microSize = Math.min(MAX_DECODE_BATCH, Math.max(2, Math.ceil(active / maxInFlight)));
    return { maxInFlight, microSize };
  }

  #maybeDispatchBatch() {
    if (!this.#batchQueue.length) return;
    const { maxInFlight, microSize } = this.#pipelineBatchPlan();
    if (this.#batchRunning >= maxInFlight) return;
    if (this.#batchQueue.length >= microSize) {
      clearTimeout(this.#batchTimer);
      this.#batchTimer = null;
      // Continuous iteration-level dispatch: fill all D WAN micro-batch lanes immediately!
      while (this.#batchQueue.length >= microSize && this.#batchRunning < maxInFlight) {
        this.#flushDecodeBatch(microSize);
      }
    } else if (!this.#batchTimer) {
      this.#batchTimer = setTimeout(() => {
        this.#batchTimer = null;
        const plan = this.#pipelineBatchPlan();
        while (this.#batchQueue.length > 0 && this.#batchRunning < plan.maxInFlight) {
          this.#flushDecodeBatch(plan.microSize);
        }
      }, BATCH_COALESCE_MS);
      this.#batchTimer.unref?.();
    }
  }

  async #flushDecodeBatch(maxTake = MAX_DECODE_BATCH) {
    if (!this.#batchQueue.length) return;
    const items = this.#batchQueue.splice(0, Math.max(1, Math.min(maxTake, MAX_DECODE_BATCH)));
    this.#batchRunning++;
    try {
      if (items.length === 1) {
        const it = items[0];
        const res = await this.#forwardAllStages(it.sessionId, {
          tokenIds: [it.tokenId],
          decodePrevIds: it.decodePrevIds,
          temperature: it.temperature,
          topP: it.topP,
          seed: it.seed,
          onDecodedDelta: it.onDecodedDelta,
        });
        it.resolve(res.tokens?.[0]);
        return;
      }

      const sessionIds = items.map(it => it.sessionId);
      const tokenIds = items.map(it => it.tokenId);
      const temperatures = items.map(it => it.temperature);
      const topPs = items.map(it => it.topP);
      const seeds = items.map(it => it.seed);
      const decodePrevMap = {};
      for (const it of items) {
        if (it.decodePrevIds?.length) decodePrevMap[it.sessionId] = it.decodePrevIds;
      }
      const wire = this.#wireForSeqLen(items.length);
      let currentMeta = {
        session_ids: sessionIds,
        token_ids: tokenIds,
        out_wire_dtype: wire,
        ...(Object.keys(decodePrevMap).length ? { decode_prev_map: decodePrevMap } : {}),
      };
      let currentPayload = null;
      const t0 = performance.now();
      let wireBytes = 0;

      for (let i = 0; i < this.#execStages.length; i++) {
        const stage = this.#execStages[i];
        const isFirst = i === 0;
        const isLast = i === this.#execStages.length - 1;
        const isTail = stage.role === 'local-tail';
        const reqMeta = isFirst
          ? { ...currentMeta, ...(isLast ? { temperatures, top_ps: topPs, seeds } : {}) }
          : {
              ...(isTail ? { tail_stage: true } : {}),
              session_ids: sessionIds,
              batch_size: items.length,
              seq_len: 1,
              wire_dtype: currentMeta.wire_dtype,
              ...(this.#needsPleIds && !isTail ? { token_ids: tokenIds } : {}),
              ...(isLast ? { temperatures, top_ps: topPs, seeds } : { out_wire_dtype: wire }),
            };
        if (!isFirst && currentPayload) wireBytes += currentPayload.length;
        const reply = await stage.client.request(OP_FORWARD_BATCH, reqMeta, isFirst ? null : currentPayload);
        if (isFirst && reply.meta.decoded_deltas) {
          for (const it of items) {
            const d = reply.meta.decoded_deltas[it.sessionId];
            if (d) it.onDecodedDelta?.(d);
          }
        }
        currentMeta = reply.meta;
        currentPayload = reply.payload;
      }

      this.#tuner.recordPlainStep({ totalMs: performance.now() - t0, payloadBytes: wireBytes });
      const tokens = currentMeta.tokens ?? [];
      for (let i = 0; i < items.length; i++) {
        items[i].resolve(tokens[i]);
      }
    } catch (err) {
      for (const it of items) it.reject(err);
    } finally {
      this.#batchRunning--;
      if (this.#batchQueue.length) this.#maybeDispatchBatch();
    }
  }

  #recordPrefixEntry(prefixId, tokenIds) {
    if (!this.#supportsPrefixCache || !prefixId || !Array.isArray(tokenIds) || tokenIds.length < PREFIX_CACHE_MIN_TOKENS) return;
    this.#prefixCache.delete(prefixId);
    this.#prefixCache.set(prefixId, { tokenIds: [...tokenIds], exactOnly: this.#prefixExactOnly });
    while (this.#prefixCache.size > PREFIX_CACHE_MAX_ENTRIES) {
      const oldest = this.#prefixCache.keys().next().value;
      if (oldest !== undefined) this.#prefixCache.delete(oldest);
      else break;
    }
  }

  async #closeSession(sessionId, { savePrefixId = null } = {}) {
    await Promise.allSettled(this.#execStages.map(s => s.client.request(OP_CLOSE, {
      session_id: sessionId,
      ...(savePrefixId ? { save_prefix_id: savePrefixId } : {}),
    })));
  }

  // Runs one chat completion end-to-end across all stages, automatically coalescing concurrent
  // sessions into batched GPU + TLS/QUIC forward passes (`OP_FORWARD_BATCH`), running Prompt-Lookup
  // N-gram / Tree / Draft speculation, and supporting mid-stream token-history replay failover!
  async generate({ messages, maxTokens = 256, temperature = 0, topP = 1, seed = null, thinking = null, signal = null, onToken = null, replayPrefixIds = null, onProgress = null }) {
    this.#inFlight++;
    const sessionId = randomUUID();
    const useSeed = seed ?? randomInt(1, 0x7fffffff);
    const tStart = performance.now();
    let firstTokenMs = null;
    let specDrafted = 0;
    let specAccepted = 0;
    let inDecode = false;
    let closeSavePrefixId = null;
    try {
      if (signal?.aborted) throw new Error('Request canceled');
      const tokRes = await this.#headWorker.client.request(OP_FORWARD, {
        helper: 'tokenize',
        messages,
        ...(thinking === false ? { thinking: false } : {}),
      });
      const basePromptIds = tokRes.meta.token_ids ?? [];
      const promptIds = replayPrefixIds?.length ? [...basePromptIds, ...replayPrefixIds] : basePromptIds;
      if (Array.isArray(tokRes.meta.eos_token_ids)) {
        for (const id of tokRes.meta.eos_token_ids) this.#eosIds.add(id);
      }
      if (!promptIds.length) throw new Error('Empty prompt after tokenization');

      // Adaptive prefill chunk size + Multi-Stage KV Prefix Caching (skips repeated system/chat prefix!).
      const hidden = this.#stages[0]?.info?.hidden_size || this.#modelInfo.hiddenSize || 1024;
      const chunkTokens = this.#tuner.choosePrefillChunkSize(hidden);
      let startOffset = 0;
      let prefixRestore = null;
      if (this.#supportsPrefixCache) {
        const hit = findBestPrefixMatch(this.#prefixCache, promptIds, { exactOnly: this.#prefixExactOnly });
        if (hit) {
          startOffset = hit.len;
          prefixRestore = { prefix_id: hit.prefixId, prefix_len: hit.len };
          const cur = this.#prefixCache.get(hit.prefixId);
          if (cur) {
            this.#prefixCache.delete(hit.prefixId);
            this.#prefixCache.set(hit.prefixId, cur);
          }
        }
      }
      const promptPrefixId = (this.#supportsPrefixCache && promptIds.length >= PREFIX_CACHE_MIN_TOKENS)
        ? `pf-${randomUUID().slice(0, 12)}`
        : null;
      let lastReply = null;
      const runPrefill = async (fromOffset, restoreSpec) => {
        const chunks = [];
        for (let offset = fromOffset; offset < promptIds.length; offset += chunkTokens) {
          chunks.push({
            offset,
            tokens: promptIds.slice(offset, offset + chunkTokens),
            isFirst: offset === fromOffset,
            isFinal: offset + chunkTokens >= promptIds.length,
          });
        }
        const buildOpts = c => {
          const useEaglePrefill = this.#hasEagle3 && c.isFinal && c.offset === 0 && this.#decodeInFlight === 0 && maxTokens >= 2;
          const prefillLookaheadK = (useEaglePrefill && this.#stages.length >= 2 && this.#tuner.shouldAsyncLookahead({ topProb: 0.5, chainLen: 4, hasDraftLookahead: true })) ? 3 : 0;
          const prefillTree = useEaglePrefill && this.#speculativeMode !== 'off' && prefillLookaheadK === 0
            ? this.#tuner.chooseSpeculativeTree(Math.min(20, maxTokens))
            : null;
          return {
            tokenIds: c.tokens,
            temperature,
            topP,
            seed: useSeed,
            prefillOnly: !c.isFinal,
            ...(c.isFirst && restoreSpec ? { prefixRestore: restoreSpec } : {}),
            ...(c.isFinal && promptPrefixId ? { savePrefixId: promptPrefixId } : {}),
            ...(useEaglePrefill ? { eagle3K: Math.min(4, maxTokens - 1), ...(prefillLookaheadK > 0 ? { eagle3LookaheadK: prefillLookaheadK } : {}), ...(prefillTree ? { eagle3Tree: prefillTree } : {}), eagle3PromptTail: c.tokens.slice(1) } : {}),
          };
        };

        // If restoring a cached prefix, verify chunk 0 first so a prefix_miss aborts before queuing later chunks.
        let startIdx = 0;
        if (restoreSpec && chunks.length > 0) {
          if (signal?.aborted) throw new Error('Request canceled');
          lastReply = await this.#forwardAllStages(sessionId, buildOpts(chunks[0]));
          if (lastReply?.prefix_miss) return false;
          startIdx = 1;
        }
        const rem = chunks.slice(startIdx);
        if (!rem.length) return true;

        // Pipelined chunked prefill across 2+ stages: overlap Stage 0 chunk i+1 with Stage 1..N chunk i
        // while strictly preserving FIFO chunk ordering on every stage!
        if (this.#stages.length >= 2 && rem.length >= 2) {
          if (this.#execStages.length === 1) {
            // Direct TLS 1.3: stage_server.py's 1-thread GPU executor enforces strict Stage 0 FIFO and
            // releases Stage 0 during downstream TLS transit so up to 2 chunks overlap end-to-end!
            const inFlight = [];
            for (const c of rem) {
              if (signal?.aborted) throw new Error('Request canceled');
              const p = this.#forwardAllStages(sessionId, buildOpts(c));
              inFlight.push(p);
              if (inFlight.length >= 2) {
                lastReply = await inFlight.shift();
              }
            }
            while (inFlight.length) {
              lastReply = await inFlight.shift();
            }
            return true;
          }
          // Multi-hop iroh QUIC: per-stage FIFO promise chains overlap Stage 0 chunk i+1 with Stage 1 chunk i!
          const stageChains = this.#execStages.map(() => Promise.resolve());
          const chunkPromises = [];
          for (const c of rem) {
            if (signal?.aborted) throw new Error('Request canceled');
            const opts = buildOpts(c);
            const wire = this.#wireForSeqLen(opts.tokenIds.length);
            const samplingFields = opts.prefillOnly
              ? { prefill_only: true }
              : {
                  ...(temperature > 0 ? { temperature } : {}),
                  ...(topP < 1 ? { top_p: topP } : {}),
                  ...(temperature > 0 && useSeed !== null ? { seed: useSeed } : {}),
                  ...(opts.eagle3Tree ? { eagle3_tree: opts.eagle3Tree, eos_token_ids: [...this.#eosIds] } : {}),
                  ...(opts.eagle3K > 0 ? { eagle3_k: opts.eagle3K, eos_token_ids: [...this.#eosIds] } : {}),
                  ...(opts.eagle3LookaheadK > 0 ? { eagle3_lookahead_k: opts.eagle3LookaheadK } : {}),
                  ...(opts.eagle3PromptTail ? { eagle3_prompt_tail: opts.eagle3PromptTail } : {}),
                };
            let prev = Promise.resolve({ meta: null, payload: null });
            for (let sIdx = 0; sIdx < this.#execStages.length; sIdx++) {
              const stage = this.#execStages[sIdx];
              const isFirst = sIdx === 0;
              const isLast = sIdx === this.#execStages.length - 1;
              const isTail = stage.role === 'local-tail';
              const prevStage = prev;
              const myTurn = Promise.all([stageChains[sIdx], prevStage]).then(async ([, up]) => {
                const reqMeta = isFirst
                  ? {
                      session_id: sessionId,
                      token_ids: opts.tokenIds,
                      out_wire_dtype: wire,
                      ...(opts.savePrefixId ? { save_prefix_id: opts.savePrefixId } : {}),
                      ...(opts.prefillOnly ? { prefill_only: true } : {}),
                    }
                  : {
                      ...(isTail ? { helper: 'tail_forward' } : {}),
                      session_id: sessionId,
                      seq_len: up.meta.seq_len,
                      wire_dtype: up.meta.wire_dtype,
                      ...(up.meta.main_bytes !== undefined ? { main_bytes: up.meta.main_bytes, aux_taps: up.meta.aux_taps } : {}),
                      ...(this.#needsPleIds && !isTail ? { token_ids: opts.tokenIds } : {}),
                      ...(opts.savePrefixId ? { save_prefix_id: opts.savePrefixId } : {}),
                      ...(isLast ? samplingFields : { out_wire_dtype: wire, ...(opts.prefillOnly ? { prefill_only: true } : {}) }),
                    };
                return stage.client.request(OP_FORWARD, reqMeta, isFirst ? null : up.payload);
              });
              stageChains[sIdx] = myTurn.then(() => {}, () => {});
              prev = myTurn;
            }
            chunkPromises.push(prev.then(r => r.meta));
          }
          const metas = await Promise.all(chunkPromises);
          lastReply = metas.at(-1);
          return true;
        }

        for (const c of rem) {
          if (signal?.aborted) throw new Error('Request canceled');
          lastReply = await this.#forwardAllStages(sessionId, buildOpts(c));
          if (lastReply?.prefix_miss) return false;
        }
        return true;
      };
      const prefillOk = await runPrefill(startOffset, prefixRestore);
      if (!prefillOk && prefixRestore) {
        this.#prefixCache.delete(prefixRestore.prefix_id);
        await this.#closeSession(sessionId);
        await runPrefill(0, null);
      } else if (prefixRestore) {
        this.#prefixHits++;
        this.#prefixSavedTokens += startOffset;
      }
      if (promptPrefixId) this.#recordPrefixEntry(promptPrefixId, promptIds);

      const generatedIds = replayPrefixIds?.length ? [...replayPrefixIds] : [];
      let emittedText = '';
      if (replayPrefixIds?.length) {
        const preDec = await this.#headWorker.client.request(OP_FORWARD, { helper: 'decode', token_ids: replayPrefixIds });
        emittedText = preDec.meta.text ?? '';
      }
      let pendingDecodeIds = [];
      let finishReason = 'length';
      let pendingTruncate = null;
      let pendingCompactTree = null;
      let kvLen = promptIds.length;

      const emitDelta = delta => {
        if (!delta) return;
        emittedText += delta;
        onToken?.(delta);
      };

      const recordNewTokens = newIds => {
        const accepted = [];
        let hitStop = false;
        for (const id of newIds) {
          if (this.#eosIds.has(id)) {
            finishReason = 'stop';
            hitStop = true;
            break;
          }
          generatedIds.push(id);
          accepted.push(id);
          if (generatedIds.length >= maxTokens) {
            finishReason = 'length';
            hitStop = true;
            break;
          }
        }
        if (accepted.length) {
          onProgress?.([...generatedIds]);
          if (onToken) pendingDecodeIds.push(...accepted);
        }
        return hitStop;
      };

      let firstTok = lastReply.tokens?.[0];
      if (firstTok === undefined) throw new Error('Final stage returned no token');
      firstTokenMs = Math.round(performance.now() - tStart);
      let done = recordNewTokens([firstTok]);
      let nextInputTok = firstTok;
      let pendingEagleDrafts = Array.isArray(lastReply.next_draft_ids) ? lastReply.next_draft_ids : [];
      let pendingEagleLookahead = Array.isArray(lastReply.next_lookahead_ids) ? lastReply.next_lookahead_ids : [];
      let pendingEagleTree = (Array.isArray(lastReply.next_tree_tokens) && Array.isArray(lastReply.next_tree_parents) && lastReply.next_tree_tokens.length >= 2)
        ? { tokens: lastReply.next_tree_tokens, parents: lastReply.next_tree_parents, prob: Number(lastReply.next_tree_prob ?? 0.5) }
        : null;
      let draftSeedExtra = [];
      let draftSynced = false;
      inDecode = true;
      this.#decodeInFlight++;

      while (!done && generatedIds.length < maxTokens) {
        if (signal?.aborted) throw new Error('Request canceled');
        const toDecode = pendingDecodeIds.length ? pendingDecodeIds : null;
        pendingDecodeIds = [];

        // 0a. Auto-discovered EAGLE-3 / Native MTP Speculative Tree (verifies 8-20 branching tokens in ONE RTT!).
        if (this.#hasEagle3 && this.#decodeInFlight === 1 && pendingEagleTree && pendingEagleTree.tokens.length >= 2 && maxTokens - generatedIds.length >= 2) {
          const tree = pendingEagleTree;
          pendingEagleTree = null;
          const remainingBudget = maxTokens - generatedIds.length - 1;
          const nextTreeCfg = remainingBudget >= 2 ? this.#tuner.chooseSpeculativeTree(Math.min(20, remainingBudget + 1)) : null;
          const tE0 = performance.now();
          const verifyReply = await this.#forwardAllStages(sessionId, {
            tokenIds: tree.tokens,
            treeTokens: tree.tokens,
            treeParents: tree.parents,
            truncateTo: pendingTruncate,
            compactTree: pendingCompactTree,
            decodePrevIds: toDecode,
            temperature,
            topP,
            seed: useSeed,
            ...(nextTreeCfg ? { eagle3Tree: nextTreeCfg } : {}),
            eagle3K: Math.min(this.#tuner.chooseSpeculativeK(6) || 4, Math.max(1, remainingBudget)),
            onDecodedDelta: emitDelta,
          });
          const accepted = Number(verifyReply.accepted_count ?? 0);
          const treeDepth = Math.max(1, ...tree.parents.map((_, idx) => {
            let d = 0; let c = idx;
            while (c > 0 && d < 32) { c = tree.parents[c]; d++; }
            return d;
          }));
          specDrafted += treeDepth;
          specAccepted += accepted;
          this.#tuner.recordSpecStep({
            k: treeDepth,
            accepted,
            draftMs: treeDepth * 0.35,
            verifyTotalMs: performance.now() - tE0,
          });
          const emitted = verifyReply.tokens ?? [];
          const baseKv = kvLen;
          kvLen += 1 + accepted;
          if (Array.isArray(verifyReply.accepted_indices) && verifyReply.accepted_indices.length > 0) {
            pendingCompactTree = { base_len: baseKv, keep_indices: verifyReply.accepted_indices };
            pendingTruncate = null;
          } else {
            pendingCompactTree = null;
            pendingTruncate = kvLen;
          }
          pendingEagleDrafts = Array.isArray(verifyReply.next_draft_ids) ? verifyReply.next_draft_ids : [];
          pendingEagleTree = (Array.isArray(verifyReply.next_tree_tokens) && Array.isArray(verifyReply.next_tree_parents) && verifyReply.next_tree_tokens.length >= 2)
            ? { tokens: verifyReply.next_tree_tokens, parents: verifyReply.next_tree_parents, prob: Number(verifyReply.next_tree_prob ?? 0.5) }
            : null;
          done = recordNewTokens(emitted);
          nextInputTok = emitted.at(-1);
          continue;
        }

        // 0b. Auto-discovered EAGLE-3 / Native MTP linear chain + Async Double-Buffered WAN Lookahead!
        if (this.#hasEagle3 && this.#decodeInFlight === 1 && pendingEagleDrafts.length > 0 && maxTokens - generatedIds.length >= 2) {
          const draftIds = pendingEagleDrafts.slice(0, Math.min(pendingEagleDrafts.length, maxTokens - generatedIds.length - 1));
          const remainingAfterA = maxTokens - generatedIds.length - (1 + draftIds.length);
          const nextTreeCfg = remainingAfterA >= 2 ? this.#tuner.chooseSpeculativeTree(Math.min(20, remainingAfterA + 1)) : null;
          const nextEagleK = Math.min(this.#tuner.chooseSpeculativeK(6) || 4, Math.max(1, maxTokens - generatedIds.length - 1));
          const tE0 = performance.now();

          // Always-On Async Double-Buffered WAN Lookahead: prefer MTP/EAGLE-3 draft continuation
          // (fires on every WAN step!), falling back to n-gram match when no draft lookahead is queued.
          let lookaheadPromise = null;
          let lookaheadToks = null;
          const draftLook = pendingEagleLookahead.slice(0, Math.min(3, remainingAfterA));
          const hasDraftLook = draftLook.length >= 1;
          const canLookahead = this.#stages.length >= 2
            && pendingCompactTree === null
            && remainingAfterA >= 2
            && this.#tuner.shouldAsyncLookahead({ topProb: 0.5, chainLen: draftIds.length, hasDraftLookahead: hasDraftLook });
          if (canLookahead) {
            if (hasDraftLook) {
              lookaheadToks = draftLook;
            } else {
              const predCont = proposeLookaheadNgram([...promptIds, ...generatedIds, ...draftIds], Math.min(3, remainingAfterA));
              if (predCont.length >= 1) {
                lookaheadToks = predCont;
              }
            }
          }
          const wantLookaheadK = (this.#stages.length >= 2 && this.#tuner.shouldAsyncLookahead({ topProb: 0.5, chainLen: nextEagleK, hasDraftLookahead: true })) ? 3 : 0;

          const frameAPromise = this.#forwardAllStages(sessionId, {
            tokenIds: [nextInputTok, ...draftIds],
            draftIds,
            truncateTo: pendingTruncate,
            compactTree: pendingCompactTree,
            decodePrevIds: toDecode,
            temperature,
            topP,
            seed: useSeed,
            ...(nextTreeCfg && !lookaheadToks && !wantLookaheadK ? { eagle3Tree: nextTreeCfg } : {}),
            eagle3K: nextEagleK,
            eagle3LookaheadK: wantLookaheadK,
            onDecodedDelta: emitDelta,
          });

          if (lookaheadToks) {
            const lookDrafts = lookaheadToks.slice(1);
            lookaheadPromise = this.#forwardAllStages(sessionId, {
              tokenIds: lookaheadToks,
              ...(lookDrafts.length ? { draftIds: lookDrafts } : {}),
              temperature,
              topP,
              seed: useSeed,
              ...(nextTreeCfg && !wantLookaheadK ? { eagle3Tree: nextTreeCfg } : {}),
              eagle3K: nextEagleK,
              eagle3LookaheadK: wantLookaheadK,
              lookahead: true,
              expectKvLen: kvLen + 1 + draftIds.length,
            });
          }

          const verifyReply = await frameAPromise;
          const accepted = Number(verifyReply.accepted_count ?? 0);
          specDrafted += draftIds.length;
          specAccepted += accepted;
          this.#tuner.recordSpecStep({
            k: draftIds.length,
            accepted,
            draftMs: draftIds.length * 0.35,
            verifyTotalMs: performance.now() - tE0,
          });
          const emitted = verifyReply.tokens ?? [];
          kvLen += 1 + accepted;
          pendingTruncate = accepted < draftIds.length ? kvLen : null;
          pendingEagleDrafts = Array.isArray(verifyReply.next_draft_ids) ? verifyReply.next_draft_ids : [];
          pendingEagleLookahead = Array.isArray(verifyReply.next_lookahead_ids) ? verifyReply.next_lookahead_ids : [];
          pendingEagleTree = (Array.isArray(verifyReply.next_tree_tokens) && Array.isArray(verifyReply.next_tree_parents) && verifyReply.next_tree_tokens.length >= 2)
            ? { tokens: verifyReply.next_tree_tokens, parents: verifyReply.next_tree_parents, prob: Number(verifyReply.next_tree_prob ?? 0.5) }
            : null;
          pendingCompactTree = null;
          done = recordNewTokens(emitted);
          nextInputTok = emitted.at(-1);

          // Resolve in-flight double-buffered lookahead Frame B cleanly (commit on exact match, else discard & truncate).
          if (lookaheadPromise) {
            const lookReply = await lookaheadPromise.catch(() => null);
            const hitLookahead = !done
              && lookReply
              && !lookReply.skipped_lookahead
              && accepted === draftIds.length
              && emitted.at(-1) === lookaheadToks[0]
              && Array.isArray(lookReply.tokens)
              && lookReply.tokens.length > 0;
            if (hitLookahead) {
              const lookDraftLen = lookaheadToks.length - 1;
              const lookAcc = Number(lookReply.accepted_count ?? 0);
              if (lookDraftLen > 0) {
                specDrafted += lookDraftLen;
                specAccepted += lookAcc;
              }
              kvLen += 1 + lookAcc;
              pendingTruncate = lookAcc < lookDraftLen ? kvLen : null;
              if (Array.isArray(lookReply.next_draft_ids)) pendingEagleDrafts = lookReply.next_draft_ids;
              if (Array.isArray(lookReply.next_lookahead_ids)) pendingEagleLookahead = lookReply.next_lookahead_ids;
              if (Array.isArray(lookReply.next_tree_tokens) && Array.isArray(lookReply.next_tree_parents) && lookReply.next_tree_tokens.length >= 2) {
                pendingEagleTree = { tokens: lookReply.next_tree_tokens, parents: lookReply.next_tree_parents, prob: Number(lookReply.next_tree_prob ?? 0.5) };
              }
              done = recordNewTokens(lookReply.tokens);
              nextInputTok = lookReply.tokens.at(-1);
            } else if (lookReply && !lookReply.skipped_lookahead) {
              // Frame B ran on stale KV — ensure next frame truncates cleanly back to true committed kvLen!
              pendingTruncate = kvLen;
            }
          }
          continue;
        }

        // 1. Dedicated Draft Model speculation (when loaded and single-user).
        const optimalK = this.#hasDraft && this.#decodeInFlight === 1 ? this.#tuner.chooseSpeculativeK(8) : 0;
        if (optimalK > 0 && maxTokens - generatedIds.length >= 2) {
          const k = Math.min(optimalK, maxTokens - generatedIds.length);
          const draftSeedTokens = draftSynced ? [...draftSeedExtra, nextInputTok] : [...promptIds, nextInputTok];
          draftSeedExtra = [];
          const tDraft0 = performance.now();
          const fused = await this.#headWorker.client.request(OP_FORWARD, {
            helper: 'draft_and_forward',
            session_id: sessionId,
            next_token: nextInputTok,
            draft_seed_tokens: draftSeedTokens,
            k,
            out_wire_dtype: this.#wireForSeqLen(1 + k),
            ...(temperature > 0 ? { temperature } : {}),
            ...(topP < 1 ? { top_p: topP } : {}),
            ...(temperature > 0 ? { seed: useSeed } : {}),
            ...(pendingTruncate !== null ? { truncate_to: pendingTruncate } : {}),
            ...(toDecode ? { decode_prev_ids: toDecode } : {}),
          });
          const draftAndS0Ms = performance.now() - tDraft0;
          if (fused.meta.decoded_delta) emitDelta(fused.meta.decoded_delta);
          draftSynced = true;
          const draftIds = fused.meta.draft_ids ?? [];
          if (draftIds.length) {
            const tVerify0 = performance.now();
            const remainingAfterA = maxTokens - generatedIds.length - (1 + draftIds.length);
            // Generic Async Double-Buffered WAN Lookahead (with 2-branch Prose Tree-Lookahead when uncertain!)
            const draftTopProb = Number(fused.meta.draft_top_prob ?? 0.5);
            const draftAltTok = Number.isInteger(fused.meta.draft_alt_token) ? fused.meta.draft_alt_token : null;
            let lookaheadPromise = null;
            let lookaheadToks = null;
            let lookaheadIsTree = false;
            if (
              this.#stages.length >= 2
              && pendingCompactTree === null
              && remainingAfterA >= 2
              && this.#tuner.shouldAsyncLookahead({ topProb: draftTopProb, chainLen: draftIds.length })
            ) {
              const predCont = proposeLookaheadNgram([...promptIds, ...generatedIds, ...draftIds], Math.min(3, remainingAfterA));
              if (predCont.length >= 1) lookaheadToks = predCont;
            }
            const verifyPromise = this.#forwardFromStage1(sessionId, fused.meta, fused.payload, {
              tokenIds: [nextInputTok, ...draftIds],
              truncateTo: pendingTruncate,
              draftIds,
              temperature,
              topP,
              seed: useSeed,
            });
            if (lookaheadToks) {
              const lookDrafts = lookaheadToks.slice(1);
              // When draft confidence is moderate (prose) and we have a runner-up candidate, verify BOTH branches in one tree pass!
              if (draftAltTok !== null && draftTopProb < 0.75 && lookDrafts.length >= 1 && draftAltTok !== lookDrafts[0]) {
                lookaheadIsTree = true;
                const treeTokens = [lookaheadToks[0], ...lookDrafts, draftAltTok];
                const treeParents = [-1, ...lookDrafts.map((_, idx) => idx), 0];
                lookaheadPromise = this.#forwardAllStages(sessionId, {
                  tokenIds: treeTokens,
                  treeTokens,
                  treeParents,
                  temperature,
                  topP,
                  seed: useSeed,
                  lookahead: true,
                  expectKvLen: kvLen + 1 + draftIds.length,
                });
              } else {
                lookaheadPromise = this.#forwardAllStages(sessionId, {
                  tokenIds: lookaheadToks,
                  ...(lookDrafts.length ? { draftIds: lookDrafts } : {}),
                  temperature,
                  topP,
                  seed: useSeed,
                  lookahead: true,
                  expectKvLen: kvLen + 1 + draftIds.length,
                });
              }
            }
            const verifyReply = await verifyPromise;
            const verifyMs = performance.now() - tVerify0;
            const accepted = Number(verifyReply.accepted_count ?? 0);
            specDrafted += draftIds.length;
            specAccepted += accepted;
            this.#tuner.recordSpecStep({
              k: draftIds.length,
              accepted,
              draftMs: draftAndS0Ms * 0.65,
              verifyTotalMs: verifyMs + draftAndS0Ms * 0.35,
              payloadBytes: fused.payload?.length ?? 0,
            });

            const emitted = verifyReply.tokens ?? [];
            kvLen += 1 + accepted;
            pendingTruncate = accepted < draftIds.length ? kvLen : null;
            // When all k drafts were accepted, draft KV hasn't seen the k-th draft token yet; feed it next step!
            draftSeedExtra = (accepted === draftIds.length && draftIds.length > 0) ? [draftIds.at(-1)] : [];
            pendingCompactTree = null;
            done = recordNewTokens(emitted);
            nextInputTok = emitted.at(-1);

            if (lookaheadPromise) {
              const lookReply = await lookaheadPromise.catch(() => null);
              const hitLookahead = !done
                && lookReply
                && !lookReply.skipped_lookahead
                && accepted === draftIds.length
                && emitted.at(-1) === lookaheadToks[0]
                && Array.isArray(lookReply.tokens)
                && lookReply.tokens.length > 0;
              if (hitLookahead) {
                const lookDraftLen = lookaheadToks.length - 1;
                const lookAcc = Number(lookReply.accepted_count ?? 0);
                if (lookDraftLen > 0) {
                  specDrafted += lookDraftLen;
                  specAccepted += lookAcc;
                }
                if (lookaheadIsTree && Array.isArray(lookReply.accepted_indices) && lookReply.accepted_indices.length) {
                  pendingCompactTree = { base_len: kvLen, keep_indices: lookReply.accepted_indices };
                  kvLen += lookReply.accepted_indices.length;
                  pendingTruncate = null;
                } else {
                  kvLen += 1 + lookAcc;
                  pendingTruncate = lookAcc < lookDraftLen ? kvLen : null;
                }
                draftSeedExtra = [...draftSeedExtra, ...lookaheadToks.slice(0, 1 + lookAcc)];
                done = recordNewTokens(lookReply.tokens);
                nextInputTok = lookReply.tokens.at(-1);
              } else if (lookReply && !lookReply.skipped_lookahead) {
                pendingTruncate = kvLen;
              }
            }
            continue;
          }
        }

        // 2. Zero-VRAM Prompt-Lookup (N-gram) / Multi-Branch Tree Speculation (works on EVERY model!).
        const useNgram = !this.#hasDraft && this.#decodeInFlight === 1 && (
          this.#speculativeMode === 'ngram'
          || this.#speculativeMode === 'tree'
          || (this.#speculativeMode === 'auto' && this.#tuner.snapshot().ring_rtt_ms >= 6)
        );
        if (useNgram && maxTokens - generatedIds.length >= 2) {
          const useTree = this.#speculativeMode === 'tree'
            || (this.#speculativeMode === 'auto' && this.#tuner.snapshot().ring_rtt_ms >= 20);
          const k = Math.min(5, maxTokens - generatedIds.length);
          const history = [...promptIds, ...generatedIds];
          const fused = await this.#headWorker.client.request(OP_FORWARD, {
            helper: 'ngram_and_forward',
            session_id: sessionId,
            next_token: nextInputTok,
            history,
            k,
            use_tree: useTree,
            out_wire_dtype: this.#wireForSeqLen(1 + k),
            ...(temperature > 0 ? { temperature } : {}),
            ...(topP < 1 ? { top_p: topP } : {}),
            ...(temperature > 0 ? { seed: useSeed } : {}),
            ...(pendingTruncate !== null ? { truncate_to: pendingTruncate } : {}),
            ...(pendingCompactTree ? { compact_tree: pendingCompactTree } : {}),
            ...(toDecode ? { decode_prev_ids: toDecode } : {}),
          });
          if (fused.meta.decoded_delta) emitDelta(fused.meta.decoded_delta);
          const draftIds = fused.meta.draft_ids ?? [];
          const treeTokens = fused.meta.tree_tokens ?? null;
          const treeParents = fused.meta.tree_parents ?? null;
          const verifyReply = await this.#forwardFromStage1(sessionId, fused.meta, fused.payload, {
            tokenIds: treeTokens ?? [nextInputTok, ...draftIds],
            truncateTo: pendingTruncate,
            compactTree: pendingCompactTree,
            ...(treeTokens && treeParents ? { treeTokens, treeParents } : (draftIds.length ? { draftIds } : {})),
            temperature,
            topP,
            seed: useSeed,
          });
          const emitted = verifyReply.tokens ?? [];
          const accepted = Number(verifyReply.accepted_count ?? 0);
          if (draftIds.length) {
            specDrafted += draftIds.length;
            specAccepted += accepted;
          }
          const baseKv = kvLen;
          kvLen += 1 + accepted;
          if (treeTokens && verifyReply.accepted_indices) {
            pendingCompactTree = { base_len: baseKv, keep_indices: verifyReply.accepted_indices };
            pendingTruncate = null;
          } else {
            pendingCompactTree = null;
            pendingTruncate = (draftIds.length > 0 && accepted < draftIds.length) ? kvLen : null;
          }
          done = recordNewTokens(emitted);
          nextInputTok = emitted.at(-1);
          continue;
        }

        let nextTok;
        if (this.#supportsBatch && pendingTruncate === null && pendingCompactTree === null && this.#decodeInFlight >= 2) {
          nextTok = await this.#enqueueBatchedDecode({
            sessionId,
            tokenId: nextInputTok,
            decodePrevIds: toDecode,
            temperature,
            topP,
            seed: useSeed,
            onDecodedDelta: emitDelta,
          });
        } else {
          const stepReply = await this.#forwardAllStages(sessionId, {
            tokenIds: [nextInputTok],
            truncateTo: pendingTruncate,
            compactTree: pendingCompactTree,
            decodePrevIds: toDecode,
            temperature,
            topP,
            seed: useSeed,
            onDecodedDelta: emitDelta,
          });
          nextTok = stepReply.tokens?.[0];
        }
        kvLen += 1;
        pendingTruncate = null;
        pendingCompactTree = null;
        if (nextTok === undefined) break;
        done = recordNewTokens([nextTok]);
        nextInputTok = nextTok;
      }

      const finalDec = await this.#headWorker.client.request(OP_FORWARD, {
        helper: 'decode',
        token_ids: generatedIds,
      });
      const fullText = finalDec.meta.text ?? '';
      if (onToken && fullText.length > emittedText.length) {
        onToken(fullText.slice(emittedText.length));
      }

      const elapsedSec = Math.max(0.001, (performance.now() - tStart) / 1000);
      const tokPerSec = Number((generatedIds.length / elapsedSec).toFixed(1));
      this.#onStats?.({
        tokens_per_second: tokPerSec,
        first_token_ms: firstTokenMs,
        speculative_accept_rate: specDrafted > 0 ? Number((specAccepted / specDrafted).toFixed(2)) : null,
        tuner: this.#tuner.snapshot(),
      });

      // Cache completed conversation KV prefix on OP_CLOSE (exact kvLen tokens fed into stages!) for instant next-turn TTFT.
      if (
        this.#supportsPrefixCache
        && !signal?.aborted
        && pendingTruncate === null
        && pendingCompactTree === null
        && generatedIds.length >= 2
      ) {
        const committedTokens = [...promptIds, ...generatedIds.slice(0, -1)];
        if (committedTokens.length === kvLen && committedTokens.length >= PREFIX_CACHE_MIN_TOKENS) {
          closeSavePrefixId = `pf-${randomUUID().slice(0, 12)}`;
          this.#recordPrefixEntry(closeSavePrefixId, committedTokens);
        }
      }

      return {
        text: fullText,
        finishReason,
        usage: {
          prompt_tokens: promptIds.length,
          completion_tokens: generatedIds.length,
          total_tokens: promptIds.length + generatedIds.length,
        },
      };
    } finally {
      if (inDecode) this.#decodeInFlight--;
      await this.#closeSession(sessionId, { savePrefixId: closeSavePrefixId });
      this.#inFlight--;
    }
  }

  async stop() {
    clearTimeout(this.#batchTimer);
    this.#batchTimer = null;
    for (const s of this.#stages) {
      if (s.role === 'remote' && s.client) s.client.close();
    }
    await this.#headWorker.stop();
  }
}

// Minimal loopback OpenAI-compatible HTTP server wrapping one or more PipelineReplicas.
// When multiple replicas are present, routes each incoming request to the least-in-flight replica
// so aggregate throughput scales linearly as more GPUs are added.
// Supports transparent mid-stream replay failover if a helper peer disconnects mid-reply!
function startOpenAiBridge({ modelInfo, getReplicas, awaitRecovery }) {
  async function generateWithFailover(params) {
    let progressIds = [];
    const maxAttempts = 2;
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      const replicas = getReplicas();
      if (!replicas?.length) throw new Error('Pipeline has no active replicas');
      const replica = replicas.reduce((best, r) => (r.inFlight < best.inFlight ? r : best), replicas[0]);
      try {
        return await replica.generate({
          ...params,
          ...(progressIds.length ? { replayPrefixIds: progressIds } : {}),
          onProgress: ids => {
            progressIds = ids;
          },
        });
      } catch (err) {
        if (params.signal?.aborted || attempt + 1 >= maxAttempts) throw err;
        const recovered = await awaitRecovery?.();
        if (!recovered) throw err;
      }
    }
    throw new Error('Pipeline failover exhausted');
  }

  const server = createServer(async (req, res) => {
    try {
      const url = new URL(req.url, 'http://127.0.0.1');
      if (req.method === 'GET' && url.pathname === '/v1/models') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          object: 'list',
          data: [{
            id: modelInfo.modelName,
            object: 'model',
            owned_by: 'sidecar-pipeline',
            root: modelInfo.dir,
          }],
        }));
        return;
      }
      if (req.method === 'POST' && url.pathname === '/v1/chat/completions') {
        const chunks = [];
        let size = 0;
        for await (const chunk of req) {
          size += chunk.length;
          if (size > MAX_HTTP_BODY_BYTES) {
            res.writeHead(413, { 'content-type': 'application/json' });
            res.end(JSON.stringify({ error: { message: 'Request too large' } }));
            return;
          }
          chunks.push(chunk);
        }
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        const messages = Array.isArray(body.messages) ? body.messages : [];
        const maxTokens = Math.max(1, Math.min(Number(body.max_tokens) || 256, 8192));
        const temperature = typeof body.temperature === 'number' ? body.temperature : 0;
        const topP = typeof body.top_p === 'number' ? body.top_p : 1;
        const seed = Number.isInteger(body.seed) ? body.seed : null;
        const thinking = body.chat_template_kwargs?.enable_thinking === false || body.reasoning_effort === 'none' ? false : null;
        const stream = Boolean(body.stream);

        const controller = new AbortController();
        res.on('close', () => {
          if (!res.writableEnded) controller.abort();
        });

        const completionId = `chatcmpl-${randomUUID().slice(0, 12)}`;
        const created = Math.floor(Date.now() / 1000);

        if (stream) {
          res.writeHead(200, {
            'content-type': 'text/event-stream',
            'cache-control': 'no-cache',
            connection: 'keep-alive',
          });
          const result = await generateWithFailover({
            messages,
            maxTokens,
            temperature,
            topP,
            seed,
            thinking,
            signal: controller.signal,
            onToken: delta => {
              if (res.writableEnded || controller.signal.aborted) return;
              res.write(`data: ${JSON.stringify({
                id: completionId,
                object: 'chat.completion.chunk',
                created,
                model: modelInfo.modelName,
                choices: [{ index: 0, delta: { role: 'assistant', content: delta }, finish_reason: null }],
              })}\n\n`);
            },
          });
          if (!res.writableEnded) {
            res.write(`data: ${JSON.stringify({
              id: completionId,
              object: 'chat.completion.chunk',
              created,
              model: modelInfo.modelName,
              choices: [{ index: 0, delta: {}, finish_reason: result.finishReason }],
              usage: result.usage,
            })}\n\n`);
            res.write('data: [DONE]\n\n');
            res.end();
          }
          return;
        }

        const result = await generateWithFailover({
          messages,
          maxTokens,
          temperature,
          topP,
          seed,
          thinking,
          signal: controller.signal,
        });
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          id: completionId,
          object: 'chat.completion',
          created,
          model: modelInfo.modelName,
          choices: [{ index: 0, message: { role: 'assistant', content: result.text }, finish_reason: result.finishReason }],
          usage: result.usage,
        }));
        return;
      }

      res.writeHead(404, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: { message: 'Not found' } }));
    } catch (err) {
      if (!res.headersSent) {
        res.writeHead(500, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: { message: err.message } }));
      } else if (!res.writableEnded) {
        res.end();
      }
    }
  });

  return new Promise((resolveSrv, rejectSrv) => {
    server.once('error', rejectSrv);
    server.listen(0, '127.0.0.1', () => {
      server.unref();
      const { port } = server.address();
      resolveSrv({
        url: `http://127.0.0.1:${port}/v1`,
        generateWithFailover,
        close: () => new Promise(r => {
          server.closeAllConnections?.();
          server.close(() => r());
        }),
      });
    });
  });
}

// Symmetric Co-op OpenAI bridge on a Helper node: whenever this peer contributes layers to a
// pooled pipeline, it automatically exposes the full pooled model locally on loopback and forwards
// chat completions over an authenticated "SP02" (COOP_MAGIC) iroh QUIC stream to the Head!
function startCoopOpenAiBridge({ modelName, modelDir = '', headPeerId, network }) {
  const server = createServer(async (req, res) => {
    try {
      const url = new URL(req.url, 'http://127.0.0.1');
      if (req.method === 'GET' && url.pathname === '/v1/models') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          object: 'list',
          data: [{
            id: modelName,
            object: 'model',
            owned_by: 'sidecar-pipeline-coop',
            ...(modelDir ? { root: modelDir } : {}),
          }],
        }));
        return;
      }
      if (req.method === 'POST' && url.pathname === '/v1/chat/completions') {
        const chunks = [];
        let size = 0;
        for await (const chunk of req) {
          size += chunk.length;
          if (size > MAX_HTTP_BODY_BYTES) {
            res.writeHead(413, { 'content-type': 'application/json' });
            res.end(JSON.stringify({ error: { message: 'Request too large' } }));
            return;
          }
          chunks.push(chunk);
        }
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        const streamMode = Boolean(body.stream);
        const completionId = `chatcmpl-${randomUUID().slice(0, 12)}`;
        const created = Math.floor(Date.now() / 1000);

        const qStream = await network.openStreamTo(headPeerId);
        try {
          await writeIrohChunked(qStream.send, COOP_MAGIC);
          await writeIrohFrame(qStream.send, OP_FORWARD, {
            messages: Array.isArray(body.messages) ? body.messages : [],
            max_tokens: Math.max(1, Math.min(Number(body.max_tokens) || 256, 8192)),
            temperature: typeof body.temperature === 'number' ? body.temperature : 0,
            top_p: typeof body.top_p === 'number' ? body.top_p : 1,
            seed: Number.isInteger(body.seed) ? body.seed : null,
            thinking: body.chat_template_kwargs?.enable_thinking === false || body.reasoning_effort === 'none' ? false : null,
            stream: streamMode,
          });
          if (streamMode) {
            res.writeHead(200, {
              'content-type': 'text/event-stream',
              'cache-control': 'no-cache',
              connection: 'keep-alive',
            });
          }
          for (;;) {
            const frame = await readIrohFrame(qStream.recv);
            if (frame.op === OP_FORWARD && frame.meta.delta && streamMode && !res.writableEnded) {
              res.write(`data: ${JSON.stringify({
                id: completionId,
                object: 'chat.completion.chunk',
                created,
                model: modelName,
                choices: [{ index: 0, delta: { role: 'assistant', content: frame.meta.delta }, finish_reason: null }],
              })}\n\n`);
              continue;
            }
            if (frame.op === OP_OK) {
              if (streamMode) {
                if (!res.writableEnded) {
                  res.write(`data: ${JSON.stringify({
                    id: completionId,
                    object: 'chat.completion.chunk',
                    created,
                    model: modelName,
                    choices: [{ index: 0, delta: {}, finish_reason: frame.meta.finish_reason || 'stop' }],
                    usage: frame.meta.usage,
                  })}\n\n`);
                  res.write('data: [DONE]\n\n');
                  res.end();
                }
              } else {
                res.writeHead(200, { 'content-type': 'application/json' });
                res.end(JSON.stringify({
                  id: completionId,
                  object: 'chat.completion',
                  created,
                  model: modelName,
                  choices: [{ index: 0, message: { role: 'assistant', content: frame.meta.text || '' }, finish_reason: frame.meta.finish_reason || 'stop' }],
                  usage: frame.meta.usage,
                }));
              }
              break;
            }
            if (frame.op === OP_ERROR) {
              throw new Error(frame.meta.error || 'Co-op pipeline head error');
            }
          }
        } finally {
          await qStream.send.finish().catch(() => {});
        }
        return;
      }

      res.writeHead(404, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: { message: 'Not found' } }));
    } catch (err) {
      if (!res.headersSent) {
        res.writeHead(502, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: { message: err.message } }));
      } else if (!res.writableEnded) {
        res.end();
      }
    }
  });

  return new Promise((resolveSrv, rejectSrv) => {
    server.once('error', rejectSrv);
    server.listen(0, '127.0.0.1', () => {
      server.unref();
      const { port } = server.address();
      resolveSrv({
        url: `http://127.0.0.1:${port}/v1`,
        modelName,
        headPeerId,
        close: () => new Promise(r => {
          server.closeAllConnections?.();
          server.close(() => r());
        }),
      });
    });
  });
}

// Coordinates both the Helper side (answering "SP01" iroh QUIC streams from paired peers) and the
// Head side (orchestrating 2..N stages + exposing a local OpenAI engine URL to Sidecar).
export class PipelineCluster extends EventEmitter {
  #settings;
  #network;
  #modelsDir;
  #hfCacheDir;
  #workerCommand;
  #envManager;
  // Gate shared with SharingGate so pausing sharing also pauses Public Swarm GPU lending.
  admits = () => true;
  #status = STATUS.stopped;
  #error = null;
  #run = null; // { bridge, replicas, modelInfo, helpers, standbyHelpers, startOpts, failoverCount, recoveryPromise }
  #waiting = null; // { modelInfo, swarm, isGroupScope, startOpts, neededGb, localGb }
  #promoting = false;
  #cachedModels = []; // HF repo IDs already having .safetensors shards warm on disk
  #lastStats = null; // { tokens_per_second, first_token_ms, speculative_accept_rate }
  #helping = new Map(); // peerId -> { worker, start_layer, end_layer, model, backend, device }
  #queue = Promise.resolve();

  constructor({
    settings,
    network,
    modelsDir = () => '',
    hfCacheDir = join(homedir(), '.cache', 'huggingface', 'hub'),
    workerCommand = null,
    envManager = null,
  }) {
    super();
    this.#settings = settings;
    this.#network = network;
    this.#modelsDir = typeof modelsDir === 'function' ? modelsDir : () => modelsDir;
    this.#hfCacheDir = hfCacheDir;
    this.#workerCommand = workerCommand;
    this.#envManager = envManager;
    this.#envManager?.on('changed', () => this.emit('changed'));

    network.handleStream(PIPELINE_MAGIC, (peerId, stream) => this.handleStream(peerId, stream));
    network.handleStream(COOP_MAGIC, (peerId, stream) => this.#handleCoopStream(peerId, stream));
    network.on('gone', peerId => this.#peerGone(peerId));
    network.on('changed', () => this.#maybePromoteWaiting());
    this.#refreshCachedModels().catch(() => {});
  }

  #maxShardCacheBytes() {
    const gb = Number(this.#settings.get('pipeline_max_shard_cache_gb') ?? 50);
    return Number.isFinite(gb) && gb > 0 ? Math.round(gb * (1024 ** 3)) : 0;
  }

  async #refreshCachedModels() {
    const dirs = [this.#modelsDir?.(), this.#hfCacheDir].filter(Boolean);
    const next = await listCachedShardRepos(dirs, 16);
    const changed = next.length !== this.#cachedModels.length || next.some((v, i) => v !== this.#cachedModels[i]);
    this.#cachedModels = next;
    if (changed) {
      this.#network.republish?.();
      this.emit('changed');
    }
    return next;
  }

  async installEnv() {
    if (!this.#envManager) throw new ClusterError(409, 'Managed GPU runtime is not available');
    return this.#envManager.install();
  }

  async uninstallEnv() {
    if (!this.#envManager) throw new ClusterError(409, 'Managed GPU runtime is not available');
    if (this.#status === STATUS.running || this.#status === STATUS.starting || this.#helping.size > 0) {
      throw new ClusterError(409, 'Stop active pipeline sessions before uninstalling the GPU runtime');
    }
    return this.#envManager.uninstall();
  }

  get url() {
    return this.#status === STATUS.running ? this.#run?.bridge.url ?? null : null;
  }

  engineUrls() {
    const urls = [];
    if (this.url) urls.push(this.url);
    for (const h of this.#helping.values()) {
      if (h.coopBridge?.url) urls.push(h.coopBridge.url);
    }
    return urls;
  }

  engineAt(url) {
    if (!url) return null;
    if (url === this.url && this.#run) {
      const desc = this.#run.replicas[0]?.describe();
      return {
        mode: 'pipeline',
        shielded: Boolean(desc?.shielded),
        helpers: this.#run.helpers.map(peerId => ({ peer_id: peerId })),
        stages: desc?.stages ?? [],
        payout_shares: desc?.payout_shares ?? [],
      };
    }
    for (const [peerId, h] of this.#helping.entries()) {
      if (h.coopBridge?.url === url) {
        return {
          mode: 'pipeline-coop',
          head_peer_id: peerId,
          model: h.model,
          shielded: Boolean(h.shielded),
        };
      }
    }
    return null;
  }

  #maxVramMb() {
    const gb = Number(this.#settings.get('pipeline_max_vram_gb') || 0);
    return Number.isFinite(gb) && gb > 0 ? Math.round(gb * 1024) : 0;
  }

  #advertisedVramMb() {
    const cap = this.#maxVramMb();
    if (process.platform === 'darwin') {
      const totalMb = Math.floor(totalmem() / (1024 * 1024));
      if (cap > 0) return Math.min(cap, Math.floor(totalMb * 0.90));
      return Math.floor(totalMb * 0.75);
    }
    return cap;
  }

  publicPoolInfo() {
    if (!this.#settings.get('pipeline_public_helper') || !this.#settings.get('public_network') || !this.admits()) return null;
    const env = this.#envManager?.state();
    return {
      public: true,
      private: false,
      label: env?.label || 'GPU',
      backend: env?.profile || 'auto',
      vram_mb: this.#advertisedVramMb(),
      busy: this.#helping.size > 0,
      cached_models: this.#cachedModels,
    };
  }

  poolInfoForPeer(peerId) {
    const pub = this.publicPoolInfo();
    if (pub) return pub;
    if (!this.#settings.get('pipeline_helper') || !this.admits()) return null;
    const isOwn = peerId && this.#settings.get('own_machines').includes(peerId);
    const inGroup = peerId && Boolean(this.#network.sharesGroupWith?.(peerId));
    if (!isOwn && !inGroup) return null;
    const env = this.#envManager?.state();
    return {
      public: false,
      private: true,
      label: env?.label || 'GPU',
      backend: env?.profile || 'auto',
      vram_mb: this.#advertisedVramMb(),
      busy: this.#helping.size > 0,
      cached_models: this.#cachedModels,
    };
  }

  state() {
    const firstReplica = this.#run?.replicas[0]?.describe() ?? null;
    const w = this.#waiting;
    return {
      status: this.#status,
      error: this.#error,
      url: this.url,
      swarm: this.#run?.swarm ?? w?.swarm ?? (this.#settings.get('pipeline_swarm') || 'auto'),
      waiting: w ? {
        model: w.modelInfo.modelName,
        swarm: w.swarm,
        needed_gb: w.neededGb,
        local_gb: Math.max(1, Math.round((this.#advertisedVramMb() || 16384) / 1024)),
      } : null,
      max_vram_gb: Number(this.#settings.get('pipeline_max_vram_gb') || 0),
      max_shard_cache_gb: Number(this.#settings.get('pipeline_max_shard_cache_gb') ?? 50),
      cached_models: [...this.#cachedModels],
      system_memory_gb: Math.round(totalmem() / (1024 ** 3)),
      unified_memory: process.platform === 'darwin' && process.arch === 'arm64',
      model: firstReplica?.model ?? w?.modelInfo.modelName ?? null,
      model_name: firstReplica?.model ?? w?.modelInfo.modelName ?? null,
      repo: firstReplica?.repo ?? w?.modelInfo.repo ?? null,
      revision: firstReplica?.revision ?? w?.modelInfo.revision ?? null,
      speculative: Boolean(firstReplica?.speculative),
      speculative_mode: firstReplica?.speculative_mode ?? 'off',
      ring_chained: Boolean(firstReplica?.ring_chained),
      direct_transport: Boolean(firstReplica?.direct_transport),
      shielded: Boolean(firstReplica?.shielded),
      symmetric_access: Boolean(this.#run?.symmetricAccess),
      payout_shares: firstReplica?.payout_shares ?? [],
      ring_rtt_ms: firstReplica?.ring_rtt_ms ?? null,
      wire_dtype: firstReplica?.wire_dtype ?? null,
      tuner: firstReplica?.tuner ?? null,
      failover_count: this.#run?.failoverCount ?? 0,
      replicas: this.#run?.replicas.length ?? 0,
      stages: firstReplica?.stages ?? [],
      metrics: this.#lastStats,
      env: this.#envManager?.state() ?? null,
      helping: [...this.#helping.entries()].map(([peer_id, h]) => ({
        peer_id,
        model: h.model,
        start_layer: h.start_layer,
        end_layer: h.end_layer,
        backend: h.backend,
        device: h.device,
        shielded: Boolean(h.shielded),
        coop_url: h.coopBridge?.url ?? null,
      })),
    };
  }

  // Head side: answers "SP02" (COOP_MAGIC) chat streams from helpers contributing layers to our
  // active pipeline so every contributor automatically gets full access to chat with the pooled model!
  async #handleCoopStream(peerId, stream) {
    const reject = async msg => {
      await writeIrohFrame(stream.send, OP_ERROR, { error: msg }).catch(() => {});
      await stream.send.finish().catch(() => {});
    };
    const run = this.#run;
    if (!run || this.#status !== STATUS.running) {
      await reject('No active pipeline cluster on this machine');
      return;
    }
    if (!run.symmetricAccess) {
      await reject('Symmetric co-op access is disabled on this cluster');
      return;
    }
    const isContributor = run.helpers.includes(peerId) || this.#settings.get('own_machines').includes(peerId);
    if (!isContributor) {
      await reject('Only peers contributing layers to this cluster may use co-op access');
      return;
    }
    try {
      const frame = await readIrohFrame(stream.recv);
      if (frame.op !== OP_FORWARD) {
        await reject(`Unexpected co-op op ${frame.op}`);
        return;
      }
      const m = frame.meta || {};
      const streamTokens = Boolean(m.stream);
      const result = await run.bridge.generateWithFailover({
        messages: Array.isArray(m.messages) ? m.messages : [],
        maxTokens: Math.max(1, Math.min(Number(m.max_tokens) || 256, 8192)),
        temperature: typeof m.temperature === 'number' ? m.temperature : 0,
        topP: typeof m.top_p === 'number' ? m.top_p : 1,
        seed: Number.isInteger(m.seed) ? m.seed : null,
        thinking: m.thinking === false ? false : null,
        onToken: streamTokens
          ? delta => {
              writeIrohFrame(stream.send, OP_FORWARD, { delta }).catch(() => {});
            }
          : null,
      });
      await writeIrohFrame(stream.send, OP_OK, {
        text: result.text,
        finish_reason: result.finishReason,
        usage: result.usage,
      });
    } catch (err) {
      await writeIrohFrame(stream.send, OP_ERROR, { error: err.message }).catch(() => {});
    } finally {
      await stream.send.finish().catch(() => {});
    }
  }

  async #resolveWorkerCommand({ autoInstall = false } = {}) {
    if (this.#workerCommand) return this.#workerCommand;
    const explicit = this.#settings.get('pipeline_python');
    if (explicit) return [explicit, DEFAULT_STAGE_SERVER];
    if (this.#envManager) {
      if (this.#envManager.ready) return [this.#envManager.pythonPath, DEFAULT_STAGE_SERVER];
      if (autoInstall) {
        const py = await this.#envManager.ensureInstalled();
        return [py, DEFAULT_STAGE_SERVER];
      }
    }
    const py = process.platform === 'win32' ? 'python' : 'python3';
    return [py, DEFAULT_STAGE_SERVER];
  }

  // Helper side: handles an inbound "SP01" binary QUIC stream from an authenticated peer.
  async handleStream(peerId, stream) {
    const reject = async msg => {
      await writeIrohFrame(stream.send, OP_ERROR, { error: msg }).catch(() => {});
      await stream.send.finish().catch(() => {});
    };
    const isOwn = this.#settings.get('own_machines').includes(peerId);
    const groupAllowed = !isOwn
      && Boolean(this.#settings.get('pipeline_helper'))
      && this.admits()
      && Boolean(this.#network.sharesGroupWith?.(peerId));
    const publicAllowed = !isOwn
      && !groupAllowed
      && Boolean(this.#settings.get('pipeline_public_helper'))
      && Boolean(this.#settings.get('public_network'))
      && this.admits();
    if (!isOwn && !groupAllowed && !publicAllowed) {
      await reject(!this.admits() && (this.#settings.get('pipeline_public_helper') || this.#settings.get('pipeline_helper')) ? 'Sharing is paused on this machine' : NOT_OWN);
      return;
    }
    if (isOwn && !this.#settings.get('pipeline_helper') && !this.#settings.get('pipeline_public_helper')) {
      await reject('Pipeline helper mode is turned off on this machine');
      return;
    }
    if (!isOwn && this.#helping.size >= 1) {
      await reject('This swarm GPU is currently busy helping another pool');
      return;
    }

    let worker = null;
    let nextRemote = null;
    let ownCoopBridge = null;
    try {
      const backend = this.#settings.get('pipeline_backend') || 'auto';
      const maxVramMb = this.#maxVramMb();
      const command = await this.#resolveWorkerCommand({ autoInstall: true });
      worker = await spawnStageWorker({ command, backend, maxVramMb });
      this.#helping.set(peerId, {
        worker,
        model: null,
        start_layer: null,
        end_layer: null,
        backend: worker.info.backend ?? backend,
        device: worker.info.device ?? 'unknown',
      });
      this.emit('changed');

      for (;;) {
        let frame;
        try {
          frame = await readIrohFrame(stream.recv);
        } catch {
          break;
        }
        try {
          if (frame.op === OP_INFO) {
            const reply = await worker.client.request(OP_INFO, {});
            const meta = { ...reply.meta };
            if (maxVramMb > 0 && Number(meta.vram_mb) > 0) meta.vram_mb = Math.min(Number(meta.vram_mb), maxVramMb);
            await writeIrohFrame(stream.send, OP_OK, meta);
            continue;
          }
          if (frame.op === OP_OPEN) {
            const startLayer = Number(frame.meta.start_layer);
            const endLayer = Number(frame.meta.end_layer);
            let modelInfo;
            try {
              modelInfo = await resolveHelperModelDir({
                repo: frame.meta.repo ?? null,
                revision: frame.meta.revision ?? null,
                configuredDir: this.#settings.get('pipeline_model_dir') || '',
                modelsDir: this.#modelsDir(),
                hfCacheDir: this.#hfCacheDir,
              });
            } catch (missingErr) {
              // Automatic Per-Layer .safetensors Shard Download: if the helper does not have the
              // full checkpoint yet, pull ONLY config.json + the shards for [startLayer, endLayer)!
              if (frame.meta.auto_download && frame.meta.repo && Number(frame.meta.num_layers) > 0) {
                const targetBase = this.#modelsDir() || this.#hfCacheDir;
                const safeSlug = String(frame.meta.repo).replace('/', '--');
                const rev = String(frame.meta.revision || 'main');
                const targetDir = join(targetBase, `models--${safeSlug}`, 'snapshots', rev);
                const maxCacheBytes = this.#maxShardCacheBytes();
                if (this.#modelsDir() && maxCacheBytes > 0) {
                  await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: targetDir }).catch(() => {});
                }
                await ensureStageShards({
                  repo: String(frame.meta.repo),
                  revision: rev,
                  targetDir,
                  startLayer,
                  endLayer,
                  numLayers: Number(frame.meta.num_layers),
                  tieWordEmbeddings: Boolean(frame.meta.tie_word_embeddings),
                  includeTokenizer: false,
                  origin: frame.meta.shard_origin || undefined,
                });
                if (this.#modelsDir() && maxCacheBytes > 0) {
                  await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: targetDir }).catch(() => {});
                }
                this.#refreshCachedModels().catch(() => {});
                modelInfo = await describeModelDir(targetDir);
              } else {
                throw missingErr;
              }
            }
            const reply = await worker.client.request(OP_OPEN, {
              model_dir: modelInfo.dir,
              start_layer: startLayer,
              end_layer: endLayer,
              enable_direct: frame.meta.enable_direct !== false,
              ...(frame.meta.max_seq_len ? { max_seq_len: Number(frame.meta.max_seq_len) } : {}),
              ...(frame.meta.quantize_bits ? { quantize_bits: Number(frame.meta.quantize_bits) } : {}),
              ...(frame.meta.tp_size ? { tp_size: Number(frame.meta.tp_size) } : {}),
              ...(Array.isArray(frame.meta.eagle3_tap_layers) ? { eagle3_tap_layers: frame.meta.eagle3_tap_layers } : {}),
              ...(frame.meta.eagle3_repo ? { eagle3_repo: frame.meta.eagle3_repo } : {}),
              ...(frame.meta.eagle3_dir ? { eagle3_dir: frame.meta.eagle3_dir } : {}),
            });
            // Optional direct stage-to-stage ring chaining: if Head asked us to forward straight
            // to `next_peer_id` (and that peer is directly connected & paired), open a direct
            // iroh QUIC stream to it AND upgrade the tensor plane to pinned TLS 1.3 if reachable!
            let chained = false;
            let chainDirect = false;
            let chainInfos = [];
            if (frame.meta.next_peer_id && frame.meta.next_open) {
              const nextPeer = String(frame.meta.next_peer_id);
              const nextConn = this.#network.connectionOf(nextPeer);
              const nextAllowed = this.#settings.get('own_machines').includes(nextPeer)
                || Boolean(this.#network.sharesGroupWith?.(nextPeer))
                || Boolean(this.#network.isPublicGpuPoolPeer?.(nextPeer));
              if (nextAllowed && nextConn && nextConn.kind === 'direct') {
                try {
                  const nextStream = await this.#network.openStreamTo(nextPeer);
                  const candidate = new RemoteStageClient(nextStream);
                  await candidate.init();
                  const nextReply = await candidate.request(OP_OPEN, frame.meta.next_open);
                  nextRemote = candidate;
                  chained = true;
                  chainInfos = [nextReply.meta, ...(nextReply.meta.chain_infos ?? [])];
                  // Attempt zero-copy pinned TLS 1.3 tensor lane from our Python worker -> next peer's Python worker!
                  const nextHost = extractHost(nextConn.address);
                  const nextHosts = [...new Set([nextHost, ...(this.#network.directAddressesOf?.(nextPeer) ?? []).map(extractHost)].filter(Boolean))];
                  if (
                    frame.meta.enable_direct !== false
                    && nextHosts.length
                    && nextReply.meta.direct_port
                    && nextReply.meta.direct_cert_sha256
                    && nextReply.meta.direct_auth_token
                    && (nextReply.meta.chain_direct !== false)
                  ) {
                    const dc = await worker.client.request(OP_FORWARD, {
                      helper: 'connect_direct',
                      host: nextHosts[0],
                      hosts: nextHosts,
                      port: nextReply.meta.direct_port,
                      cert_sha256: nextReply.meta.direct_cert_sha256,
                      auth_token: nextReply.meta.direct_auth_token,
                      needs_ple_ids: Boolean(nextReply.meta.needs_ple_ids),
                    });
                    chainDirect = Boolean(dc.meta.direct_connected);
                  }
                } catch {}
              }
            }
            let coopBridge = ownCoopBridge ?? this.#helping.get(peerId)?.coopBridge ?? null;
            if (frame.meta.coop_access && !coopBridge) {
              const coopHeadPeer = String(frame.meta.coop_head_peer || peerId);
              const coopModelName = String(frame.meta.coop_model_name || modelInfo.modelName);
              try {
                coopBridge = await startCoopOpenAiBridge({
                  modelName: coopModelName,
                  modelDir: modelInfo.dir,
                  headPeerId: coopHeadPeer,
                  network: this.#network,
                });
                ownCoopBridge = coopBridge;
              } catch {
                coopBridge = null;
              }
            }
            this.#helping.set(peerId, {
              worker,
              model: modelInfo.modelName,
              start_layer: startLayer,
              end_layer: endLayer,
              backend: reply.meta.backend ?? worker.info.backend,
              device: reply.meta.device ?? worker.info.device,
              shielded: Boolean(frame.meta.shielded),
              coopBridge,
            });
            if (coopBridge) this.emit('engines');
            this.emit('changed');
            const openMeta = { ...reply.meta };
            if (maxVramMb > 0 && Number(openMeta.vram_mb) > 0) openMeta.vram_mb = Math.min(Number(openMeta.vram_mb), maxVramMb);
            await writeIrohFrame(stream.send, OP_OK, {
              ...openMeta,
              chained,
              ...(chained ? { chain_direct: chainDirect, chain_infos: chainInfos } : {}),
            });
            continue;
          }
          if (frame.op === OP_FORWARD || frame.op === OP_FORWARD_BATCH) {
            const localReply = await worker.client.request(frame.op, frame.meta, frame.payload);
            if (nextRemote) {
              // Forward activations directly to next stage over our direct iroh QUIC ring link!
              const nextMeta = frame.op === OP_FORWARD_BATCH
                ? {
                    session_ids: frame.meta.session_ids,
                    batch_size: frame.meta.batch_size,
                    seq_len: 1,
                    wire_dtype: localReply.meta.wire_dtype,
                    ...(frame.meta.token_ids ? { token_ids: frame.meta.token_ids } : {}),
                    ...(frame.meta.temperatures ? { temperatures: frame.meta.temperatures } : {}),
                    ...(frame.meta.top_ps ? { top_ps: frame.meta.top_ps } : {}),
                    ...(frame.meta.seeds ? { seeds: frame.meta.seeds } : {}),
                    ...(frame.meta.out_wire_dtype ? { out_wire_dtype: frame.meta.out_wire_dtype } : {}),
                  }
                : {
                    session_id: frame.meta.session_id,
                    seq_len: localReply.meta.seq_len,
                    wire_dtype: localReply.meta.wire_dtype,
                    ...(frame.meta.token_ids ? { token_ids: frame.meta.token_ids } : {}),
                    ...(frame.meta.truncate_to !== undefined ? { truncate_to: frame.meta.truncate_to } : {}),
                    ...(frame.meta.draft_ids ? { draft_ids: frame.meta.draft_ids } : {}),
                    ...(frame.meta.temperature !== undefined ? { temperature: frame.meta.temperature } : {}),
                    ...(frame.meta.top_p !== undefined ? { top_p: frame.meta.top_p } : {}),
                    ...(frame.meta.seed !== undefined ? { seed: frame.meta.seed } : {}),
                    ...(frame.meta.out_wire_dtype ? { out_wire_dtype: frame.meta.out_wire_dtype } : {}),
                  };
              const downstream = await nextRemote.request(frame.op, nextMeta, localReply.payload);
              await writeIrohFrame(stream.send, OP_OK, downstream.meta, downstream.payload);
            } else {
              await writeIrohFrame(stream.send, OP_OK, localReply.meta, localReply.payload);
            }
            continue;
          }
          if (frame.op === OP_TRUNCATE || frame.op === OP_CLOSE) {
            const [localReply] = await Promise.all([
              worker.client.request(frame.op, frame.meta, frame.payload),
              nextRemote ? nextRemote.request(frame.op, frame.meta).catch(() => {}) : Promise.resolve(),
            ]);
            await writeIrohFrame(stream.send, OP_OK, localReply.meta, localReply.payload);
            continue;
          }
          await writeIrohFrame(stream.send, OP_ERROR, { error: `Unknown pipeline op ${frame.op}` });
        } catch (err) {
          await writeIrohFrame(stream.send, OP_ERROR, { error: err.message });
        }
      }
    } catch (err) {
      await reject(err.message);
    } finally {
      if (nextRemote) nextRemote.close();
      const entry = this.#helping.get(peerId);
      if (entry?.worker === worker) {
        this.#helping.delete(peerId);
        if (entry.coopBridge) {
          await entry.coopBridge.close().catch(() => {});
          if (ownCoopBridge === entry.coopBridge) ownCoopBridge = null;
          this.emit('engines');
        }
        this.emit('changed');
      }
      if (ownCoopBridge) {
        await ownCoopBridge.close().catch(() => {});
        ownCoopBridge = null;
      }
      if (worker) await worker.stop().catch(() => {});
    }
  }

  start(opts = {}) {
    return this.#serially(() => this.#start(opts));
  }

  stop() {
    return this.#serially(() => this.#stopNow(null));
  }

  async settingsChanged() {
    const own = this.#settings.get('own_machines');
    const helperOn = this.#settings.get('pipeline_helper');
    const publicHelperOn = Boolean(this.#settings.get('pipeline_public_helper')) && Boolean(this.#settings.get('public_network')) && this.admits();
    // Seamlessly auto-provision the isolated GPU runtime in the background the moment helper mode is enabled.
    if ((helperOn || publicHelperOn) && !this.#workerCommand && !this.#settings.get('pipeline_python') && this.#envManager && this.#envManager.state().status === 'idle') {
      this.#envManager.install().catch(() => {});
    }
    for (const [peerId, entry] of [...this.#helping.entries()]) {
      const stillAllowed = own.includes(peerId) ? (helperOn || publicHelperOn) : publicHelperOn;
      if (!stillAllowed) {
        this.#helping.delete(peerId);
        if (entry.coopBridge) {
          await entry.coopBridge.close().catch(() => {});
          this.emit('engines');
        }
        await entry.worker.stop().catch(() => {});
        this.emit('changed');
      }
    }
    if (this.#run) {
      const helpers = this.#settings.get('pipeline_helpers');
      const allowPublic = Boolean(this.#run.usedPublicSwarm) && Boolean(this.#settings.get('public_network'));
      const disallowed = this.#run.helpers.some(peerId => {
        if (own.includes(peerId)) return !helpers.includes(peerId);
        return !allowPublic;
      });
      if (disallowed) await this.stop();
    }
  }

  async #peerGone(peerId) {
    const helping = this.#helping.get(peerId);
    if (helping) {
      this.#helping.delete(peerId);
      if (helping.coopBridge) {
        await helping.coopBridge.close().catch(() => {});
        this.emit('engines');
      }
      await helping.worker.stop().catch(() => {});
      this.emit('changed');
    }
    if (this.#run?.helpers.includes(peerId)) {
      await this.#serially(() => this.#handleHelperFailover(peerId));
    }
  }

  // Petals-style hot replay failover: if a standby helper or surviving healthy helpers remain,
  // transparently re-split and rebuild the replica(s) in-place while keeping the HTTP bridge open
  // so in-flight requests replay their generated prefix and continue streaming uninterrupted!
  async #handleHelperFailover(failedPeerId) {
    const run = this.#run;
    if (!run || !run.helpers.includes(failedPeerId)) return;
    const surviving = run.helpers.filter(id => id !== failedPeerId && Boolean(this.#network.connectionOf(id)));
    const nextStandby = (run.standbyHelpers ?? []).find(id => id !== failedPeerId && !surviving.includes(id) && Boolean(this.#network.connectionOf(id)));
    const nextHelpers = nextStandby ? [...surviving, nextStandby] : surviving;
    if (!nextHelpers.length) {
      await this.#stopNow(`Pipeline helper ${failedPeerId.slice(0, 8)} disconnected`);
      return;
    }

    let resolveRecovery;
    run.recoveryPromise = new Promise(r => { resolveRecovery = r; });
    try {
      const oldReplicas = run.replicas;
      const rebuilt = await this.#buildReplicas({
        ...run.startOpts,
        helpers: nextHelpers,
        modelInfo: run.modelInfo,
      });
      run.replicas = rebuilt.replicas;
      run.helpers = rebuilt.activeHelpers;
      run.standbyHelpers = (run.standbyHelpers ?? []).filter(id => id !== nextStandby && id !== failedPeerId);
      run.failoverCount = (run.failoverCount ?? 0) + 1;
      await Promise.allSettled(oldReplicas.map(r => r.stop()));
      this.emit('changed');
      resolveRecovery(true);
    } catch (err) {
      resolveRecovery(false);
      await this.#stopNow(`Pipeline failover failed after ${failedPeerId.slice(0, 8)} disconnected: ${err.message}`);
    } finally {
      if (this.#run === run) run.recoveryPromise = null;
    }
  }

  #serially(task) {
    const run = this.#queue.then(task);
    this.#queue = run.then(() => {}, () => {});
    return run;
  }

  async #buildReplicas({
    helpers,
    modelInfo,
    draftDir,
    backend,
    wireDtype,
    speculativeMode,
    explicitSplit,
    stagesPerReplica,
    quantizeBits,
    directRing,
    directTransport,
    shielded,
    symmetricAccess,
    allowRelayed,
    autoDownload,
    shardOrigin,
    autoEagle3 = true,
    autoSelect = false,
  }) {
    const replicaGroups = helpers.length ? planReplicas(helpers, stagesPerReplica) : [[]];
    const replicas = [];
    const openedWorkers = [];
    const openedRemotes = [];
    try {
      const workerCmd = await this.#resolveWorkerCommand({ autoInstall: true });
      const headMaxVramMb = this.#maxVramMb();
      for (const groupHelpers of replicaGroups) {
        const headWorker = await spawnStageWorker({ command: workerCmd, backend, maxVramMb: headMaxVramMb });
        openedWorkers.push(headWorker);
        const headInfo = { ...(await headWorker.client.request(OP_INFO, {})).meta };
        if (headMaxVramMb > 0 && Number(headInfo.vram_mb) > 0) headInfo.vram_mb = Math.min(Number(headInfo.vram_mb), headMaxVramMb);
        const probed = [];

        for (const peerId of groupHelpers) {
          const conn = this.#network.connectionOf(peerId);
          if (!conn) throw new ClusterError(409, `Machine ${peerId.slice(0, 8)} is not connected`);
          if (conn.kind === 'relayed' && allowRelayed === false) {
            throw new ClusterError(409, `Machine ${peerId.slice(0, 8)} is connected via a relay; pass allow_relayed: true or open a direct path`);
          }
          const stream = await this.#network.openStreamTo(peerId);
          const remote = new RemoteStageClient(stream);
          await remote.init();
          openedRemotes.push(remote);
          // 1st OP_INFO wakes/boots remote worker; 2nd OP_INFO measures true live network RTT (not Python boot time!).
          const remoteInfo = (await remote.request(OP_INFO, {})).meta;
          const tPing = performance.now();
          await remote.request(OP_INFO, {});
          const rttMs = Number((performance.now() - tPing).toFixed(2));
          const hosts = [...new Set([extractHost(conn.address), ...(this.#network.directAddressesOf?.(peerId) ?? []).map(extractHost)].filter(Boolean))];
          probed.push({ peerId, client: remote, info: remoteInfo, rttMs, host: hosts[0] ?? null, hosts });
        }

        // Minimum-hop greedy packer + Pairwise-RTT Ring TSP:
        // 1. When auto-selecting, pack the FEWEST high-VRAM/low-RTT peers that fit the model (even 0 remote
        //    hops if Head fits alone!), closing extra streams so we never pay unnecessary WAN hops.
        // 2. Order multi-helper rings via exact shortest Hamiltonian cycle (TSP) to eliminate cross-region zig-zags.
        let effectiveQuantizeBits = quantizeBits;
        let modelBytes = effectiveModelBytes(modelInfo, effectiveQuantizeBits);
        let orderedRemotes;
        if (autoSelect && !explicitSplit && !stagesPerReplica && probed.length > 0 && modelBytes >= 64 * 1024 * 1024) {
          let hopPlan = selectMinHopHelpers({ headInfo, helperProfiles: probed, modelBytes, maxHelpers: 4 });
          // Auto-INT4 hop reduction: if quantizeBits is auto (0) and INT4 drops the hop count (e.g. 4 stages -> 1-2 stages!),
          // prefer INT4 so we cut both WAN hops AND memory bandwidth in half.
          if (!effectiveQuantizeBits && hopPlan.selected.length >= 2 && modelInfo.weightBytes > 0) {
            const int4Bytes = effectiveModelBytes(modelInfo, 4);
            if (int4Bytes > 0 && int4Bytes < modelBytes * 0.75) {
              const int4Plan = selectMinHopHelpers({ headInfo, helperProfiles: probed, modelBytes: int4Bytes, maxHelpers: 4 });
              if (int4Plan.selected.length < hopPlan.selected.length) {
                effectiveQuantizeBits = 4;
                modelBytes = int4Bytes;
                hopPlan = int4Plan;
              }
            }
          }
          orderedRemotes = hopPlan.selected;
          for (const extra of hopPlan.standby) {
            try { await extra.client.close(); } catch {}
          }
        } else {
          orderedRemotes = orderHelpersByRingTsp(probed);
        }
        const profiles = [headInfo, ...orderedRemotes.map(r => r.info)];
        // Head-and-Tail Shielded Privacy Mode keeps BOTH opening layers + embed_tokens AND closing
        // layers + lm_head + sampling locally on Head (when enough layers exist & no manual split).
        const useShielded = Boolean(shielded) && orderedRemotes.length > 0 && !explicitSplit && modelInfo.numLayers >= orderedRemotes.length + 2;
        const splitOpts = { modelBytes };
        const shieldedPlan = useShielded ? computeShieldedLayerSplits(modelInfo.numLayers, profiles, splitOpts) : null;
        const headSplit = orderedRemotes.length === 0
          ? { start_layer: 0, end_layer: modelInfo.numLayers }
          : shieldedPlan ? shieldedPlan.head : computeLayerSplits(modelInfo.numLayers, profiles, explicitSplit, splitOpts)[0];
        const remoteSplits = orderedRemotes.length === 0
          ? []
          : shieldedPlan
            ? shieldedPlan.middles
            : computeLayerSplits(modelInfo.numLayers, profiles, explicitSplit, splitOpts).slice(1);
        const tailSplit = shieldedPlan ? shieldedPlan.tail : null;
        let estimatedRingRttMs = directRing !== false
          ? ringCycleRttMs(orderedRemotes)
          : orderedRemotes.reduce((sum, r) => sum + r.rttMs, 0);

        // If Head is starting from a Hugging Face repo ID (shard-only mode), download ONLY Head's
        // opening shards (+ Tail shards when shielded + tokenizer) — NEVER the full huge model!
        if (modelInfo.shardOnly && modelInfo.repo) {
          const tie = Boolean(modelInfo.config?.tie_word_embeddings);
          const maxCacheBytes = this.#maxShardCacheBytes();
          if (this.#modelsDir() && maxCacheBytes > 0) {
            await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: modelInfo.dir }).catch(() => {});
          }
          await ensureStageShards({
            repo: modelInfo.repo,
            revision: modelInfo.revision || 'main',
            targetDir: modelInfo.dir,
            startLayer: headSplit.start_layer,
            endLayer: headSplit.end_layer,
            numLayers: modelInfo.numLayers,
            tieWordEmbeddings: tie,
            includeTokenizer: true,
            ...(shardOrigin ? { origin: shardOrigin } : {}),
          });
          if (tailSplit) {
            await ensureStageShards({
              repo: modelInfo.repo,
              revision: modelInfo.revision || 'main',
              targetDir: modelInfo.dir,
              startLayer: tailSplit.start_layer,
              endLayer: tailSplit.end_layer,
              numLayers: modelInfo.numLayers,
              tieWordEmbeddings: tie,
              includeTokenizer: false,
              ...(shardOrigin ? { origin: shardOrigin } : {}),
            });
          }
          if (this.#modelsDir() && maxCacheBytes > 0) {
            await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: modelInfo.dir }).catch(() => {});
          }
          this.#refreshCachedModels().catch(() => {});
        }

        // Auto-discover a verified EAGLE-3 draft head when no manual draft model is configured
        // and the final stage runs PyTorch (zero config, ~200-400 MB safetensors, 75-90% accept!).
        // On Apple Silicon MLX multi-node pools (where Tail is MLX), auto-discover a tiny matching
        // 4-bit MLX draft model (e.g. Qwen3-0.6B, ~350 MB) for 3-4x single-user WAN speedup!
        let eagle3Repo = null;
        let eagle3TapLayers = null;
        let autoDraftRepo = null;
        const explicitDraftIsRepo = Boolean(draftDir && !isAbsolute(draftDir) && /^[\w.-]+\/[\w.-]+$/.test(draftDir));
        const lastStageBackend = tailSplit ? headInfo?.backend : orderedRemotes.at(-1)?.info?.backend;
        if (!draftDir && speculativeMode !== 'off' && autoEagle3 !== false && lastStageBackend === 'torch') {
          try {
            const disc = (await headWorker.client.request(OP_FORWARD, {
              helper: 'discover_eagle3',
              model_dir: modelInfo.dir,
              repo_id: modelInfo.repo,
              num_layers: modelInfo.numLayers,
            })).meta;
            if (disc?.found && disc.repo_id && Array.isArray(disc.tap_layers) && disc.tap_layers.length === 3) {
              eagle3Repo = disc.repo_id;
              eagle3TapLayers = disc.tap_layers;
            }
          } catch { /* offline, unsupported model, or fake worker — proceed without EAGLE-3 */ }
        }
        if (!draftDir && !eagle3Repo && speculativeMode !== 'off' && autoEagle3 !== false && orderedRemotes.length > 0 && headInfo?.backend === 'mlx') {
          try {
            const disc = (await headWorker.client.request(OP_FORWARD, {
              helper: 'discover_auto_draft',
              model_dir: modelInfo.dir,
              repo_id: modelInfo.repo,
            })).meta;
            if (disc?.found && disc.repo_id) autoDraftRepo = disc.repo_id;
          } catch { /* offline or unsupported model — fall back to Prompt-Lookup Tree Spec */ }
        }

        // Open Stage 0 locally (plus local Tail stage when shielded, plus optional draft/EAGLE-3 head).
        const headOpen = { ...(await headWorker.client.request(OP_OPEN, {
          model_dir: modelInfo.dir,
          start_layer: headSplit.start_layer,
          end_layer: headSplit.end_layer,
          enable_direct: false,
          ...(tailSplit ? { tail_start_layer: tailSplit.start_layer, tail_end_layer: tailSplit.end_layer } : {}),
          ...(draftDir && !explicitDraftIsRepo ? { draft_dir: draftDir } : {}),
          ...(explicitDraftIsRepo ? { draft_repo: draftDir } : (autoDraftRepo ? { draft_repo: autoDraftRepo } : {})),
          ...(effectiveQuantizeBits ? { quantize_bits: effectiveQuantizeBits } : {}),
          ...(eagle3TapLayers ? { eagle3_tap_layers: eagle3TapLayers } : {}),
          ...(tailSplit && eagle3Repo ? { eagle3_repo: eagle3Repo } : {}),
        })).meta };
        if (headMaxVramMb > 0 && Number(headOpen.vram_mb) > 0) headOpen.vram_mb = Math.min(Number(headOpen.vram_mb), headMaxVramMb);
        if (headMaxVramMb > 0 && headOpen.tail_info && Number(headOpen.tail_info.vram_mb) > 0) {
          headOpen.tail_info = { ...headOpen.tail_info, vram_mb: Math.min(Number(headOpen.tail_info.vram_mb), headMaxVramMb) };
        }

        const tailStageEntry = tailSplit
          ? {
              role: 'local-tail',
              peerId: this.#network.peerId,
              client: headWorker.client,
              ...tailSplit,
              info: headOpen.tail_info ?? headOpen,
            }
          : null;

        // Shared metadata for automatic per-layer shard downloads, shielded privacy flag, & symmetric co-op access!
        const shardMeta = {
          num_layers: modelInfo.numLayers,
          tie_word_embeddings: Boolean(modelInfo.config?.tie_word_embeddings),
          ...(autoDownload ? { auto_download: true } : {}),
          ...(shardOrigin ? { shard_origin: shardOrigin } : {}),
          ...(eagle3TapLayers ? { eagle3_tap_layers: eagle3TapLayers } : {}),
          enable_direct: directTransport !== false,
          shielded: useShielded,
          ...(symmetricAccess !== false
            ? {
                coop_access: true,
                coop_head_peer: this.#network.peerId,
                coop_model_name: modelInfo.modelName,
              }
            : {}),
        };

        // Try direct stage-to-stage ring chaining when >=2 remote helpers are in this replica
        // (Head -> Helper 1 -> Helper 2 -> ...), cutting WAN hops in half! Falls back to star routing seamlessly.
        let ringChained = false;
        let usedDirectTransport = false;
        let stages = [];
        let execStages = [];

        if (orderedRemotes.length >= 2 && directRing !== false) {
          let nestedOpen = null;
          for (let idx = orderedRemotes.length - 1; idx >= 0; idx--) {
            const isFinalRemote = !tailSplit && idx === orderedRemotes.length - 1;
            const openPayload = {
              repo: modelInfo.repo,
              revision: modelInfo.revision,
              start_layer: remoteSplits[idx].start_layer,
              end_layer: remoteSplits[idx].end_layer,
              ...shardMeta,
              ...(effectiveQuantizeBits ? { quantize_bits: effectiveQuantizeBits } : {}),
              ...(isFinalRemote && eagle3Repo ? { eagle3_repo: eagle3Repo } : {}),
              ...(nestedOpen ? { next_peer_id: orderedRemotes[idx + 1].peerId, next_open: nestedOpen } : {}),
            };
            nestedOpen = openPayload;
          }
          const firstReply = await orderedRemotes[0].client.request(OP_OPEN, nestedOpen);
          if (firstReply.meta.chained && (firstReply.meta.chain_infos?.length ?? 0) === orderedRemotes.length - 1) {
            ringChained = true;
            for (let idx = 1; idx < orderedRemotes.length; idx++) orderedRemotes[idx].client.close();
            const allRemoteInfos = [firstReply.meta, ...firstReply.meta.chain_infos];
            stages = [
              { role: 'local', peerId: this.#network.peerId, client: headWorker.client, ...headSplit, info: headOpen },
              ...orderedRemotes.map((r, idx) => ({
                role: 'remote',
                peerId: r.peerId,
                client: idx === 0 ? r.client : null,
                start_layer: remoteSplits[idx].start_layer,
                end_layer: remoteSplits[idx].end_layer,
                info: allRemoteInfos[idx],
              })),
              ...(tailStageEntry ? [tailStageEntry] : []),
            ];
            execStages = tailStageEntry ? [stages[0], stages[1], tailStageEntry] : [stages[0], stages[1]];
            // Upgrade Head -> Stage 1 to zero-copy pinned TLS 1.3 if Stage 1 -> Stage 2..N-1 also connected directly!
            if (
              directTransport !== false
              && firstReply.meta.chain_direct
              && orderedRemotes[0].hosts?.length
              && firstReply.meta.direct_port
              && firstReply.meta.direct_cert_sha256
              && firstReply.meta.direct_auth_token
            ) {
              const dc = await headWorker.client.request(OP_FORWARD, {
                helper: 'connect_direct',
                host: orderedRemotes[0].hosts[0],
                hosts: orderedRemotes[0].hosts,
                port: firstReply.meta.direct_port,
                cert_sha256: firstReply.meta.direct_cert_sha256,
                auth_token: firstReply.meta.direct_auth_token,
                needs_ple_ids: !useShielded && stages.slice(1).some(s => Boolean(s.info?.needs_ple_ids)),
              });
              if (dc.meta.direct_connected) {
                usedDirectTransport = true;
                execStages = [stages[0]];
                estimatedRingRttMs = Math.min(estimatedRingRttMs, Number(dc.meta.direct_rtt_ms || 0.4) * orderedRemotes.length);
              }
            }
          } else {
            const restOpens = await Promise.all(orderedRemotes.slice(1).map((r, i) =>
              r.client.request(OP_OPEN, {
                repo: modelInfo.repo,
                revision: modelInfo.revision,
                start_layer: remoteSplits[i + 1].start_layer,
                end_layer: remoteSplits[i + 1].end_layer,
                ...shardMeta,
                ...(effectiveQuantizeBits ? { quantize_bits: effectiveQuantizeBits } : {}),
              }).then(reply => ({ ...r, ...remoteSplits[i + 1], info: reply.meta })),
            ));
            stages = [
              { role: 'local', peerId: this.#network.peerId, client: headWorker.client, ...headSplit, info: headOpen },
              { role: 'remote', peerId: orderedRemotes[0].peerId, client: orderedRemotes[0].client, ...remoteSplits[0], info: firstReply.meta },
              ...restOpens.map(r => ({ role: 'remote', peerId: r.peerId, client: r.client, start_layer: r.start_layer, end_layer: r.end_layer, info: r.info })),
              ...(tailStageEntry ? [tailStageEntry] : []),
            ];
            execStages = stages;
          }
        } else {
          const remoteOpens = await Promise.all(orderedRemotes.map((r, idx) =>
            r.client.request(OP_OPEN, {
              repo: modelInfo.repo,
              revision: modelInfo.revision,
              start_layer: remoteSplits[idx].start_layer,
              end_layer: remoteSplits[idx].end_layer,
              ...shardMeta,
              ...(effectiveQuantizeBits ? { quantize_bits: effectiveQuantizeBits } : {}),
              ...(!tailSplit && idx === orderedRemotes.length - 1 && eagle3Repo ? { eagle3_repo: eagle3Repo } : {}),
            }).then(reply => ({ ...r, ...remoteSplits[idx], info: reply.meta })),
          ));
          stages = [
            { role: 'local', peerId: this.#network.peerId, client: headWorker.client, ...headSplit, info: headOpen },
            ...remoteOpens.map(r => ({ role: 'remote', peerId: r.peerId, client: r.client, start_layer: r.start_layer, end_layer: r.end_layer, info: r.info })),
            ...(tailStageEntry ? [tailStageEntry] : []),
          ];
          execStages = stages;
          // 2-machine zero-copy pinned TLS 1.3 tensor lane: Head Python worker -> Helper Python worker (-> Local Tail if shielded)!
          if (
            orderedRemotes.length === 1
            && directTransport !== false
            && orderedRemotes[0].hosts?.length
            && remoteOpens[0].info.direct_port
            && remoteOpens[0].info.direct_cert_sha256
            && remoteOpens[0].info.direct_auth_token
          ) {
            const dc = await headWorker.client.request(OP_FORWARD, {
              helper: 'connect_direct',
              host: orderedRemotes[0].hosts[0],
              hosts: orderedRemotes[0].hosts,
              port: remoteOpens[0].info.direct_port,
              cert_sha256: remoteOpens[0].info.direct_cert_sha256,
              auth_token: remoteOpens[0].info.direct_auth_token,
              needs_ple_ids: !useShielded && Boolean(remoteOpens[0].info.needs_ple_ids),
            });
            if (dc.meta.direct_connected) {
              usedDirectTransport = true;
              execStages = [stages[0]];
              estimatedRingRttMs = Math.min(estimatedRingRttMs, Number(dc.meta.direct_rtt_ms || 0.4));
            }
          }
        }

        replicas.push(new PipelineReplica({
          headWorker,
          stages,
          execStages,
          ringChained,
          directTransport: usedDirectTransport,
          shielded: useShielded,
          modelInfo,
          wireDtype,
          speculativeMode,
          eosIds: headOpen.eos_token_ids ?? [],
          hasDraft: Boolean(headOpen.has_draft),
          initialRttMs: estimatedRingRttMs,
          initialLinkMbps: usedDirectTransport ? 5000 : 180,
          onStats: stats => {
            this.#lastStats = stats;
            this.emit('changed');
          },
        }));
      }
      return { replicas, activeHelpers: replicaGroups.flat() };
    } catch (err) {
      for (const r of openedRemotes) r.close();
      await Promise.allSettled(openedWorkers.map(w => w.stop()));
      throw err;
    }
  }

  #peerHasWarmModel(peerId, targetRepo) {
    if (!targetRepo) return false;
    const want = String(targetRepo).trim().toLowerCase();
    const info = this.#network.gpuPoolInfoOf?.(peerId)
      ?? (this.#network.publicGpuPoolPeers?.() ?? []).find(p => p.peer_id === peerId)?.gpu_pool;
    const list = info?.cached_models;
    return Array.isArray(list) && list.some(r => String(r).toLowerCase() === want);
  }

  #collectAutoHelpers(swarmScope, targetRepo = null) {
    const own = this.#settings.get('own_machines');
    const isGroupScope = !['auto', 'public', 'private'].includes(swarmScope);
    const helpers = [];
    const addUnique = id => { if (id && id !== this.#network.peerId && !helpers.includes(id)) helpers.push(id); };
    const connectedOwn = own.filter(id => Boolean(this.#network.connectionOf?.(id)));
    if (isGroupScope) {
      for (const p of (this.#network.gpuPoolPeersForGroup?.(swarmScope) ?? []).filter(p => !p.gpu_pool?.busy)) addUnique(p.peer_id);
      for (const id of connectedOwn) {
        if (this.#network.sharesGroupWith?.(id, swarmScope)) addUnique(id);
      }
    } else if (swarmScope === 'private') {
      for (const id of connectedOwn) addUnique(id);
    } else if (swarmScope === 'public') {
      if (this.#settings.get('public_network')) {
        for (const p of (this.#network.publicGpuPoolPeers?.() ?? []).filter(p => !p.gpu_pool?.busy)) addUnique(p.peer_id);
      }
      for (const id of connectedOwn) addUnique(id);
    } else {
      // 'auto' (default): paired machines first, then Public Swarm GPUs automatically (1 model = 1 swarm).
      for (const id of connectedOwn) addUnique(id);
      if (this.#settings.get('public_network')) {
        for (const p of (this.#network.publicGpuPoolPeers?.() ?? []).filter(p => !p.gpu_pool?.busy)) addUnique(p.peer_id);
      }
    }
    if (targetRepo && helpers.length > 1) {
      // Prefer GPUs that ALREADY have shards for `targetRepo` warm on disk (0-second startup!).
      const warm = helpers.filter(id => this.#peerHasWarmModel(id, targetRepo));
      const cold = helpers.filter(id => !warm.includes(id));
      return [...warm, ...cold];
    }
    return helpers;
  }

  #maybePromoteWaiting() {
    if (!this.#waiting || this.#promoting || this.#run) return;
    const found = this.#collectAutoHelpers(this.#waiting.swarm, this.#waiting.modelInfo?.repo ?? this.#waiting.modelInfo?.modelName);
    if (!found.length) return;
    this.#promoting = true;
    this.#serially(async () => {
      try {
        const w = this.#waiting;
        if (!w || this.#run) return;
        let helpers = this.#collectAutoHelpers(w.swarm, w.modelInfo?.repo ?? w.modelInfo?.modelName);
        if (!helpers.length) return;
        const standbyHelpers = [];
        if (!w.startOpts.stagesPerReplica && helpers.length > 4) {
          standbyHelpers.push(...helpers.slice(4));
          helpers = helpers.slice(0, 4);
        }
        const own = this.#settings.get('own_machines');
        const hasPublicHelper = helpers.some(peerId => !own.includes(peerId));
        const shielded = hasPublicHelper ? true : w.startOpts.shielded;
        this.#waiting = null;
        this.#status = STATUS.starting;
        this.#error = null;
        this.emit('changed');
        try {
          await this.#launchRun({
            modelInfo: w.modelInfo,
            swarmScope: w.swarm,
            helpers,
            standbyHelpers,
            hasPublicHelper,
            startOpts: { ...w.startOpts, shielded },
          });
        } catch (err) {
          // Helper dropped mid-handshake: keep the swarm open in waiting state for the next peer.
          this.#waiting = w;
          this.#status = STATUS.waiting;
          this.#error = null;
          this.emit('changed');
        }
      } finally {
        this.#promoting = false;
      }
    }).catch(() => {});
  }

  async #launchRun({ modelInfo, swarmScope, helpers, standbyHelpers, hasPublicHelper, startOpts }) {
    const { replicas, activeHelpers } = await this.#buildReplicas({ ...startOpts, helpers, modelInfo });
    const runObj = {
      bridge: null,
      replicas,
      modelInfo,
      swarm: swarmScope,
      helpers: activeHelpers,
      usedPublicSwarm: hasPublicHelper,
      standbyHelpers: [...standbyHelpers],
      startOpts,
      symmetricAccess: Boolean(startOpts.symmetricAccess),
      failoverCount: 0,
      recoveryPromise: null,
    };
    const bridge = await startOpenAiBridge({
      modelInfo,
      getReplicas: () => runObj.replicas,
      awaitRecovery: async () => {
        if (!runObj.recoveryPromise) await new Promise(r => setTimeout(r, 80));
        return runObj.recoveryPromise ? await runObj.recoveryPromise : false;
      },
    });
    runObj.bridge = bridge;
    this.#run = runObj;
    this.#waiting = null;
    this.#status = STATUS.running;
    this.#error = null;
    this.emit('engines');
    this.emit('changed');
    return this.state();
  }

  async #start(opts = {}) {
    if (this.#run || this.#waiting) throw new ClusterError(409, 'Pipeline cluster is already running');
    const own = this.#settings.get('own_machines');
    const explicitHelpers = opts.helpers ?? opts.helper_peers;
    const pinnedHelpers = this.#settings.get('pipeline_helpers') ?? [];
    const legacyUsePublic = Boolean(opts.usePublicSwarm ?? opts.use_public_swarm ?? this.#settings.get('pipeline_use_public_swarm'));
    const rawSwarm = String(opts.swarm ?? opts.pipeline_swarm ?? this.#settings.get('pipeline_swarm') ?? 'auto');
    const swarmScope = rawSwarm === 'private' && legacyUsePublic ? 'auto' : rawSwarm;
    const isGroupScope = !['auto', 'public', 'private'].includes(swarmScope);

    let helpers = explicitHelpers ? [...explicitHelpers] : [...pinnedHelpers];
    const autoSelect = !explicitHelpers && helpers.length === 0;
    const addUnique = id => { if (id && id !== this.#network.peerId && !helpers.includes(id)) helpers.push(id); };

    const modelDir = opts.modelDir ?? opts.model_dir ?? this.#settings.get('pipeline_model_dir');
    const targetRepoHint = modelDir && /^[\w.-]+\/[\w.-]+$/.test(modelDir)
      ? modelDir
      : (() => {
          const m = /models--([^/\\]+--[^/\\]+)/.exec(String(modelDir || ''));
          return m ? m[1].replace(/--/, '/') : null;
        })();

    if (autoSelect) {
      helpers = this.#collectAutoHelpers(swarmScope, targetRepoHint);
    } else if (legacyUsePublic && this.#settings.get('public_network')) {
      for (const p of (this.#network.publicGpuPoolPeers?.() ?? []).filter(p => !p.gpu_pool?.busy)) addUnique(p.peer_id);
    }

    let standbyHelpers = [...(opts.standbyHelpers ?? opts.standby_helpers ?? [])];
    const draftDir = opts.draftDir ?? opts.draft_dir ?? this.#settings.get('pipeline_draft_dir');
    const backend = opts.backend ?? this.#settings.get('pipeline_backend') ?? 'auto';
    const wireDtype = opts.wireDtype ?? opts.wire_dtype ?? this.#settings.get('pipeline_wire_dtype') ?? 'auto';
    const speculativeMode = opts.speculativeMode ?? opts.speculative_mode ?? 'auto';
    const explicitSplit = Number(opts.splitLayer ?? opts.split_layer ?? 0);
    const stagesPerReplica = Number(opts.stagesPerReplica ?? opts.stages_per_replica ?? 0);
    const quantizeBits = Number(opts.quantizeBits ?? opts.quantize_bits ?? 0);
    const directRing = opts.directRing ?? opts.direct_ring ?? true;
    const directTransport = opts.directTransport ?? opts.direct_transport ?? true;
    // When auto-selecting from a large swarm, keep the top 4 helpers active and hold surplus GPUs as hot-standby failover.
    if (autoSelect && !stagesPerReplica && helpers.length > 4) {
      for (const extra of helpers.slice(4)) {
        if (!standbyHelpers.includes(extra)) standbyHelpers.push(extra);
      }
      helpers = helpers.slice(0, 4);
    }
    const hasPublicHelper = helpers.some(peerId => !own.includes(peerId));
    // Always enforce Head-and-Tail Shielded Privacy whenever a non-paired (Public or Group) GPU is used!
    const shielded = hasPublicHelper ? true : (opts.shielded ?? this.#settings.get('pipeline_shielded') ?? true);
    const symmetricAccess = opts.symmetricAccess ?? opts.symmetric_access ?? this.#settings.get('pipeline_symmetric_access') ?? true;
    const allowRelayed = opts.allowRelayed ?? opts.allow_relayed ?? true;
    const autoDownload = Boolean(opts.autoDownload ?? opts.auto_download ?? true);
    const shardOrigin = opts.shardOrigin ?? opts.shard_origin ?? null;

    if (!modelDir) throw new ClusterError(400, 'Choose the model to pool first');
    for (const peerId of [...helpers, ...standbyHelpers]) {
      const allowed = own.includes(peerId)
        || (isGroupScope && this.#network.sharesGroupWith?.(peerId, swarmScope))
        || (this.#settings.get('public_network') && this.#network.isPublicGpuPoolPeer?.(peerId));
      if (!allowed) throw new ClusterError(403, `Machine ${peerId.slice(0, 8)} is neither paired nor lending in the selected swarm`);
    }

    let modelInfo;
    const isHfRepo = !isAbsolute(modelDir) && /^[\w.-]+\/[\w.-]+$/.test(modelDir);
    if (isHfRepo) {
      const baseRoot = typeof this.#modelsDir === 'function' ? this.#modelsDir() : this.#modelsDir;
      if (!baseRoot) throw new ClusterError(400, 'No models folder configured for automatic shard downloads');
      const revision = String(opts.revision || 'main');
      const targetDir = join(baseRoot, 'pipeline-shards', modelDir.replace(/\//g, '--'), revision);
      await ensureModelMetadata({
        repo: modelDir,
        revision,
        targetDir,
        ...(shardOrigin ? { origin: shardOrigin } : {}),
      });
      modelInfo = await describeModelDir(targetDir);
      modelInfo.repo = modelDir;
      modelInfo.revision = revision;
      modelInfo.modelName = modelDir;
      modelInfo.shardOnly = true;
    } else {
      await access(modelDir, constants.R_OK).catch(() => {
        throw new ClusterError(400, `Cannot read model folder ${modelDir}`);
      });
      modelInfo = await describeModelDir(modelDir);
    }

    const startOpts = {
      draftDir,
      backend,
      wireDtype,
      speculativeMode,
      explicitSplit,
      stagesPerReplica,
      quantizeBits,
      directRing,
      directTransport,
      shielded,
      symmetricAccess,
      allowRelayed,
      autoDownload,
      shardOrigin,
      autoSelect,
    };

    // Solo / Seed-first swarm support:
    // If no remote helper GPUs are online yet, NEVER dead-end the user!
    // - If the model fits in this device's memory budget, boot immediately as a 1-node local swarm.
    // - If the model is too large for this device alone, open the swarm in `waiting` state and
    //   auto-launch the instant helper GPUs join the selected swarm!
    if (helpers.length === 0) {
      const localMb = this.#advertisedVramMb() || 16384;
      const localBudgetBytes = Math.round(localMb * 1024 * 1024 * 0.90);
      const neededBytes = effectiveModelBytes(modelInfo, quantizeBits);
      const fitsLocally = !opts.wait_for_helpers && (neededBytes === 0 || neededBytes <= localBudgetBytes);
      if (!fitsLocally) {
        this.#waiting = {
          modelInfo,
          swarm: swarmScope,
          isGroupScope,
          startOpts,
          neededGb: Math.max(1, Math.ceil(neededBytes / (1024 ** 3))),
          localGb: Math.max(1, Math.round(localMb / 1024)),
        };
        this.#status = STATUS.waiting;
        this.#error = null;
        this.emit('changed');
        return this.state();
      }
    }

    this.#status = STATUS.starting;
    this.#error = null;
    this.#lastStats = null;
    this.emit('changed');

    try {
      return await this.#launchRun({ modelInfo, swarmScope, helpers, standbyHelpers, hasPublicHelper, startOpts });
    } catch (err) {
      this.#status = STATUS.failed;
      this.#error = err.message;
      this.emit('changed');
      throw err;
    }
  }

  async #stopNow(reason) {
    const run = this.#run;
    this.#run = null;
    this.#waiting = null;
    if (run) {
      await run.bridge.close().catch(() => {});
      await Promise.allSettled(run.replicas.map(r => r.stop()));
    }
    const wasRunning = this.#status === STATUS.running;
    this.#status = reason ? STATUS.failed : STATUS.stopped;
    this.#error = reason;
    if (wasRunning || run) this.emit('engines');
    this.emit('changed');
  }

  async stopAll() {
    await this.stop();
    for (const [peerId, entry] of [...this.#helping.entries()]) {
      this.#helping.delete(peerId);
      if (entry.coopBridge) await entry.coopBridge.close().catch(() => {});
      await entry.worker.stop().catch(() => {});
    }
  }
}
