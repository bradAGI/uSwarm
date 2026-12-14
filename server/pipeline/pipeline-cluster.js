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
import { homedir, networkInterfaces, tmpdir, totalmem } from 'node:os';
import { basename, dirname, isAbsolute, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { generateEphemeralTlsCert } from '../../lib/protocol/ephemeral-tls.js';
import { ClusterError } from '../cluster/cluster-programs.ts';
import { validateRevision } from '../models/hf-download.js';
import { isRepoId } from '../models/hf-snapshot.js';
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
import { PipelineTuner, orderHelpersByRtt, orderHelpersByRingTsp, planHybridTopology, recommendedMicrobatchDepth, ringCycleRttMs, selectMinHopHelpers } from './pipeline-tuner.js';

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
import { enforceShardDiskCap, ensureModelMetadata, ensureStageShards, hasAllStageShards, listCachedShardRepos } from './pipeline-shards.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const RAW_STAGE_SERVER = resolve(HERE, '../../workers/pipeline/stage_server.py');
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

// Shielded Privacy+ tiers for distributed Head-and-Tail inference:
// - standard: Head >=1 + Tail >=1 local layers, zero noise, no padding.
// - enhanced: Deeper local Head (>=4) & Tail (>=2) layers, 32-token causal decoy bucketing
//   (100% bit-exact output), and subtle RMS-scaled Stage-0 activation noise (sigma = 0.015).
// - maximum: Deepest local Head (>=6) & Tail (>=3) layers, 32-token causal decoy bucketing,
//   stronger Stage-0 activation noise (sigma = 0.035), and relay-only transport (no direct TCP port).
export function privacyShieldProfile(mode = 'standard') {
  if (mode === 'maximum') {
    return { mode: 'maximum', minHeadLayers: 6, minTailLayers: 3, bucketSize: 32, noiseStd: 0.035, forceRelayOnly: true };
  }
  if (mode === 'enhanced') {
    return { mode: 'enhanced', minHeadLayers: 4, minTailLayers: 2, bucketSize: 32, noiseStd: 0.015, forceRelayOnly: false };
  }
  return { mode: 'standard', minHeadLayers: 1, minTailLayers: 1, bucketSize: 0, noiseStd: 0, forceRelayOnly: false };
}

// Pads a prompt with random trailing decoy tokens up to the next `bucketSize` multiple so
// middle-layer remote helpers cannot fingerprint exact prompt length. Because transformer
// self-attention is strictly causal, sampling at `samplePos = promptIds.length - 1` produces
// bit-exact output, and `truncate_to = promptIds.length` discards the decoys on decode step 1.
export function bucketPromptWithDecoys(promptIds, bucketSize = 32, { eosIds = null, vocabSize = 0 } = {}) {
  if (!Array.isArray(promptIds) || promptIds.length === 0 || !bucketSize || bucketSize <= 1) {
    return { tokens: promptIds ?? [], padCount: 0, samplePos: Math.max(0, (promptIds?.length ?? 1) - 1) };
  }
  const targetLen = Math.ceil(promptIds.length / bucketSize) * bucketSize;
  const padCount = targetLen - promptIds.length;
  if (padCount <= 0) {
    return { tokens: promptIds, padCount: 0, samplePos: promptIds.length - 1 };
  }
  const eos = eosIds instanceof Set ? eosIds : new Set(eosIds ?? []);
  const maxVocab = Number.isInteger(vocabSize) && vocabSize > 16 ? Math.min(vocabSize, 32000) : 0;
  const decoys = [];
  for (let i = 0; i < padCount; i++) {
    let tok = promptIds[randomInt(0, promptIds.length)];
    if (maxVocab > 16) {
      for (let tries = 0; tries < 8; tries++) {
        const cand = randomInt(1, maxVocab);
        if (!eos.has(cand)) { tok = cand; break; }
      }
    }
    decoys.push(tok);
  }
  return {
    tokens: [...promptIds, ...decoys],
    padCount,
    samplePos: promptIds.length - 1,
  };
}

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

// Local interface IPs a peer on the same LAN, VPC, or datacenter can dial directly over our
// cert-pinned, token-authenticated TLS 1.3 tensor lane (bypassing WAN NAT hairpin blocks).
function localDirectHosts() {
  const lanV4 = [];
  const loopV4 = [];
  const otherV6 = [];
  const ifaces = networkInterfaces();
  for (const entries of Object.values(ifaces)) {
    if (!Array.isArray(entries)) continue;
    for (const e of entries) {
      const addr = e?.address;
      if (!addr) continue;
      if (e.family === 'IPv4' || e.family === 4) {
        if (addr.startsWith('169.254.')) continue;
        if (e.internal || addr.startsWith('127.')) loopV4.push(addr);
        else lanV4.push(addr);
      } else if (e.family === 'IPv6' || e.family === 6) {
        if (addr.toLowerCase().startsWith('fe80:')) continue;
        if (!e.internal && addr !== '::1') otherV6.push(addr);
      }
    }
  }
  return [...new Set([...lanV4, ...loopV4, ...otherV6])].slice(0, 8);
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
    const flatRepo = repo.replace('/', '--');
    const resolveRef = async base => {
      try {
        const ref = (await readFile(join(base, safeRepoDir, 'refs', revision), 'utf8')).trim();
        if (/^[A-Za-z0-9._-]+$/.test(ref)) candidates.push(join(base, safeRepoDir, 'snapshots', ref));
      } catch {}
    };
    if (hfCacheDir) {
      candidates.push(join(hfCacheDir, safeRepoDir, 'snapshots', revision));
      await resolveRef(hfCacheDir);
    }
    if (modelsDir) {
      candidates.push(join(modelsDir, 'pipeline-shards', flatRepo, revision));
      candidates.push(join(modelsDir, safeRepoDir, 'snapshots', revision));
      await resolveRef(modelsDir);
      candidates.push(join(modelsDir, flatRepo));
      candidates.push(join(modelsDir, basename(repo)));
    }
  }
  for (const cand of candidates) {
    try {
      const info = await describeModelDir(cand);
      if (repo && info.repo && info.repo !== repo) continue;
      if (revision && revision !== 'main' && info.revision && info.revision !== revision) continue;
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

// Strict environment allowlist for spawned Python stage workers: prevents leaking user secrets
// (GITHUB_TOKEN, AWS_*, OPENAI_API_KEY, SSH_AUTH_SOCK, etc.) into inference subprocesses.
const WORKER_ENV_EXACT = new Set([
  'PATH', 'HOME', 'USER', 'LOGNAME', 'SHELL', 'TMPDIR', 'TEMP', 'TMP', 'LANG',
  'SYSTEMROOT', 'COMSPEC', 'WINDIR', 'LOCALAPPDATA', 'APPDATA', 'USERPROFILE', 'PROGRAMDATA',
  'HF_HOME', 'HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'HF_HUB_OFFLINE', 'HF_XET_HIGH_PERFORMANCE',
  'HF_HUB_ENABLE_HF_TRANSFER', 'TOKENIZERS_PARALLELISM', 'LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH',
  'DYLD_FALLBACK_LIBRARY_PATH', 'CUDA_HOME', 'CUDA_PATH', 'CUDA_VISIBLE_DEVICES',
  'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'HSA_OVERRIDE_GFX_VERSION',
  'NCCL_DEBUG', 'NCCL_SOCKET_IFNAME', 'NCCL_IB_DISABLE', 'PYTORCH_CUDA_ALLOC_CONF',
  'PYTORCH_ENABLE_MPS_FALLBACK', 'TRITON_CACHE_DIR', 'PYTHONUNBUFFERED', 'PYTHONUTF8',
  'SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'VIRTUAL_ENV', 'CONDA_PREFIX',
]);
const WORKER_ENV_PREFIXES = ['LC_', 'SIDECAR_', 'MLX_', 'CUDA_', 'TORCH_', 'PYTORCH_', 'ROCM_', 'HIP_', 'TRITON_'];

export function sanitizedWorkerEnv(extra = {}, baseEnv = process.env) {
  const out = {};
  for (const [k, v] of Object.entries(baseEnv || {})) {
    if (v === undefined) continue;
    const upper = k.toUpperCase();
    if (WORKER_ENV_EXACT.has(upper) || WORKER_ENV_PREFIXES.some(p => upper.startsWith(p))) {
      out[k] = v;
    }
  }
  if (!out.PYTORCH_CUDA_ALLOC_CONF && !extra.PYTORCH_CUDA_ALLOC_CONF) {
    out.PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True';
  }
  return { ...out, ...extra };
}

export function validateRemoteShardOrigin(origin, { allowLocalTestOrigin = false } = {}) {
  if (!origin) return undefined;
  let parsed;
  try {
    parsed = new URL(String(origin));
  } catch {
    throw new ClusterError(400, 'Invalid shard_origin URL');
  }
  if (parsed.protocol === 'https:' && parsed.hostname === 'huggingface.co' && !parsed.port) {
    return 'https://huggingface.co';
  }
  if (allowLocalTestOrigin && parsed.protocol === 'http:' && (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost')) {
    return parsed.origin;
  }
  throw new ClusterError(403, `Untrusted shard_origin refused: ${parsed.origin}`);
}

export function validateRemoteShardPath(targetBase, repo, revision) {
  const cleanRepo = String(repo || '').trim();
  if (!isRepoId(cleanRepo)) throw new ClusterError(400, 'Invalid repository id in remote pipeline request');
  const cleanRev = validateRevision(revision || 'main');
  const safeSlug = cleanRepo.replace('/', '--');
  const resolvedBase = resolve(targetBase);
  const targetDir = resolve(resolvedBase, `models--${safeSlug}`, 'snapshots', cleanRev);
  if (!targetDir.startsWith(`${resolvedBase}/`) && !targetDir.startsWith(`${resolvedBase}\\`)) {
    throw new ClusterError(403, 'Path traversal refused in remote pipeline request');
  }
  return { cleanRepo, cleanRev, targetDir };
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
  const env = sanitizedWorkerEnv({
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
  });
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
  const client = new SocketFrameClient(socket, {
    closeMessage: () => {
      const lines = stderrTail.trim().split(/\r?\n/).map(l => l.trim()).filter(Boolean);
      const lastErr = lines.at(-1) || '';
      const why = child.signalCode
        ? `signal ${child.signalCode}${child.signalCode === 'SIGKILL' ? ' (out of memory or terminated)' : ''}`
        : child.exitCode !== null
          ? `exit code ${child.exitCode}`
          : 'socket closed unexpectedly';
      return lastErr ? `Stage worker stopped (${why}): ${lastErr.slice(-220)}` : `Stage worker stopped (${why})`;
    },
  });

  async function cleanup() {
    client.close();
    if (child.exitCode === null && !child.killed) {
      child.kill(process.platform === 'win32' ? undefined : 'SIGTERM');
      await new Promise(/** @param {(value?: void) => void} r */ r => {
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
  #closeError = null;
  #onClosed = [];

  constructor(stream) {
    this.#stream = stream;
  }

  get closed() {
    return this.#closed;
  }

  #raceClosed(promise, timeoutMs = 0) {
    if (this.#closed) return Promise.reject(this.#closeError || new Error('Remote stage stream is closed'));
    return new Promise((resolve, reject) => {
      let settled = false;
      let timer = null;
      const done = (fn, val) => {
        if (settled) return;
        settled = true;
        if (timer) clearTimeout(timer);
        const idx = this.#onClosed.indexOf(onClose);
        if (idx >= 0) this.#onClosed.splice(idx, 1);
        fn(val);
      };
      const onClose = err => done(reject, err || new Error('Remote stage stream is closed'));
      this.#onClosed.push(onClose);
      if (timeoutMs > 0) {
        timer = setTimeout(() => done(reject, new Error(`Remote stage timed out after ${Math.round(timeoutMs / 1000)}s`)), timeoutMs);
        timer.unref?.();
      }
      Promise.resolve(promise).then(v => done(resolve, v), e => done(reject, e));
    });
  }

  async init({ timeoutMs = 0 } = {}) {
    await this.#raceClosed(writeIrohChunked(this.#stream.send, PIPELINE_MAGIC), timeoutMs);
  }

  request(op, meta = {}, payload = null, { timeoutMs = (op === OP_FORWARD || op === OP_FORWARD_BATCH ? 90_000 : 0) } = {}) {
    const run = this.#queue.then(async () => {
      if (this.#closed) throw (this.#closeError || new Error('Remote stage stream is closed'));
      try {
        await this.#raceClosed(writeIrohFrame(this.#stream.send, op, meta, payload), timeoutMs);
        const reply = await this.#raceClosed(readIrohFrame(this.#stream.recv), timeoutMs);
        if (reply.op === OP_ERROR) {
          throw new Error(reply.meta?.error || 'Remote pipeline stage error');
        }
        return reply;
      } catch (err) {
        if (timeoutMs > 0 && /timed out/i.test(err?.message || '')) {
          this.close(err.message);
        }
        throw err;
      }
    });
    this.#queue = run.then(() => {}, () => {});
    return run;
  }

  close(reason = 'Remote stage stream is closed') {
    if (this.#closed) return;
    this.#closed = true;
    this.#closeError = new Error(reason);
    for (const fn of this.#onClosed.splice(0)) fn(this.#closeError);
    this.#stream.send.reset?.(0n)?.catch?.(() => {});
    this.#stream.send.finish().catch(() => {});
    this.#stream.recv.stop(0n).catch(() => {});
  }
}

// One active N-stage pipeline replica: Stage 0 (local) + Stages 1..N-1 (remote over iroh QUIC,
// either direct stage-to-stage chained ring or star-routed). Supports true continuous GPU
// micro-batching (OP_FORWARD_BATCH), RTT/bandwidth auto-tuning (PipelineTuner), and
// adaptive fused speculative decoding.
const THINK_OPEN_TAGS = ['<think>', '<|thought|>'];
const THINK_CLOSE_TAGS = ['</think>', '</|thought|>'];

function partialTagSuffixLength(text, tags) {
  let hold = 0;
  for (const tag of tags) {
    const maxLen = Math.min(text.length, tag.length - 1);
    for (let n = maxLen; n > hold; n--) {
      if (tag.startsWith(text.slice(text.length - n))) {
        hold = n;
        break;
      }
    }
  }
  return hold;
}

function findEarliestTag(text, tags) {
  let bestIdx = -1;
  let bestTag = '';
  for (const tag of tags) {
    const idx = text.indexOf(tag);
    if (idx !== -1 && (bestIdx === -1 || idx < bestIdx)) {
      bestIdx = idx;
      bestTag = tag;
    }
  }
  return bestIdx === -1 ? null : { idx: bestIdx, tag: bestTag };
}

// Streaming splitter for reasoning models (<think>...</think> or prompts that open <think> before generation).
export class ThinkingStreamParser {
  constructor(startsInThinking = false) {
    this.inThinking = Boolean(startsInThinking);
    this.pending = '';
    this.trimLead = false;
    this.content = '';
    this.reasoning = '';
  }

  #takeContent(str) {
    if (!str) return '';
    let out = str;
    if (this.trimLead) {
      out = out.replace(/^[\r\n]+/, '');
      if (out.length > 0) this.trimLead = false;
    }
    this.content += out;
    return out;
  }

  #takeReasoning(str) {
    if (!str) return '';
    this.reasoning += str;
    return str;
  }

  push(chunk) {
    if (!chunk) return { content: '', reasoning: '' };
    this.pending += chunk;
    let content = '';
    let reasoning = '';
    while (this.pending.length > 0) {
      if (this.inThinking) {
        const hit = findEarliestTag(this.pending, THINK_CLOSE_TAGS);
        if (hit) {
          reasoning += this.#takeReasoning(this.pending.slice(0, hit.idx));
          this.pending = this.pending.slice(hit.idx + hit.tag.length);
          this.inThinking = false;
          this.trimLead = true;
          continue;
        }
        const hold = partialTagSuffixLength(this.pending, THINK_CLOSE_TAGS);
        reasoning += this.#takeReasoning(this.pending.slice(0, this.pending.length - hold));
        this.pending = hold ? this.pending.slice(this.pending.length - hold) : '';
        break;
      }
      const hit = findEarliestTag(this.pending, THINK_OPEN_TAGS);
      if (hit) {
        content += this.#takeContent(this.pending.slice(0, hit.idx));
        this.pending = this.pending.slice(hit.idx + hit.tag.length);
        this.inThinking = true;
        this.trimLead = false;
        continue;
      }
      const hold = partialTagSuffixLength(this.pending, THINK_OPEN_TAGS);
      content += this.#takeContent(this.pending.slice(0, this.pending.length - hold));
      this.pending = hold ? this.pending.slice(this.pending.length - hold) : '';
      break;
    }
    return { content, reasoning };
  }

  flush() {
    if (!this.pending) return { content: '', reasoning: '' };
    const tail = this.pending;
    this.pending = '';
    return this.inThinking
      ? { content: '', reasoning: this.#takeReasoning(tail) }
      : { content: this.#takeContent(tail), reasoning: '' };
  }
}

class PipelineReplica {
  #headWorker;
  #stages; // [{ role: 'local' | 'remote' | 'local-tail', peerId, client, start_layer, end_layer, info }]
  #execStages; // Active RPC stages (when direct TLS 1.3 or ring chaining is active, this is [Stage 0] or [Stage 0, Stage 1, ...])
  #ringChained;
  #directTransport;
  #shielded;
  #allCloud;
  #privacyShield;
  #modelInfo;
  #isMoe;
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
  #keepaliveTimer = null;
  #onStats;

  constructor({
    headWorker,
    stages,
    execStages = null,
    ringChained = false,
    directTransport = false,
    shielded = false,
    allCloud = false,
    privacyShield = 'standard',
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
    this.#allCloud = Boolean(allCloud);
    this.#privacyShield = privacyShieldProfile(privacyShield).mode;
    this.#modelInfo = modelInfo;
    this.#isMoe = Number(modelInfo?.config?.num_experts ?? modelInfo?.config?.n_routed_experts ?? modelInfo?.config?.num_local_experts ?? 0) >= 16;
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
    this.#tuner = new PipelineTuner({ initialRttMs, initialLinkMbps });
    this.#onStats = onStats;
    // Keep remote QUIC streams + NAT pinholes warm between chat turns (zero-IPC Node ping prevents idle NAT stalls!).
    const remoteExec = this.#execStages.filter(s => (s.role === 'remote' || s.role === 'remote-head') && s.client);
    if (remoteExec.length) {
      this.#keepaliveTimer = setInterval(() => {
        if (this.#inFlight > 0) return;
        for (const s of remoteExec) {
          if (!s.client.closed) s.client.request(OP_INFO, { ping: true }, null, { timeoutMs: 8000 }).catch(() => {});
        }
      }, 5_000);
      this.#keepaliveTimer.unref?.();
    }
  }

  get inFlight() {
    return this.#inFlight;
  }

  get #headClient() {
    return this.#headWorker?.client ?? this.#stages[0]?.client;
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
      all_cloud: this.#allCloud,
      privacy_shield: this.#privacyShield,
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

  #stage0NoiseStd() {
    if (!this.#shielded || this.#stages.length < 2) return 0;
    return privacyShieldProfile(this.#privacyShield).noiseStd;
  }

  async #forwardAllStages(sessionId, { tokenIds, samplePos = null, truncateTo = null, compactTree = null, treeParents = null, treeTokens = null, draftIds = null, decodePrevIds = null, temperature = 0, topP = 1, seed = null, eagle3K = 0, eagle3LookaheadK = 0, eagle3Tree = null, eagle3PromptTail = null, lookahead = false, expectKvLen = null, prefixRestore = null, savePrefixId = null, prefillOnly = false, onDecodedDelta = null }) {
    const seqLen = tokenIds.length;
    const wire = this.#wireForSeqLen(seqLen);
    const noiseStd = this.#stage0NoiseStd();
    const samplingFields = prefillOnly
      ? { prefill_only: true }
      : {
          ...(samplePos !== null ? { sample_pos: samplePos } : {}),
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
      ...(noiseStd > 0 ? { privacy_noise_std: noiseStd } : {}),
      ...(truncateTo !== null ? { truncate_to: truncateTo } : {}),
      ...(compactTree ? { compact_tree: compactTree } : {}),
      ...(treeParents ? { tree_parents: treeParents } : {}),
      ...(draftIds || treeTokens || lookahead ? { spec_verify: true } : {}),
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
            ...(draftIds || treeTokens || lookahead ? { spec_verify: true } : {}),
            ...(lookahead ? { lookahead: true, ...(expectKvLen !== null ? { expect_kv_len: expectKvLen } : {}) } : {}),
            ...(prefixRestore ? { prefix_restore: prefixRestore } : {}),
            ...(savePrefixId ? { save_prefix_id: savePrefixId } : {}),
            ...(isLast ? { ...samplingFields, ...(this.#ringChained ? { out_wire_dtype: wire } : {}) } : { out_wire_dtype: wire }),
          };
      if (!isFirst && currentPayload) wireBytes += currentPayload.length;
      const tStage0 = performance.now();
      const reply = await stage.client.request(OP_FORWARD, reqMeta, isFirst ? null : currentPayload);
      const dtStage = Math.round(performance.now() - tStage0);
      if (dtStage > 600) {
        console.warn(
          `[pipeline] slow stage=${i} (${stage.role} ${stage.peerId?.slice(0, 8) || 'local'}) seq=${seqLen} wire=${wire} inB=${isFirst ? 0 : (currentPayload?.length || 0)} outB=${reply.payload?.length || 0} ms=${dtStage}`,
        );
      }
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
        ...(isLast ? { ...samplingFields, ...(this.#ringChained ? { out_wire_dtype: wire } : {}) } : { out_wire_dtype: wire }),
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
      const noiseStd = this.#stage0NoiseStd();
      let currentMeta = {
        session_ids: sessionIds,
        token_ids: tokenIds,
        out_wire_dtype: wire,
        ...(noiseStd > 0 ? { privacy_noise_std: noiseStd } : {}),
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
  async generate({ messages, maxTokens = 256, temperature = 0, topP = 1, seed = null, thinking = null, signal = null, onToken = null, onReasoning = null, replayPrefixIds = null, onProgress = null }) {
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
      const tokRes = await this.#headClient.request(OP_FORWARD, {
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
        const suffixLen = hit ? promptIds.length - hit.len : 0;
        // Hybrid SSM / GatedDeltaNet layers must step multi-token suffixes 1 token at a time after
        // prefix restore (~25x slower/tok than parallel prefill), so only restore when it actually wins.
        const worthwhile = hit && (!this.#prefixExactOnly || suffixLen <= 4 || hit.len >= suffixLen * 25);
        if (worthwhile) {
          startOffset = hit.len;
          prefixRestore = { prefix_id: hit.prefixId, prefix_len: hit.len };
          const cur = this.#prefixCache.get(hit.prefixId);
          if (cur) {
            this.#prefixCache.delete(hit.prefixId);
            this.#prefixCache.set(hit.prefixId, cur);
          }
        }
      }
      const shieldProf = privacyShieldProfile(this.#privacyShield);
      const bucketSize = (this.#shielded && this.#stages.length >= 2) ? shieldProf.bucketSize : 0;
      let prefillPadCount = 0;
      const promptPrefixId = (this.#supportsPrefixCache && !bucketSize && promptIds.length >= PREFIX_CACHE_MIN_TOKENS)
        ? `pf-${randomUUID().slice(0, 12)}`
        : null;
      let lastReply = null;
      const runPrefill = async (fromOffset, restoreSpec) => {
        prefillPadCount = 0;
        const chunks = [];
        for (let offset = fromOffset; offset < promptIds.length; offset += chunkTokens) {
          chunks.push({
            offset,
            tokens: promptIds.slice(offset, offset + chunkTokens),
            samplePos: null,
            isFirst: offset === fromOffset,
            isFinal: offset + chunkTokens >= promptIds.length,
          });
        }
        // Causal prompt-length bucketing: pad the final prefill chunk to a 32-token boundary with
        // random trailing decoys, sample strictly at the real final token (`samplePos`), and
        // truncate decoy KV entries before decode step 1 — 100% bit-exact output!
        if (bucketSize > 1 && chunks.length > 0) {
          const lastChunk = chunks[chunks.length - 1];
          const realLen = lastChunk.tokens.length;
          const totalLen = promptIds.length;
          const remPad = (bucketSize - (totalLen % bucketSize)) % bucketSize;
          if (remPad > 0) {
            const bucketed = bucketPromptWithDecoys(
              lastChunk.tokens,
              realLen + remPad,
              { eosIds: this.#eosIds, vocabSize: Number(this.#modelInfo?.config?.vocab_size || 0) },
            );
            lastChunk.tokens = bucketed.tokens;
            lastChunk.samplePos = realLen - 1;
            prefillPadCount = bucketed.padCount;
          }
        }
        const buildOpts = c => {
          const useEaglePrefill = this.#hasEagle3 && c.isFinal && c.samplePos === null && c.tokens.length >= 2 && this.#decodeInFlight === 0 && maxTokens >= 2;
          const prefillLookaheadK = (useEaglePrefill && this.#directTransport && this.#stages.length >= 2 && this.#tuner.shouldAsyncLookahead({ topProb: 0.5, chainLen: 4, hasDraftLookahead: true })) ? 3 : 0;
          const prefillTree = useEaglePrefill && !this.#isMoe && this.#speculativeMode !== 'off' && prefillLookaheadK === 0
            ? this.#tuner.chooseSpeculativeTree(Math.min(20, maxTokens))
            : null;
          return {
            tokenIds: c.tokens,
            ...(c.samplePos !== null ? { samplePos: c.samplePos } : {}),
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
            const noiseStd = this.#stage0NoiseStd();
            const samplingFields = opts.prefillOnly
              ? { prefill_only: true }
              : {
                  ...(opts.samplePos !== undefined && opts.samplePos !== null ? { sample_pos: opts.samplePos } : {}),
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
                      ...(noiseStd > 0 ? { privacy_noise_std: noiseStd } : {}),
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
                      ...(isLast ? { ...samplingFields, ...(this.#ringChained ? { out_wire_dtype: wire } : {}) } : { out_wire_dtype: wire, ...(opts.prefillOnly ? { prefill_only: true } : {}) }),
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
      const thinkParser = new ThinkingStreamParser(Boolean(tokRes.meta.starts_in_thinking) && thinking !== false);
      let emittedText = '';
      if (replayPrefixIds?.length) {
        const preDec = await this.#headClient.request(OP_FORWARD, { helper: 'decode', token_ids: replayPrefixIds });
        emittedText = preDec.meta.text ?? '';
        thinkParser.push(emittedText);
      }
      let pendingDecodeIds = [];
      let finishReason = 'length';
      let pendingTruncate = prefillPadCount > 0 ? promptIds.length : null;
      let pendingCompactTree = null;
      let kvLen = promptIds.length;

      const emitDelta = delta => {
        if (!delta) return;
        emittedText += delta;
        const parsed = thinkParser.push(delta);
        if (parsed.reasoning) onReasoning?.(parsed.reasoning);
        if (parsed.content) onToken?.(parsed.content);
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
      const tFirstToken = performance.now();
      firstTokenMs = Math.round(tFirstToken - tStart);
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
          const nextTreeCfg = !this.#isMoe && remainingBudget >= 2 ? this.#tuner.chooseSpeculativeTree(Math.min(20, remainingBudget + 1)) : null;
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
          const nextTreeCfg = !this.#isMoe && remainingAfterA >= 2 ? this.#tuner.chooseSpeculativeTree(Math.min(20, remainingAfterA + 1)) : null;
          const acceptSnap = this.#tuner.snapshot().accept_rate ?? 0.5;
          const moeK = acceptSnap < 0.45 ? 2 : (acceptSnap < 0.70 ? 3 : 4);
          const nextEagleK = Math.min(this.#isMoe ? moeK : (this.#tuner.chooseSpeculativeK(6) || 4), Math.max(1, maxTokens - generatedIds.length - 1));
          const tE0 = performance.now();

          // Always-On Async Double-Buffered WAN Lookahead: prefer MTP/EAGLE-3 draft continuation
          // (fires on every WAN step!), falling back to n-gram match when no draft lookahead is queued.
          let lookaheadPromise = null;
          let lookaheadToks = null;
          const draftLook = pendingEagleLookahead.slice(0, Math.min(3, remainingAfterA));
          const hasDraftLook = draftLook.length >= 1;
          const canLookahead = this.#directTransport
            && this.#stages.length >= 2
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
          const wantLookaheadK = (this.#directTransport && this.#stages.length >= 2 && this.#tuner.shouldAsyncLookahead({ topProb: 0.5, chainLen: nextEagleK, hasDraftLookahead: true })) ? 3 : 0;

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
          const noiseStd = this.#stage0NoiseStd();
          const fused = await this.#headClient.request(OP_FORWARD, {
            helper: 'draft_and_forward',
            session_id: sessionId,
            next_token: nextInputTok,
            draft_seed_tokens: draftSeedTokens,
            k,
            out_wire_dtype: this.#wireForSeqLen(1 + k),
            ...(noiseStd > 0 ? { privacy_noise_std: noiseStd } : {}),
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

        // 2. Zero-VRAM Prompt-Lookup (N-gram) / Multi-Branch Tree Speculation (only when model has
        //    no dedicated draft model and no Native MTP / EAGLE-3 head).
        const useNgram = !this.#hasDraft && !this.#hasEagle3 && !(this.#allCloud && this.#ringChained && !this.#directTransport) && this.#decodeInFlight === 1 && (
          this.#speculativeMode === 'ngram'
          || this.#speculativeMode === 'tree'
          || (this.#speculativeMode === 'auto' && this.#tuner.snapshot().ring_rtt_ms >= 6)
        );
        if (useNgram && maxTokens - generatedIds.length >= 2) {
          const useTree = this.#speculativeMode === 'tree'
            || (this.#speculativeMode === 'auto' && this.#tuner.snapshot().ring_rtt_ms >= 20);
          const k = Math.min(5, maxTokens - generatedIds.length);
          const history = [...promptIds, ...generatedIds];
          const noiseStd = this.#stage0NoiseStd();
          const fused = await this.#headClient.request(OP_FORWARD, {
            helper: 'ngram_and_forward',
            session_id: sessionId,
            next_token: nextInputTok,
            history,
            k,
            use_tree: useTree,
            out_wire_dtype: this.#wireForSeqLen(1 + k),
            ...(noiseStd > 0 ? { privacy_noise_std: noiseStd } : {}),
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
          const rearmEagle = this.#hasEagle3 && this.#decodeInFlight === 1 && this.#speculativeMode !== 'off' && maxTokens - generatedIds.length >= 2;
          const rearmK = rearmEagle ? Math.min(this.#tuner.chooseSpeculativeK(6) || 4, maxTokens - generatedIds.length - 1) : 0;
          const stepReply = await this.#forwardAllStages(sessionId, {
            tokenIds: [nextInputTok],
            truncateTo: pendingTruncate,
            compactTree: pendingCompactTree,
            decodePrevIds: toDecode,
            temperature,
            topP,
            seed: useSeed,
            ...(rearmK > 0 ? { eagle3K: rearmK } : {}),
            onDecodedDelta: emitDelta,
          });
          nextTok = stepReply.tokens?.[0];
          if (rearmK > 0) {
            if (Array.isArray(stepReply.next_draft_ids)) pendingEagleDrafts = stepReply.next_draft_ids;
            if (Array.isArray(stepReply.next_lookahead_ids)) pendingEagleLookahead = stepReply.next_lookahead_ids;
            if (Array.isArray(stepReply.next_tree_tokens) && Array.isArray(stepReply.next_tree_parents) && stepReply.next_tree_tokens.length >= 2) {
              pendingEagleTree = { tokens: stepReply.next_tree_tokens, parents: stepReply.next_tree_parents, prob: Number(stepReply.next_tree_prob ?? 0.5) };
            }
          }
        }
        kvLen += 1;
        pendingTruncate = null;
        pendingCompactTree = null;
        if (nextTok === undefined) break;
        done = recordNewTokens([nextTok]);
        nextInputTok = nextTok;
      }

      const finalDec = await this.#headClient.request(OP_FORWARD, {
        helper: 'decode',
        token_ids: generatedIds,
      });
      const fullText = finalDec.meta.text ?? '';
      if (fullText.length > emittedText.length) {
        const parsed = thinkParser.push(fullText.slice(emittedText.length));
        if (parsed.reasoning) onReasoning?.(parsed.reasoning);
        if (parsed.content) onToken?.(parsed.content);
      }
      const flushed = thinkParser.flush();
      if (flushed.reasoning) onReasoning?.(flushed.reasoning);
      if (flushed.content) onToken?.(flushed.content);

      let tokPerSec = null;
      if (generatedIds.length >= 2) {
        const decodeSec = Math.max(0.05, (performance.now() - tFirstToken) / 1000);
        tokPerSec = Number(((generatedIds.length - 1) / decodeSec).toFixed(1));
      }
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
        text: thinkParser.content,
        reasoning: thinkParser.reasoning,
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
    clearInterval(this.#keepaliveTimer);
    this.#keepaliveTimer = null;
    for (const s of this.#stages) {
      if ((s.role === 'remote' || s.role === 'remote-head') && s.client) s.client.close();
    }
    if (this.#headWorker) await this.#headWorker.stop();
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
        const thinking = body.chat_template_kwargs?.enable_thinking === false || body.reasoning_effort === 'none' || body.thinking === false ? false : null;
        const stream = Boolean(body.stream);

        const controller = new AbortController();
        res.on('close', () => {
          if (!res.writableEnded) controller.abort();
        });

        const completionId = `chatcmpl-${randomUUID().slice(0, 12)}`;
        const created = Math.floor(Date.now() / 1000);

        if (stream) {
          const ensureSseHeaders = () => {
            if (res.headersSent) return;
            res.writeHead(200, {
              'content-type': 'text/event-stream',
              'cache-control': 'no-cache',
              connection: 'keep-alive',
            });
          };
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
              ensureSseHeaders();
              res.write(`data: ${JSON.stringify({
                id: completionId,
                object: 'chat.completion.chunk',
                created,
                model: modelInfo.modelName,
                choices: [{ index: 0, delta: { role: 'assistant', content: delta }, finish_reason: null }],
              })}\n\n`);
            },
            onReasoning: delta => {
              if (res.writableEnded || controller.signal.aborted) return;
              ensureSseHeaders();
              res.write(`data: ${JSON.stringify({
                id: completionId,
                object: 'chat.completion.chunk',
                created,
                model: modelInfo.modelName,
                choices: [{ index: 0, delta: { role: 'assistant', reasoning_content: delta }, finish_reason: null }],
              })}\n\n`);
            },
          });
          if (!res.writableEnded) {
            ensureSseHeaders();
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
          choices: [{ index: 0, message: { role: 'assistant', content: result.text, ...(result.reasoning ? { reasoning_content: result.reasoning } : {}) }, finish_reason: result.finishReason }],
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
        close: () => new Promise(/** @param {(value?: void) => void} r */ r => {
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
            if (frame.op === OP_FORWARD && (frame.meta.delta || frame.meta.reasoning_delta) && streamMode && !res.writableEnded) {
              const deltaObj = { role: 'assistant' };
              if (frame.meta.reasoning_delta) deltaObj.reasoning_content = frame.meta.reasoning_delta;
              if (frame.meta.delta) deltaObj.content = frame.meta.delta;
              res.write(`data: ${JSON.stringify({
                id: completionId,
                object: 'chat.completion.chunk',
                created,
                model: modelName,
                choices: [{ index: 0, delta: deltaObj, finish_reason: null }],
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
                  choices: [{ index: 0, message: { role: 'assistant', content: frame.meta.text || '', ...(frame.meta.reasoning ? { reasoning_content: frame.meta.reasoning } : {}) }, finish_reason: frame.meta.finish_reason || 'stop' }],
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
        close: () => new Promise(/** @param {(value?: void) => void} r */ r => {
          server.closeAllConnections?.();
          server.close(() => r());
        }),
      });
    });
  });
}

// Coordinates both the Helper side (answering "SP01" iroh QUIC streams from paired peers) and the
// Head side (orchestrating 2..N stages + exposing a local OpenAI engine URL to Sidecar).
// Combines per-node shard download progress (local Head + remote Helpers) into a single
// pool-wide progress object with accurate parallel-bottleneck ETA (`eta_s`).
export function aggregateStartProgress(byNode) {
  const entries = Object.values(byNode || {}).filter(Boolean);
  if (!entries.length) return { phase: null, progress: null, headProgress: null };
  const activeDownloads = entries.filter(e => e.phase === 'downloading' && (e.total_files > 0 || e.bytes_total > 0));
  const headEntry = byNode?.local ?? null;
  const headProgress = headEntry && headEntry.phase === 'downloading' && (headEntry.total_files > 0 || headEntry.bytes_total > 0)
    ? {
        done_files: Number(headEntry.done_files) || 0,
        total_files: Number(headEntry.total_files) || 0,
        bytes_done: Number(headEntry.bytes_done) || 0,
        bytes_total: Number(headEntry.bytes_total) || 0,
        bps: Number(headEntry.bps) || 0,
        label: headEntry.label || 'Head shards',
      }
    : null;
  if (!activeDownloads.length) {
    return { phase: 'loading', progress: null, headProgress: null };
  }
  const tracked = entries.filter(e => (e.total_files > 0 || e.bytes_total > 0));
  let done_files = 0;
  let total_files = 0;
  let bytes_done = 0;
  let bytes_total = 0;
  let bps = 0;
  let maxEtaSec = 0;
  for (const e of tracked) {
    done_files += Number(e.done_files) || 0;
    total_files += Number(e.total_files) || 0;
    bytes_done += Number(e.bytes_done) || 0;
    bytes_total += Number(e.bytes_total) || 0;
    if (e.phase === 'downloading') {
      const eb = Number(e.bps) || 0;
      bps += eb;
      const rem = Math.max(0, (Number(e.bytes_total) || 0) - (Number(e.bytes_done) || 0));
      if (eb > 0 && rem > 0) {
        maxEtaSec = Math.max(maxEtaSec, Math.ceil(rem / eb));
      }
    }
  }
  const eta_s = maxEtaSec > 0
    ? maxEtaSec
    : (bps > 0 && bytes_total > bytes_done ? Math.ceil((bytes_total - bytes_done) / bps) : 0);
  const label = activeDownloads.length === 1 && activeDownloads[0].label
    ? activeDownloads[0].label
    : headProgress
      ? `Head + ${activeDownloads.length - 1} GPU${activeDownloads.length - 1 === 1 ? '' : 's'}`
      : `${activeDownloads.length} GPU${activeDownloads.length === 1 ? '' : 's'}`;
  return {
    phase: 'downloading',
    progress: {
      done_files,
      total_files,
      bytes_done,
      bytes_total,
      bps,
      eta_s,
      label,
      active_gpus: activeDownloads.length,
    },
    headProgress,
  };
}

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
  #starting = null; // { model, repo, helpers, phase, progress }
  #startAbort = null; // AbortController for canceling in-flight shard downloads on stop()
  #events = []; // [{ ts, text, tone }] — live status timeline for GPU Pool UI
  #promoting = false;
  #promoteTimer = null;
  #promoteBlockedUntil = 0;
  #recentlyReleased = new Map(); // peerId -> ts (wait briefly for busy->false catalog republish on fast model switch)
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
    this.#envManager?.on('changed', () => {
      this.#network.republish?.();
      this.emit('changed');
    });

    network.handleStream(PIPELINE_MAGIC, (peerId, stream) => this.handleStream(peerId, stream));
    network.handleStream(COOP_MAGIC, (peerId, stream) => this.#handleCoopStream(peerId, stream));
    network.handle?.('pipeline_progress', (peerId, msg) => this.#onHelperProgress(peerId, msg));
    network.handle?.('pipeline_cancel', (peerId, msg) => this.#onHelperCancel(peerId, msg));
    network.on('gone', peerId => this.#peerGone(peerId));
    network.on('changed', () => this.#maybePromoteWaiting());
    this.#refreshCachedModels().catch(() => {});
  }

  #onHelperCancel(fromPeerId, msg) {
    const targetAttempt = typeof msg?.attempt_id === 'string' ? msg.attempt_id : '';
    for (const [keyPeer, entry] of this.#helping.entries()) {
      const matchesPeer = keyPeer === fromPeerId || entry.reportPeer === fromPeerId;
      const matchesAttempt = Boolean(targetAttempt && entry.attemptId && entry.attemptId === targetAttempt);
      if (matchesPeer || matchesAttempt) {
        entry.abort?.abort(new Error('Canceled by pool head'));
      }
    }
  }

  #recomputeStartProgress(attemptId) {
    if (!this.#starting || this.#starting.attemptId !== attemptId) return;
    const agg = aggregateStartProgress(this.#starting.progressByNode);
    if (!agg.phase) return;
    this.#starting = {
      ...this.#starting,
      phase: agg.phase,
      progress: agg.progress,
      head_progress: agg.headProgress,
    };
  }

  #onHelperProgress(peerId, msg) {
    if (!this.#starting || this.#starting.attemptId !== msg?.attempt_id) return;
    const byNode = { ...(this.#starting.progressByNode || {}) };
    const prev = byNode[peerId] || {};
    const label = msg.end_layer > msg.start_layer ? `Layers ${msg.start_layer}–${msg.end_layer}` : 'shards';
    byNode[peerId] = {
      phase: msg.phase,
      label,
      done_files: msg.phase === 'downloading' ? msg.done_files : (msg.total_files || prev.total_files || 0),
      total_files: msg.total_files || prev.total_files || 0,
      bytes_done: msg.phase === 'downloading' ? msg.bytes_done : (msg.bytes_total || prev.bytes_total || prev.bytes_done || 0),
      bytes_total: msg.bytes_total || prev.bytes_total || 0,
      bps: msg.phase === 'downloading' ? msg.bps : 0,
    };
    const hs = { ...(this.#starting.helperStates || {}) };
    let planned = this.#starting.planned_stages;
    if (msg.phase === 'downloading') {
      const pct = msg.bytes_total > 0
        ? Math.min(99, Math.max(1, Math.round((msg.bytes_done / msg.bytes_total) * 100)))
        : (msg.total_files > 0 ? Math.min(99, Math.round((msg.done_files / msg.total_files) * 100)) : 0);
      const gbPart = msg.bytes_total >= 1e9
        ? ` · ${(msg.bytes_done / 1e9).toFixed(1)}/${(msg.bytes_total / 1e9).toFixed(1)} GB`
        : '';
      const mbpsPart = msg.bps >= 1e6 ? ` · ${Math.round(msg.bps / 1e6)} MB/s` : '';
      hs[peerId] = `Downloading ${pct}%${gbPart}${mbpsPart}`;
    } else if (msg.phase === 'loading') {
      hs[peerId] = msg.end_layer > msg.start_layer
        ? `Loading layers ${msg.start_layer}–${msg.end_layer}…`
        : 'Loading onto GPU…';
    } else if (msg.phase === 'ready') {
      hs[peerId] = msg.end_layer > msg.start_layer
        ? `Ready · Layers ${msg.start_layer}–${msg.end_layer}`
        : 'Ready';
      if (Array.isArray(planned)) {
        planned = planned.map(s => ((s.role === 'remote' || s.role === 'remote-head') && s.peer_id === peerId) ? { ...s, status: 'ready' } : s);
      }
    }
    this.#starting = {
      ...this.#starting,
      progressByNode: byNode,
      helperStates: hs,
      planned_stages: planned,
    };
    this.#recomputeStartProgress(msg.attempt_id);
    this.emit('changed');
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

  #pushEvent(text, tone = 'info', emit = true) {
    if (!text) return;
    const last = this.#events.at(-1);
    if (last && last.text === text && last.tone === tone && Date.now() - last.ts < 1500) return;
    this.#events.push({ ts: Date.now(), text: String(text), tone });
    if (this.#events.length > 25) this.#events.splice(0, this.#events.length - 25);
    if (emit) this.emit('changed');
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
    const detected = Number(this.#envManager?.state()?.vram_mb || 0);
    if (cap > 0) return detected > 0 ? Math.min(cap, detected) : cap;
    return detected;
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
      starting: this.#starting ? {
        model: this.#starting.model,
        repo: this.#starting.repo,
        helpers: this.#starting.helpers,
        phase: this.#starting.phase,
        attemptId: this.#starting.attemptId,
        num_layers: this.#starting.num_layers,
        helperStates: this.#starting.helperStates ? { ...this.#starting.helperStates } : {},
        planned_stages: Array.isArray(this.#starting.planned_stages) ? this.#starting.planned_stages.map(s => ({ ...s })) : [],
        progress: this.#starting.progress ? { ...this.#starting.progress } : null,
        head_progress: this.#starting.head_progress ? { ...this.#starting.head_progress } : null,
      } : null,
      events: this.#events.slice(-25),
      max_vram_gb: Number(this.#settings.get('pipeline_max_vram_gb') || 0),
      max_shard_cache_gb: Number(this.#settings.get('pipeline_max_shard_cache_gb') ?? 50),
      cached_models: [...this.#cachedModels],
      system_memory_gb: Math.round(totalmem() / (1024 ** 3)),
      unified_memory: process.platform === 'darwin' && process.arch === 'arm64',
      model: firstReplica?.model ?? w?.modelInfo.modelName ?? this.#starting?.model ?? null,
      model_name: firstReplica?.model ?? w?.modelInfo.modelName ?? this.#starting?.model ?? null,
      repo: firstReplica?.repo ?? w?.modelInfo.repo ?? this.#starting?.repo ?? null,
      revision: firstReplica?.revision ?? w?.modelInfo.revision ?? null,
      speculative: Boolean(firstReplica?.speculative),
      speculative_mode: firstReplica?.speculative_mode ?? 'off',
      ring_chained: Boolean(firstReplica?.ring_chained),
      direct_transport: Boolean(firstReplica?.direct_transport),
      shielded: Boolean(firstReplica?.shielded),
      all_cloud: Boolean(firstReplica?.all_cloud),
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
        onReasoning: streamTokens
          ? reasoning_delta => {
              writeIrohFrame(stream.send, OP_FORWARD, { reasoning_delta }).catch(() => {});
            }
          : null,
      });
      await writeIrohFrame(stream.send, OP_OK, {
        text: result.text,
        ...(result.reasoning ? { reasoning: result.reasoning } : {}),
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
    // If this same peer already holds a stale/previous session (e.g. rapid model switch or Stop+Start),
    // abort it and wait briefly for cleanup so the GPU is never stuck "Helping another pool" or double-allocated.
    const existingSamePeer = this.#helping.get(peerId);
    if (existingSamePeer) {
      existingSamePeer.abort?.abort(new Error('Superseded by new stream from same peer'));
      if (existingSamePeer.donePromise) {
        await Promise.race([
          existingSamePeer.donePromise,
          new Promise(r => { const t = setTimeout(r, 2500); t.unref?.(); }),
        ]);
      }
    }
    if (!isOwn && this.#helping.size >= 1) {
      await reject('This swarm GPU is currently busy helping another pool');
      return;
    }

    const streamAbort = new AbortController();
    let resolveDone = () => {};
    const donePromise = new Promise(r => { resolveDone = () => r(undefined); });
    let activeReportPeer = peerId;
    let activeAttemptId = '';
    let worker = null;
    let nextRemote = null;
    let activeRingCandidate = null;
    let activeRingNextPeer = null;
    let ownCoopBridge = null;
    const onStreamAbort = () => {
      if (activeRingNextPeer) {
        this.#network.sendTo?.(activeRingNextPeer, { type: 'pipeline_cancel', attempt_id: activeAttemptId });
        activeRingNextPeer = null;
      }
      if (activeRingCandidate) { try { activeRingCandidate.close('Upstream stream aborted'); } catch {} activeRingCandidate = null; }
      if (nextRemote) { try { nextRemote.close('Upstream stream aborted'); } catch {} }
      if (worker) { worker.stop().catch(() => {}); }
      stream.recv.stop?.(0n)?.catch?.(() => {});
      stream.send.reset?.(0n)?.catch?.(() => {});
    };
    streamAbort.signal.addEventListener('abort', onStreamAbort, { once: true });
    // Watch peer disconnect (`gone`) alongside control-plane `pipeline_cancel` so closing,
    // switching models, or crashing Head aborts in-flight shard downloads or GPU loads immediately
    // without touching iroh's SendStream/RecvStream mutexes.
    const onPeerGone = gonePeer => {
      if ((gonePeer === peerId || gonePeer === activeReportPeer) && !streamAbort.signal.aborted) {
        streamAbort.abort(new Error(`Peer ${gonePeer.slice(0, 8)} disconnected`));
      }
    };
    this.#network.on?.('gone', onPeerGone);

    try {
      const backend = this.#settings.get('pipeline_backend') || 'auto';
      const maxVramMb = this.#maxVramMb();
      let command = null;
      const ensureWorker = async () => {
        if (worker) return worker;
        if (streamAbort.signal.aborted) throw new Error('Stream aborted');
        command ??= await this.#resolveWorkerCommand({ autoInstall: true });
        if (streamAbort.signal.aborted) throw new Error('Stream aborted');
        worker = await spawnStageWorker({ command, backend, maxVramMb });
        if (streamAbort.signal.aborted) {
          await worker.stop().catch(() => {});
          throw new Error('Stream aborted');
        }
        this.#helping.set(peerId, {
          worker,
          abort: streamAbort,
          donePromise,
          reportPeer: activeReportPeer,
          attemptId: activeAttemptId,
          model: null,
          start_layer: null,
          end_layer: null,
          backend: worker.info.backend ?? backend,
          device: worker.info.device ?? 'unknown',
        });
        this.emit('changed');
        return worker;
      };

      for (;;) {
        let frame;
        try {
          frame = await readIrohFrame(stream.recv);
        } catch {
          break;
        }
        try {
          if (frame.op === OP_INFO && frame.meta?.ping) {
            await writeIrohFrame(stream.send, OP_OK, { pong: true });
            continue;
          }
          await ensureWorker();
          if (frame.op === OP_INFO) {
            const reply = await worker.client.request(OP_INFO, {});
            const meta = { ...reply.meta };
            if (maxVramMb > 0 && Number(meta.vram_mb) > 0) meta.vram_mb = Math.min(Number(meta.vram_mb), maxVramMb);
            if (frame.meta?.probe_next_peer_id) {
              const nextPeer = String(frame.meta.probe_next_peer_id);
              const nextConn = this.#network.connectionOf(nextPeer);
              const nextAllowed = this.#settings.get('own_machines').includes(nextPeer)
                || Boolean(this.#network.sharesGroupWith?.(nextPeer))
                || Boolean(this.#network.isPublicGpuPoolPeer?.(nextPeer));
              let nextReachable = false;
              let nextRttMs = null;
              if (nextAllowed && nextConn && nextConn.kind === 'direct') {
                let probeClient = null;
                try {
                  const s = await Promise.race([
                    this.#network.openStreamTo(nextPeer),
                    new Promise((_, rej) => { const t = setTimeout(() => rej(new Error('ring probe open timeout')), 2500); t.unref?.(); }),
                  ]);
                  probeClient = new RemoteStageClient(s);
                  await probeClient.init({ timeoutMs: 2500 });
                  // Warm-up 1-RTT ping (completes QUIC handshake/MTU discovery) followed by a 16 KB burst
                  // (fits inside initial CWND so high-RTT WAN links don't pay 4-RTT slow-start and falsely
                  // fail as NAT blackholes, while still catching broken/blackholed UDP paths in 2s!).
                  await probeClient.request(OP_INFO, { ping: true }, null, { timeoutMs: 2500 });
                  const burst = Buffer.alloc(16 * 1024);
                  const tBurst0 = performance.now();
                  await probeClient.request(OP_INFO, { ping: true }, burst, { timeoutMs: 2500 });
                  nextRttMs = Number((performance.now() - tBurst0).toFixed(1));
                  nextReachable = nextRttMs <= 800;
                  if (!nextReachable) {
                    console.warn(`[pipeline-helper] Ring probe -> ${nextPeer.slice(0, 8)} too slow for 16KB burst (${nextRttMs} ms) — using Star QUIC`);
                  }
                } catch (probeErr) {
                  console.warn(`[pipeline-helper] Ring probe -> ${nextPeer.slice(0, 8)} unreachable: ${probeErr?.message || probeErr}`);
                } finally {
                  probeClient?.close();
                }
              }
              meta.next_reachable = nextReachable;
              meta.next_rtt_ms = nextRttMs;
            }
            await writeIrohFrame(stream.send, OP_OK, meta);
            continue;
          }
          if (frame.op === OP_OPEN) {
            const startLayer = Number(frame.meta.start_layer);
            const endLayer = Number(frame.meta.end_layer);
            const tOpen0 = Date.now();
            console.warn(`[pipeline-helper] OP_OPEN ${frame.meta.repo || 'local'} [${startLayer}..${endLayer}) next=${frame.meta.next_peer_id ? String(frame.meta.next_peer_id).slice(0, 8) : 'none'}`);
            // Optional direct stage-to-stage ring chaining: kick off `next_open` IN PARALLEL with our
            // own shard download & GPU weight load so all N helpers in a ring boot simultaneously (Nx faster)!
            const nextChainPromise = (async () => {
              if (!frame.meta.next_peer_id || !frame.meta.next_open) return null;
              const nextPeer = String(frame.meta.next_peer_id);
              const nextConn = this.#network.connectionOf(nextPeer);
              const nextAllowed = this.#settings.get('own_machines').includes(nextPeer)
                || Boolean(this.#network.sharesGroupWith?.(nextPeer))
                || Boolean(this.#network.isPublicGpuPoolPeer?.(nextPeer));
              if (!nextAllowed || !nextConn || nextConn.kind !== 'direct') {
                console.warn(`[pipeline-helper] Ring skip -> ${nextPeer.slice(0, 8)} allowed=${nextAllowed} conn=${nextConn?.kind || 'none'}`);
                return null;
              }
              let candidate = null;
              try {
                const openWithTimeout = (p, ms, label) => Promise.race([
                  p,
                  new Promise((_, rej) => { const t = setTimeout(() => rej(new Error(label)), ms); t.unref?.(); }),
                ]);
                const nextStream = await openWithTimeout(this.#network.openStreamTo(nextPeer), 2500, 'ring openStreamTo timeout');
                if (streamAbort.signal.aborted) {
                  nextStream.send.reset?.(0n)?.catch?.(() => {});
                  nextStream.recv.stop?.(0n)?.catch?.(() => {});
                  return null;
                }
                candidate = new RemoteStageClient(nextStream);
                activeRingCandidate = candidate;
                activeRingNextPeer = nextPeer;
                await candidate.init({ timeoutMs: 2500 });
                // Zero-spawn fast ping before OP_OPEN so blackholed cloud NAT fails in 2s instead of stalling!
                await candidate.request(OP_INFO, { ping: true }, null, { timeoutMs: 2500 });
                const nextReply = await candidate.request(OP_OPEN, frame.meta.next_open, null, { timeoutMs: 900_000 });
                activeRingCandidate = null;
                activeRingNextPeer = null;
                return { candidate, nextPeer, nextConn, nextReply };
              } catch (ringErr) {
                activeRingCandidate = null;
                activeRingNextPeer = null;
                console.warn(`[pipeline-helper] Ring chain -> ${nextPeer.slice(0, 8)} fallback: ${ringErr?.message || ringErr}`);
                candidate?.close();
                return null;
              }
            })();

            const reportPeer = typeof frame.meta.report_to_peer_id === 'string' && frame.meta.report_to_peer_id
              ? frame.meta.report_to_peer_id
              : peerId;
            const reportAttemptId = typeof frame.meta.attempt_id === 'string' ? frame.meta.attempt_id : '';
            activeReportPeer = reportPeer;
            activeAttemptId = reportAttemptId;
            const curHelp = this.#helping.get(peerId);
            if (curHelp?.abort === streamAbort) {
              this.#helping.set(peerId, { ...curHelp, reportPeer, attemptId: reportAttemptId });
            }
            let lastHelperProg = null;
            const sendHelperProgress = (phase, prog = null) => {
              if (!reportAttemptId || !this.#network.sendTo) return;
              const p = prog || lastHelperProg || {};
              this.#network.sendTo(reportPeer, {
                type: 'pipeline_progress',
                attempt_id: reportAttemptId,
                phase,
                start_layer: startLayer,
                end_layer: endLayer,
                done_files: Number(p.done_files) || 0,
                total_files: Number(p.total_files) || 0,
                bytes_done: Number(p.bytes_done) || 0,
                bytes_total: Number(p.bytes_total) || 0,
                bps: phase === 'downloading' ? (Number(p.bps) || 0) : 0,
              });
            };

            const ownOpenPromise = (async () => {
              let resolvedInfo = null;
              try {
                resolvedInfo = await resolveHelperModelDir({
                  repo: frame.meta.repo ?? null,
                  revision: frame.meta.revision ?? null,
                  configuredDir: this.#settings.get('pipeline_model_dir') || '',
                  modelsDir: this.#modelsDir(),
                  hfCacheDir: this.#hfCacheDir,
                });
              } catch (missingErr) {
                if (!frame.meta.auto_download || !frame.meta.repo || !(Number(frame.meta.num_layers) > 0)) {
                  throw missingErr;
                }
              }
              // Automatic Per-Layer .safetensors Shard Download (also tops up any partial cached
              // snapshot when a helper is later assigned a different layer slice!).
              const needsDownload = !resolvedInfo
                || !(await hasAllStageShards({
                  dir: resolvedInfo.dir,
                  startLayer,
                  endLayer,
                  numLayers: Number(frame.meta.num_layers),
                  tieWordEmbeddings: Boolean(frame.meta.tie_word_embeddings),
                }));
              if (needsDownload && frame.meta.auto_download && frame.meta.repo && Number(frame.meta.num_layers) > 0) {
                const targetBase = this.#modelsDir() || this.#hfCacheDir;
                const { cleanRepo, cleanRev, targetDir } = validateRemoteShardPath(targetBase, frame.meta.repo, frame.meta.revision || 'main');
                const destDir = resolvedInfo?.dir ?? targetDir;
                const safeOrigin = validateRemoteShardOrigin(frame.meta.shard_origin, {
                  allowLocalTestOrigin: Boolean(this.#workerCommand),
                });
                const maxCacheBytes = this.#maxShardCacheBytes();
                if (this.#modelsDir() && maxCacheBytes > 0) {
                  await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: destDir }).catch(() => {});
                }
                let lastProgSentAt = 0;
                await ensureStageShards({
                  repo: cleanRepo,
                  revision: cleanRev,
                  targetDir: destDir,
                  startLayer,
                  endLayer,
                  numLayers: Number(frame.meta.num_layers),
                  tieWordEmbeddings: Boolean(frame.meta.tie_word_embeddings),
                  includeTokenizer: startLayer === 0,
                  origin: safeOrigin,
                  signal: streamAbort.signal,
                  concurrency: 6,
                  onProgress: p => {
                    if (streamAbort.signal.aborted) return;
                    lastHelperProg = p;
                    const now = Date.now();
                    if (p.done_files < p.total_files && now - lastProgSentAt < 750) return;
                    lastProgSentAt = now;
                    sendHelperProgress('downloading', p);
                  },
                });
                if (streamAbort.signal.aborted) throw new Error('Stream aborted');
                if (this.#modelsDir() && maxCacheBytes > 0) {
                  await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: destDir }).catch(() => {});
                }
                this.#refreshCachedModels().catch(() => {});
                resolvedInfo = await describeModelDir(destDir);
              }
              sendHelperProgress('loading', lastHelperProg);
              if (worker.client.closed) {
                console.warn('[pipeline-helper] Stage worker closed before OP_OPEN — respawning cleanly…');
                await worker.stop().catch(() => {});
                worker = await spawnStageWorker({ command, backend, maxVramMb });
                const cur = this.#helping.get(peerId);
                if (cur) this.#helping.set(peerId, { ...cur, worker });
              }
              const relayOnly = Boolean(this.#settings.get('privacy_relay_only'));
              const safeEagleRepo = frame.meta.eagle3_repo && isRepoId(String(frame.meta.eagle3_repo)) ? String(frame.meta.eagle3_repo) : null;
              const openReply = await worker.client.request(OP_OPEN, {
                model_dir: resolvedInfo.dir,
                start_layer: startLayer,
                end_layer: endLayer,
                enable_direct: !relayOnly && frame.meta.enable_direct !== false,
                ...(frame.meta.max_seq_len ? { max_seq_len: Number(frame.meta.max_seq_len) } : {}),
                ...(frame.meta.quantize_bits ? { quantize_bits: Number(frame.meta.quantize_bits) } : {}),
                ...(frame.meta.tp_size ? { tp_size: Number(frame.meta.tp_size) } : {}),
                ...(Array.isArray(frame.meta.eagle3_tap_layers) ? { eagle3_tap_layers: frame.meta.eagle3_tap_layers } : {}),
                ...(safeEagleRepo ? { eagle3_repo: safeEagleRepo } : {}),
              });
              sendHelperProgress('ready', lastHelperProg);
              return { modelInfo: resolvedInfo, reply: openReply };
            })();

            const [{ modelInfo, reply }, nextOutcome] = await Promise.all([ownOpenPromise, nextChainPromise]);
            console.warn(`[pipeline-helper] OP_OPEN ready ${modelInfo.modelName} [${startLayer}..${endLayer}) in ${((Date.now() - tOpen0) / 1000).toFixed(1)}s chained=${Boolean(nextOutcome)}`);
            let chained = false;
            let chainDirect = false;
            let chainInfos = [];
            if (nextOutcome) {
              const { candidate, nextPeer, nextConn, nextReply } = nextOutcome;
              const gotChainInfos = [nextReply.meta, ...(nextReply.meta.chain_infos ?? [])];
              const expectedChainLen = Number(frame.meta.expected_chain_len || 0);
              if (expectedChainLen > 0 && gotChainInfos.length < expectedChainLen) {
                // Partial ring chain (a downstream hop failed): close `candidate` immediately so its GPU
                // frees VRAM before Head falls back to Star QUIC, preventing double-worker OOM on the same GPU.
                console.warn(`[pipeline-helper] Partial ring chain (${gotChainInfos.length}/${expectedChainLen}) -> closing ${nextPeer.slice(0, 8)} before Star fallback`);
                candidate.close();
              } else {
                nextRemote = candidate;
                chained = true;
                chainInfos = gotChainInfos;
                // Attempt zero-copy pinned TLS 1.3 tensor lane from our Python worker -> next peer's Python worker!
                const nextHost = extractHost(nextConn.address);
                const nextHosts = [...new Set([
                  ...(Array.isArray(nextReply.meta.direct_hosts) ? nextReply.meta.direct_hosts : []),
                  nextHost,
                  ...(this.#network.directAddressesOf?.(nextPeer) ?? []).map(extractHost),
                ].filter(Boolean))];
                if (
                  frame.meta.enable_direct !== false
                  && nextHosts.length
                  && nextReply.meta.direct_port
                  && nextReply.meta.direct_cert_sha256
                  && nextReply.meta.direct_auth_token
                  && (nextReply.meta.chain_direct !== false)
                ) {
                  try {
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
                  } catch {}
                }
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
              abort: streamAbort,
              donePromise,
              reportPeer,
              attemptId: reportAttemptId,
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
            if (!this.#settings.get('privacy_relay_only') && openMeta.direct_port) {
              openMeta.direct_hosts = localDirectHosts();
            }
            await writeIrohFrame(stream.send, OP_OK, {
              ...openMeta,
              chained,
              ...(chained ? { chain_direct: chainDirect, chain_infos: chainInfos } : {}),
            });
            continue;
          }
          if (frame.op === OP_FORWARD || frame.op === OP_FORWARD_BATCH) {
            const tFwd0 = Date.now();
            const fwdTag = frame.meta?.helper || (frame.meta?.token_ids ? `tok=${frame.meta.token_ids.length}` : `seq=${frame.meta?.seq_len}`);
            const slowLocal = setTimeout(() => console.warn(`[pipeline-helper] STUCK >15s in local worker: ${fwdTag} meta=${JSON.stringify(frame.meta).slice(0, 240)}`), 15_000);
            slowLocal.unref?.();
            let localReply;
            try {
              localReply = await worker.client.request(frame.op, frame.meta, frame.payload);
            } finally {
              clearTimeout(slowLocal);
            }
            const tLocal = Date.now() - tFwd0;
            if (nextRemote && !frame.meta?.helper && !localReply.meta?.direct_chained && !localReply.meta?.skipped_lookahead && !localReply.meta?.prefix_miss) {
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
                : (() => {
                    const m = {
                      session_id: frame.meta.session_id,
                      seq_len: localReply.meta.seq_len,
                      wire_dtype: localReply.meta.wire_dtype,
                    };
                    if (localReply.meta.main_bytes !== undefined) {
                      m.main_bytes = localReply.meta.main_bytes;
                      m.aux_taps = localReply.meta.aux_taps;
                    }
                    for (const k of [
                      'token_ids', 'truncate_to', 'compact_tree', 'tree_parents', 'tree_tokens',
                      'draft_ids', 'spec_verify', 'temperature', 'top_p', 'seed', 'sample_pos', 'prefill_only',
                      'eagle3_k', 'eagle3_lookahead_k', 'eagle3_tree', 'eagle3_prompt_tail',
                      'eagle3_adaptive', 'eagle3_min_prob', 'eagle3_max_k', 'eos_token_ids',
                      'lookahead', 'expect_kv_len', 'prefix_restore', 'save_prefix_id',
                      'out_wire_dtype',
                    ]) {
                      if (frame.meta[k] !== undefined && frame.meta[k] !== null) m[k] = frame.meta[k];
                    }
                    return m;
                  })();
              const tNext0 = Date.now();
              let downstream;
              try {
                downstream = await nextRemote.request(frame.op, nextMeta, localReply.payload, { timeoutMs: 45_000 });
              } catch (ringFwdErr) {
                console.warn(`[pipeline-helper] downstream ring hop failed: ${ringFwdErr?.message || ringFwdErr}`);
                await writeIrohFrame(stream.send, OP_ERROR, { error: ringFwdErr?.message || 'Downstream ring stage failed' }).catch(() => {});
                break;
              }
              const tNext = Date.now() - tNext0;
              if (tLocal + tNext > 2000) console.warn(`[pipeline-helper] slow fwd ${fwdTag} local=${tLocal}ms next=${tNext}ms`);
              const mergedMeta = {
                ...downstream.meta,
                ...(localReply.meta?.decoded_delta ? { decoded_delta: localReply.meta.decoded_delta } : {}),
                ...(localReply.meta?.decoded_deltas ? { decoded_deltas: localReply.meta.decoded_deltas } : {}),
              };
              await writeIrohFrame(stream.send, OP_OK, mergedMeta, downstream.payload);
            } else {
              if (tLocal > 2000) console.warn(`[pipeline-helper] slow local ${fwdTag} local=${tLocal}ms`);
              await writeIrohFrame(stream.send, OP_OK, localReply.meta, localReply.payload);
            }
            continue;
          }
          if (frame.op === OP_TRUNCATE || frame.op === OP_CLOSE) {
            const [localReply] = await Promise.all([
              worker.client.request(frame.op, frame.meta, frame.payload),
              nextRemote ? nextRemote.request(frame.op, frame.meta, null, { timeoutMs: 15_000 }).catch(() => {}) : Promise.resolve(),
            ]);
            await writeIrohFrame(stream.send, OP_OK, localReply.meta, localReply.payload);
            continue;
          }
          await writeIrohFrame(stream.send, OP_ERROR, { error: `Unknown pipeline op ${frame.op}` });
        } catch (err) {
          if (streamAbort.signal.aborted) break;
          console.warn(`[pipeline-helper] op=${frame.op} error: ${err?.message || err}`);
          await writeIrohFrame(stream.send, OP_ERROR, { error: err.message }).catch(() => {});
        }
      }
    } catch (err) {
      if (!streamAbort.signal.aborted) await reject(err.message);
    } finally {
      this.#network.off?.('gone', onPeerGone);
      streamAbort.signal.removeEventListener('abort', onStreamAbort);
      console.warn(`[pipeline-helper] stream closed for ${peerId.slice(0, 8)}`);
      if (activeRingCandidate) { try { activeRingCandidate.close(); } catch {} activeRingCandidate = null; }
      if (nextRemote) nextRemote.close();
      const entry = this.#helping.get(peerId);
      if (entry?.abort === streamAbort || entry?.worker === worker) {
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
      resolveDone();
    }
  }

  start(opts = {}) {
    return this.#serially(() => this.#start(opts));
  }

  stop() {
    const cancelTargets = new Set([
      ...(this.#starting?.helpers ?? []),
      ...(this.#run?.helpers ?? []),
    ]);
    const cancelAttempt = this.#starting?.attemptId || '';
    const now = Date.now();
    for (const peerId of cancelTargets) {
      this.#recentlyReleased.set(peerId, now);
      this.#network.sendTo?.(peerId, { type: 'pipeline_cancel', attempt_id: cancelAttempt });
    }
    this.#startAbort?.abort(new Error('Stopped by user'));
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
        if (own.includes(peerId)) return helpers.length > 0 && !helpers.includes(peerId);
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
    allCloud = false,
    privacyShield = 'standard',
    symmetricAccess,
    allowRelayed,
    autoDownload,
    shardOrigin,
    autoEagle3 = true,
    autoSelect = false,
  }) {
    const attemptId = randomUUID();
    const attemptAbort = new AbortController();
    const onParentAbort = () => attemptAbort.abort(this.#startAbort?.signal?.reason ?? new Error('Aborted'));
    this.#startAbort?.signal?.addEventListener('abort', onParentAbort, { once: true });
    if (this.#startAbort?.signal?.aborted) attemptAbort.abort(this.#startAbort.signal.reason);
    if (this.#starting) {
      this.#starting = { ...this.#starting, attemptId, helperStates: {}, progressByNode: {}, head_progress: null };
    }
    const setHelperPhase = (peerId, phaseText) => {
      if (!this.#starting || this.#starting.attemptId !== attemptId) return;
      this.#starting = {
        ...this.#starting,
        helperStates: { ...(this.#starting.helperStates || {}), [peerId]: phaseText },
      };
      this.emit('changed');
    };
    const replicaGroups = helpers.length ? planReplicas(helpers, stagesPerReplica) : [[]];
    const replicas = [];
    const openedWorkers = [];
    const openedRemotes = [];
    attemptAbort.signal.addEventListener('abort', () => {
      for (const r of openedRemotes) { try { r.close('Start aborted'); } catch {} }
      for (const w of openedWorkers) { w.stop().catch(() => {}); }
    }, { once: true });
    try {
      const workerCmd = (allCloud && !shielded && helpers.length > 0) ? null : await this.#resolveWorkerCommand({ autoInstall: true });
      const headMaxVramMb = this.#maxVramMb();
      for (const groupHelpers of replicaGroups) {
        const useAllCloud = Boolean(allCloud) && !shielded && groupHelpers.length > 0;
        let headWorker = null;
        let headInfo = null;
        if (!useAllCloud) {
          headWorker = await spawnStageWorker({ command: workerCmd, backend, maxVramMb: headMaxVramMb });
          openedWorkers.push(headWorker);
          headInfo = { ...(await headWorker.client.request(OP_INFO, {})).meta };
          if (headMaxVramMb > 0 && Number(headInfo.vram_mb) > 0) headInfo.vram_mb = Math.min(Number(headInfo.vram_mb), headMaxVramMb);
        }
        const probed = [];

        for (const peerId of groupHelpers) {
          setHelperPhase(peerId, 'Probing GPU…');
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
          const devName = remoteInfo.device_name || remoteInfo.device || remoteInfo.backend || 'GPU';
          const vramGb = remoteInfo.vram_mb ? `${Math.round(Number(remoteInfo.vram_mb) / 1024)} GB` : '';
          setHelperPhase(peerId, `Connected (${rttMs} ms RTT)`);
          this.#pushEvent(`Probed ${peerId.slice(0, 8)} · ${devName}${vramGb ? ` (${vramGb})` : ''} · ${rttMs} ms RTT`);
        }

        // Minimum-hop greedy packer + Pairwise-RTT Ring TSP:
        // 1. When auto-selecting, pack the FEWEST high-VRAM/low-RTT peers that fit the model (even 0 remote
        //    hops if Head fits alone!), closing extra streams so we never pay unnecessary WAN hops.
        // 2. Order multi-helper rings via exact shortest Hamiltonian cycle (TSP) to eliminate cross-region zig-zags.
        let effectiveQuantizeBits = quantizeBits;
        let modelBytes = effectiveModelBytes(modelInfo, effectiveQuantizeBits);
        // Auto-INT4 when FP8/BF16 weights are tight for remote helper VRAM (cuts VRAM, download size, & bandwidth 2x!).
        if (!effectiveQuantizeBits && modelInfo.totalBytes > 0 && probed.length > 0) {
          const int4Bytes = effectiveModelBytes(modelInfo, 4);
          const remoteVramBytes = probed.reduce((s, r) => s + Math.max(0, Number(r.info?.vram_mb) || 0) * 1024 * 1024, 0);
          const allQuantCapable = [...(headInfo ? [headInfo] : []), ...probed.map(r => r.info)].every(p => p?.backend === 'torch' || p?.backend === 'mlx');
          if (allQuantCapable && int4Bytes > 0 && int4Bytes < modelBytes * 0.75 && remoteVramBytes > 0 && remoteVramBytes * 0.82 < modelBytes) {
            effectiveQuantizeBits = 4;
            modelBytes = int4Bytes;
          }
        }
        let orderedRemotes;
        if (autoSelect && !explicitSplit && !stagesPerReplica && probed.length > 0 && modelBytes >= 64 * 1024 * 1024) {
          const packHeadInfo = headInfo || { vram_mb: 0, bandwidth_gbps: 0 };
          let hopPlan = selectMinHopHelpers({ headInfo: packHeadInfo, helperProfiles: probed, modelBytes, maxHelpers: 4 });
          // Auto-INT4 hop reduction: if quantizeBits is auto (0) and INT4 drops the hop count (e.g. 4 stages -> 1-2 stages!),
          // prefer INT4 so we cut both WAN hops AND memory bandwidth in half.
          if (!effectiveQuantizeBits && hopPlan.selected.length >= 2 && modelInfo.totalBytes > 0) {
            const int4Bytes = effectiveModelBytes(modelInfo, 4);
            if (int4Bytes > 0 && int4Bytes < modelBytes * 0.75) {
              const int4Plan = selectMinHopHelpers({ headInfo: packHeadInfo, helperProfiles: probed, modelBytes: int4Bytes, maxHelpers: 4 });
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
        const profiles = useAllCloud ? orderedRemotes.map(r => r.info) : [headInfo, ...orderedRemotes.map(r => r.info)];
        const shieldProf = privacyShieldProfile(privacyShield);
        // Head-and-Tail Shielded Privacy Mode keeps BOTH opening layers + embed_tokens AND closing
        // layers + lm_head + sampling locally on Head (when enough layers exist & no manual split).
        // If the model has early Per-Layer Embedding (PLE) layers (e.g. Qwen4 `ple_layer_ids: [2]`),
        // keep those layers on Head too so raw `token_ids` NEVER leave this device!
        const useShielded = !useAllCloud && Boolean(shielded) && orderedRemotes.length > 0 && !explicitSplit && modelInfo.numLayers >= orderedRemotes.length + 2;
        const rawPleIds = Array.isArray(modelInfo.config?.ple_layer_ids) ? modelInfo.config.ple_layer_ids.map(Number).filter(Number.isInteger) : [];
        const earlyPleMax = rawPleIds.filter(pid => pid > 0 && pid <= Math.floor(modelInfo.numLayers / 2)).reduce((m, pid) => Math.max(m, pid), 0);
        const effMinHeadLayers = Math.max(shieldProf.minHeadLayers, earlyPleMax);
        const splitOpts = {
          modelBytes,
          ...(useShielded ? {
            minHeadLayers: effMinHeadLayers,
            minTailLayers: shieldProf.minTailLayers,
            ...(modelInfo.shardOnly ? { maxLocalLayers: effMinHeadLayers + shieldProf.minTailLayers } : {}),
          } : {}),
        };
        const shieldedPlan = useShielded ? computeShieldedLayerSplits(modelInfo.numLayers, profiles, splitOpts) : null;
        let effectiveExplicitSplit = explicitSplit;
        if (!useAllCloud && !useShielded && !effectiveExplicitSplit && modelInfo.shardOnly && orderedRemotes.length > 0 && modelInfo.numLayers > orderedRemotes.length + 1) {
          const remoteVramBytes = orderedRemotes.reduce((s, r) => s + Math.max(0, Number(r.info?.vram_mb) || 0) * 1024 * 1024, 0);
          const remoteShareBytes = modelBytes > 0 ? modelBytes * ((modelInfo.numLayers - 1) / modelInfo.numLayers) : 0;
          if (remoteVramBytes === 0 || remoteVramBytes * 0.85 >= remoteShareBytes) {
            effectiveExplicitSplit = 1;
          }
        }
        const unshieldedSplits = (!shieldedPlan && orderedRemotes.length > 0)
          ? computeLayerSplits(modelInfo.numLayers, profiles, effectiveExplicitSplit, splitOpts)
          : null;
        const headSplit = useAllCloud
          ? null
          : orderedRemotes.length === 0
            ? { start_layer: 0, end_layer: modelInfo.numLayers }
            : shieldedPlan ? shieldedPlan.head : unshieldedSplits[0];
        const remoteSplits = orderedRemotes.length === 0
          ? []
          : useAllCloud
            ? unshieldedSplits
            : shieldedPlan ? shieldedPlan.middles : unshieldedSplits.slice(1);
        const tailSplit = shieldedPlan ? shieldedPlan.tail : null;
        let estimatedRingRttMs = directRing !== false
          ? ringCycleRttMs(orderedRemotes)
          : orderedRemotes.reduce((sum, r) => sum + r.rttMs, 0);

        const setPlannedStageStatus = (predicate, nextStatus) => {
          if (!this.#starting || this.#starting.attemptId !== attemptId || !Array.isArray(this.#starting.planned_stages)) return;
          let changed = false;
          const updated = this.#starting.planned_stages.map(s => {
            if (predicate(s) && s.status !== nextStatus) {
              changed = true;
              return { ...s, status: nextStatus };
            }
            return s;
          });
          if (changed) {
            this.#starting = { ...this.#starting, planned_stages: updated };
            this.emit('changed');
          }
        };
        if (this.#starting && this.#starting.attemptId === attemptId) {
          const hs = { ...(this.#starting.helperStates || {}) };
          for (let idx = 0; idx < orderedRemotes.length; idx++) {
            hs[orderedRemotes[idx].peerId] = `Loading layers ${remoteSplits[idx].start_layer}–${remoteSplits[idx].end_layer}…`;
          }
          const headInitialStatus = useAllCloud ? 'loading' : (modelInfo.shardOnly && modelInfo.repo ? 'downloading' : 'loading');
          const plannedStages = [
            ...(!useAllCloud && headSplit ? [{ role: 'local', peer_id: this.#network.peerId, start_layer: headSplit.start_layer, end_layer: headSplit.end_layer, status: headInitialStatus }] : []),
            ...orderedRemotes.map((r, idx) => ({
              role: useAllCloud && idx === 0 ? 'remote-head' : 'remote',
              peer_id: r.peerId,
              start_layer: remoteSplits[idx].start_layer,
              end_layer: remoteSplits[idx].end_layer,
              status: 'loading',
            })),
            ...(tailSplit ? [{ role: 'local-tail', peer_id: this.#network.peerId, start_layer: tailSplit.start_layer, end_layer: tailSplit.end_layer, status: headInitialStatus }] : []),
          ];
          this.#starting = {
            ...this.#starting,
            num_layers: modelInfo.numLayers,
            helpers: orderedRemotes.map(r => r.peerId),
            helperStates: hs,
            planned_stages: plannedStages,
            phase: headInitialStatus,
          };
          this.emit('changed');
        }
        const splitDesc = [
          ...(!useAllCloud && headSplit ? [`Head [${headSplit.start_layer}..${headSplit.end_layer})`] : []),
          ...remoteSplits.map((s, idx) => `${useAllCloud && idx === 0 ? 'Cloud Head ' : ''}${orderedRemotes[idx].peerId.slice(0, 8)} [${s.start_layer}..${s.end_layer})`),
          ...(tailSplit ? [`Tail [${tailSplit.start_layer}..${tailSplit.end_layer})`] : []),
        ].join(' → ');
        this.#pushEvent(`Layer split (${modelInfo.numLayers}L${useAllCloud ? ', all-cloud' : useShielded ? ', shielded' : ''}${effectiveQuantizeBits ? `, INT${effectiveQuantizeBits}` : ''}): ${splitDesc}`);

        // Auto-discover a verified EAGLE-3 draft head or tiny matching MLX draft model from config.json
        // BEFORE launching shard downloads so Head and all Remote Helpers download & open IN PARALLEL!
        let eagle3Repo = null;
        let eagle3TapLayers = null;
        let autoDraftRepo = null;
        const explicitDraftIsRepo = Boolean(draftDir && !isAbsolute(draftDir) && /^[\w.-]+\/[\w.-]+$/.test(draftDir));
        const lastStageBackend = tailSplit ? headInfo?.backend : orderedRemotes.at(-1)?.info?.backend;
        if (headWorker && !draftDir && speculativeMode !== 'off' && autoEagle3 !== false && lastStageBackend === 'torch') {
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
        if (headWorker && !draftDir && !eagle3Repo && speculativeMode !== 'off' && autoEagle3 !== false && orderedRemotes.length > 0 && headInfo?.backend === 'mlx') {
          try {
            const disc = (await headWorker.client.request(OP_FORWARD, {
              helper: 'discover_auto_draft',
              model_dir: modelInfo.dir,
              repo_id: modelInfo.repo,
            })).meta;
            if (disc?.found && disc.repo_id) autoDraftRepo = disc.repo_id;
          } catch { /* offline or unsupported model — fall back to Prompt-Lookup Tree Spec */ }
        }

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

        // Run Head's 4x-parallel selective shard download + Stage 0/Tail load IN PARALLEL with
        // Remote Helpers' selective shard download + stage load so neither side waits idle!
        const headPrepPromise = useAllCloud ? Promise.resolve(null) : (async () => {
          if (modelInfo.shardOnly && modelInfo.repo) {
            const tie = Boolean(modelInfo.config?.tie_word_embeddings);
            const maxCacheBytes = this.#maxShardCacheBytes();
            if (this.#modelsDir() && maxCacheBytes > 0) {
              await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: modelInfo.dir }).catch(() => {});
            }
            let lastProgEmit = 0;
            const onHeadProgress = (label, p) => {
              if (!this.#starting || this.#starting.attemptId !== attemptId || attemptAbort.signal.aborted) return;
              const now = Date.now();
              if (p.done_files < p.total_files && now - lastProgEmit < 250) return;
              lastProgEmit = now;
              const byNode = { ...(this.#starting.progressByNode || {}), local: { ...p, phase: 'downloading', label } };
              this.#starting = { ...this.#starting, progressByNode: byNode };
              this.#recomputeStartProgress(attemptId);
              this.emit('changed');
            };
            await ensureStageShards({
              repo: modelInfo.repo,
              revision: modelInfo.revision || 'main',
              targetDir: modelInfo.dir,
              startLayer: headSplit.start_layer,
              endLayer: headSplit.end_layer,
              extraRanges: tailSplit ? [tailSplit] : [],
              numLayers: modelInfo.numLayers,
              tieWordEmbeddings: tie,
              includeTokenizer: true,
              signal: attemptAbort.signal,
              concurrency: 4,
              ...(shardOrigin ? { origin: shardOrigin } : {}),
              onProgress: p => onHeadProgress(tailSplit ? 'Head + Tail shards' : 'Head shards', p),
            });
            if (this.#modelsDir() && maxCacheBytes > 0) {
              await enforceShardDiskCap({ modelsDir: this.#modelsDir(), maxBytes: maxCacheBytes, preserveDir: modelInfo.dir }).catch(() => {});
            }
            this.#refreshCachedModels().catch(() => {});
          }
          if (attemptAbort.signal.aborted) throw new Error('Start aborted');
          if (this.#starting && this.#starting.attemptId === attemptId) {
            const prevLocal = this.#starting.progressByNode?.local;
            const byNode = {
              ...(this.#starting.progressByNode || {}),
              ...(prevLocal ? { local: { ...prevLocal, phase: 'loading', bytes_done: prevLocal.bytes_total || prevLocal.bytes_done, done_files: prevLocal.total_files || prevLocal.done_files, bps: 0 } } : {}),
            };
            this.#starting = { ...this.#starting, progressByNode: byNode };
            this.#recomputeStartProgress(attemptId);
            if (!this.#starting.progress) this.#starting = { ...this.#starting, phase: 'loading' };
            this.emit('changed');
          }
          setPlannedStageStatus(s => s.role === 'local' || s.role === 'local-tail', 'loading');
          if (headWorker.client.closed) {
            this.#pushEvent('Local GPU worker restarted after download — reloading…');
            await headWorker.stop().catch(() => {});
            headWorker = await spawnStageWorker({ command: workerCmd, backend, maxVramMb: headMaxVramMb });
            openedWorkers.push(headWorker);
          }
          this.#pushEvent(`Loading Head layers [${headSplit.start_layer}..${headSplit.end_layer})${tailSplit ? ` + Tail [${tailSplit.start_layer}..${tailSplit.end_layer})` : ''} onto local GPU…`);
          const openMeta = { ...(await headWorker.client.request(OP_OPEN, {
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
          if (headMaxVramMb > 0 && Number(openMeta.vram_mb) > 0) openMeta.vram_mb = Math.min(Number(openMeta.vram_mb), headMaxVramMb);
          if (headMaxVramMb > 0 && openMeta.tail_info && Number(openMeta.tail_info.vram_mb) > 0) {
            openMeta.tail_info = { ...openMeta.tail_info, vram_mb: Math.min(Number(openMeta.tail_info.vram_mb), headMaxVramMb) };
          }
          setPlannedStageStatus(s => s.role === 'local' || s.role === 'local-tail', 'ready');
          this.#pushEvent(`Head layers [${headSplit.start_layer}..${headSplit.end_layer})${tailSplit ? ` + Tail [${tailSplit.start_layer}..${tailSplit.end_layer})` : ''} ready on local GPU`, 'ok');
          return openMeta;
        })();

        // Try direct stage-to-stage ring chaining when >=2 remote helpers are in this replica
        // (Head -> Helper 1 -> Helper 2 -> ...), cutting WAN hops in half! Falls back to star routing seamlessly.
        const progressMeta = {
          attempt_id: attemptId,
          ...(this.#network.peerId ? { report_to_peer_id: this.#network.peerId } : {}),
        };
        const remoteOpenPromise = (async () => {
          if (orderedRemotes.length >= 2 && directRing !== false) {
            // Release Head's probe streams to downstream helpers [1..N-1] BEFORE ring-chaining so
            // public/unpaired helpers drop their busy probe slot and accept Helper i-1's direct stream!
            await Promise.allSettled(orderedRemotes.slice(1).map(r => r.client.close()));
            await new Promise(r => setTimeout(r, 150));
            // Fast 2.5s Ring preflight ping on Helper 0 -> Helper 1 so symmetric cloud NATs skip
            // straight to parallel Star QUIC instead of stalling Helper 1 behind Helper 0's model load.
            let ringPreflightOk = true;
            try {
              const ping = await orderedRemotes[0].client.request(OP_INFO, {
                probe_next_peer_id: orderedRemotes[1].peerId,
              }, null, { timeoutMs: 10_000 });
              if (ping.meta?.next_reachable === false) {
                ringPreflightOk = false;
                this.#pushEvent(`Direct helper-to-helper NAT blocked — using parallel Star QUIC across ${orderedRemotes.length} GPUs`, 'info');
              } else if (typeof ping.meta?.next_rtt_ms === 'number') {
                this.#pushEvent(`Direct GPU-to-GPU ring verified (${ping.meta.next_rtt_ms} ms RTT)`, 'ok');
              }
            } catch {
              ringPreflightOk = false;
            }
            if (!ringPreflightOk) {
              // Re-open parallel direct Star QUIC streams to downstream helpers [1..N-1] immediately!
              const reopened = await Promise.all(orderedRemotes.slice(1).map(async r => {
                const stream = await this.#network.openStreamTo(r.peerId);
                const client = new RemoteStageClient(stream);
                await client.init();
                openedRemotes.push(client);
                return { ...r, client };
              }));
              const allStar = [orderedRemotes[0], ...reopened];
              const remoteOpens = await Promise.all(allStar.map((r, idx) =>
                r.client.request(OP_OPEN, {
                  repo: modelInfo.repo,
                  revision: modelInfo.revision,
                  start_layer: remoteSplits[idx].start_layer,
                  end_layer: remoteSplits[idx].end_layer,
                  ...shardMeta,
                  ...progressMeta,
                  ...(effectiveQuantizeBits ? { quantize_bits: effectiveQuantizeBits } : {}),
                  ...(!tailSplit && idx === allStar.length - 1 && eagle3Repo ? { eagle3_repo: eagle3Repo } : {}),
                }).then(reply => {
                  setPlannedStageStatus(s => (s.role === 'remote' || s.role === 'remote-head') && s.peer_id === r.peerId, 'ready');
                  setHelperPhase(r.peerId, `Ready · Layers ${remoteSplits[idx].start_layer}–${remoteSplits[idx].end_layer}`);
                  return { ...r, ...remoteSplits[idx], info: reply.meta };
                }),
              ));
              return { mode: 'star', remoteOpens };
            }
            let nestedOpen = null;
            for (let idx = orderedRemotes.length - 1; idx >= 0; idx--) {
              const isFinalRemote = !tailSplit && idx === orderedRemotes.length - 1;
              const openPayload = {
                repo: modelInfo.repo,
                revision: modelInfo.revision,
                start_layer: remoteSplits[idx].start_layer,
                end_layer: remoteSplits[idx].end_layer,
                ...shardMeta,
                ...progressMeta,
                ...(effectiveQuantizeBits ? { quantize_bits: effectiveQuantizeBits } : {}),
                ...(isFinalRemote && eagle3Repo ? { eagle3_repo: eagle3Repo } : {}),
                ...(nestedOpen ? { next_peer_id: orderedRemotes[idx + 1].peerId, next_open: nestedOpen, expected_chain_len: orderedRemotes.length - 1 - idx } : {}),
              };
              nestedOpen = openPayload;
            }
            const firstReply = await orderedRemotes[0].client.request(OP_OPEN, nestedOpen);
            if (firstReply.meta.chained && (firstReply.meta.chain_infos?.length ?? 0) === orderedRemotes.length - 1) {
              for (let idx = 0; idx < orderedRemotes.length; idx++) {
                setPlannedStageStatus(s => (s.role === 'remote' || s.role === 'remote-head') && s.peer_id === orderedRemotes[idx].peerId, 'ready');
                setHelperPhase(orderedRemotes[idx].peerId, `Ready · Layers ${remoteSplits[idx].start_layer}–${remoteSplits[idx].end_layer}`);
              }
              return { mode: 'ring', firstReply };
            }
            setPlannedStageStatus(s => (s.role === 'remote' || s.role === 'remote-head') && s.peer_id === orderedRemotes[0].peerId, 'ready');
            setHelperPhase(orderedRemotes[0].peerId, `Ready · Layers ${remoteSplits[0].start_layer}–${remoteSplits[0].end_layer}`);
            // Ring fallback: allow any closed partial ring hop to unload VRAM before re-opening direct Star streams.
            await new Promise(r => setTimeout(r, 300));
            const restOpens = await Promise.all(orderedRemotes.slice(1).map(async (r, i) => {
              const stream = await this.#network.openStreamTo(r.peerId);
              const client = new RemoteStageClient(stream);
              await client.init();
              openedRemotes.push(client);
              const reply = await client.request(OP_OPEN, {
                repo: modelInfo.repo,
                revision: modelInfo.revision,
                start_layer: remoteSplits[i + 1].start_layer,
                end_layer: remoteSplits[i + 1].end_layer,
                ...shardMeta,
                ...progressMeta,
                ...(effectiveQuantizeBits ? { quantize_bits: effectiveQuantizeBits } : {}),
              });
              setPlannedStageStatus(s => s.role === 'remote' && s.peer_id === r.peerId, 'ready');
              setHelperPhase(r.peerId, `Ready · Layers ${remoteSplits[i + 1].start_layer}–${remoteSplits[i + 1].end_layer}`);
              return { ...r, client, ...remoteSplits[i + 1], info: reply.meta };
            }));
            return { mode: 'ring-fallback', firstReply, restOpens };
          }
          const remoteOpens = await Promise.all(orderedRemotes.map((r, idx) =>
            r.client.request(OP_OPEN, {
              repo: modelInfo.repo,
              revision: modelInfo.revision,
              start_layer: remoteSplits[idx].start_layer,
              end_layer: remoteSplits[idx].end_layer,
              ...shardMeta,
              ...progressMeta,
              ...(effectiveQuantizeBits ? { quantize_bits: effectiveQuantizeBits } : {}),
              ...(!tailSplit && idx === orderedRemotes.length - 1 && eagle3Repo ? { eagle3_repo: eagle3Repo } : {}),
            }).then(reply => {
              setPlannedStageStatus(s => (s.role === 'remote' || s.role === 'remote-head') && s.peer_id === r.peerId, 'ready');
              setHelperPhase(r.peerId, `Ready · Layers ${remoteSplits[idx].start_layer}–${remoteSplits[idx].end_layer}`);
              return { ...r, ...remoteSplits[idx], info: reply.meta };
            }),
          ));
          return { mode: 'star', remoteOpens };
        })();

        const [headOpen, remoteOutcome] = await Promise.all([
          headPrepPromise.catch(err => { attemptAbort.abort(err); throw err; }),
          remoteOpenPromise.then(res => {
            for (let idx = 0; idx < orderedRemotes.length; idx++) {
              setHelperPhase(orderedRemotes[idx].peerId, `Ready · Layers ${remoteSplits[idx].start_layer}–${remoteSplits[idx].end_layer}`);
            }
            return res;
          }).catch(err => { attemptAbort.abort(err); throw err; }),
        ]);

        const tailStageEntry = tailSplit
          ? {
              role: 'local-tail',
              peerId: this.#network.peerId,
              client: headWorker.client,
              ...tailSplit,
              info: headOpen.tail_info ?? headOpen,
            }
          : null;

        let ringChained = false;
        let usedDirectTransport = false;
        let stages = [];
        let execStages = [];

        if (remoteOutcome.mode === 'ring') {
          const { firstReply } = remoteOutcome;
          ringChained = true;
          this.#pushEvent(`Ring-chained ${orderedRemotes.length} helpers over direct QUIC (~${Math.round(estimatedRingRttMs)} ms cycle RTT)`, 'ok');
          const allRemoteInfos = [firstReply.meta, ...firstReply.meta.chain_infos];
          stages = [
            ...(!useAllCloud && headSplit ? [{ role: 'local', peerId: this.#network.peerId, client: headWorker.client, ...headSplit, info: headOpen }] : []),
            ...orderedRemotes.map((r, idx) => ({
              role: useAllCloud && idx === 0 ? 'remote-head' : 'remote',
              peerId: r.peerId,
              client: idx === 0 ? r.client : null,
              start_layer: remoteSplits[idx].start_layer,
              end_layer: remoteSplits[idx].end_layer,
              info: allRemoteInfos[idx],
            })),
            ...(tailStageEntry ? [tailStageEntry] : []),
          ];
          execStages = useAllCloud ? [stages[0]] : (tailStageEntry ? [stages[0], stages[1], tailStageEntry] : [stages[0], stages[1]]);
          // Upgrade Head -> Stage 1 to zero-copy pinned TLS 1.3 if Stage 1 -> Stage 2..N-1 also connected directly!
          if (
            !useAllCloud
            && directTransport !== false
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
        } else if (remoteOutcome.mode === 'ring-fallback') {
          const { firstReply, restOpens } = remoteOutcome;
          stages = [
            ...(!useAllCloud && headSplit ? [{ role: 'local', peerId: this.#network.peerId, client: headWorker.client, ...headSplit, info: headOpen }] : []),
            { role: useAllCloud ? 'remote-head' : 'remote', peerId: orderedRemotes[0].peerId, client: orderedRemotes[0].client, ...remoteSplits[0], info: firstReply.meta },
            ...restOpens.map(r => ({ role: 'remote', peerId: r.peerId, client: r.client, start_layer: r.start_layer, end_layer: r.end_layer, info: r.info })),
            ...(tailStageEntry ? [tailStageEntry] : []),
          ];
          execStages = stages;
        } else {
          const { remoteOpens } = remoteOutcome;
          stages = [
            ...(!useAllCloud && headSplit ? [{ role: 'local', peerId: this.#network.peerId, client: headWorker.client, ...headSplit, info: headOpen }] : []),
            ...remoteOpens.map((r, idx) => ({ role: useAllCloud && idx === 0 ? 'remote-head' : 'remote', peerId: r.peerId, client: r.client, start_layer: r.start_layer, end_layer: r.end_layer, info: r.info })),
            ...(tailStageEntry ? [tailStageEntry] : []),
          ];
          execStages = stages;
          // Same-LAN / same-datacenter zero-copy pinned TLS 1.3 upgrade across remote helpers:
          // even when cloud/home NAT blocks UDP hairpinning between helpers, direct TLS 1.3 TCP
          // over their local LAN/VPC/loopback IPs streams activations GPU-to-GPU at <1 ms & 10-40 Gbps!
          if (remoteOpens.length >= 2 && directTransport !== false) {
            const connectedIdx = [];
            let allDirect = true;
            let totalDirectRtt = 0;
            for (let i = remoteOpens.length - 2; i >= 0; i--) {
              const cur = remoteOpens[i];
              const nxt = remoteOpens[i + 1];
              const candHosts = [...new Set([
                ...(Array.isArray(nxt.info?.direct_hosts) ? nxt.info.direct_hosts : []),
                ...(Array.isArray(nxt.hosts) ? nxt.hosts : []),
              ].filter(Boolean))];
              if (!candHosts.length || !nxt.info?.direct_port || !nxt.info?.direct_cert_sha256 || !nxt.info?.direct_auth_token) {
                allDirect = false;
                break;
              }
              try {
                const dc = await cur.client.request(OP_FORWARD, {
                  helper: 'connect_direct',
                  host: candHosts[0],
                  hosts: candHosts,
                  port: nxt.info.direct_port,
                  cert_sha256: nxt.info.direct_cert_sha256,
                  auth_token: nxt.info.direct_auth_token,
                  needs_ple_ids: !useShielded && remoteOpens.slice(i + 1).some(s => Boolean(s.info?.needs_ple_ids)),
                }, null, { timeoutMs: 3000 });
                if (dc.meta?.direct_connected) {
                  connectedIdx.push(i);
                  totalDirectRtt += Number(dc.meta.direct_rtt_ms || 0.4);
                } else {
                  allDirect = false;
                  break;
                }
              } catch {
                allDirect = false;
                break;
              }
            }
            if (allDirect && connectedIdx.length === remoteOpens.length - 1) {
              ringChained = true;
              usedDirectTransport = true;
              execStages = useAllCloud ? [stages[0]] : (tailStageEntry ? [stages[0], stages[1], tailStageEntry] : [stages[0], stages[1]]);
              const firstHopRtt = Number(remoteOpens[0].rttMs || 25);
              estimatedRingRttMs = Number((firstHopRtt + totalDirectRtt).toFixed(1));
              this.#pushEvent(`Direct GPU-to-GPU TLS 1.3 lane active (${totalDirectRtt.toFixed(1)} ms) — zero WAN activation relay`, 'ok');
            } else if (connectedIdx.length) {
              await Promise.allSettled(connectedIdx.map(i =>
                remoteOpens[i].client.request(OP_FORWARD, { helper: 'disconnect_direct' }, null, { timeoutMs: 2000 }),
              ));
            }
          }
          // 2-machine zero-copy pinned TLS 1.3 tensor lane: Head Python worker -> Helper Python worker (-> Local Tail if shielded)!
          if (
            !useAllCloud
            && orderedRemotes.length === 1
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

        const replicaHeadWorker = useAllCloud ? { client: orderedRemotes[0].client, stop: async () => {} } : headWorker;
        const headMetaInfo = useAllCloud ? (stages[0]?.info ?? {}) : (headOpen ?? {});
        replicas.push(new PipelineReplica({
          headWorker: replicaHeadWorker,
          stages,
          execStages,
          ringChained,
          directTransport: usedDirectTransport,
          shielded: useShielded,
          allCloud: useAllCloud,
          privacyShield: shieldProf.mode,
          modelInfo,
          wireDtype,
          speculativeMode,
          eosIds: headMetaInfo.eos_token_ids ?? [],
          hasDraft: Boolean(headMetaInfo.has_draft),
          initialRttMs: estimatedRingRttMs,
          initialLinkMbps: usedDirectTransport ? 5000 : 180,
          onStats: stats => {
            this.#lastStats = {
              ...(this.#lastStats ?? {}),
              ...stats,
              tokens_per_second: stats.tokens_per_second ?? this.#lastStats?.tokens_per_second ?? null,
            };
            this.emit('changed');
          },
        }));
      }
      return { replicas, activeHelpers: replicaGroups.flat() };
    } catch (err) {
      attemptAbort.abort(err);
      for (const r of openedRemotes) r.close();
      await Promise.allSettled(openedWorkers.map(w => w.stop()));
      throw err instanceof ClusterError ? err : new ClusterError(502, err?.message || String(err));
    } finally {
      this.#startAbort?.signal?.removeEventListener('abort', onParentAbort);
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
    if (Date.now() < this.#promoteBlockedUntil) return;
    const w0 = this.#waiting;
    const found = this.#collectAutoHelpers(w0.swarm, w0.modelInfo?.repo ?? w0.modelInfo?.modelName);
    if (!found.length) return;
    // When multiple cloud GPUs connect in the same discovery burst, wait briefly (~2s) if
    // the first GPU alone doesn't cover the model's VRAM yet so sibling GPUs can join the split.
    const helperVramGb = found.reduce((sum, peerId) => {
      const info = this.#network.gpuPoolInfoOf?.(peerId)
        ?? (this.#network.publicGpuPoolPeers?.() ?? []).find(p => p.peer_id === peerId)?.gpu_pool;
      return sum + Math.round((Number(info?.vram_mb) || 24576) / 1024);
    }, 0);
    const availGb = w0.startOpts?.allCloud ? helperVramGb : ((w0.localGb || 0) + helperVramGb);
    const minFitGb = Math.max(1, Math.ceil((w0.neededGb || 0) * 0.55));
    if (availGb < minFitGb && !this.#promoteTimer) {
      this.#promoteTimer = setTimeout(() => {
        this.#promoteTimer = null;
        this.#runPromoteWaiting();
      }, 2000);
      this.#promoteTimer.unref?.();
      return;
    }
    if (availGb >= minFitGb && this.#promoteTimer) {
      clearTimeout(this.#promoteTimer);
      this.#promoteTimer = null;
    }
    if (this.#promoteTimer) return;
    this.#runPromoteWaiting();
  }

  #runPromoteWaiting() {
    if (!this.#waiting || this.#promoting || this.#run) return;
    if (Date.now() < this.#promoteBlockedUntil) return;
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
        const allCloud = Boolean(w.startOpts.allCloud);
        const shielded = allCloud ? false : (hasPublicHelper ? true : w.startOpts.shielded);
        this.#waiting = null;
        this.#starting = { model: w.modelInfo.modelName, repo: w.modelInfo.repo ?? null, helpers: [...helpers], phase: 'probing', progress: null };
        this.#startAbort = new AbortController();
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
          const aborted = this.#startAbort?.signal?.aborted;
          this.#starting = null;
          if (aborted) {
            this.#waiting = null;
            this.#status = STATUS.stopped;
            this.#error = null;
            this.#pushEvent('Start canceled.', 'info', false);
          } else {
            // Helper dropped mid-handshake: keep the swarm open in waiting state with short backoff.
            this.#promoteBlockedUntil = Date.now() + 2500;
            this.#waiting = w;
            this.#status = STATUS.waiting;
            this.#error = null;
          }
          this.emit('changed');
        } finally {
          this.#startAbort = null;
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
    this.#starting = null;
    this.#status = STATUS.running;
    this.#error = null;
    const readyDesc = replicas[0]?.describe();
    const specLabel = readyDesc?.speculative_mode && readyDesc.speculative_mode !== 'off' ? ` · ${readyDesc.speculative_mode.toUpperCase()}` : '';
    const ringLabel = readyDesc?.direct_transport ? ' · Direct TLS 1.3' : readyDesc?.ring_chained ? ' · Ring QUIC' : '';
    this.#pushEvent(`Ready · ${modelInfo.modelName} live across ${readyDesc?.stages?.length ?? 1} stages${ringLabel}${specLabel}`, 'ok', false);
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
      // After a rapid Stop -> Start / model switch, give helpers we just released up to 1.5s to
      // broadcast their `busy: false` catalog update before treating the swarm as empty.
      const now = Date.now();
      for (const [pid, ts] of this.#recentlyReleased.entries()) {
        if (now - ts > 4000) this.#recentlyReleased.delete(pid);
      }
      if (helpers.length === 0 && this.#recentlyReleased.size > 0) {
        const deadline = Date.now() + 1500;
        while (helpers.length === 0 && Date.now() < deadline) {
          await new Promise(r => setTimeout(r, 80));
          helpers = this.#collectAutoHelpers(swarmScope, targetRepoHint);
        }
      }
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
    const rawDirectTransport = opts.directTransport ?? opts.direct_transport ?? true;
    const privacyShield = privacyShieldProfile(
      opts.privacyShield ?? opts.privacy_shield ?? this.#settings.get('pipeline_privacy_shield') ?? 'standard',
    ).mode;
    const shieldProf = privacyShieldProfile(privacyShield);
    const directTransport = Boolean(rawDirectTransport) && !this.#settings.get('privacy_relay_only') && !shieldProf.forceRelayOnly;
    // When auto-selecting from a large swarm, keep the top 4 helpers active and hold surplus GPUs as hot-standby failover.
    if (autoSelect && !stagesPerReplica && helpers.length > 4) {
      for (const extra of helpers.slice(4)) {
        if (!standbyHelpers.includes(extra)) standbyHelpers.push(extra);
      }
      helpers = helpers.slice(0, 4);
    }
    const hasPublicHelper = helpers.some(peerId => !own.includes(peerId));
    // All-Cloud mode (0 local layers): runs 100% of layers on remote GPUs (Public Swarm, Group, or paired cloud).
    const allCloud = Boolean(opts.allCloud ?? opts.all_cloud ?? this.#settings.get('pipeline_all_cloud'));
    // Shielded privacy stays on by default for Public/Group GPUs unless the user explicitly selected All Cloud.
    const shielded = allCloud ? false : (hasPublicHelper ? true : (opts.shielded ?? this.#settings.get('pipeline_shielded') ?? true));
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
      allCloud,
      privacyShield,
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
      const fitsLocally = !allCloud && !opts.wait_for_helpers && (neededBytes === 0 || neededBytes <= localBudgetBytes);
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
        this.#pushEvent(`Swarm open for ${modelInfo.modelName} (~${this.#waiting.neededGb} GB needed, ${this.#waiting.localGb} GB local) — waiting for helper GPUs`, 'warn', false);
        this.emit('changed');
        return this.state();
      }
    }

    this.#starting = { model: modelInfo.modelName, repo: modelInfo.repo ?? null, helpers: [...helpers], phase: 'probing', progress: null };
    this.#startAbort = new AbortController();
    this.#status = STATUS.starting;
    this.#error = null;
    this.#lastStats = null;
    this.#pushEvent(`Starting ${modelInfo.modelName} (${helpers.length ? `${helpers.length} helper${helpers.length === 1 ? '' : 's'}` : 'local GPU'})…`, 'info', false);
    this.emit('changed');

    try {
      return await this.#launchRun({ modelInfo, swarmScope, helpers, standbyHelpers, hasPublicHelper, startOpts });
    } catch (err) {
      const aborted = this.#startAbort?.signal?.aborted;
      this.#starting = null;
      this.#status = aborted ? STATUS.stopped : STATUS.failed;
      this.#error = aborted ? null : err.message;
      this.#pushEvent(aborted ? 'Start canceled.' : `Failed: ${err.message}`, aborted ? 'info' : 'err', false);
      this.emit('changed');
      if (!aborted) throw err;
      return this.state();
    } finally {
      this.#startAbort = null;
    }
  }

  async #stopNow(reason) {
    if (this.#promoteTimer) { clearTimeout(this.#promoteTimer); this.#promoteTimer = null; }
    const run = this.#run;
    this.#run = null;
    this.#waiting = null;
    this.#starting = null;
    if (run) {
      await run.bridge.close().catch(() => {});
      await Promise.allSettled(run.replicas.map(r => r.stop()));
    }
    const wasRunning = this.#status === STATUS.running;
    const prevStatus = this.#status;
    this.#status = reason ? STATUS.failed : STATUS.stopped;
    this.#error = reason;
    if (reason) this.#pushEvent(`Stopped: ${reason}`, 'err', false);
    else if (prevStatus !== STATUS.stopped) this.#pushEvent('GPU Pool stopped.', 'info', false);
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
