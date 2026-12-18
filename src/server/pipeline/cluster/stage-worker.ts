// Spawning a Python stage worker and the command and environment it runs with.

import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { connect as connectSocket } from 'node:net';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { withCurrentNames } from '../../config/env.ts';
import { generateEphemeralTlsCert } from '../ephemeral-tls.ts';
import { ClusterError } from '../../cluster/cluster-error.ts';
import { SocketFrameClient } from '../pipeline-wire.ts';

const HERE = dirname(fileURLToPath(import.meta.url));
const RAW_STAGE_SERVER = resolve(HERE, '../../../../workers/pipeline/stage_server.py');
export const DEFAULT_STAGE_SERVER = RAW_STAGE_SERVER.replace(/app\.asar([\\/])/, 'app.asar.unpacked$1');

const WORKER_READY_TIMEOUT_MS = 60_000;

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
        USWARM_MLX_TP_BACKEND: mlxBackend,
        ...(isJaccl ? { MLX_IBV_DEVICES: String(tpIbvDevices), MLX_METAL_FAST_SYNCH: '1' } : {}),
        ...(tpHostfile ? { MLX_HOSTFILE: String(tpHostfile) } : {}),
      },
    };
  }
  // PyTorch local multi-GPU NCCL/RCCL via `python -m torch.distributed.run` (works across venvs without PATH).
  // On AMD ROCm (especially RDNA 4 / Docker), hipIpcGetMemHandle fails across processes unless NCCL_P2P_DISABLE=1
  // routes RCCL through fast host SHM (~54 us all-reduce on EPYC DDR5 -> 1.77x TP=2 speedup on 2x R9700).
  const isRocmHost = process.platform === 'linux' && (
    existsSync('/dev/kfd') || Boolean(process.env.ROCM_PATH || process.env.HIP_VISIBLE_DEVICES || process.env.ROCR_VISIBLE_DEVICES)
  );
  return {
    command: [pyBin, '-m', 'torch.distributed.run', '--standalone', `--nproc_per_node=${n}`, ...rest],
    env: isRocmHost && process.env.NCCL_P2P_DISABLE === undefined ? { NCCL_P2P_DISABLE: '1' } : {},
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
  'HSA_ENABLE_IPC_MODE_LEGACY', 'FLASH_ATTENTION_TRITON_AMD_ENABLE',
  'NCCL_DEBUG', 'NCCL_SOCKET_IFNAME', 'NCCL_IB_DISABLE', 'NCCL_P2P_DISABLE', 'NCCL_SHM_DISABLE', 'PYTORCH_CUDA_ALLOC_CONF',
  'PYTORCH_ENABLE_MPS_FALLBACK', 'TRITON_CACHE_DIR', 'PYTHONUNBUFFERED', 'PYTHONUTF8',
  'SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'VIRTUAL_ENV', 'CONDA_PREFIX',
  // Explicit allowlist of Python GPU worker tuning variables (never admit arbitrary USWARM_* app secrets).
  'USWARM_ADAPTIVE_DRAFT', 'USWARM_AUTO_DRAFT', 'USWARM_CUDA_GRAPHS', 'USWARM_DRAFT_MODEL',
  'USWARM_HYBRID_MLP_GRAPHS', 'USWARM_LOCAL_TP', 'USWARM_MAX_VRAM_MB', 'USWARM_MLX_COMPILE', 'USWARM_MLX_FAST_SYNCH',
  'USWARM_MLX_KV_BITS', 'USWARM_MLX_TP_BACKEND', 'USWARM_MOE_VRAM_CACHE_MB', 'USWARM_OP_OPEN_WARMUP', 'USWARM_PLE_ON_GPU',
  'USWARM_PREFER_MLX_CUDA', 'USWARM_PREFIX_CACHE', 'USWARM_PREFIX_CACHE_ENTRIES',
  'USWARM_QUANTIZE_MOE_DENSE', 'USWARM_RAM_OFFLOAD', 'USWARM_TORCH_KV_BITS', 'USWARM_TP_LM_HEAD',
  'USWARM_USE_TORCHAO_FP8',
]);
const WORKER_ENV_PREFIXES = ['LC_', 'MLX_', 'CUDA_', 'TORCH_', 'PYTORCH_', 'ROCM_', 'HIP_', 'TRITON_'];

export function sanitizedWorkerEnv(extra: Record<string, any> = {}, baseEnv: NodeJS.ProcessEnv = process.env): Record<string, any> {
  const out: Record<string, string> = {};
  // The workers read only USWARM_ names: a tuning variable still spelled the deprecated way is renamed here.
  for (const [k, v] of Object.entries(withCurrentNames(baseEnv || {}))) {
    if (v === undefined) continue;
    const upper = k.toUpperCase();
    if (WORKER_ENV_EXACT.has(upper) || WORKER_ENV_PREFIXES.some(p => upper.startsWith(p))) {
      out[k] = v;
    }
  }
  if (!out.PYTORCH_CUDA_ALLOC_CONF && !extra.PYTORCH_CUDA_ALLOC_CONF) {
    out.PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True';
  }
  const isRocmHost = process.platform === 'linux' && (
    existsSync('/dev/kfd') || Boolean(out.ROCM_PATH || out.HIP_VISIBLE_DEVICES || out.ROCR_VISIBLE_DEVICES)
  );
  if (isRocmHost) {
    if (!out.FLASH_ATTENTION_TRITON_AMD_ENABLE && !extra.FLASH_ATTENTION_TRITON_AMD_ENABLE) {
      out.FLASH_ATTENTION_TRITON_AMD_ENABLE = 'TRUE';
    }
    if (!out.HSA_ENABLE_IPC_MODE_LEGACY && !extra.HSA_ENABLE_IPC_MODE_LEGACY) {
      out.HSA_ENABLE_IPC_MODE_LEGACY = '0';
    }
  }
  return { ...out, ...extra };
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
  visibleDevices = '',
  ramOffload = true,
  timeoutMs = WORKER_READY_TIMEOUT_MS,
  useTcpIpc = process.platform === 'win32',
}) {
  const dir = useTcpIpc ? null : await mkdtemp(join(tmpdir(), 'uswarm-stage-'));
  const socketPath = dir ? join(dir, 'stage.sock') : null;
  const ipcToken = useTcpIpc ? randomBytes(32) : null;
  const tlsCreds = generateEphemeralTlsCert('uswarm-tensor');
  const launched = buildLocalTpWorkerCommand({ command, backend, tpSize, tpHostfile, tpIbvDevices });
  const [bin, ...baseArgs] = launched.command;
  const ipcArgs = useTcpIpc ? ['--tcp-port', '0'] : ['--socket', socketPath];
  // Per-GPU OS process isolation: honor user-selected GPU subset (`visibleDevices`, e.g. "0" or "1")
  // and when targeting a specific `cuda:N` (with tpSize=1), pin CUDA_VISIBLE_DEVICES to that GPU.
  let effectiveDevice = device;
  const cleanVisible = typeof visibleDevices === 'string' ? visibleDevices.trim() : '';
  let cudaVisibleOverride: string | null = cleanVisible || null;
  const cudaIdxMatch = Number(tpSize) <= 1 ? /^cuda:(\d+)$/.exec(String(device || '')) : null;
  if (cudaIdxMatch) {
    const reqIdx = Number(cudaIdxMatch[1]);
    const poolStr = cleanVisible || process.env.CUDA_VISIBLE_DEVICES || '';
    const existing = poolStr ? poolStr.split(',').map(s => s.trim()).filter(Boolean) : null;
    cudaVisibleOverride = existing && reqIdx < existing.length ? existing[reqIdx] : String(reqIdx);
    effectiveDevice = 'cuda:0';
  }
  const args = [...baseArgs, ...ipcArgs, '--backend', backend, '--device', effectiveDevice];
  const env = sanitizedWorkerEnv({
    ...launched.env,
    USWARM_TLS_CERT_PEM: tlsCreds.certPem,
    USWARM_TLS_KEY_PEM: tlsCreds.keyPem,
    ...(cudaVisibleOverride !== null
      ? {
          CUDA_VISIBLE_DEVICES: cudaVisibleOverride,
          HIP_VISIBLE_DEVICES: cudaVisibleOverride,
          ROCR_VISIBLE_DEVICES: cudaVisibleOverride,
        }
      : {}),
    ...(ipcToken ? { USWARM_IPC_TOKEN: ipcToken.toString('hex') } : {}),
    ...(maxVramMb > 0 ? { USWARM_MAX_VRAM_MB: String(Math.round(maxVramMb)) } : {}),
    USWARM_RAM_OFFLOAD: ramOffload ? '1' : '0',
  });
  const useProcessGroup = process.platform !== 'win32' && Number(tpSize) > 1;
  const child = spawn(bin, args, { stdio: ['ignore', 'pipe', 'pipe'], env, ...(useProcessGroup ? { detached: true } : {}) });

  let stderrTail = '';
  child.stderr.on('data', chunk => {
    stderrTail = (stderrTail + chunk.toString('utf8')).slice(-4000);
  });

  const readyInfo = await new Promise<Record<string, any>>((resolveReady, rejectReady) => {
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
      for (;;) {
        const nl = stdoutBuf.indexOf('\n');
        if (nl === -1) return;
        const line = stdoutBuf.slice(0, nl).trim();
        stdoutBuf = stdoutBuf.slice(nl + 1);
        if (!line) continue;
        if (Number(tpSize) > 1 && !line.startsWith('{')) continue;
        clearTimeout(timer);
        child.off('exit', onExit);
        try {
          const parsed = JSON.parse(line);
          if (!parsed.ready) throw new Error('Missing ready flag');
          resolveReady(parsed);
        } catch {
          rejectReady(new ClusterError(500, `Unexpected stage worker banner: ${line}`));
        }
        return;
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

  function signalTree(sig: NodeJS.Signals | undefined) {
    if (useProcessGroup && child.pid) {
      try {
        process.kill(-child.pid, sig);
        return;
      } catch {
        // Process group already exited (ESRCH) or not permitted; fall back to child.kill.
      }
    }
    try { child.kill(sig); } catch {}
  }

  async function cleanup() {
    client.close();
    if (child.exitCode === null && !child.killed) {
      signalTree(process.platform === 'win32' ? undefined : 'SIGTERM');
      await new Promise<void>(r => {
        const t = setTimeout(() => {
          if (child.exitCode === null) signalTree(process.platform === 'win32' ? undefined : 'SIGKILL');
          r();
        }, 2500);
        t.unref();
        child.once('exit', () => { clearTimeout(t); r(); });
      });
    }
    if (useProcessGroup && child.pid) {
      // Reap any straggling rank child that survived launcher exit while blocked in NCCL/RCCL.
      try { process.kill(-child.pid, 'SIGKILL'); } catch {}
    }
    if (dir) await rm(dir, { recursive: true, force: true }).catch(() => {});
  }

  return { child, client, info: readyInfo, stop: cleanup };
}
