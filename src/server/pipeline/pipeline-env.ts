// Zero-CLI managed Python GPU worker runtime for µSwarm's GPU Pools.
//
// Automatically detects the machine's GPU (Apple Silicon MLX, NVIDIA CUDA including RTX 3090/4090/5090,
// AMD ROCm, or CPU), bootstraps standalone `uv` (verified by GitHub Releases SHA-256 digest),
// creates an isolated Python 3.12 venv inside `<dataDir>/pipeline-venv` (no pre-installed Python needed!),
// and installs the exact matching GPU runtime (`mlx-lm` or `torch --torch-backend=auto` + `transformers` +
// `safetensors` + `numpy` + optional `torchao`) with live progress events.

import { execFile as execFileCb, spawn } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { existsSync } from 'node:fs';
import { access, constants, mkdir, readdir, readFile, rm, unlink, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { downloadReleaseAsset, fetchRelease, ReleaseDownloadError } from '../system/release-download.ts';
import { UswarmError } from '../core/uswarm-error.ts';

const execFileAsync = promisify(execFileCb);

const UV_RELEASE_API = 'https://api.github.com/repos/astral-sh/uv/releases/latest';
const MAX_UV_ARCHIVE_BYTES = 256 * 1024 * 1024;
const READY_MARKER = '.uswarm-ready.json';
// Migration only: the marker an environment set up under the earlier name carries, so that it is
// not set up again.
const EARLIER_READY_MARKER = '.sidecar-ready.json';

export class PipelineEnvError extends UswarmError {
  static code = 'pipeline_env_refused' as const;

  constructor(status: number, message: string) {
    super(message, { status });
  }
}

export function pickUvAsset(assets, platform = process.platform, arch = process.arch) {
  if (!Array.isArray(assets)) return null;
  const valid = assets.filter(a => a && typeof a.name === 'string' && typeof a.browser_download_url === 'string');
  const match = re => valid.find(a => re.test(a.name));
  if (platform === 'darwin') {
    const target = arch === 'arm64' ? 'aarch64-apple-darwin' : 'x86_64-apple-darwin';
    return match(new RegExp(`^uv-${target}\\.tar\\.gz$`, 'i')) ?? null;
  }
  if (platform === 'win32') {
    const target = arch === 'arm64' ? 'aarch64-pc-windows-msvc' : 'x86_64-pc-windows-msvc';
    return match(new RegExp(`^uv-${target}\\.zip$`, 'i')) ?? null;
  }
  if (platform === 'linux') {
    const target = arch === 'arm64' ? 'aarch64-unknown-linux-gnu' : 'x86_64-unknown-linux-gnu';
    return match(new RegExp(`^uv-${target}\\.tar\\.gz$`, 'i')) ?? null;
  }
  return null;
}

export function venvPythonPath(venvDir, platform = process.platform) {
  return platform === 'win32'
    ? join(venvDir, 'Scripts', 'python.exe')
    : join(venvDir, 'bin', 'python');
}

async function findFileRecursive(root, filename, depth = 0) {
  if (depth > 4) return null;
  const entries = await readdir(root, { withFileTypes: true }).catch(() => []);
  for (const e of entries) {
    const full = join(root, e.name);
    if (e.isFile() && e.name.toLowerCase() === filename.toLowerCase()) return full;
    if (e.isDirectory()) {
      const found = await findFileRecursive(full, filename, depth + 1);
      if (found) return found;
    }
  }
  return null;
}

function runCommand(bin, args, { env = process.env, timeoutMs = 15 * 60_000, onLine = null } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, { stdio: ['ignore', 'pipe', 'pipe'], env });
    let tail = '';
    const handle = chunk => {
      const text = chunk.toString('utf8');
      tail = (tail + text).slice(-4000);
      if (onLine) {
        for (const line of text.split(/\r?\n/)) {
          const t = line.trim();
          if (t) onLine(t);
        }
      }
    };
    child.stdout.on('data', handle);
    child.stderr.on('data', handle);
    const timer = setTimeout(() => {
      child.kill(process.platform === 'win32' ? undefined : 'SIGTERM');
      reject(new PipelineEnvError(504, `Timed out running ${bin} ${args[0] ?? ''}`));
    }, timeoutMs);
    timer.unref();
    child.once('error', err => {
      clearTimeout(timer);
      reject(new PipelineEnvError(500, `Could not run ${bin}: ${err.message}`));
    });
    child.once('exit', (code, signal) => {
      clearTimeout(timer);
      if (code === 0) return resolve({ output: tail });
      const lastLine = tail.trim().split(/\r?\n/).pop() || '';
      reject(new PipelineEnvError(502, `${bin} ${args[0] ?? ''} failed (${signal ?? code})${lastLine ? `: ${lastLine}` : ''}`));
    });
  });
}

export interface GpuDeviceInfo {
  index: number;
  name: string;
  vram_mb: number;
  free_vram_mb: number;
}

async function readLinuxAmdVram(drmDir = '/sys/class/drm'): Promise<{ vramMb: number; freeVramMb: number; gpuCount: number; cards: { vramMb: number; freeVramMb: number }[] }> {
  let vramBytes = 0;
  let freeBytes = 0;
  let gpuCount = 0;
  const cards: { vramMb: number; freeVramMb: number }[] = [];
  try {
    const entries = (await readdir(drmDir)).sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    for (const entry of entries) {
      if (!/^card\d+$/.test(entry)) continue;
      try {
        try {
          const vendor = (await readFile(`${drmDir}/${entry}/device/vendor`, 'utf8')).trim().toLowerCase();
          if (vendor && vendor !== '0x1002') continue;
        } catch {}
        const raw = (await readFile(`${drmDir}/${entry}/device/mem_info_vram_total`, 'utf8')).trim();
        const bytes = Number(raw);
        if (Number.isFinite(bytes) && bytes >= 512 * 1024 * 1024) {
          vramBytes += bytes;
          gpuCount += 1;
          let cardFree = bytes;
          try {
            const usedRaw = (await readFile(`${drmDir}/${entry}/device/mem_info_vram_used`, 'utf8')).trim();
            const used = Number(usedRaw);
            cardFree = Number.isFinite(used) && used >= 0 ? Math.max(0, bytes - used) : bytes;
          } catch {}
          freeBytes += cardFree;
          cards.push({ vramMb: Math.round(bytes / (1024 * 1024)), freeVramMb: Math.round(cardFree / (1024 * 1024)) });
        }
      } catch {}
    }
  } catch {}
  const vramMb = vramBytes > 0 ? Math.round(vramBytes / (1024 * 1024)) : 0;
  const freeVramMb = vramBytes > 0 ? Math.round(freeBytes / (1024 * 1024)) : 0;
  return { vramMb, freeVramMb, gpuCount, cards };
}

// Fast live free-VRAM probe for discrete GPUs (sysfs on ROCm, nvidia-smi on CUDA) so GPU Pool
// advertises currently available VRAM when another engine (Radiance, vLLM, Ollama) holds memory.
async function readLiveFreeVramMb(profile: string | null, {
  exec = execFileAsync,
  readAmdVram = readLinuxAmdVram,
}: {
  exec?: typeof execFileAsync;
  readAmdVram?: () => Promise<{ vramMb: number; freeVramMb?: number; gpuCount: number; cards?: { vramMb: number; freeVramMb: number }[] }>;
} = {}): Promise<{ total: number; perGpu: number[] } | null> {
  if (profile === 'rocm') {
    const res = await readAmdVram();
    if (res.gpuCount <= 0) return null;
    const perGpu = Array.isArray(res.cards) ? res.cards.map(c => c.freeVramMb) : [];
    return { total: res.freeVramMb ?? res.vramMb, perGpu };
  }
  if (profile === 'cuda') {
    try {
      const { stdout } = await exec('nvidia-smi', ['--query-gpu=memory.free', '--format=csv,noheader,nounits'], { timeout: 2000 });
      const vals = stdout.trim().split(/\r?\n/).map(l => Number.parseInt(l.trim(), 10)).filter(n => Number.isFinite(n) && n >= 0);
      if (vals.length > 0) return { total: vals.reduce((a, b) => a + b, 0), perGpu: vals };
    } catch {}
  }
  return null;
}

export function formatGpuNames(names: string[]): string {
  const counts = new Map<string, number>();
  for (const raw of names) {
    const clean = String(raw || '').trim();
    if (!clean) continue;
    counts.set(clean, (counts.get(clean) || 0) + 1);
  }
  return [...counts.entries()].map(([name, count]) => (count > 1 ? `${count}× ${name}` : name)).join(' + ');
}

export async function detectPipelineHardware({
  platform = process.platform,
  arch = process.arch,
  exec = execFileAsync,
  hasKfd = () => existsSync('/dev/kfd'),
  readAmdVram = readLinuxAmdVram,
}: {
  platform?: string;
  arch?: string;
  exec?: typeof execFileAsync;
  hasKfd?: () => boolean;
  readAmdVram?: () => Promise<{ vramMb: number; freeVramMb?: number; gpuCount: number; cards?: { vramMb: number; freeVramMb: number }[] }>;
} = {}) {
  if (platform === 'darwin' && arch === 'arm64') {
    return {
      profile: 'mlx',
      label: 'Apple Silicon (MLX + PyTorch MPS)',
      torchBackend: null,
      // Include PyTorch (Apple MPS) alongside MLX so architectures not yet in mlx-lm
      // (e.g. Qwen4 Hyper-Connections) seamlessly auto-fallback to MPS GPU on Mac.
      packages: ['mlx-lm', 'torch', 'transformers', 'safetensors', 'numpy', 'tiktoken', 'sentencepiece', 'protobuf'],
      optionalPackages: [],
    };
  }
  // Probe NVIDIA GPU (Windows & Linux, e.g. RTX 3090 / 4090 / 5090 / L40S).
  try {
    const { stdout } = await exec('nvidia-smi', ['--query-gpu=index,name,memory.total,memory.free', '--format=csv,noheader,nounits'], { timeout: 2500 });
    const lines = stdout.trim().split(/\r?\n/).map(l => l.trim()).filter(Boolean);
    const parsed = lines.map((line, i) => {
      const cols = line.split(',').map(s => s.trim());
      const hasIdx = cols.length >= 4 && /^\d+$/.test(cols[0]);
      const index = hasIdx ? Number.parseInt(cols[0], 10) : i;
      const rawName = hasIdx ? cols[1] : cols[0];
      const rawMem = hasIdx ? cols[2] : cols[1];
      const rawFree = hasIdx ? cols[3] : cols[2];
      const mb = Number.parseInt(rawMem || '', 10);
      const freeMb = Number.parseInt(rawFree || '', 10);
      return {
        index,
        name: rawName || '',
        mb: Number.isFinite(mb) && mb > 0 ? mb : 0,
        freeMb: Number.isFinite(freeMb) && freeMb >= 0 ? freeMb : (Number.isFinite(mb) && mb > 0 ? mb : 0),
      };
    }).filter(g => g.name);
    if (parsed.length > 0) {
      const gpuName = formatGpuNames(parsed.map(g => g.name));
      const vramMb = parsed.reduce((sum, g) => sum + g.mb, 0);
      const freeVramMb = parsed.reduce((sum, g) => sum + g.freeMb, 0);
      const gpus: GpuDeviceInfo[] = parsed.map(g => ({ index: g.index, name: g.name, vram_mb: g.mb, free_vram_mb: g.freeMb }));
      let mlxCudaPkg = 'mlx[cuda12]';
      if (platform === 'linux') {
        try {
          const { stdout: smiFull } = await exec('nvidia-smi', [], { timeout: 2000 });
          const m = /CUDA Version:\s*(\d+)/i.exec(String(smiFull || ''));
          if (m && Number(m[1]) >= 13) mlxCudaPkg = 'mlx[cuda13]';
        } catch {}
      }
      return {
        profile: 'cuda',
        label: `NVIDIA CUDA (${gpuName})`,
        vram_mb: vramMb,
        free_vram_mb: freeVramMb,
        gpus,
        torchBackend: 'auto',
        packages: ['torch', 'transformers', 'safetensors', 'numpy', 'tiktoken', 'sentencepiece', 'protobuf'],
        optionalPackages: platform === 'win32'
          ? ['triton-windows', 'torchao', 'flash-linear-attention']
          : ['torchao', 'flash-linear-attention', 'causal-conv1d', mlxCudaPkg, 'mlx-lm'],
      };
    }
  } catch {}

  // Probe AMD ROCm on Linux (supports multi-GPU rigs like 2x Radeon AI PRO R9700, even on
  // clean hosts with only the kernel amdgpu driver `/dev/kfd` and no `rocminfo` installed).
  if (platform === 'linux') {
    let rocmFound = false;
    const gpuNames: string[] = [];
    try {
      const { stdout } = await exec('rocminfo', [], { timeout: 2500 });
      if (/gfx\d+/i.test(stdout)) {
        rocmFound = true;
        let lastMarketing = '';
        for (const rawLine of stdout.split(/\r?\n/)) {
          const mName = /^\s*Marketing Name:\s*(.+)$/.exec(rawLine);
          if (mName) { lastMarketing = mName[1].trim(); continue; }
          if (/^\s*Device Type:\s*GPU\b/i.test(rawLine)) {
            gpuNames.push(lastMarketing || 'AMD GPU');
            lastMarketing = '';
          } else if (/^\s*Device Type:\s*CPU\b/i.test(rawLine)) {
            lastMarketing = '';
          }
        }
      }
    } catch {}
    const { vramMb, freeVramMb, gpuCount, cards = [] } = rocmFound || hasKfd() ? await readAmdVram() : { vramMb: 0, freeVramMb: 0, gpuCount: 0, cards: [] };
    if (rocmFound || (hasKfd() && vramMb > 0)) {
      const gpuDesc = gpuNames.length > 0
        ? formatGpuNames(gpuNames)
        : gpuCount > 1
          ? `${gpuCount}× AMD GPU`
          : gpuCount === 1
            ? 'AMD GPU'
            : '';
      const count = Math.max(gpuNames.length, cards.length, gpuCount);
      const gpus: GpuDeviceInfo[] = Array.from({ length: count }, (_, idx) => ({
        index: idx,
        name: gpuNames[idx] || gpuNames[0] || 'AMD GPU',
        vram_mb: cards[idx]?.vramMb ?? (count > 0 ? Math.round(vramMb / count) : 0),
        free_vram_mb: cards[idx]?.freeVramMb ?? (count > 0 ? Math.round((freeVramMb ?? vramMb) / count) : 0),
      }));
      return {
        profile: 'rocm',
        label: gpuDesc ? `AMD ROCm (${gpuDesc})` : 'AMD ROCm',
        vram_mb: vramMb,
        free_vram_mb: freeVramMb ?? vramMb,
        gpus,
        torchBackend: 'auto',
        packages: ['torch', 'transformers', 'safetensors', 'numpy', 'tiktoken', 'sentencepiece', 'protobuf'],
        optionalPackages: [],
      };
    }
  }

  return {
    profile: 'cpu',
    label: 'CPU (PyTorch)',
    torchBackend: 'cpu',
    packages: ['torch', 'transformers', 'safetensors', 'numpy'],
    optionalPackages: [],
  };
}

// Probes existing system / conda / virtual-env Python executables to reuse an already-installed
// GPU stack (PyTorch CUDA/ROCm or Apple MLX) with 0 MB downloaded and no extra venv created.
export async function detectExistingPython({
  profile,
  platform = process.platform,
  exec = execFileAsync,
  env = process.env,
}: { profile?: string; platform?: string; exec?: typeof execFileAsync; env?: NodeJS.ProcessEnv } = {}) {
  if (!profile || profile === 'cpu') return null;
  const isWin = platform === 'win32';
  const pySub = isWin ? 'python.exe' : join('bin', 'python3');
  const home = homedir();
  const candidates = [];
  const pushUnique = p => {
    if (p && !candidates.includes(p)) candidates.push(p);
  };
  if (env.VIRTUAL_ENV) pushUnique(join(env.VIRTUAL_ENV, isWin ? join('Scripts', 'python.exe') : join('bin', 'python')));
  if (env.CONDA_PREFIX) pushUnique(join(env.CONDA_PREFIX, pySub));
  pushUnique(isWin ? 'python' : 'python3');
  if (!isWin) pushUnique('python');
  const commonDirs = isWin
    ? [join(home, 'miniconda3'), join(home, 'anaconda3'), join(home, 'miniforge3'), 'C:\\ProgramData\\miniconda3', 'C:\\ProgramData\\anaconda3']
    : [join(home, 'miniconda3'), join(home, 'anaconda3'), join(home, 'miniforge3'), '/opt/homebrew/bin'];
  for (const dir of commonDirs) {
    const candidate = dir === '/opt/homebrew/bin' ? join(dir, 'python3') : join(dir, pySub);
    try {
      if (existsSync(candidate)) pushUnique(candidate);
    } catch {}
  }

  const checkCode = profile === 'mlx'
    ? 'import sys, mlx.core, mlx_lm, transformers, safetensors, numpy; print("USWARM_PY_OK:" + sys.executable)'
    : 'import sys, torch, transformers, safetensors, numpy; assert torch.cuda.is_available(); print("USWARM_PY_OK:" + sys.executable)';

  for (const bin of candidates) {
    try {
      const { stdout } = await exec(bin, ['-c', checkCode], { timeout: 3500 });
      const line = String(stdout || '').split(/\r?\n/).find(l => l.startsWith('USWARM_PY_OK:'));
      if (line) {
        const exe = line.slice('USWARM_PY_OK:'.length).trim();
        if (exe) return exe;
      }
    } catch {}
  }
  return null;
}

export class PipelineEnvManager extends EventEmitter {
  #dataDir;
  #platform;
  #arch;
  #uvReleaseApi;
  #exec;
  #runner;
  #status = 'idle'; // idle | installing | ready | error
  #phase = null;
  #message = null;
  #progress = null;
  #error = null;
  #hardware = null;
  #installedProfile = null;
  #installedLabel = null;
  #hasMlxCuda = false;
  #source = null; // 'managed' | 'system'
  #systemPythonPath = null;
  #installing = null;

  constructor({
    dataDir,
    platform = process.platform,
    arch = process.arch,
    uvReleaseApi = UV_RELEASE_API,
    exec = execFileAsync,
    runner = runCommand,
  }) {
    super();
    this.#dataDir = dataDir;
    this.#platform = platform;
    this.#arch = arch;
    this.#uvReleaseApi = uvReleaseApi;
    this.#exec = exec;
    this.#runner = runner;
  }

  get venvDir() {
    return join(this.#dataDir, 'pipeline-venv');
  }

  get uvDir() {
    return join(this.#dataDir, 'pipeline-uv');
  }

  get pythonPath() {
    if (this.#source === 'system' && this.#systemPythonPath) return this.#systemPythonPath;
    return venvPythonPath(this.venvDir, this.#platform);
  }

  get ready() {
    return this.#status === 'ready';
  }

  state() {
    return {
      status: this.#status,
      source: this.#source,
      phase: this.#phase,
      message: this.#message,
      progress: this.#progress,
      profile: this.#installedProfile ?? this.#hardware?.profile ?? null,
      label: this.#installedLabel ?? this.#hardware?.label ?? null,
      vram_mb: Number(this.#hardware?.vram_mb || 0),
      free_vram_mb: typeof this.#hardware?.free_vram_mb === 'number' ? this.#hardware.free_vram_mb : null,
      gpus: Array.isArray(this.#hardware?.gpus) ? this.#hardware.gpus : [],
      has_mlx_cuda: this.#hasMlxCuda,
      python_path: this.#status === 'ready' ? this.pythonPath : null,
      error: this.#error,
    };
  }

  #setProgress(phase, message, progress) {
    this.#phase = phase;
    this.#message = message;
    this.#progress = progress;
    this.emit('changed');
  }

  async probe() {
    if (!this.#hardware) {
      this.#hardware = await detectPipelineHardware({
        platform: this.#platform,
        arch: this.#arch,
        exec: this.#exec,
      });
    }
    if (this.#installing) return this.state();
    try {
      const managedPy = venvPythonPath(this.venvDir, this.#platform);
      await access(managedPy, constants.F_OK);
      const marker = JSON.parse(await readFile(join(this.venvDir, READY_MARKER), 'utf8').catch(() => readFile(join(this.venvDir, EARLIER_READY_MARKER), 'utf8')));
      if (marker && marker.profile) {
        this.#status = 'ready';
        this.#source = 'managed';
        this.#systemPythonPath = null;
        this.#installedProfile = marker.profile;
        this.#installedLabel = marker.label || this.#hardware.label;
        this.#hasMlxCuda = Boolean(marker.has_mlx_cuda);
        this.#phase = null;
        this.#message = null;
        this.#progress = null;
        this.#error = null;
        this.emit('changed');
        return this.state();
      }
    } catch {}
    // Reuse an existing system/conda Python if it already has the GPU stack (0 MB download!).
    const existing = await detectExistingPython({
      profile: this.#hardware.profile,
      platform: this.#platform,
      exec: this.#exec,
    });
    if (existing) {
      this.#status = 'ready';
      this.#source = 'system';
      this.#systemPythonPath = existing;
      this.#installedProfile = this.#hardware.profile;
      this.#installedLabel = `Existing Python · ${this.#hardware.label}`;
      this.#phase = null;
      this.#message = null;
      this.#progress = null;
      this.#error = null;
      this.emit('changed');
      return this.state();
    }
    if (this.#status === 'ready') {
      this.#status = 'idle';
      this.#source = null;
      this.#systemPythonPath = null;
      this.#installedProfile = null;
      this.#installedLabel = null;
      this.#hasMlxCuda = false;
    }
    this.emit('changed');
    return this.state();
  }

  // Re-reads live free VRAM on discrete GPUs and emits `changed` when available memory shifted by >= 512 MB.
  async refreshFreeVram() {
    const profile = this.#installedProfile ?? this.#hardware?.profile ?? null;
    if (!this.#hardware || (profile !== 'rocm' && profile !== 'cuda')) return this.state();
    const next = await readLiveFreeVramMb(profile, { exec: this.#exec });
    if (next === null) return this.state();
    const prev = typeof this.#hardware.free_vram_mb === 'number' ? this.#hardware.free_vram_mb : this.#hardware.vram_mb;
    const updatedGpus = Array.isArray(this.#hardware.gpus)
      ? this.#hardware.gpus.map((g, i) => (typeof next.perGpu[i] === 'number' ? { ...g, free_vram_mb: next.perGpu[i] } : g))
      : [];
    if (Math.abs(next.total - (prev ?? 0)) >= 512) {
      this.#hardware = { ...this.#hardware, free_vram_mb: next.total, gpus: updatedGpus };
      this.emit('changed');
    } else if (updatedGpus.length) {
      this.#hardware = { ...this.#hardware, gpus: updatedGpus };
    }
    return this.state();
  }

  async #findOrInstallUv() {
    const binName = this.#platform === 'win32' ? 'uv.exe' : 'uv';
    // 1. Check previously downloaded µSwarm-managed uv.
    const managed = await findFileRecursive(this.uvDir, binName);
    if (managed) return managed;

    // 2. Check uv already on PATH.
    try {
      await this.#exec(binName, ['--version'], { timeout: 3000 });
      return binName;
    } catch {}

    // 3. Download official standalone uv binary from GitHub Releases (SHA-256 verified).
    this.#setProgress('downloading_uv', 'Downloading standalone uv package manager…', 0.12);
    const release = await fetchRelease(this.#uvReleaseApi);
    const asset = pickUvAsset(release.assets, this.#platform, this.#arch);
    if (!asset) {
      throw new PipelineEnvError(404, `No standalone uv build available for ${this.#platform}/${this.#arch}`);
    }

    await mkdir(this.uvDir, { recursive: true, mode: 0o700 });
    const archivePath = join(this.uvDir, asset.name);
    await downloadReleaseAsset(asset, archivePath, { releaseApiUrl: this.#uvReleaseApi, maxBytes: MAX_UV_ARCHIVE_BYTES });

    const extractDir = join(this.uvDir, 'bin');
    await rm(extractDir, { recursive: true, force: true }).catch(() => {});
    await mkdir(extractDir, { recursive: true, mode: 0o700 });
    try {
      if (archivePath.toLowerCase().endsWith('.tar.gz')) {
        await this.#exec('/usr/bin/tar', ['-xzf', archivePath, '-C', extractDir]);
      } else if (this.#platform === 'win32') {
        await this.#exec('powershell.exe', [
          '-NoProfile',
          '-Command',
          `Expand-Archive -LiteralPath '${archivePath.replace(/'/g, "''")}' -DestinationPath '${extractDir.replace(/'/g, "''")}' -Force`,
        ]);
      } else {
        await this.#exec('unzip', ['-q', '-o', archivePath, '-d', extractDir]);
      }
    } finally {
      await unlink(archivePath).catch(() => {});
    }

    const found = await findFileRecursive(extractDir, binName);
    if (!found) throw new PipelineEnvError(502, 'Downloaded uv archive did not contain uv binary');
    return found;
  }

  async ensureInstalled() {
    await this.probe();
    if (this.#status === 'ready') return this.pythonPath;
    await this.install();
    return this.pythonPath;
  }

  async install() {
    if (this.#installing) return this.#installing;
    this.#installing = this.#doInstall().finally(() => {
      this.#installing = null;
    });
    return this.#installing;
  }

  async #doInstall() {
    this.#status = 'installing';
    this.#error = null;
    this.#setProgress('detecting', 'Detecting GPU hardware…', 0.05);

    try {
      this.#hardware = await detectPipelineHardware({
        platform: this.#platform,
        arch: this.#arch,
        exec: this.#exec,
      });
      const hw = this.#hardware;
      const uv = await this.#findOrInstallUv();

      this.#setProgress('creating_venv', `Setting up isolated Python 3.12 runtime for ${hw.label}…`, 0.28);
      await mkdir(this.#dataDir, { recursive: true, mode: 0o700 });
      await this.#runner(uv, ['venv', '--python', '3.12', '--clear', this.venvDir]);

      const py = this.pythonPath;
      this.#setProgress('installing_runtime', `Installing ${hw.label} GPU packages (one-time download)…`, 0.55);
      const pipArgs = ['pip', 'install', '--python', py];
      if (hw.torchBackend) pipArgs.push(`--torch-backend=${hw.torchBackend}`);
      pipArgs.push(...hw.packages);
      await this.#runner(uv, pipArgs, {
        timeoutMs: 25 * 60_000,
        onLine: line => {
          if (/Downloading|Installing|Installed|Prepared/i.test(line)) {
            this.#setProgress('installing_runtime', `${hw.label}: ${line.slice(0, 90)}`, 0.72);
          }
        },
      });

      // Best-effort optional packages (e.g. torchao for Ampere/Ada/Hopper quant, mlx-cuda for Linux NVIDIA MLX).
      const installedOptional = [];
      for (const pkg of hw.optionalPackages) {
        const isMlxCuda = pkg.startsWith('mlx[cuda') || pkg.startsWith('mlx-');
        const desc = isMlxCuda ? `${pkg} accelerated MLX-CUDA kernels` : `${pkg} quantization kernels`;
        this.#setProgress('installing_quant', `Installing ${desc} (optional)…`, 0.88);
        try {
          await this.#runner(uv, ['pip', 'install', '--python', py, pkg], { timeoutMs: 5 * 60_000 });
          installedOptional.push(pkg);
        } catch {}
      }
      const hasMlxCuda =
        installedOptional.some(p => p.startsWith('mlx[cuda') || p.startsWith('mlx-cuda')) &&
        installedOptional.includes('mlx-lm');

      this.#setProgress('verifying', `Verifying ${hw.label} worker runtime…`, 0.95);
      const verifyCode = hw.profile === 'mlx'
        ? 'import mlx.core, mlx_lm, safetensors, numpy; print("ok")'
        : 'import torch, transformers, safetensors, numpy; print("ok")';
      await this.#runner(py, ['-c', verifyCode], { timeoutMs: 60_000 });

      await writeFile(
        join(this.venvDir, READY_MARKER),
        JSON.stringify(
          { profile: hw.profile, label: hw.label, has_mlx_cuda: hasMlxCuda, installed_at: Date.now() },
          null,
          2,
        ),
        { mode: 0o600 },
      );

      this.#status = 'ready';
      this.#source = 'managed';
      this.#systemPythonPath = null;
      this.#installedProfile = hw.profile;
      this.#installedLabel = hw.label;
      this.#hasMlxCuda = hasMlxCuda;
      this.#phase = null;
      this.#message = null;
      this.#progress = null;
      this.#error = null;
      this.emit('changed');
      return this.state();
    } catch (err) {
      this.#status = 'error';
      this.#phase = null;
      this.#message = null;
      this.#progress = null;
      this.#error = err.message;
      this.emit('changed');
      throw err instanceof PipelineEnvError ? err : new PipelineEnvError(err instanceof ReleaseDownloadError ? err.status : 502, err.message);
    }
  }

  async uninstall() {
    if (this.#installing) {
      throw new PipelineEnvError(409, 'Cannot uninstall while GPU runtime is still installing');
    }
    await rm(this.venvDir, { recursive: true, force: true });
    this.#status = 'idle';
    this.#source = null;
    this.#systemPythonPath = null;
    this.#installedProfile = null;
    this.#installedLabel = null;
    this.#hasMlxCuda = false;
    this.#phase = null;
    this.#message = null;
    this.#progress = null;
    this.#error = null;
    this.emit('changed');
    return this.state();
  }
}
