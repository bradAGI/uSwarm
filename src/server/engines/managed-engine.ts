// On-demand managed `llama-server` inference engine.
//
// Keeps Sidecar's desktop installer small while giving newcomers a 1-click path from
// downloading a GGUF model to running & serving it locally:
//  - Uses an existing `llama-server` binary if already installed on the machine, OR
//  - Downloads the official `ggml-org/llama.cpp` GitHub Release binary into `dataDir/engines/llama-cpp/`
//    with strict HTTPS GitHub host allowlisting and SHA-256 verification when GitHub provides a digest.
//  - Spawns `llama-server` bound strictly to `127.0.0.1`, auto-attaches its `/v1` URL to Sidecar's
//    engine registry, and shuts it down cleanly when Sidecar exits.
import { createHash } from 'node:crypto';
import { execFile as execFileCb, spawn } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { constants as fsConstants, createWriteStream } from 'node:fs';
import { access, chmod, mkdir, readdir, realpath, rm, stat, unlink } from 'node:fs/promises';
import { createServer } from 'node:net';
import type { AddressInfo } from 'node:net';
import { homedir } from 'node:os';
import { basename, join, relative, sep } from 'node:path';
import { promisify } from 'node:util';

import { childEnv } from '../system/owned-program.ts';
import { findBinary } from './starter.ts';
import { OTHER_ENGINES } from './starter-data.ts';
import { USER_AGENT } from '../system/user-agent.ts';

const execFile = promisify(execFileCb);

export const LLAMA_CPP_RELEASE_API = 'https://api.github.com/repos/ggml-org/llama.cpp/releases/latest';
const MAX_META_BYTES = 2 * 1024 * 1024;
const MAX_ARCHIVE_BYTES = 512 * 1024 * 1024;
const MAX_REDIRECTS = 6;
const META_TIMEOUT_MS = 20_000;
const DOWNLOAD_TIMEOUT_MS = 180_000;
const HEALTH_POLL_MS = 350;
const START_TIMEOUT_MS = 60_000;
const STOP_GRACE_MS = 5_000;
const LLAMA_SERVER_INFO = OTHER_ENGINES.find(e => e.binary === 'llama-server') ?? {
  binary: 'llama-server',
  locations: {
    darwin: ['/opt/homebrew/bin', '/usr/local/bin', '~/.local/bin'],
    linux: ['/usr/local/bin', '/usr/bin', '~/.local/bin'],
    win32: ['%LOCALAPPDATA%\\llama.cpp', '%USERPROFILE%\\scoop\\shims'],
  },
};

export class ManagedEngineError extends Error {
  declare status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

function isLoopbackHost(host) {
  const bare = host.replace(/^\[|\]$/g, '').toLowerCase();
  return bare === 'localhost' || bare === '127.0.0.1' || bare === '::1';
}

export function isAllowedEngineUrl(targetUrl, baseOrigin, allowLoopback = false) {
  let parsed;
  try {
    parsed = new URL(targetUrl);
  } catch {
    return false;
  }
  if (parsed.origin === baseOrigin && (allowLoopback || parsed.protocol === 'https:')) return true;
  if (parsed.protocol !== 'https:') return false;
  const host = parsed.hostname.toLowerCase();
  return host === 'api.github.com'
    || host === 'github.com'
    || host.endsWith('.githubusercontent.com');
}

// Picks the matching official `ggml-org/llama.cpp` release asset for `platform` and `arch`.
export function pickLlamaCppAsset(assets, platform = process.platform, arch = process.arch) {
  if (!Array.isArray(assets)) return null;
  const valid = assets.filter(a => a && typeof a.name === 'string' && typeof a.browser_download_url === 'string');
  const match = pattern => valid.find(a => pattern.test(a.name));
  if (platform === 'darwin') {
    const a = arch === 'arm64' ? 'arm64' : 'x64';
    return match(new RegExp(`bin-macos-${a}\\.(?:tar\\.gz|zip)$`, 'i')) ?? null;
  }
  if (platform === 'linux') {
    const a = arch === 'arm64' ? 'arm64' : 'x64';
    return match(new RegExp(`bin-ubuntu-${a}\\.(?:tar\\.gz|zip)$`, 'i'))
      ?? match(new RegExp(`bin-linux-${a}\\.(?:tar\\.gz|zip)$`, 'i'))
      ?? null;
  }
  if (platform === 'win32') {
    if (arch === 'arm64') {
      return match(/bin-win-(?:cpu|opencl)-arm64\.zip$/i) ?? null;
    }
    return match(/bin-win-vulkan-x64\.zip$/i)
      ?? match(/bin-win-cpu-x64\.zip$/i)
      ?? null;
  }
  return null;
}

async function fetchSafe(url, { baseOrigin, allowLoopback, timeoutMs, signal, headers = {} }) {
  let current = url;
  for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
    if (!isAllowedEngineUrl(current, baseOrigin, allowLoopback)) {
      throw new ManagedEngineError(502, 'Refused engine download redirect to untrusted host');
    }
    const timeout = AbortSignal.timeout(timeoutMs);
    const combined = signal ? AbortSignal.any([signal, timeout]) : timeout;
    const res = await fetch(current, {
      headers: { 'User-Agent': USER_AGENT, ...headers },
      redirect: 'manual',
      signal: combined,
    });
    if (res.status >= 300 && res.status < 400) {
      const loc = res.headers.get('location');
      await res.body?.cancel();
      if (!loc) throw new ManagedEngineError(502, 'Engine download redirect missing Location header');
      current = new URL(loc, current).toString();
      continue;
    }
    return res;
  }
  throw new ManagedEngineError(502, 'Too many redirects while downloading llama-server');
}

async function readBoundedJson(response, maxBytes) {
  if (!response.body) throw new ManagedEngineError(502, 'Empty release metadata response');
  const reader = response.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) throw new ManagedEngineError(502, 'Release metadata exceeded size limit');
      chunks.push(Buffer.from(value));
    }
  } finally {
    reader.cancel().catch(() => {});
  }
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}

async function freeLoopbackPort() {
  return new Promise((resolve, reject) => {
    const srv = createServer();
    srv.once('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address() as AddressInfo;
      srv.close(() => resolve(port));
    });
  });
}

async function findExecutableRecursive(dir, binaryName, depth = 0) {
  if (depth > 4) return null;
  let entries;
  try {
    entries = await readdir(dir, { withFileTypes: true });
  } catch {
    return null;
  }
  for (const entry of entries) {
    const full = join(dir, entry.name);
    if (entry.isFile() && entry.name === binaryName) {
      try {
        await access(full, fsConstants.X_OK);
        return full;
      } catch {
        try {
          await chmod(full, 0o755);
          return full;
        } catch {
          return null;
        }
      }
    }
  }
  for (const entry of entries) {
    if (entry.isDirectory()) {
      const found = await findExecutableRecursive(join(dir, entry.name), binaryName, depth + 1);
      if (found) return found;
    }
  }
  return null;
}

async function scanGgufFiles(rootDir, maxFiles = 64, depth = 0, out = []) {
  if (depth > 4 || out.length >= maxFiles) return out;
  let entries;
  try {
    entries = await readdir(rootDir, { withFileTypes: true });
  } catch {
    return out;
  }
  for (const entry of entries) {
    if (out.length >= maxFiles) break;
    if (entry.name.startsWith('.')) continue;
    const full = join(rootDir, entry.name);
    if (entry.isDirectory()) {
      await scanGgufFiles(full, maxFiles, depth + 1, out);
    } else if (entry.isFile() && entry.name.toLowerCase().endsWith('.gguf')) {
      // Skip non-first shards of a split GGUF (llama-server takes shard 00001-of-NNNNN).
      const split = /-(\d{5})-of-(\d{5})\.gguf$/i.exec(entry.name);
      if (split && Number(split[1]) !== 1) continue;
      try {
        const info = await stat(full);
        out.push({ name: entry.name, path: full, size_bytes: info.size });
      } catch {
        // Skip disappearing file.
      }
    }
  }
  return out;
}

async function isInsideDir(filePath, dirPath) {
  try {
    const [realFile, realDir] = await Promise.all([realpath(filePath), realpath(dirPath)]);
    const rel = relative(realDir, realFile);
    return Boolean(rel) && !rel.startsWith('..') && !rel.startsWith(sep) && !relative(realDir, realFile).includes(`..${sep}`);
  } catch {
    return false;
  }
}

export class ManagedEngine extends EventEmitter {
  #installDir;
  #modelsDirFn;
  #releaseApiUrl;
  #platform;
  #arch;
  #env;
  #homeDir;
  #detectSystem;
  #status = 'not_installed';
  #source = null;
  #binaryPath = null;
  #version = null;
  #progress = null;
  #error = null;
  #url = null;
  #modelPath = null;
  #modelName = null;
  #availableModels = [];
  #child = null;
  #installTask = null;
  #installAbort = null;
  #stopping = false;

  constructor({
    dataDir,
    modelsDir,
    releaseApiUrl = LLAMA_CPP_RELEASE_API,
    platform = process.platform,
    arch = process.arch,
    env = process.env,
    homeDir = homedir(),
    detectSystem = true,
  }) {
    super();
    this.#installDir = join(dataDir, 'engines', 'llama-cpp');
    this.#modelsDirFn = typeof modelsDir === 'function' ? modelsDir : () => modelsDir;
    this.#releaseApiUrl = releaseApiUrl;
    this.#platform = platform;
    this.#arch = arch;
    this.#env = env;
    this.#homeDir = homeDir;
    this.#detectSystem = detectSystem;
  }

  get #binaryName() {
    return this.#platform === 'win32' ? 'llama-server.exe' : 'llama-server';
  }

  engineUrls() {
    return this.#status === 'running' && this.#url ? [this.#url] : [];
  }

  state() {
    const sourceLabel = this.#source === 'managed'
      ? 'Sidecar managed'
      : this.#source === 'system'
        ? (this.#binaryPath?.includes('/homebrew/') ? 'Homebrew' : 'System')
        : null;
    return {
      status: this.#status,
      installed: Boolean(this.#binaryPath),
      source: this.#source,
      source_label: sourceLabel,
      binary_path: this.#binaryPath,
      platform: this.#platform,
      arch: this.#arch,
      version: this.#version,
      progress: this.#progress,
      url: this.#url,
      model_path: this.#modelPath,
      model_name: this.#modelName,
      error: this.#error,
      available_models: this.#availableModels,
    };
  }

  async refresh() {
    const modelsDir = this.#modelsDirFn();
    this.#availableModels = modelsDir ? await scanGgufFiles(modelsDir) : [];
    await this.#detectBinary();
    this.emit('changed');
    return this.state();
  }

  async #detectBinary() {
    const managed = await findExecutableRecursive(this.#installDir, this.#binaryName);
    if (managed) {
      this.#binaryPath = managed;
      this.#source = 'managed';
      if (this.#status === 'not_installed') this.#status = 'ready';
      return managed;
    }
    const system = this.#detectSystem
      ? await findBinary(LLAMA_SERVER_INFO, { platform: this.#platform, env: this.#env, homeDir: this.#homeDir })
      : null;
    if (system) {
      this.#binaryPath = system;
      this.#source = 'system';
      if (this.#status === 'not_installed') this.#status = 'ready';
      return system;
    }
    this.#binaryPath = null;
    this.#source = null;
    if (this.#status === 'ready') this.#status = 'not_installed';
    return null;
  }

  // Downloads and extracts the official `ggml-org/llama.cpp` release binary into `dataDir/engines/llama-cpp/`.
  async install({ signal }: { signal?: AbortSignal } = {}) {
    if (this.#installTask) return this.#installTask;
    const ac = new AbortController();
    this.#installAbort = ac;
    const combined = signal ? AbortSignal.any([signal, ac.signal]) : ac.signal;
    this.#installTask = this.#doInstall({ signal: combined }).finally(() => {
      if (this.#installAbort === ac) this.#installAbort = null;
      this.#installTask = null;
    });
    return this.#installTask;
  }

  cancelInstall() {
    if (this.#installAbort) {
      this.#installAbort.abort();
      this.#installAbort = null;
    }
    return this.state();
  }

  async uninstall() {
    await this.stop();
    if (this.#source !== 'managed') {
      throw new ManagedEngineError(409, 'Only Sidecar-managed llama-server copies can be uninstalled here');
    }
    await rm(this.#installDir, { recursive: true, force: true });
    this.#binaryPath = null;
    this.#source = null;
    this.#version = null;
    this.#error = null;
    this.#status = 'not_installed';
    await this.#detectBinary();
    this.emit('changed');
    return this.state();
  }

  async #doInstall({ signal }) {
    const existing = await this.#detectBinary();
    if (existing) {
      this.#error = null;
      this.#progress = null;
      if (!this.#child) this.#status = 'ready';
      this.emit('changed');
      return this.state();
    }

    const parsedBase = new URL(this.#releaseApiUrl);
    const baseOrigin = parsedBase.origin;
    const allowLoopback = isLoopbackHost(parsedBase.hostname);

    this.#status = 'installing';
    this.#progress = 0;
    this.#error = null;
    this.emit('changed');

    const tmpArchive = join(this.#installDir, `download-${Date.now()}`);
    try {
      const metaRes = await fetchSafe(this.#releaseApiUrl, {
        baseOrigin, allowLoopback, timeoutMs: META_TIMEOUT_MS, signal,
        headers: { Accept: 'application/vnd.github+json' },
      });
      if (!metaRes.ok) {
        await metaRes.body?.cancel();
        throw new ManagedEngineError(502, `GitHub Releases answered with HTTP ${metaRes.status}`);
      }
      const release = await readBoundedJson(metaRes, MAX_META_BYTES);
      const asset = pickLlamaCppAsset(release.assets, this.#platform, this.#arch);
      if (!asset) {
        throw new ManagedEngineError(404, `No official llama-server binary found for ${this.#platform}/${this.#arch}`);
      }
      if (Number.isSafeInteger(asset.size) && asset.size > MAX_ARCHIVE_BYTES) {
        throw new ManagedEngineError(502, 'Engine archive exceeds maximum allowed size');
      }

      await mkdir(this.#installDir, { recursive: true, mode: 0o700 });
      const archivePath = `${tmpArchive}-${basename(asset.name)}`;
      const assetRes = await fetchSafe(asset.browser_download_url, {
        baseOrigin, allowLoopback, timeoutMs: DOWNLOAD_TIMEOUT_MS, signal,
      });
      if (!assetRes.ok || !assetRes.body) {
        await assetRes.body?.cancel();
        throw new ManagedEngineError(502, `Could not download llama-server (HTTP ${assetRes.status})`);
      }

      const total = asset.size || Number.parseInt(assetRes.headers.get('content-length') ?? '', 10) || 0;
      const hash = createHash('sha256');
      const out = createWriteStream(archivePath, { mode: 0o600 });
      const reader = assetRes.body.getReader();
      let received = 0;
      let lastPct = -1;
      try {
        for (;;) {
          if (signal?.aborted) throw new ManagedEngineError(499, 'Engine installation canceled');
          const { done, value } = await reader.read();
          if (done) break;
          const chunk = Buffer.from(value);
          received += chunk.length;
          if (received > MAX_ARCHIVE_BYTES) throw new ManagedEngineError(502, 'Engine archive exceeded size limit');
          hash.update(chunk);
          if (!out.write(chunk)) {
            await new Promise<void>((resolve, reject) => {
              out.once('drain', resolve);
              out.once('error', reject);
            });
          }
          if (total > 0) {
            const pct = Math.min(99, Math.round((99 * received) / total));
            if (pct !== lastPct) {
              lastPct = pct;
              this.#progress = pct;
              this.emit('changed');
            }
          }
        }
        await new Promise<void>((resolve, reject) => out.end(err => (err ? reject(err) : resolve())));
      } catch (e) {
        out.destroy();
        reader.cancel().catch(() => {});
        await unlink(archivePath).catch(() => {});
        throw e;
      }

      // Require a published SHA-256 digest from GitHub Releases API (`sha256:<64-hex>`) — never run an unverified binary.
      const digestMatch = typeof asset.digest === 'string' && /^sha256:([0-9a-f]{64})$/i.exec(asset.digest.trim());
      if (!digestMatch) {
        await unlink(archivePath).catch(() => {});
        throw new ManagedEngineError(502, 'Release did not publish a SHA-256 checksum; refusing unverified binary');
      }
      const actual = hash.digest('hex');
      if (actual !== digestMatch[1].toLowerCase()) {
        await unlink(archivePath).catch(() => {});
        throw new ManagedEngineError(502, 'The download did not match its published checksum and was deleted.');
      }

      const extractDir = join(this.#installDir, 'bin');
      await rm(extractDir, { recursive: true, force: true }).catch(() => {});
      await mkdir(extractDir, { recursive: true, mode: 0o700 });
      try {
        if (archivePath.toLowerCase().endsWith('.tar.gz') || archivePath.toLowerCase().endsWith('.tgz')) {
          await execFile('/usr/bin/tar', ['-xzf', archivePath, '-C', extractDir]);
        } else if (this.#platform === 'darwin') {
          await execFile('/usr/bin/ditto', ['-xk', archivePath, extractDir]);
        } else if (this.#platform === 'win32') {
          await execFile('powershell.exe', ['-NoProfile', '-Command', `Expand-Archive -LiteralPath '${archivePath.replace(/'/g, "''")}' -DestinationPath '${extractDir.replace(/'/g, "''")}' -Force`]);
        } else {
          await execFile('unzip', ['-q', '-o', archivePath, '-d', extractDir]);
        }
        if (this.#platform === 'darwin') {
          await execFile('/usr/bin/xattr', ['-cr', extractDir]).catch(() => {});
        }
      } finally {
        await unlink(archivePath).catch(() => {});
      }

      const bin = await findExecutableRecursive(extractDir, this.#binaryName);
      if (!bin) throw new ManagedEngineError(502, 'Downloaded archive did not contain llama-server');

      this.#binaryPath = bin;
      this.#source = 'managed';
      this.#version = typeof release.tag_name === 'string' ? release.tag_name : null;
      this.#progress = null;
      this.#status = 'ready';
      this.#error = null;
      this.emit('changed');
      return this.state();
    } catch (e) {
      this.#progress = null;
      this.#status = this.#binaryPath ? 'ready' : 'error';
      this.#error = e.message;
      this.emit('changed');
      throw e instanceof ManagedEngineError ? e : new ManagedEngineError(502, e.message);
    }
  }

  // Starts `llama-server` on `modelPath` (which must be a `.gguf` inside `models_dir`), or the first downloaded `.gguf`.
  async start(modelPath = null) {
    const modelsDir = this.#modelsDirFn();
    this.#availableModels = modelsDir ? await scanGgufFiles(modelsDir) : [];

    let binary = await this.#detectBinary();
    if (!binary) {
      await this.install();
      binary = this.#binaryPath;
    }

    const chosen = modelPath ? String(modelPath) : this.#availableModels[0]?.path;
    if (!chosen) {
      throw new ManagedEngineError(409, 'No downloaded GGUF model found yet. Pull a GGUF model from Discover first.');
    }
    if (!chosen.toLowerCase().endsWith('.gguf')) {
      throw new ManagedEngineError(400, 'Managed llama-server runs .gguf model files');
    }
    if (!modelsDir || !(await isInsideDir(chosen, modelsDir))) {
      throw new ManagedEngineError(400, 'Model file must be inside your downloaded models folder');
    }

    await this.stop();

    const port = await freeLoopbackPort();
    const baseUrl = `http://127.0.0.1:${port}`;
    this.#status = 'starting';
    this.#modelPath = chosen;
    this.#modelName = basename(chosen);
    this.#url = null;
    this.#error = null;
    this.emit('changed');

    const child = spawn(binary, [
      '-m', chosen,
      '--host', '127.0.0.1',
      '--port', String(port),
      '--jinja',
      '--metrics',
    ], {
      env: childEnv(this.#env),
      stdio: ['ignore', 'ignore', 'pipe'],
    });
    this.#child = child;
    let stderrTail = '';
    child.stderr?.on('data', chunk => {
      stderrTail = (stderrTail + chunk.toString('utf8')).slice(-600);
    });

    const exited = new Promise(resolve => child.once('exit', (code, signal) => resolve({ code, signal })));
    child.once('exit', (code, signal) => {
      if (this.#child !== child) return;
      const wasStopping = this.#stopping;
      this.#child = null;
      this.#url = null;
      if (!wasStopping && this.#status === 'running') {
        this.#status = 'error';
        this.#error = `llama-server exited (${signal ?? `code ${code}`})`;
      } else if (wasStopping) {
        this.#status = this.#binaryPath ? 'ready' : 'not_installed';
        this.#modelPath = null;
        this.#modelName = null;
      }
      this.emit('engines');
      this.emit('changed');
    });

    const deadline = Date.now() + START_TIMEOUT_MS;
    while (Date.now() < deadline) {
      if (this.#child !== child) {
        throw new ManagedEngineError(502, 'Managed llama-server stopped while starting');
      }
      let early = null;
      const race = await Promise.race([
        exited.then(info => { early = info; }),
        new Promise(resolve => setTimeout(resolve, HEALTH_POLL_MS)),
      ]);
      void race;
      if (early) {
        this.#child = null;
        this.#status = 'error';
        this.#error = `llama-server failed to start (${early.signal ?? `code ${early.code}`})${stderrTail ? `: ${stderrTail.trim().split('\n').pop()}` : ''}`;
        this.emit('changed');
        throw new ManagedEngineError(502, this.#error);
      }
      try {
        const res = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(1500) });
        if (res.ok) {
          this.#url = `${baseUrl}/v1`;
          this.#status = 'running';
          this.#error = null;
          this.emit('engines');
          this.emit('changed');
          return this.state();
        }
      } catch {
        // Still loading weights.
      }
    }

    await this.stop();
    this.#status = 'error';
    this.#error = 'Timed out waiting for managed llama-server to load the model';
    this.emit('changed');
    throw new ManagedEngineError(504, this.#error);
  }

  async stop() {
    const child = this.#child;
    if (!child) {
      this.#url = null;
      if (this.#status === 'running' || this.#status === 'starting') {
        this.#status = this.#binaryPath ? 'ready' : 'not_installed';
        this.#modelPath = null;
        this.#modelName = null;
        this.emit('engines');
        this.emit('changed');
      }
      return this.state();
    }
    this.#stopping = true;
    try {
      const done = new Promise(resolve => child.once('exit', resolve));
      child.kill('SIGTERM');
      const killer = setTimeout(() => child.kill('SIGKILL'), STOP_GRACE_MS);
      killer.unref();
      await done;
      clearTimeout(killer);
    } finally {
      this.#stopping = false;
      this.#child = null;
      this.#url = null;
      this.#modelPath = null;
      this.#modelName = null;
      this.#status = this.#binaryPath ? 'ready' : 'not_installed';
      this.emit('engines');
      this.emit('changed');
    }
    return this.state();
  }
}
