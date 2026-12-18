// Unsigned-safe GitHub Releases auto-updater for macOS builds.
//
// macOS's built-in Squirrel.Mac refuses to apply updates unless both the running app and the
// new release are signed with a paid Apple Developer ID certificate. This module implements
// the exact same GitHub Releases feed flow (`latest-mac.yml` + `.zip`) with strict HTTPS host
// allowlisting and cryptographic SHA-512 verification against `latest-mac.yml`, then swaps the
// `.app` bundle atomically after the current process exits and relaunches it.
import { createHash, createPublicKey, verify as cryptoVerify } from 'node:crypto';
import { execFile as execFileCb, spawn } from 'node:child_process';
import { constants as fsConstants, createWriteStream } from 'node:fs';
import { access, mkdir, readdir, rename, rm, stat, unlink } from 'node:fs/promises';
import { basename, dirname, join } from 'node:path';
import { promisify } from 'node:util';

import { JSON_SCHEMA, load } from 'js-yaml';
import { envOf } from '../../server/config/env.ts';
import { isLoopbackAddress } from '../../server/system/is-loopback-address.ts';
import { USER_AGENT } from '../../server/system/user-agent.ts';

const execFile = promisify(execFileCb);

const GITHUB_RELEASE_BASE = 'https://github.com/bradAGI/uswarm/releases/latest/download';
export const GITHUB_RELEASES_PAGE = 'https://github.com/bradAGI/uswarm/releases/latest';
const MAX_FEED_BYTES = 256 * 1024;
const MAX_REDIRECTS = 6;
const FEED_TIMEOUT_MS = 15_000;
const DOWNLOAD_TIMEOUT_MS = 60_000;
const SAFE_ZIP_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.zip$/i;
const BASE64_SHA512 = /^[A-Za-z0-9+/]{86}==$/;

// Verifies an optional offline Ed25519 signature over `latest-mac.yml` bytes when a pinned
// signing public key is configured (`publicKeyPem` or `USWARM_RELEASE_PUBLIC_KEY_PEM`).
// Without a pinned key, update integrity relies on GitHub HTTPS and the manifest's SHA-512 only.
export function verifyReleaseManifestSignature(manifestText, signatureBase64, publicKeyPem) {
  if (typeof manifestText !== 'string' || typeof signatureBase64 !== 'string' || typeof publicKeyPem !== 'string') {
    return false;
  }
  const cleanSig = signatureBase64.trim();
  if (!cleanSig) return false;
  try {
    const pubKey = createPublicKey(publicKeyPem);
    const sigBuf = Buffer.from(cleanSig, 'base64');
    if (sigBuf.length !== 64) return false;
    return cryptoVerify(null, Buffer.from(manifestText, 'utf8'), pubKey, sigBuf);
  } catch {
    return false;
  }
}

export function isAllowedReleaseUrl(targetUrl, baseOrigin, allowLoopback = false) {
  let parsed;
  try {
    parsed = new URL(targetUrl);
  } catch {
    return false;
  }
  if (parsed.origin === baseOrigin && (allowLoopback || parsed.protocol === 'https:')) return true;
  if (parsed.protocol !== 'https:') return false;
  const host = parsed.hostname.toLowerCase();
  return host === 'github.com'
    || host === 'objects.githubusercontent.com'
    || host === 'release-assets.githubusercontent.com'
    || host === 'github-releases.githubusercontent.com'
    || host.endsWith('.githubusercontent.com');
}

// Compares two semver strings (`v3.1.0`, `3.2.0-rc.1`). Returns > 0 if `a > b`, < 0 if `a < b`, 0 if equal.
export function compareVersions(a, b) {
  const parse = raw => {
    const clean = String(raw ?? '').trim().replace(/^v/i, '');
    const [core, pre = ''] = clean.split('-', 2);
    const parts = core.split('.').map(n => Number.parseInt(n, 10));
    if (parts.length < 2 || parts.some(n => !Number.isInteger(n) || n < 0)) return null;
    while (parts.length < 3) parts.push(0);
    return { parts: parts.slice(0, 3), pre };
  };
  const left = parse(a);
  const right = parse(b);
  if (!left || !right) return 0;
  for (let i = 0; i < 3; i++) {
    if (left.parts[i] !== right.parts[i]) return left.parts[i] - right.parts[i];
  }
  if (!left.pre && !right.pre) return 0;
  if (!left.pre) return 1;
  if (!right.pre) return -1;
  return left.pre.localeCompare(right.pre, undefined, { numeric: true });
}

// Extracts the `.app` bundle path from an executable path like `/Applications/uSwarm.app/Contents/MacOS/uSwarm`.
export function bundlePathOf(execPath) {
  if (typeof execPath !== 'string') return null;
  const idx = execPath.indexOf('.app/Contents/MacOS/');
  if (idx < 0) return null;
  return execPath.slice(0, idx + 4);
}

// True only when `appPath` is a real writable `.app` bundle (not a mounted read-only DMG or AppTranslocation path).
export async function isWritableAppBundle(appPath) {
  if (!appPath || !appPath.endsWith('.app')) return false;
  if (appPath.startsWith('/Volumes/') || appPath.includes('/AppTranslocation/')) return false;
  try {
    await access(appPath, fsConstants.W_OK);
    await access(dirname(appPath), fsConstants.W_OK);
    return true;
  } catch {
    return false;
  }
}

// What `latest-mac.yml` may hold; every field is checked before it is used.
interface MacFeedDocument {
  version?: unknown;
  path?: unknown;
  sha512?: unknown;
  files?: unknown;
}

// Parses `electron-builder`'s `latest-mac.yml` and picks the `.zip` asset matching `arch`.
export function parseMacFeed(yamlText, arch: string = process.arch) {
  const doc = load(yamlText, { schema: JSON_SCHEMA }) as MacFeedDocument | null;
  if (!doc || typeof doc !== 'object' || typeof doc.version !== 'string') {
    throw new Error('Invalid latest-mac.yml feed');
  }
  const files = Array.isArray(doc.files) ? doc.files : [];
  const zips = files.filter(f => f && typeof f.url === 'string' && SAFE_ZIP_NAME.test(f.url) && BASE64_SHA512.test(f.sha512 ?? ''));
  const archTag = arch === 'arm64' ? 'arm64' : 'x64';
  const chosen = zips.find(f => f.url.toLowerCase().includes(archTag))
    ?? zips.find(f => !f.url.toLowerCase().includes(arch === 'arm64' ? 'x64' : 'arm64'))
    ?? (typeof doc.path === 'string' && SAFE_ZIP_NAME.test(doc.path) && typeof doc.sha512 === 'string' && BASE64_SHA512.test(doc.sha512)
      ? { url: doc.path, sha512: doc.sha512, size: null }
      : null);
  if (!chosen) throw new Error(`No matching macOS ${archTag} zip asset in latest-mac.yml`);
  return {
    version: doc.version.trim(),
    file: chosen.url,
    sha512: chosen.sha512,
    size: Number.isSafeInteger(chosen.size) && chosen.size > 0 ? chosen.size : null,
  };
}

async function fetchSafe(url, { baseOrigin, allowLoopback, signal, timeoutMs }) {
  let current = url;
  for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
    if (!isAllowedReleaseUrl(current, baseOrigin, allowLoopback)) {
      throw new Error('Refused update redirect to untrusted host');
    }
    const timeout = AbortSignal.timeout(timeoutMs);
    const combined = signal ? AbortSignal.any([signal, timeout]) : timeout;
    const res = await fetch(current, {
      headers: { 'User-Agent': USER_AGENT },
      redirect: 'manual',
      signal: combined,
    });
    if (res.status >= 300 && res.status < 400) {
      const loc = res.headers.get('location');
      await res.body?.cancel();
      if (!loc) throw new Error('Redirect missing Location header');
      current = new URL(loc, current).toString();
      continue;
    }
    return res;
  }
  throw new Error('Too many redirects while fetching release');
}

async function readBoundedText(response, maxBytes) {
  if (!response.body) throw new Error('Empty update feed response');
  const reader = response.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) throw new Error('Update feed exceeded maximum size');
      chunks.push(Buffer.from(value));
    }
  } finally {
    reader.cancel().catch(() => {});
  }
  return Buffer.concat(chunks).toString('utf8');
}

// Checks `latest-mac.yml`, and if a newer version exists, downloads & SHA-512-verifies the `.zip` into `cacheDir`.
// What checkAndDownloadMacUpdate is given: the version running, where to look and keep the
// download, and what to call as it goes.
export interface MacUpdateCheckOptions {
  currentVersion: string;
  arch?: string;
  feedBase?: string;
  cacheDir: string;
  publicKeyPem?: string | null;
  onChecking?: () => void;
  onDownloading?: (version: string) => void;
  onProgress?: (pct: number) => void;
  signal?: AbortSignal;
}

export async function checkAndDownloadMacUpdate({
  currentVersion,
  arch = process.arch,
  feedBase = GITHUB_RELEASE_BASE,
  cacheDir,
  publicKeyPem = envOf('RELEASE_PUBLIC_KEY_PEM') || null,
  onChecking,
  onDownloading,
  onProgress,
  signal,
}: MacUpdateCheckOptions) {
  const base = feedBase.replace(/\/+$/, '');
  const parsedBase = new URL(base);
  const baseOrigin = parsedBase.origin;
  const allowLoopback = isLoopbackAddress(parsedBase.hostname);

  onChecking?.();
  const feedRes = await fetchSafe(`${base}/latest-mac.yml`, { baseOrigin, allowLoopback, signal, timeoutMs: FEED_TIMEOUT_MS });
  if (feedRes.status === 404) {
    await feedRes.body?.cancel();
    return { available: false, version: currentVersion };
  }
  if (!feedRes.ok) {
    await feedRes.body?.cancel();
    throw new Error(`Update feed answered with HTTP ${feedRes.status}`);
  }
  const feedText = await readBoundedText(feedRes, MAX_FEED_BYTES);
  if (publicKeyPem) {
    const sigRes = await fetchSafe(`${base}/latest-mac.yml.sig`, { baseOrigin, allowLoopback, signal, timeoutMs: FEED_TIMEOUT_MS });
    if (!sigRes.ok) {
      await sigRes.body?.cancel();
      throw new Error(`Missing release manifest signature (HTTP ${sigRes.status})`);
    }
    const sigText = await readBoundedText(sigRes, 4096);
    if (!verifyReleaseManifestSignature(feedText, sigText, publicKeyPem)) {
      throw new Error('Release manifest Ed25519 signature verification failed');
    }
  }
  const feed = parseMacFeed(feedText, arch);
  if (compareVersions(feed.version, currentVersion) <= 0) {
    return { available: false, version: currentVersion };
  }

  await mkdir(cacheDir, { recursive: true, mode: 0o700 });
  const zipPath = join(cacheDir, feed.file);
  const partPath = `${zipPath}.part`;

  // Reuse an already-downloaded zip if its SHA-512 still matches.
  try {
    const info = await stat(zipPath);
    if (info.isFile() && (!feed.size || info.size === feed.size)) {
      const { createReadStream } = await import('node:fs');
      const hash = createHash('sha512');
      for await (const chunk of createReadStream(zipPath)) hash.update(chunk);
      if (hash.digest('base64') === feed.sha512) {
        return { available: true, version: feed.version, zipPath, sha512: feed.sha512, signatureVerified: Boolean(publicKeyPem) };
      }
    }
  } catch {
    // Not cached yet; download fresh.
  }

  onDownloading?.(feed.version);
  const assetRes = await fetchSafe(`${base}/${encodeURIComponent(feed.file)}`, {
    baseOrigin, allowLoopback, signal, timeoutMs: DOWNLOAD_TIMEOUT_MS,
  });
  if (!assetRes.ok || !assetRes.body) {
    await assetRes.body?.cancel();
    throw new Error(`Release asset answered with HTTP ${assetRes.status}`);
  }

  const totalBytes = feed.size ?? (Number.parseInt(assetRes.headers.get('content-length') ?? '', 10) || 0);
  const hash = createHash('sha512');
  const out = createWriteStream(partPath, { mode: 0o600 });
  const reader = assetRes.body.getReader();
  let received = 0;
  let lastPct = -1;

  try {
    for (;;) {
      if (signal?.aborted) throw new Error('Update download canceled');
      const { done, value } = await reader.read();
      if (done) break;
      const chunk = Buffer.from(value);
      hash.update(chunk);
      received += chunk.length;
      if (!out.write(chunk)) {
        await new Promise<void>((resolve, reject) => {
          out.once('drain', resolve);
          out.once('error', reject);
        });
      }
      if (totalBytes > 0) {
        const pct = Math.min(100, Math.round((100 * received) / totalBytes));
        if (pct !== lastPct) {
          lastPct = pct;
          onProgress?.(pct);
        }
      }
    }
    await new Promise<void>((resolve, reject) => out.end(err => (err ? reject(err) : resolve())));
  } catch (e) {
    out.destroy();
    reader.cancel().catch(() => {});
    await unlink(partPath).catch(() => {});
    throw e;
  }

  if (feed.size && received !== feed.size) {
    await unlink(partPath).catch(() => {});
    throw new Error(`Update size mismatch (expected ${feed.size}, got ${received})`);
  }
  const actualSha = hash.digest('base64');
  if (actualSha !== feed.sha512) {
    await unlink(partPath).catch(() => {});
    throw new Error('Update SHA-512 verification failed');
  }
  await rename(partPath, zipPath);
  return { available: true, version: feed.version, zipPath, sha512: actualSha, signatureVerified: Boolean(publicKeyPem) };
}

// Detached Node script that waits for the parent Electron PID to exit, swaps the `.app` atomically,
// removes the old backup + staging files, and relaunches the updated app.
const SWAP_SCRIPT = `
const { renameSync, rmSync } = require('node:fs');
const { execFileSync } = require('node:child_process');
const [parentPidStr, targetApp, newApp, stageDir, zipPath, shouldRelaunch] = process.argv.slice(1);
const parentPid = Number(parentPidStr);
const backupApp = targetApp + '.prev-' + Date.now();
function alive(pid) {
  try { process.kill(pid, 0); return true; } catch { return false; }
}
const deadline = Date.now() + 20000;
const timer = setInterval(() => {
  if (alive(parentPid) && Date.now() < deadline) return;
  clearInterval(timer);
  try {
    renameSync(targetApp, backupApp);
    try {
      try {
        renameSync(newApp, targetApp);
      } catch (moveErr) {
        if (moveErr.code !== 'EXDEV') throw moveErr;
        execFileSync('/usr/bin/ditto', [newApp, targetApp]);
      }
    } catch (err) {
      rmSync(targetApp, { recursive: true, force: true });
      renameSync(backupApp, targetApp);
      throw err;
    }
    rmSync(backupApp, { recursive: true, force: true });
    rmSync(stageDir, { recursive: true, force: true });
    rmSync(zipPath, { force: true });
    if (shouldRelaunch === '1') {
      const cleanEnv = { ...process.env };
      delete cleanEnv.ELECTRON_RUN_AS_NODE;
      execFileSync('/usr/bin/open', ['-n', targetApp], { env: cleanEnv, stdio: 'ignore' });
    }
  } catch (err) {
    console.error('[uswarm-updater] swap failed:', err);
  }
  process.exit(0);
}, 150);
`;

// Extracts a verified `.zip` and schedules an atomic bundle swap on exit.
// Only clears `com.apple.quarantine` when `signatureVerified` is true (offline Ed25519 manifest verified).
export async function applyMacUpdateAndRelaunch({ zipPath, appPath, pid = process.pid, relaunch = true, signatureVerified = false }) {
  const stageDir = join(dirname(zipPath), `stage-${Date.now()}`);
  await rm(stageDir, { recursive: true, force: true }).catch(() => {});
  await mkdir(stageDir, { recursive: true, mode: 0o700 });
  try {
    await execFile('/usr/bin/ditto', ['-xk', zipPath, stageDir]);
    const entries = await readdir(stageDir);
    const appName = entries.find(name => name.endsWith('.app'));
    if (!appName) throw new Error('Update archive contained no .app bundle');
    const extractedApp = join(stageDir, appName);
    await access(join(extractedApp, 'Contents', 'Info.plist'), fsConstants.R_OK);
    await access(join(extractedApp, 'Contents', 'MacOS', basename(appPath, '.app')), fsConstants.X_OK);
    if (signatureVerified) {
      await execFile('/usr/bin/xattr', ['-cr', extractedApp]).catch(() => {});
    }
    const helper = spawn(process.execPath, ['-e', SWAP_SCRIPT, String(pid), appPath, extractedApp, stageDir, zipPath, relaunch ? '1' : '0'], {
      detached: true,
      stdio: 'ignore',
      env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' },
    });
    helper.unref();
  } catch (e) {
    await rm(stageDir, { recursive: true, force: true }).catch(() => {});
    throw e;
  }
}
