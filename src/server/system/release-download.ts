// One download from a GitHub release, for the managed `llama-server` and the GPU runtime's `uv`.
// It follows redirects only to GitHub's own hosts (or back to a loopback test server that stands
// in for the release API), bounds every read, and keeps a file only when its SHA-256 matches the
// digest GitHub publishes for the asset: a release without one is refused.
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { createWriteStream } from 'node:fs';
import type { WriteStream } from 'node:fs';
import { unlink } from 'node:fs/promises';

import { isLoopbackAddress } from './is-loopback-address.ts';
import { USER_AGENT } from './user-agent.ts';
import { UswarmError } from '../core/uswarm-error.ts';

// The hosts a release's metadata and assets are served from and redirected through.
const RELEASE_HOSTS = new Set([
  'api.github.com',
  'github.com',
  'objects.githubusercontent.com',
  'release-assets.githubusercontent.com',
]);
const MAX_REDIRECTS = 6;
const MAX_RELEASE_BYTES = 2 * 1024 * 1024;
const RELEASE_TIMEOUT_MS = 20_000;
const ASSET_TIMEOUT_MS = 180_000;

export class ReleaseDownloadError extends UswarmError {
  static code = 'release_download_failed' as const;

  constructor(status: number, message: string) {
    super(message, { status });
  }
}

// What a release lists for one asset, as GitHub's API names it.
export type ReleaseAsset = {
  name: string;
  browser_download_url: string;
  size?: number;
  digest?: string;
};

export type Release = { tag_name?: unknown; assets?: unknown };

// Whether a download may go to `url`: an HTTPS GitHub release host, or the origin of
// `releaseApiUrl` itself when that is a loopback server (a test standing in for GitHub).
export function isAllowedReleaseUrl(url: string, releaseApiUrl: string): boolean {
  let target: URL;
  let api: URL;
  try {
    target = new URL(url);
    api = new URL(releaseApiUrl);
  } catch {
    return false;
  }
  if (isLoopbackAddress(api.hostname)) return target.origin === api.origin;
  return target.protocol === 'https:' && RELEASE_HOSTS.has(target.hostname.toLowerCase());
}

async function fetchAllowed(url: string, releaseApiUrl: string, { timeoutMs, signal, headers = {} }: {
  timeoutMs: number; signal?: AbortSignal; headers?: Record<string, string>;
}): Promise<Response> {
  let current = url;
  for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
    if (!isAllowedReleaseUrl(current, releaseApiUrl)) {
      throw new ReleaseDownloadError(502, 'Refused a download redirect to a host that is not GitHub');
    }
    const timeout = AbortSignal.timeout(timeoutMs);
    const res = await fetch(current, {
      headers: { 'User-Agent': USER_AGENT, ...headers },
      redirect: 'manual',
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    });
    if (res.status >= 300 && res.status < 400) {
      const location = res.headers.get('location');
      await res.body?.cancel();
      if (!location) throw new ReleaseDownloadError(502, 'A download redirect named no Location');
      current = new URL(location, current).toString();
      continue;
    }
    return res;
  }
  throw new ReleaseDownloadError(502, 'Too many redirects while downloading a release');
}

// The release `releaseApiUrl` describes (GitHub's `/releases/latest` answer), read up to 2 MB.
// Reads a release API answer: JSON, bounded, from GitHub (or a loopback stand-in).
async function fetchReleaseJson(releaseApiUrl: string, signal?: AbortSignal): Promise<unknown> {
  const res = await fetchAllowed(releaseApiUrl, releaseApiUrl, {
    timeoutMs: RELEASE_TIMEOUT_MS, signal, headers: { Accept: 'application/vnd.github+json' },
  });
  if (!res.ok || !res.body) {
    await res.body?.cancel();
    throw new ReleaseDownloadError(502, `GitHub Releases answered with HTTP ${res.status}`);
  }
  const reader = res.body.getReader();
  const chunks: Buffer[] = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > MAX_RELEASE_BYTES) throw new ReleaseDownloadError(502, 'Release metadata exceeded its size limit');
      chunks.push(Buffer.from(value));
    }
  } finally {
    reader.cancel().catch(() => {});
  }
  try {
    return JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch {
    throw new ReleaseDownloadError(502, 'Release metadata was not JSON');
  }
}

// One release, from an API URL that names one (`/releases/latest`, `/releases/tags/<tag>`).
export async function fetchRelease(releaseApiUrl: string, { signal }: { signal?: AbortSignal } = {}): Promise<Release> {
  const release = await fetchReleaseJson(releaseApiUrl, signal);
  if (release && typeof release === 'object' && !Array.isArray(release)) return release as Release;
  throw new ReleaseDownloadError(502, 'Release metadata was not a JSON object');
}

// The releases an API URL lists (`/releases?per_page=N`, newest first); a URL that names one
// release gives a list of that one.
export async function fetchReleases(releaseApiUrl: string, { signal }: { signal?: AbortSignal } = {}): Promise<Release[]> {
  const answer = await fetchReleaseJson(releaseApiUrl, signal);
  const list = Array.isArray(answer) ? answer : [answer];
  return list.filter((release): release is Release => Boolean(release) && typeof release === 'object' && !Array.isArray(release));
}

// Removes what a download wrote so far. The stream opens its file in the background, so it is
// closed first: removed before it opened, the file would appear again once it did.
async function discard(out: WriteStream, path: string): Promise<void> {
  if (!out.closed) await new Promise<void>(resolve => { out.once('close', () => resolve()); out.destroy(); });
  await unlink(path).catch(() => {});
}

// Downloads `asset` to `path` and checks it against its published SHA-256 digest. Nothing is
// left at `path` unless it matched. `onProgress` gets the fraction written so far, from 0 to 1.
export async function downloadReleaseAsset(asset: ReleaseAsset, path: string, {
  releaseApiUrl, maxBytes, signal, onProgress,
}: {
  releaseApiUrl: string;
  maxBytes: number;
  signal?: AbortSignal;
  onProgress?: (fraction: number) => void;
}): Promise<void> {
  const digest = typeof asset.digest === 'string' && /^sha256:([0-9a-f]{64})$/i.exec(asset.digest.trim());
  if (!digest) {
    throw new ReleaseDownloadError(502, 'The release did not publish a SHA-256 checksum; refusing an unverified binary');
  }
  if (Number.isSafeInteger(asset.size) && asset.size > maxBytes) {
    throw new ReleaseDownloadError(502, 'The release asset exceeds its size limit');
  }
  const res = await fetchAllowed(asset.browser_download_url, releaseApiUrl, { timeoutMs: ASSET_TIMEOUT_MS, signal });
  if (!res.ok || !res.body) {
    await res.body?.cancel();
    throw new ReleaseDownloadError(502, `Could not download ${asset.name} (HTTP ${res.status})`);
  }

  const total = asset.size || Number.parseInt(res.headers.get('content-length') ?? '', 10) || 0;
  const hash = createHash('sha256');
  const out = createWriteStream(path, { mode: 0o600 });
  const reader = res.body.getReader();
  let received = 0;
  try {
    for (;;) {
      if (signal?.aborted) throw new ReleaseDownloadError(499, 'The download was canceled');
      const { done, value } = await reader.read();
      if (done) break;
      const chunk = Buffer.from(value);
      received += chunk.length;
      if (received > maxBytes) throw new ReleaseDownloadError(502, 'The release asset exceeded its size limit');
      hash.update(chunk);
      // once() rejects on 'error' and removes both listeners, so none pile up over a large file.
      if (!out.write(chunk)) await once(out, 'drain');
      if (total > 0) onProgress?.(Math.min(1, received / total));
    }
    // Closed, not only flushed, so that the file can be removed on any system.
    await new Promise<void>((resolve, reject) => {
      out.once('close', resolve);
      out.once('error', reject);
      out.end();
    });
  } catch (e) {
    reader.cancel().catch(() => {});
    await discard(out, path);
    throw e;
  }
  if (hash.digest('hex') !== digest[1].toLowerCase()) {
    await unlink(path).catch(() => {});
    throw new ReleaseDownloadError(502, 'The download did not match its published checksum and was deleted.');
  }
}

