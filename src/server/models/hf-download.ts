// Downloads from the Hugging Face hub over HTTPS, with no dependency: search, a repository's file
// listing with its digests, and the files themselves. It takes only the static files peer
// transfers take (never `.py` scripts or pickle weights), checks every redirect, verifies each LFS
// file's SHA-256, and saves into `models_dir`. The owner's token (`hf_token`), when given, goes
// only to the hub itself (huggingface.co), never to the CDN a download is redirected to. A download
// stopped with `PAUSED` as its abort reason keeps its `.part` files, and the next download of the
// same files goes on from them with an HTTP Range request; every file is still checked whole.
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, open, rename, rm, stat, unlink } from 'node:fs/promises';
import { isAbsolute, join, relative, sep } from 'node:path';

import { HUB_URL } from './hf-hub.ts';
import { isRepoId } from './hf-snapshot.ts';
import { isLoopbackAddress } from '../system/is-loopback-address.ts';
import { gitBlobSha1File, isSafeBundleFileName, isSafeGgufPartName, safeModelDirName, safeModelFileName } from '../transfer/file-safety.ts';
import { TransferError } from '../transfer/transfer-error.ts';
import { USER_AGENT } from '../system/user-agent.ts';

const TREE_TIMEOUT_MS = 15_000;
const FILE_CONNECT_TIMEOUT_MS = 30_000;
const MAX_TREE_BYTES = 2 * 1024 * 1024;
const MAX_REDIRECTS = 5;
const MAX_REPO_FILES = 256;
const MAX_METADATA_BYTES = 64 * 1024 * 1024;
const MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024;
const COMMIT_HEX = /^[0-9a-f]{40}$/;
const SHA256_HEX = /^[0-9a-f]{64}$/;
const SHARD_GGUF = /^(.+)-(\d{5})-of-(\d{5})\.gguf$/i;

// The abort reason that pauses a download: its partial files are kept to go on from.
export const PAUSED = 'paused';
const isPaused = signal => signal?.aborted && signal.reason === PAUSED;

function isPrivateHost(host) {
  const bare = host.replace(/^\[|\]$/g, '').toLowerCase();
  if (!bare || isLoopbackAddress(bare) || bare === '::' || bare === '0.0.0.0' || bare.endsWith('.local')) return true;
  if (bare.startsWith('10.') || bare.startsWith('169.254.') || bare.startsWith('0.')) return true;
  if (/^172\.(?:1[6-9]|2\d|3[01])\./.test(bare)) return true;
  if (bare.startsWith('192.168.')) return true;
  if (/^(?:fc|fd|fe[89ab])[0-9a-f]{0,2}:/.test(bare)) return true;
  return false;
}

function isAllowedDownloadUrl(targetUrl, baseOrigin, allowLoopback) {
  let parsed;
  try {
    parsed = new URL(targetUrl);
  } catch {
    return false;
  }
  if (parsed.origin === baseOrigin) return true;
  if (parsed.protocol !== 'https:') return false;
  if (!allowLoopback && isPrivateHost(parsed.hostname)) return false;
  const host = parsed.hostname.toLowerCase();
  return host === 'huggingface.co'
    || host.endsWith('.huggingface.co')
    || host.endsWith('.hf.co')
    || host.endsWith('.xethub.hf.co')
    || host.endsWith('.cloudfront.net')
    || host.endsWith('.r2.cloudflarestorage.com');
}

function isSafeHfFileName(name) {
  return isSafeBundleFileName(name) || isSafeGgufPartName(name) || /\.rad$/i.test(name);
}

function assertInside(targetPath, dir) {
  const rel = relative(dir, targetPath);
  if (!rel || rel.split(sep)[0] === '..' || isAbsolute(rel)) {
    throw new TransferError(400, 'Destination path escapes the models folder');
  }
}

// The Authorization header for a request to `url`: the owner's `token` as a bearer token when
// `url` is on the hub's own origin (`baseOrigin`, huggingface.co), and nothing for any other host a
// redirect leads to, such as the CDN, whose signed links need none.
export function hubAuthorization(url: string, baseOrigin: string, token: string | null): Record<string, string> {
  return token && new URL(url).origin === baseOrigin ? { Authorization: `Bearer ${token}` } : {};
}

// With `connectOnly`, `timeoutMs` bounds the wait for the answer's headers only, so that a large
// file may take as long as it takes to arrive; otherwise it bounds the whole request, body included.
async function fetchWithSafeRedirects(url, { baseOrigin, allowLoopback, signal, headers = {}, timeoutMs = FILE_CONNECT_TIMEOUT_MS, token = null, connectOnly = false }: { baseOrigin: string; allowLoopback: boolean; signal?: AbortSignal | null; headers?: Record<string, string>; timeoutMs?: number; token?: string | null; connectOnly?: boolean }) {
  let current = url;
  for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
    if (!isAllowedDownloadUrl(current, baseOrigin, allowLoopback)) {
      throw new TransferError(400, 'Refused redirect to untrusted download host');
    }
    const timeout = new AbortController();
    const timer = setTimeout(() => timeout.abort(new DOMException('The request timed out', 'TimeoutError')), timeoutMs);
    timer.unref();
    const combined = signal ? AbortSignal.any([signal, timeout.signal]) : timeout.signal;
    let response;
    try {
      response = await fetch(current, {
        headers: { 'User-Agent': USER_AGENT, ...headers, ...hubAuthorization(current, baseOrigin, token) },
        redirect: 'manual',
        signal: combined,
      });
    } finally {
      if (connectOnly) clearTimeout(timer);
    }
    if (response.status >= 300 && response.status < 400) {
      const loc = response.headers.get('location');
      await response.body?.cancel();
      if (!loc) throw new TransferError(502, `Hugging Face redirect (${response.status}) had no Location header`);
      current = new URL(loc, current).toString();
      continue;
    }
    return response;
  }
  throw new TransferError(502, 'Too many redirects while downloading from Hugging Face');
}

async function readBoundedJson(response, maxBytes) {
  if (!response.body) throw new TransferError(502, 'Empty response from Hugging Face');
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  try {
    while (received < maxBytes) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(Buffer.from(value));
      received += value.byteLength;
    }
    if (received >= maxBytes) throw new TransferError(502, 'Hugging Face metadata response exceeded size limit');
  } finally {
    reader.cancel().catch(() => {});
  }
  try {
    return JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch {
    throw new TransferError(502, 'Malformed JSON response from Hugging Face');
  }
}

export function validateRevision(revision) {
  if (revision === undefined || revision === null || revision === '') return 'main';
  if (typeof revision !== 'string') throw new TransferError(400, 'Revision must be "main" or a 40-character commit hash');
  const trimmed = revision.trim();
  if (trimmed === 'main' || COMMIT_HEX.test(trimmed)) return trimmed;
  throw new TransferError(400, 'Revision must be "main" or a 40-character commit hash');
}

const DISCOVER_FORMATS = new Set(['all', 'gguf', 'mlx', 'safetensors', 'lora']);
const DISCOVER_SORTS = new Set(['downloads', 'likes', 'lastModified']);

function inferHfFormat(id, tags, libraryName) {
  const lowerId = id.toLowerCase();
  const tagSet = new Set(tags.map(t => t.toLowerCase()));
  if (tagSet.has('gguf') || lowerId.includes('gguf')) return 'gguf';
  if (tagSet.has('mlx') || libraryName === 'mlx' || lowerId.startsWith('mlx-community/')) return 'mlx';
  if (tagSet.has('lora') || tagSet.has('peft')) return 'lora';
  if (tagSet.has('safetensors')) return 'safetensors';
  return 'other';
}

// Searches public models on Hugging Face using plain fetch (zero npm dependencies).
export async function searchHfModels({ query = '', format = 'all', sort = 'downloads', limit = 30, hubUrl = HUB_URL, signal = null } = {}) {
  const cleanQuery = typeof query === 'string' ? query.trim().slice(0, 128) : '';
  const cleanFormat = DISCOVER_FORMATS.has(format) ? format : 'all';
  const cleanSort = DISCOVER_SORTS.has(sort) ? sort : 'downloads';
  const cleanLimit = Math.max(1, Math.min(50, Number.isInteger(limit) ? limit : Number.parseInt(limit as unknown as string, 10) || 30));

  const base = hubUrl.replace(/\/+$/, '');
  const baseOrigin = new URL(base).origin;
  const allowLoopback = isPrivateHost(new URL(base).hostname);

  const params = new URLSearchParams({
    sort: cleanSort,
    direction: '-1',
    limit: String(cleanLimit),
  });
  if (cleanQuery) params.set('search', cleanQuery);
  if (cleanFormat === 'gguf') params.set('filter', 'gguf');
  else if (cleanFormat === 'mlx') params.set('filter', 'mlx');
  else if (cleanFormat === 'lora') params.set('filter', 'lora');
  else if (cleanFormat === 'safetensors') params.set('filter', 'safetensors');
  else if (!cleanQuery) params.set('pipeline_tag', 'text-generation');

  const res = await fetchWithSafeRedirects(`${base}/api/models?${params.toString()}`, {
    baseOrigin, allowLoopback, signal, timeoutMs: TREE_TIMEOUT_MS,
  });
  if (!res.ok) {
    await res.body?.cancel();
    throw new TransferError(502, `Hugging Face catalog search answered with HTTP ${res.status}`);
  }
  const entries = await readBoundedJson(res, MAX_TREE_BYTES);
  if (!Array.isArray(entries)) throw new TransferError(502, 'Unexpected search format from Hugging Face');

  const items = [];
  for (const entry of entries) {
    if (!entry || typeof entry.id !== 'string' || !isRepoId(entry.id) || entry.private) continue;
    const tags = Array.isArray(entry.tags) ? entry.tags.filter(t => typeof t === 'string') : [];
    const licenseTag = tags.find(t => t.startsWith('license:'));
    items.push({
      repo: entry.id,
      format: inferHfFormat(entry.id, tags, entry.library_name),
      downloads: Number.isFinite(entry.downloads) ? entry.downloads : 0,
      likes: Number.isFinite(entry.likes) ? entry.likes : 0,
      gated: entry.gated === undefined || entry.gated === null ? null : Boolean(entry.gated),
      license: licenseTag ? licenseTag.slice('license:'.length) : null,
      pipeline_tag: typeof entry.pipeline_tag === 'string' ? entry.pipeline_tag : null,
      last_modified: typeof entry.lastModified === 'string' ? entry.lastModified : null,
    });
  }
  return items;
}

// The exact commit a revision names: itself when it is one, otherwise what the hub says the branch
// or tag points at now, or null when the hub does not say.
async function resolveHfCommit(base, repo, rev, fetchOptions) {
  if (COMMIT_HEX.test(rev)) return rev;
  const metaRes = await fetchWithSafeRedirects(`${base}/api/models/${repo}/revision/${encodeURIComponent(rev)}`, fetchOptions);
  if (metaRes.status === 404) {
    await metaRes.body?.cancel();
    throw new TransferError(404, `Repository ${repo} not found on Hugging Face`);
  }
  if (metaRes.status === 401 || metaRes.status === 403) {
    await metaRes.body?.cancel();
    throw new TransferError(403, `Repository ${repo} is gated or private on Hugging Face`);
  }
  if (metaRes.ok) {
    const meta = await readBoundedJson(metaRes, MAX_TREE_BYTES);
    if (typeof meta?.sha === 'string' && COMMIT_HEX.test(meta.sha)) return meta.sha;
    return null;
  }
  await metaRes.body?.cancel();
  return null;
}

// Most pages of a recursive tree listing followed, and most files kept: far more than any model
// repository holds, and a bound on what a hub can make the node read.
const MAX_TREE_PAGES = 20;
const MAX_DIGEST_FILES = 10_000;
const GIT_OID_HEX = /^[0-9a-f]{40}$/;

// The next page of a hub listing, from its `Link: <url>; rel="next"` header, or null.
const nextPageOf = response => response.headers.get('link')?.match(/<([^>]+)>\s*;\s*rel="next"/)?.[1] ?? null;

// What Hugging Face says one file of a repository holds (listHfFileDigests).
export interface HfFileDigest {
  sha256: string | null;
  git_oid: string | null;
  size: number | null;
}

// Every file of a repository at one commit, by its path in the repository.
export interface HfFileDigests {
  commit: string;
  files: Map<string, HfFileDigest>;
}

// What Hugging Face says each file of `repo` at `revision` holds, for checking files that arrived
// another way (BitTorrent). Every file of the repository, nested ones included, by its path in the
// repository: `sha256` for a file kept in LFS (the official digest of its content), `git_oid` for
// any file (the git blob id, the SHA-1 of "blob <size>\0" and the content), and `size`. The
// revision is resolved to its commit first, so the answer describes one fixed set of files.
// Throws TransferError when the hub cannot answer; nothing is guessed.
export async function listHfFileDigests(repo, { revision = 'main', hubUrl = HUB_URL, token = null, signal = null }: { revision?: string; hubUrl?: string; token?: string | null; signal?: AbortSignal | null } = {}): Promise<HfFileDigests> {
  if (!isRepoId(repo)) throw new TransferError(400, 'Invalid Hugging Face repository id (expected org/name)');
  const rev = validateRevision(revision);
  const base = hubUrl.replace(/\/+$/, '');
  const baseOrigin = new URL(base).origin;
  const fetchOptions = { baseOrigin, allowLoopback: isPrivateHost(new URL(base).hostname), token, signal, timeoutMs: TREE_TIMEOUT_MS };
  const commit = await resolveHfCommit(base, repo, rev, fetchOptions);
  if (!commit) throw new TransferError(502, `Hugging Face did not say which commit ${repo} at ${rev} is`);

  const files = new Map<string, HfFileDigest>();
  let url = `${base}/api/models/${repo}/tree/${commit}?recursive=true`;
  for (let page = 0; url; page++) {
    if (page >= MAX_TREE_PAGES) throw new TransferError(502, `The file list of ${repo} is longer than ${MAX_TREE_PAGES} pages`);
    const res = await fetchWithSafeRedirects(url, fetchOptions);
    if (res.status === 404) {
      await res.body?.cancel();
      throw new TransferError(404, `Repository ${repo} at ${rev} not found on Hugging Face`);
    }
    if (res.status === 401 || res.status === 403) {
      await res.body?.cancel();
      throw new TransferError(403, `Repository ${repo} is gated or private on Hugging Face`);
    }
    if (!res.ok) {
      await res.body?.cancel();
      throw new TransferError(502, `Hugging Face answered with HTTP ${res.status}`);
    }
    const next = nextPageOf(res);
    const entries = await readBoundedJson(res, MAX_TREE_BYTES);
    if (!Array.isArray(entries)) throw new TransferError(502, 'Unexpected tree format from Hugging Face');
    for (const entry of entries) {
      if (!entry || entry.type !== 'file' || typeof entry.path !== 'string') continue;
      const sha256 = typeof entry.lfs?.oid === 'string' && SHA256_HEX.test(entry.lfs.oid) ? entry.lfs.oid : null;
      const gitOid = typeof entry.oid === 'string' && GIT_OID_HEX.test(entry.oid) ? entry.oid : null;
      const size = Number.isSafeInteger(entry.lfs?.size) ? entry.lfs.size : (Number.isSafeInteger(entry.size) ? entry.size : null);
      files.set(entry.path, { sha256, git_oid: gitOid, size });
      if (files.size > MAX_DIGEST_FILES) throw new TransferError(502, `${repo} lists more than ${MAX_DIGEST_FILES} files`);
    }
    if (next) {
      const resolvedNext = new URL(next, base);
      if (resolvedNext.origin !== baseOrigin) {
        throw new TransferError(502, 'Refused cross-origin file list page from Hugging Face');
      }
      url = resolvedNext.href;
    } else {
      url = null;
    }
  }
  return { commit, files };
}

// Lists safe top-level model/config/tokenizer files in a Hugging Face repository at `revision`.
export async function listHfRepoFiles(repo, { revision = 'main', hubUrl = HUB_URL, token = null, signal = null }: { revision?: string; hubUrl?: string; token?: string | null; signal?: AbortSignal | null } = {}) {
  if (!isRepoId(repo)) throw new TransferError(400, 'Invalid Hugging Face repository id (expected org/name)');
  const rev = validateRevision(revision);
  const base = hubUrl.replace(/\/+$/, '');
  const baseOrigin = new URL(base).origin;
  const allowLoopback = isPrivateHost(new URL(base).hostname);

  // Resolve exact commit SHA when revision is 'main', plus tree listing with official LFS SHA-256 OIDs.
  const commit = await resolveHfCommit(base, repo, rev, { baseOrigin, allowLoopback, signal, timeoutMs: TREE_TIMEOUT_MS, token });

  const treeRes = await fetchWithSafeRedirects(`${base}/api/models/${repo}/tree/${encodeURIComponent(commit ?? rev)}`, {
    baseOrigin, allowLoopback, signal, timeoutMs: TREE_TIMEOUT_MS, token,
  });
  if (treeRes.status === 404) {
    await treeRes.body?.cancel();
    throw new TransferError(404, `Repository ${repo} at ${rev} not found on Hugging Face`);
  }
  if (treeRes.status === 401 || treeRes.status === 403) {
    await treeRes.body?.cancel();
    throw new TransferError(403, `Repository ${repo} is gated or private on Hugging Face`);
  }
  if (!treeRes.ok) {
    await treeRes.body?.cancel();
    throw new TransferError(502, `Hugging Face answered with HTTP ${treeRes.status}`);
  }
  const entries = await readBoundedJson(treeRes, MAX_TREE_BYTES);
  if (!Array.isArray(entries)) throw new TransferError(502, 'Unexpected tree format from Hugging Face');

  const files = [];
  for (const entry of entries) {
    if (!entry || entry.type !== 'file' || typeof entry.path !== 'string') continue;
    // Top-level files only; reject subdirectories, dotfiles, scripts, and pickle checkpoints.
    if (entry.path.includes('/') || !isSafeHfFileName(entry.path)) continue;
    const size = Number.isSafeInteger(entry.lfs?.size) ? entry.lfs.size : (Number.isSafeInteger(entry.size) ? entry.size : 0);
    if (!/\.(?:safetensors|gguf|rad)$/i.test(entry.path) && size > MAX_METADATA_BYTES) continue;
    const lfsSha = typeof entry.lfs?.oid === 'string' && SHA256_HEX.test(entry.lfs.oid) ? entry.lfs.oid : null;
    const gitOid = typeof entry.oid === 'string' && GIT_OID_HEX.test(entry.oid) ? entry.oid : null;
    files.push({ name: entry.path, size, sha256: lfsSha, git_oid: gitOid });
    if (files.length >= MAX_REPO_FILES) break;
  }
  files.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));

  const ggufFiles = files.filter(f => f.name.toLowerCase().endsWith('.gguf'));
  const safetensorsFiles = files.filter(f => f.name.toLowerCase().endsWith('.safetensors'));
  const radFiles = files.filter(f => f.name.toLowerCase().endsWith('.rad'));
  const hasConfig = files.some(f => f.name === 'config.json' || f.name === 'adapter_config.json');

  let kind = 'unknown';
  if (hasConfig && safetensorsFiles.length > 0) kind = 'safetensors-bundle';
  else if (ggufFiles.length > 0) kind = 'gguf';
  else if (radFiles.length > 0) kind = 'rad';
  else if (safetensorsFiles.length === 1) kind = 'safetensors-file';

  return { repo, revision: commit ?? rev, commit, kind, files };
}

// Selects which files from `listing` to download given an optional `selectedFile` name.
// For multi-quant GGUF repos with multiple unrelated .gguf files, requires choosing one file
// so users never accidentally pull 150 GB of every quantization at once.
export function planHfDownload(listing, selectedFile = null) {
  const { files, kind } = listing;
  if (selectedFile) {
    if (!isSafeHfFileName(selectedFile)) throw new TransferError(400, 'Invalid or disallowed file name');
    const chosen = files.find(f => f.name === selectedFile);
    if (!chosen) throw new TransferError(404, `File ${selectedFile} not found in ${listing.repo}`);
    const shard = SHARD_GGUF.exec(chosen.name);
    if (shard) {
      const prefix = shard[1].toLowerCase();
      const total = Number(shard[3]);
      const group = files.filter(f => {
        const m = SHARD_GGUF.exec(f.name);
        return m && m[1].toLowerCase() === prefix && Number(m[3]) === total;
      });
      if (group.length > 1) return { mode: 'dir', format: 'gguf', files: group };
    }
    const ext = chosen.name.toLowerCase();
    const format = ext.endsWith('.rad') ? 'rad' : ext.endsWith('.safetensors') ? 'safetensors' : 'gguf';
    return { mode: 'file', format, files: [chosen] };
  }

  if (kind === 'safetensors-bundle') {
    const bundle = files.filter(f => isSafeBundleFileName(f.name));
    return { mode: 'dir', format: 'safetensors', files: bundle };
  }
  if (kind === 'gguf') {
    const ggufs = files.filter(f => f.name.toLowerCase().endsWith('.gguf'));
    if (ggufs.length === 1) return { mode: 'file', format: 'gguf', files: ggufs };
    // Check if all GGUFs belong to one split-GGUF set.
    const firstShard = SHARD_GGUF.exec(ggufs[0].name);
    if (firstShard) {
      const prefix = firstShard[1].toLowerCase();
      const total = Number(firstShard[3]);
      if (ggufs.length === total && ggufs.every(f => {
        const m = SHARD_GGUF.exec(f.name);
        return m && m[1].toLowerCase() === prefix && Number(m[3]) === total;
      })) {
        return { mode: 'dir', format: 'gguf', files: ggufs };
      }
    }
    throw new TransferError(409, `Repository ${listing.repo} holds ${ggufs.length} GGUF files; pick which quantization file to download`);
  }
  if (kind === 'rad') {
    const rads = files.filter(f => f.name.toLowerCase().endsWith('.rad'));
    if (rads.length === 1) {
      const readme = files.find(f => f.name === 'README.md');
      return readme ? { mode: 'dir', format: 'rad', files: [readme, rads[0]] } : { mode: 'file', format: 'rad', files: rads };
    }
    throw new TransferError(409, `Repository ${listing.repo} holds ${rads.length} .rad files; pick which file to download`);
  }
  if (kind === 'safetensors-file') {
    return { mode: 'file', format: 'safetensors', files: files.filter(f => f.name.toLowerCase().endsWith('.safetensors')) };
  }
  throw new TransferError(400, `Repository ${listing.repo} contains no supported GGUF, RAD, or safetensors model files`);
}

async function verifyDownloadedFile(path, entry) {
  const info = await stat(path);
  if (!info.isFile()) throw new Error(`${entry.name} is not a regular file`);
  if (entry.size > 0 && info.size !== entry.size) {
    throw new Error(`${entry.name} size mismatch (expected ${entry.size}, got ${info.size})`);
  }
  if (entry.name === 'config.json' || entry.name === 'adapter_config.json') {
    const { readFile } = await import('node:fs/promises');
    const parsed = JSON.parse(await readFile(path, 'utf8'));
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error(`${entry.name} is not a valid JSON object`);
  } else if (entry.name.toLowerCase().endsWith('.gguf')) {
    const fh = await open(path, 'r');
    try {
      const buf = Buffer.alloc(4);
      const { bytesRead } = await fh.read(buf, 0, 4, 0);
      if (bytesRead !== 4 || buf.toString('ascii') !== 'GGUF') throw new Error(`${entry.name} does not start with GGUF magic`);
    } finally {
      await fh.close();
    }
  } else if (entry.name.toLowerCase().endsWith('.safetensors')) {
    const fh = await open(path, 'r');
    try {
      if (info.size < 8) throw new Error(`${entry.name} is too short to be safetensors`);
      const lenBuf = Buffer.alloc(8);
      await fh.read(lenBuf, 0, 8, 0);
      const headerLen = Number(lenBuf.readBigUInt64LE(0));
      if (!Number.isSafeInteger(headerLen) || headerLen <= 1 || headerLen > MAX_SAFETENSORS_HEADER_BYTES || 8 + headerLen > info.size) {
        throw new Error(`${entry.name} has an invalid safetensors header`);
      }
    } finally {
      await fh.close();
    }
  }
}

// Adds the first `bytes` of the file at `path` to `hash`.
async function hashPrefix(hash, path, bytes, signal) {
  if (bytes <= 0) return;
  for await (const chunk of createReadStream(path, { start: 0, end: bytes - 1, signal })) hash.update(chunk);
}

// Downloads `url` into `targetPath`. With `resume`, a partial file already there whose SHA-256 is
// known is gone on from by an HTTP Range request (`onResumed` is told how many bytes it held); a
// server that answers the whole file instead starts it over. The SHA-256 is of the whole file either way.
async function downloadOneFile(url, targetPath, expectedSha256, { baseOrigin, allowLoopback, signal, onBytes, onResumed = (_bytes: number) => {}, token = null, expectedSize = 0, expectedGitOid = null, resume = false }) {
  let have = resume && expectedSha256 ? ((await stat(targetPath).catch(() => null))?.size ?? 0) : 0;
  if (expectedSize > 0 && have > expectedSize) have = 0;
  const hash = createHash('sha256');
  if (have > 0 && have === expectedSize) {
    await hashPrefix(hash, targetPath, have, signal);
    onResumed(have);
  } else {
    const response = await fetchWithSafeRedirects(url, { baseOrigin, allowLoopback, signal, token, connectOnly: true, headers: have > 0 ? { Range: `bytes=${have}-` } : {} });
    if (!response.ok || !response.body) {
      await response.body?.cancel();
      throw new Error(`HTTP ${response.status} downloading ${url}`);
    }
    const appending = have > 0 && response.status === 206 && response.headers.get('content-range')?.startsWith(`bytes ${have}-`);
    if (appending) {
      await hashPrefix(hash, targetPath, have, signal);
      onResumed(have);
    }
    let written = appending ? have : 0;
    const out = createWriteStream(targetPath, { mode: 0o644, flags: appending ? 'a' : 'w' });
    const reader = response.body.getReader();
    try {
      for (;;) {
        if (signal?.aborted) throw new TransferError(499, isPaused(signal) ? 'Download paused' : 'Download canceled');
        const { done, value } = await reader.read();
        if (done) break;
        const chunk = Buffer.from(value);
        written += chunk.length;
        if (expectedSize > 0 && written > expectedSize) {
          throw new Error(`Downloaded file exceeded expected size (${expectedSize} bytes)`);
        }
        hash.update(chunk);
        if (!out.write(chunk)) {
          await new Promise<void>((resolve, reject) => {
            out.once('drain', resolve);
            out.once('error', reject);
          });
        }
        onBytes(chunk.length);
      }
      await new Promise<void>((resolve, reject) => {
        out.end(err => (err ? reject(err) : resolve()));
      });
    } catch (e) {
      // Flushed, so that a pause keeps every byte that arrived.
      await new Promise<void>(resolve => out.end(() => resolve()));
      reader.cancel().catch(() => {});
      throw e;
    }
  }
  const actualSha = hash.digest('hex');
  if (expectedSha256 && actualSha !== expectedSha256) {
    throw new Error(`SHA-256 verification failed (expected ${expectedSha256.slice(0, 12)}…, got ${actualSha.slice(0, 12)}…)`);
  }
  if (!expectedSha256 && expectedGitOid) {
    const actualOid = await gitBlobSha1File(targetPath);
    if (actualOid !== expectedGitOid) {
      throw new Error(`Git blob verification failed (expected ${expectedGitOid.slice(0, 12)}…, got ${actualOid.slice(0, 12)}…)`);
    }
  }
  return actualSha;
}

// Executes a verified Hugging Face HTTPS download into `modelsDir`, reporting progress via callbacks.
export async function executeHfDownload({ repo, revision, selectedFile, listing: preListing = null, plan: prePlan = null, modelsDir, hubUrl = HUB_URL, token = null, signal, onMeta, onProgress, onResumed = (_bytes: number) => {}, onStage }) {
  const listing = preListing ?? await listHfRepoFiles(repo, { revision, hubUrl, token, signal });
  const plan = prePlan ?? planHfDownload(listing, selectedFile);
  const totalBytes = plan.files.reduce((sum, f) => sum + f.size, 0);
  await mkdir(modelsDir, { recursive: true });

  const base = hubUrl.replace(/\/+$/, '');
  const baseOrigin = new URL(base).origin;
  const allowLoopback = isPrivateHost(new URL(base).hostname);
  const revForUrl = listing.commit ?? listing.revision;

  if (plan.mode === 'file') {
    const [entry] = plan.files;
    const nameHint = entry.name.toLowerCase().endsWith('.gguf') ? entry.name : repo;
    const shaHint = entry.sha256 ?? listing.commit ?? 'hf000000';
    const dest = join(modelsDir, safeModelFileName(nameHint, shaHint, plan.format));
    assertInside(dest, modelsDir);
    const partPath = `${dest}.part`;
    onMeta({ format: plan.format, kind: 'file', totalBytes, filesTotal: 1, revision: listing.commit ? `${repo.toLowerCase()}@${listing.commit}` : null, partPath });

    try {
      const fileUrl = `${base}/${repo}/resolve/${encodeURIComponent(revForUrl)}/${encodeURIComponent(entry.name)}`;
      await downloadOneFile(fileUrl, partPath, entry.sha256, { baseOrigin, allowLoopback, signal, onBytes: onProgress, onResumed, token, expectedSize: entry.size, expectedGitOid: entry.git_oid ?? null, resume: true });
      onStage('verifying');
      await verifyDownloadedFile(partPath, entry);
      await rename(partPath, dest);
      return dest;
    } catch (e) {
      if (!isPaused(signal)) await unlink(partPath).catch(() => {});
      throw e;
    }
  }

  const destDir = join(modelsDir, safeModelDirName(repo, listing.commit ? `hf@${listing.commit}` : 'hf'));
  assertInside(destDir, modelsDir);
  const partDir = `${destDir}.part`;
  onMeta({ format: plan.format, kind: 'dir', totalBytes, filesTotal: plan.files.length, revision: listing.commit ? `${repo.toLowerCase()}@${listing.commit}` : null, partPath: partDir });
  // A folder left by a paused download is gone on from; each file in it is checked whole again.
  await mkdir(partDir, { recursive: true });

  try {
    for (const entry of plan.files) {
      if (signal?.aborted) throw new TransferError(499, 'Download canceled');
      const target = join(partDir, entry.name);
      assertInside(target, partDir);
      const fileUrl = `${base}/${repo}/resolve/${encodeURIComponent(revForUrl)}/${encodeURIComponent(entry.name)}`;
      await downloadOneFile(fileUrl, target, entry.sha256, { baseOrigin, allowLoopback, signal, onBytes: onProgress, onResumed, token, expectedSize: entry.size, expectedGitOid: entry.git_oid ?? null, resume: true });
    }
    onStage('verifying');
    for (const entry of plan.files) {
      const target = join(partDir, entry.name);
      await verifyDownloadedFile(target, entry);
    }
    await rm(destDir, { recursive: true, force: true }).catch(() => {});
    await rename(partDir, destDir);
    return destDir;
  } catch (e) {
    if (!isPaused(signal)) await rm(partDir, { recursive: true, force: true }).catch(() => {});
    throw e;
  }
}
