// Per-layer .safetensors shard planner & selective downloader for multi-peer pipelines.
// Allows each helper peer to download ONLY config.json + the .safetensors shards covering
// its assigned layer slice [startLayer, endLayer), cutting disk & download size by 50–75%.

import { createWriteStream } from 'node:fs';
import { mkdir, readdir, readFile, realpath, rename, rm, stat, statfs, writeFile } from 'node:fs/promises';
import { basename, join, resolve } from 'node:path';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import type { ReadableStream as WebReadableStream } from 'node:stream/web';
import { isRepoId } from '../models/hf-snapshot.ts';
import { blocksOfSublayers } from './cluster/model-dir.ts';
import { gitBlobSha1File, isSafeBundleFileName, sha256File } from '../transfer/file-safety.ts';
import { USER_AGENT } from '../system/user-agent.ts';

// A repository shards are fetched from: owner and name, each as Hugging Face allows it, so that no
// `..` segment turns the download URL into another path on the hub.
const isShardRepo = repo => isRepoId(repo) && repo.includes('/');

const HF_ORIGIN = 'https://huggingface.co';
const TOKENIZER_FILES = [
  'tokenizer.json',
  'tokenizer_config.json',
  'special_tokens_map.json',
  'vocab.json',
  'merges.txt',
  'tokenizer.model',
  'tiktoken.model',
  'tekken.json',
  'chat_template.jinja',
  'generation_config.json',
];

function isSafeFilename(name) {
  return typeof name === 'string' && isSafeBundleFileName(name);
}

function parseLayerIndex(tensorKey) {
  // Matches `model.layers.14.*`, `language_model.model.layers.14.*`, `transformer.h.14.*`, `layers.14.*`
  const m = /(?:^|\.)(?:layers|h)\.(\d+)\./.exec(tensorKey);
  return m ? Number(m[1]) : null;
}

// Pure helper: whether tensor key `key` is needed by a stage owning decoder blocks `[startLayer, endLayer)`.
export function tensorNeededForStage(key: string, { startLayer, endLayer, numLayers, tieWordEmbeddings = false, hasMtp = false, sublayerBlocks = null }: { startLayer: number; endLayer: number; numLayers: number; tieWordEmbeddings?: boolean; hasMtp?: boolean; sublayerBlocks?: number[] | null }) {
  const isFirst = startLayer === 0;
  const isLast = endLayer >= numLayers;
  const needEmbed = isFirst || (isLast && (tieWordEmbeddings || hasMtp));
  const low = key.toLowerCase();
  // Skip vision-only tower shards on text-only pipeline splits (e.g. Kimi K2.5, Qwen4 Vision, Mistral 5 Pixtral).
  if (
    low.startsWith('vision_tower.')
    || low.startsWith('visual.')
    || low.startsWith('model.visual.')
    || low.startsWith('vision_model.')
    || low.startsWith('vision_encoder.')
    || low.startsWith('patch_merger.')
    || low.startsWith('pre_mm_projector_norm.')
    || low.startsWith('mm_embeddings.vision_encoder.')
    || low.startsWith('mm_embeddings.patch_merger.')
    || low.startsWith('mm_embeddings.pre_mm_projector_norm.')
    || low.startsWith('mm_embeddings.vision_language_projection.')
    || low.includes('.image_tokens_fake_quantizer')
  ) {
    return false;
  }
  // Native MTP head weights (`mtp.*` for Qwen3.5/Qwen4/GLM-4.5+, `mtp_*` for Mistral 5) belong exclusively on the last stage.
  if (low.startsWith('mtp.') || low.startsWith('mtp_')) return isLast;
  const rawIdx = parseLayerIndex(key);
  if (rawIdx !== null) {
    const layerIdx = sublayerBlocks && rawIdx < sublayerBlocks.length ? sublayerBlocks[rawIdx] : rawIdx;
    return layerIdx >= startLayer && layerIdx < endLayer;
  }
  if (low.includes('embed_tokens') || low.includes('wte') || low === 'tok_embeddings.weight' || low === 'mm_embeddings.tok_embeddings.weight') {
    return needEmbed;
  }
  if (
    low.includes('lm_head')
    || low === 'output.weight'
    || low === 'norm.weight'
    || low === 'wide_residual_readout.read_logit'
    || low.endsWith('.norm.weight')
    || low.endsWith('.norm.bias')
    || low.includes('hyper_connection_mixer')
    || low.includes('ln_f')
  ) {
    return isLast;
  }
  // Small global metadata / rotary tensors: include on first/last stage if present.
  return isFirst || isLast;
}

// Pure function: given `weight_map` from `model.safetensors.index.json` (or Mistral's
// `consolidated.safetensors.index.json`), returns ONLY the shard filenames required by a stage
// owning layers `[startLayer, endLayer)`.
export function shardsForLayerRange(indexData, { startLayer, endLayer, numLayers, tieWordEmbeddings = false, hybridLayerPattern = null }) {
  const weightMap = indexData?.weight_map;
  if (!weightMap || typeof weightMap !== 'object') {
    return { shards: ['model.safetensors'], totalShards: 1, savedRatio: 0 };
  }
  const hasMtp = Object.keys(weightMap).some(k => {
    const low = k.toLowerCase();
    return low.startsWith('mtp.') || low.startsWith('mtp_');
  });
  const sublayerBlocks = typeof hybridLayerPattern === 'string' && hybridLayerPattern.length > 0 ? blocksOfSublayers(hybridLayerPattern) : null;
  const allShards = new Set<string>();
  const needed = new Set<string>();

  for (const [key, shard] of Object.entries(weightMap as Record<string, string>)) {
    if (!isSafeFilename(shard)) continue;
    allShards.add(shard);
    if (tensorNeededForStage(key, { startLayer, endLayer, numLayers, tieWordEmbeddings, hasMtp, sublayerBlocks })) {
      needed.add(shard);
    }
  }

  const totalShards = Math.max(1, allShards.size);
  const shards = [...needed].sort();
  const savedRatio = Number(((totalShards - shards.length) / totalShards).toFixed(3));
  return { shards, totalShards, savedRatio };
}

async function existsNonEmpty(path) {
  try {
    const st = await stat(path);
    return st.isFile() && st.size > 0;
  } catch {
    return false;
  }
}

async function readHybridPattern(dir: string): Promise<string | null> {
  for (const name of ['config.json', 'params.json']) {
    try {
      const cfg = JSON.parse(await readFile(join(dir, name), 'utf8'));
      const pat = cfg?.hybrid_layer_pattern ?? cfg?.text_config?.hybrid_layer_pattern;
      if (typeof pat === 'string' && pat.length > 0) return pat;
    } catch {}
  }
  return null;
}

// Fast local-only check: returns true if `dir` already contains every `.safetensors` shard
// needed for `[startLayer, endLayer)` (or a local Range-sliced stage bundle, or single-file model).
export async function hasAllStageShards({ dir, startLayer, endLayer, numLayers, tieWordEmbeddings = false }) {
  if (!dir) return false;
  const slicedFile = join(dir, `stage-${startLayer}-${endLayer}.safetensors`);
  if (await existsNonEmpty(slicedFile)) return true;
  let idxPath = join(dir, 'model.safetensors.index.json');
  if (!(await existsNonEmpty(idxPath))) {
    idxPath = join(dir, 'consolidated.safetensors.index.json');
    if (!(await existsNonEmpty(idxPath))) return true;
  }
  try {
    const indexData = JSON.parse(await readFile(idxPath, 'utf8'));
    const hybridLayerPattern = await readHybridPattern(dir);
    const { shards } = shardsForLayerRange(indexData, { startLayer, endLayer, numLayers, tieWordEmbeddings, hybridLayerPattern });
    if (!shards.length) return true;
    const checks = await Promise.all(shards.map(f => existsNonEmpty(join(dir, f))));
    return checks.every(Boolean);
  } catch {
    return false;
  }
}

// Downloads `url` to `destPath` through `<destPath>.part`, resuming a partial file by HTTP Range.
// The file takes its own name only once `verify(partPath)` resolves; a file that fails it is
// deleted, so the next start downloads it again from the beginning rather than resuming bad bytes.
async function downloadFileResumable(url, destPath, { fetchFn = fetch, signal = null, token = null, expectedBytes = 0, onBytes = null, verify = null }: { fetchFn?: typeof fetch; signal?: AbortSignal | null; token?: string | null; expectedBytes?: number; onBytes?: ((delta: number, total: number, resumed: boolean) => void) | null; verify?: ((partPath: string) => Promise<void>) | null } = {}) {
  const promote = async (partPath: string) => {
    if (verify) {
      try {
        await verify(partPath);
      } catch (err) {
        await rm(partPath, { force: true }).catch(() => {});
        throw err;
      }
    }
    await rename(partPath, destPath);
  };
  const headers: Record<string, string> = { 'user-agent': USER_AGENT };
  if (token) headers.authorization = `Bearer ${token}`;
  // Deterministic `.part` path so closing/reopening the app resumes seamlessly via HTTP Range!
  const partPath = `${destPath}.part`;
  let existingBytes = 0;
  try {
    const st = await stat(partPath);
    if (st.isFile() && st.size > 0) existingBytes = st.size;
  } catch {}
  // If we already have the exact full file on disk from a prior interrupted run, promote immediately!
  if (existingBytes > 0 && expectedBytes > 0 && existingBytes === expectedBytes) {
    await promote(partPath);
    if (onBytes) onBytes(existingBytes, expectedBytes, true);
    return true;
  }
  if (existingBytes > 0 && expectedBytes > 0 && existingBytes > expectedBytes) {
    // Oversized/stale partial file: start clean.
    await rm(partPath, { force: true }).catch(() => {});
    existingBytes = 0;
  }

  const reqHeaders = existingBytes > 0 ? { ...headers, range: `bytes=${existingBytes}-` } : headers;
  let res = await fetchFn(url, { headers: reqHeaders, redirect: 'follow', signal });
  if (res.status === 416 && existingBytes > 0) {
    // Range Not Satisfiable: check if `.part` already matches server size, else restart from 0.
    const cr = res.headers?.get?.('content-range') || '';
    const m = /\/(\d+)$/.exec(cr);
    const totalFrom416 = m ? Number(m[1]) : expectedBytes;
    if (totalFrom416 > 0 && existingBytes === totalFrom416) {
      await promote(partPath);
      if (onBytes) onBytes(existingBytes, totalFrom416, true);
      return true;
    }
    await rm(partPath, { force: true }).catch(() => {});
    existingBytes = 0;
    res = await fetchFn(url, { headers, redirect: 'follow', signal });
  }
  if (!res.ok) {
    if (res.status === 404) return false;
    throw new Error(`Shard download HTTP ${res.status} for ${basename(destPath)}`);
  }

  const resuming = res.status === 206 && existingBytes > 0;
  const contentLength = Number(res.headers?.get?.('content-length') || 0);
  let totalBytes = expectedBytes;
  if (resuming) {
    const cr = res.headers?.get?.('content-range') || '';
    const m = /\/(\d+)$/.exec(cr);
    if (m) totalBytes = Number(m[1]);
    else if (contentLength > 0) totalBytes = existingBytes + contentLength;
    if (onBytes) onBytes(existingBytes, totalBytes, true);
  } else {
    existingBytes = 0;
    if (contentLength > 0) totalBytes = contentLength;
    if (onBytes && totalBytes > 0) onBytes(0, totalBytes, false);
  }

  const bodyStream = Readable.fromWeb(res.body as WebReadableStream);
  const outStream = createWriteStream(partPath, { flags: resuming ? 'a' : 'w' });
  const pipeOpts = signal ? { signal } : undefined;
  if (onBytes) {
    const meter = new Transform({
      transform(chunk, _enc, cb) {
        onBytes(chunk.byteLength, 0, false);
        cb(null, chunk);
      },
    });
    await (pipeOpts ? pipeline(bodyStream, meter, outStream, pipeOpts) : pipeline(bodyStream, meter, outStream));
  } else {
    await (pipeOpts ? pipeline(bodyStream, outStream, pipeOpts) : pipeline(bodyStream, outStream));
  }
  const written = existingBytes + outStream.bytesWritten;
  // Never promote a truncated file — keep `.part` intact so next run resumes cleanly!
  if (totalBytes > 0 && written < totalBytes) {
    throw new Error(`Incomplete shard download for ${basename(destPath)} (${written}/${totalBytes} bytes)`);
  }
  await promote(partPath);
  return true;
}

// What Hugging Face says each file of `repo` at `revision` holds: the SHA-256 of a file kept in LFS
// (every weights shard) and the git blob id of any file, by path. A helper downloads what a head
// names, so nothing it downloads is taken on the head's word or the transfer's: every file is held
// to this list, and when the hub does not give it, nothing is downloaded.
const MAX_DIGEST_PAGES = 20;
const SHA256_HEX = /^[0-9a-f]{64}$/;
const GIT_OID_HEX = /^[0-9a-f]{40}$/;

// Resolves a floating revision like `main` to its exact 40-hex Hugging Face commit SHA so
// cached snapshots never mix files from different commits. Falls back to `revision` when
// already a 40-hex commit or if a mock hub does not expose `/revision/`.
export async function resolveShardRevision({ origin = HF_ORIGIN, repo, revision = 'main', fetchFn = fetch, signal = null, token = null }) {
  if (!isShardRepo(repo)) throw new Error(`Invalid Hugging Face repository id: ${repo}`);
  if (GIT_OID_HEX.test(revision)) return revision;
  const base = origin.replace(/\/$/, '');
  const headers: Record<string, string> = { 'user-agent': USER_AGENT };
  if (token) headers.authorization = `Bearer ${token}`;
  try {
    const res = await fetchFn(`${base}/api/models/${repo}/revision/${encodeURIComponent(revision)}`, { headers, redirect: 'follow', signal });
    if (!res.ok) {
      await res.body?.cancel?.().catch?.(() => {});
      return revision;
    }
    const data = await res.json().catch(() => null);
    if (typeof data?.sha === 'string' && GIT_OID_HEX.test(data.sha)) return data.sha;
  } catch {}
  return revision;
}

async function listShardDigests({ origin, repo, revision, fetchFn, signal, token }) {
  const headers: Record<string, string> = { 'user-agent': USER_AGENT };
  if (token) headers.authorization = `Bearer ${token}`;
  const base = origin.replace(/\/$/, '');
  const digests = new Map<string, { sha256: string | null; gitOid: string | null; size: number }>();
  let url = `${base}/api/models/${repo}/tree/${encodeURIComponent(revision)}?recursive=true`;
  for (let page = 0; url; page++) {
    if (page >= MAX_DIGEST_PAGES) throw new Error(`The file list of ${repo} is longer than ${MAX_DIGEST_PAGES} pages`);
    const res = await fetchFn(url, { headers, redirect: 'follow', signal });
    if (!res.ok) {
      await res.body?.cancel?.().catch?.(() => {});
      throw new Error(`Hugging Face did not list the files of ${repo}@${revision} (HTTP ${res.status}), so no shard is downloaded unchecked`);
    }
    const entries = await res.json().catch(() => null);
    if (!Array.isArray(entries)) throw new Error(`Hugging Face's file list of ${repo}@${revision} is not a list`);
    for (const entry of entries) {
      if (!entry || entry.type !== 'file' || typeof entry.path !== 'string') continue;
      const size = Number.isSafeInteger(entry.lfs?.size) ? entry.lfs.size : (Number.isSafeInteger(entry.size) ? entry.size : 0);
      digests.set(entry.path, {
        sha256: typeof entry.lfs?.oid === 'string' && SHA256_HEX.test(entry.lfs.oid) ? entry.lfs.oid : null,
        gitOid: typeof entry.oid === 'string' && GIT_OID_HEX.test(entry.oid) ? entry.oid : null,
        size,
      });
    }
    const next = res.headers?.get?.('link')?.match(/<([^>]+)>\s*;\s*rel="next"/)?.[1];
    if (next) {
      const resolvedNext = new URL(next, base);
      if (resolvedNext.origin !== new URL(base).origin) {
        throw new Error(`Refused cross-origin file list page while reading ${repo}@${revision}`);
      }
      url = resolvedNext.href;
    } else {
      url = null;
    }
  }
  return digests;
}

// A check of a downloaded file against what the hub lists for `path`: its SHA-256 where it has one
// (always so for weights), else its git blob id. A file the hub does not list, or weights with no
// SHA-256, are refused.
function verifierFor(digests: Map<string, { sha256: string | null; gitOid: string | null }>, path: string) {
  return async (partPath: string) => {
    const listed = digests.get(path);
    if (listed?.sha256) {
      const actual = await sha256File(partPath);
      if (actual !== listed.sha256) throw new Error(`SHA-256 of ${path} does not match Hugging Face's (expected ${listed.sha256.slice(0, 12)}…, got ${actual.slice(0, 12)}…)`);
      return;
    }
    if (path.endsWith('.safetensors')) throw new Error(`Hugging Face lists no SHA-256 for ${path}, so it is not used`);
    if (listed?.gitOid) {
      const actual = await gitBlobSha1File(partPath);
      if (actual !== listed.gitOid) throw new Error(`${path} does not match Hugging Face's copy (git blob ${listed.gitOid.slice(0, 12)}…, got ${actual.slice(0, 12)}…)`);
      return;
    }
    throw new Error(`Hugging Face does not list ${path}, so it is not used`);
  };
}

// A `models--<org>--<name>` folder in the models folder is the pools' own cache only when it holds
// this file, written when a shard download made the folder. The models folder may be (or hold) a
// Hugging Face cache, whose folders have the same names: those are the owner's, and neither the
// disk cap nor clearing the shard cache may delete them. (`pipeline-shards/` is always the pools'.)
export const POOL_SHARDS_MARKER = '.uswarm-pool-shards';

// Makes `dir`, a snapshot folder shards are downloaded into, and marks the `models--` folder that
// holds it as the pools' when this download is what made it.
async function makeShardDir(dir: string) {
  const snapshot = /[\\/](models--[^\\/]+)[\\/]snapshots[\\/][^\\/]+$/.exec(dir);
  const repoDir = snapshot ? dir.slice(0, snapshot.index + 1 + snapshot[1].length) : null;
  const madeHere = repoDir !== null && !(await stat(repoDir).then(() => true, () => false));
  await mkdir(dir, { recursive: true });
  if (madeHere) await writeFile(join(repoDir, POOL_SHARDS_MARKER), 'Layer shards a µSwarm GPU Pool downloaded; cleared with its shard cache.\n');
}

// Whether a `models--` folder holds the pools' marker.
const markedForPools = (folder: string) => stat(join(folder, POOL_SHARDS_MARKER)).then(info => info.isFile(), () => false);

// Downloads ONLY `config.json` + `model.safetensors.index.json` (~50 KB) into `targetDir` so Head
// can inspect layer count & total model size and plan VRAM-safe splits BEFORE downloading any shards!
export async function ensureModelMetadata({
  repo,
  revision = 'main',
  targetDir,
  fetchFn = fetch,
  signal = null,
  token = null,
  origin = HF_ORIGIN,
}) {
  if (!isShardRepo(repo)) {
    throw new Error(`Invalid Hugging Face repository id: ${repo}`);
  }
  const dir = resolve(targetDir);
  await makeShardDir(dir);
  // Remove stale `.part-*` fragments left behind by killed processes (>10 min old).
  try {
    const now = Date.now();
    for (const name of await readdir(dir)) {
      if (!name.includes('.part-')) continue;
      const p = join(dir, name);
      const st = await stat(p).catch(() => null);
      if (st?.isFile() && now - st.mtimeMs > 10 * 60 * 1000) await rm(p, { force: true }).catch(() => {});
    }
  } catch {}
  const baseUrl = `${origin.replace(/\/$/, '')}/${repo}/resolve/${encodeURIComponent(revision)}`;
  let listed: Promise<Map<string, { sha256: string | null; gitOid: string | null; size: number }>> | null = null;
  const digests = () => (listed ??= listShardDigests({ origin, repo, revision, fetchFn, signal, token }));
  const checked = async (path: string) => ({ verify: verifierFor(await digests(), path) });

  const cfgPath = join(dir, 'config.json');
  const paramsPath = join(dir, 'params.json');
  if (!(await existsNonEmpty(cfgPath)) && !(await existsNonEmpty(paramsPath))) {
    const map = await digests();
    if (map.has('config.json')) {
      const ok = await downloadFileResumable(`${baseUrl}/config.json`, cfgPath, { fetchFn, signal, token, verify: verifierFor(map, 'config.json') });
      if (!ok) throw new Error(`Missing config.json in ${repo}@${revision}`);
    } else if (map.has('params.json')) {
      const ok = await downloadFileResumable(`${baseUrl}/params.json`, paramsPath, { fetchFn, signal, token, verify: verifierFor(map, 'params.json') });
      if (!ok) throw new Error(`Missing params.json in ${repo}@${revision}`);
    } else {
      throw new Error(`Missing config.json or params.json in ${repo}@${revision}`);
    }
  }
  const idxPath = join(dir, 'model.safetensors.index.json');
  const consolidatedIdxPath = join(dir, 'consolidated.safetensors.index.json');
  if (!(await existsNonEmpty(idxPath)) && !(await existsNonEmpty(consolidatedIdxPath))) {
    const map = await digests();
    if (map.has('model.safetensors.index.json')) {
      await downloadFileResumable(`${baseUrl}/model.safetensors.index.json`, idxPath, { fetchFn, signal, token, verify: verifierFor(map, 'model.safetensors.index.json') });
    } else if (map.has('consolidated.safetensors.index.json')) {
      await downloadFileResumable(`${baseUrl}/consolidated.safetensors.index.json`, consolidatedIdxPath, { fetchFn, signal, token, verify: verifierFor(map, 'consolidated.safetensors.index.json') });
    }
  }
  return { dir, repo, revision };
}

// Ensures a stage's local snapshot directory has `config.json`, optional tokenizer files (Stage 0),
// and ONLY the `.safetensors` shards needed for `[startLayer, endLayer)`.
export async function ensureStageShards({
  repo,
  revision = 'main',
  targetDir,
  startLayer,
  endLayer,
  extraRanges = [],
  numLayers,
  tieWordEmbeddings = false,
  includeTokenizer = false,
  indexData = null,
  fetchFn = fetch,
  signal = null,
  token = null,
  origin = HF_ORIGIN,
  concurrency = 2,
  onProgress = null,
}) {
  if (!isShardRepo(repo)) {
    throw new Error(`Invalid Hugging Face repository id: ${repo}`);
  }
  const dir = resolve(targetDir);
  await makeShardDir(dir);
  // Remove ONLY legacy random `.part-<timestamp>-*` fragments; KEEP deterministic `.part` files for instant resume!
  try {
    const now = Date.now();
    for (const name of await readdir(dir)) {
      if (!name.includes('.part-')) continue;
      const p = join(dir, name);
      const st = await stat(p).catch(() => null);
      if (st?.isFile() && now - st.mtimeMs > 10 * 60 * 1000) await rm(p, { force: true }).catch(() => {});
    }
  } catch {}
  const baseUrl = `${origin.replace(/\/$/, '')}/${repo}/resolve/${encodeURIComponent(revision)}`;
  // Asked once, and only when something is to be downloaded.
  let listed: Promise<Map<string, { sha256: string | null; gitOid: string | null; size: number }>> | null = null;
  const digests = () => (listed ??= listShardDigests({ origin, repo, revision, fetchFn, signal, token }));
  const checked = async (path: string) => ({ verify: verifierFor(await digests(), path) });

  const downloaded = [];
  let skipped = 0;

  // 1. Ensure config.json or Mistral's params.json
  const cfgPath = join(dir, 'config.json');
  const paramsPath = join(dir, 'params.json');
  if (!(await existsNonEmpty(cfgPath)) && !(await existsNonEmpty(paramsPath))) {
    const map = await digests();
    if (map.has('config.json')) {
      const ok = await downloadFileResumable(`${baseUrl}/config.json`, cfgPath, { fetchFn, signal, token, verify: verifierFor(map, 'config.json') });
      if (!ok) throw new Error(`Missing config.json in ${repo}@${revision}`);
      downloaded.push('config.json');
    } else if (map.has('params.json')) {
      const ok = await downloadFileResumable(`${baseUrl}/params.json`, paramsPath, { fetchFn, signal, token, verify: verifierFor(map, 'params.json') });
      if (!ok) throw new Error(`Missing params.json in ${repo}@${revision}`);
      downloaded.push('params.json');
    } else {
      throw new Error(`Missing config.json or params.json in ${repo}@${revision}`);
    }
  } else {
    skipped++;
  }
  const hybridLayerPattern = await readHybridPattern(dir);

  // 2. Determine minimal shard list from model.safetensors.index.json or consolidated.safetensors.index.json
  let resolvedIndex = indexData;
  const idxPath = join(dir, 'model.safetensors.index.json');
  const consolidatedIdxPath = join(dir, 'consolidated.safetensors.index.json');
  if (!resolvedIndex) {
    if (!(await existsNonEmpty(idxPath)) && !(await existsNonEmpty(consolidatedIdxPath))) {
      const map = await digests();
      if (map.has('model.safetensors.index.json')) {
        const ok = await downloadFileResumable(`${baseUrl}/model.safetensors.index.json`, idxPath, { fetchFn, signal, token, verify: verifierFor(map, 'model.safetensors.index.json') });
        if (ok) downloaded.push('model.safetensors.index.json');
      } else if (map.has('consolidated.safetensors.index.json')) {
        const ok = await downloadFileResumable(`${baseUrl}/consolidated.safetensors.index.json`, consolidatedIdxPath, { fetchFn, signal, token, verify: verifierFor(map, 'consolidated.safetensors.index.json') });
        if (ok) downloaded.push('consolidated.safetensors.index.json');
      }
    } else {
      skipped++;
    }
    const activeIdx = (await existsNonEmpty(idxPath)) ? idxPath : (await existsNonEmpty(consolidatedIdxPath)) ? consolidatedIdxPath : null;
    if (activeIdx) {
      resolvedIndex = JSON.parse(await readFile(activeIdx, 'utf8'));
    }
  }

  const plan = shardsForLayerRange(resolvedIndex, { startLayer, endLayer, numLayers, tieWordEmbeddings, hybridLayerPattern });
  const mergedShards = new Set(plan.shards.filter(isSafeFilename));
  for (const extra of Array.isArray(extraRanges) ? extraRanges : []) {
    if (!extra || typeof extra !== 'object') continue;
    const ep = shardsForLayerRange(resolvedIndex, {
      startLayer: Number(extra.start_layer ?? extra.startLayer ?? 0),
      endLayer: Number(extra.end_layer ?? extra.endLayer ?? 0),
      numLayers,
      tieWordEmbeddings,
      hybridLayerPattern,
    });
    for (const s of ep.shards) if (isSafeFilename(s)) mergedShards.add(s);
  }
  const safePlanShards = [...mergedShards].sort();

  // 3a. For scattered multi-shard checkpoints (e.g. Mistral 5 lexicographically sorted shards where
  // Head + Tail or a helper stage would otherwise pull 38-200 GB of shards for only ~4-20 GB of
  // weights), fetch ONLY each shard's tiny header + exact tensor byte ranges via HTTP Range and
  // write one `stage-{s}-{e}.safetensors` bundle per layer range.
  const sliceRanges: Array<{ startLayer: number; endLayer: number }> = [
    { startLayer, endLayer },
    ...(Array.isArray(extraRanges) ? extraRanges : [])
      .filter(extra => extra && typeof extra === 'object')
      .map(extra => ({
        startLayer: Number(extra.start_layer ?? extra.startLayer ?? 0),
        endLayer: Number(extra.end_layer ?? extra.endLayer ?? 0),
      })),
  ];
  const canRangeSlice = Boolean(
    hybridLayerPattern
    && resolvedIndex?.weight_map
    && safePlanShards.length >= 1
  );
  if (canRangeSlice) {
    const slicedChecks = await Promise.all(
      sliceRanges.map(r => existsNonEmpty(join(dir, `stage-${r.startLayer}-${r.endLayer}.safetensors`))),
    );
    if (slicedChecks.every(Boolean)) {
      skipped += safePlanShards.length;
      return finishStageDownload({ dir, plan, downloaded, skipped, includeTokenizer, baseUrl, fetchFn, signal, token, checked });
    }
    const slicedNames = await tryRangeSlicedRanges({
      dir,
      sliceRanges,
      baseUrl,
      resolvedIndex,
      numLayers,
      tieWordEmbeddings,
      hybridLayerPattern,
      safePlanShards,
      digests,
      fetchFn,
      signal,
      token,
      onProgress,
    });
    if (slicedNames) {
      downloaded.push(...slicedNames);
      return finishStageDownload({ dir, plan, downloaded, skipped, includeTokenizer, baseUrl, fetchFn, signal, token, checked });
    }
  }

  // 3. Download ONLY missing shards for this stage's layer slice(s) with upfront exact size & ETA!
  const missingShards = [];
  let alreadyCompleteBytes = 0;
  for (const shard of safePlanShards) {
    const dest = join(dir, shard);
    try {
      const st = await stat(dest);
      if (st.isFile() && st.size > 0) {
        skipped++;
        alreadyCompleteBytes += st.size;
        continue;
      }
    } catch {}
    missingShards.push(shard);
  }

  // Pre-download free disk space check against the planned missing shard bytes.
  if (missingShards.length > 0) {
    const digestMap = await digests();
    let plannedBytes = 0;
    for (const shard of missingShards) {
      plannedBytes += digestMap.get(shard)?.size ?? 0;
    }
    if (plannedBytes > 0) {
      const fsInfo = await statfs(dir).catch(() => null);
      if (fsInfo) {
        const availBytes = Number(fsInfo.bavail) * Number(fsInfo.bsize);
        if (Number.isFinite(availBytes) && availBytes > 0 && plannedBytes > availBytes) {
          throw new Error(`Not enough free disk space for ${repo} shards (need ${(plannedBytes / (1024 ** 3)).toFixed(1)} GB, ${(availBytes / (1024 ** 3)).toFixed(1)} GB free)`);
        }
      }
    }
  }

  const totalFiles = safePlanShards.length;
  let doneFiles = totalFiles - missingShards.length;
  let bytesDone = alreadyCompleteBytes;
  let bytesTransferred = 0; // Fresh bytes downloaded this session (for accurate live bps/ETA even when resuming!)
  let bytesTotal = alreadyCompleteBytes;
  const knownSizes = new Map();
  const preCredited = new Map();
  // Fast parallel HEAD preflight (~150 ms) + local `.part` scan so total bytes, resumed %, and ETA are exact from second 0!
  if (missingShards.length > 0 && onProgress) {
    const headers: Record<string, string> = { 'user-agent': USER_AGENT };
    if (token) headers.authorization = `Bearer ${token}`;
    await Promise.all(missingShards.map(async shard => {
      try {
        const res = await fetchFn(`${baseUrl}/${shard}`, { method: 'HEAD', headers, redirect: 'follow', signal });
        const len = Number(res.headers?.get?.('content-length') || 0);
        if (len > 0) {
          knownSizes.set(shard, len);
          bytesTotal += len;
        }
      } catch {}
      try {
        const st = await stat(join(dir, `${shard}.part`));
        if (st.isFile() && st.size > 0) {
          const cap = knownSizes.get(shard) || st.size;
          const credited = Math.min(st.size, cap);
          preCredited.set(shard, credited);
          bytesDone += credited;
        }
      } catch {}
    }));
  }
  const startedAt = Date.now();
  let lastEmit = 0;
  const activeFiles = new Set();

  const emitProgress = (force = false) => {
    if (!onProgress) return;
    const now = Date.now();
    if (!force && now - lastEmit < 250) return;
    lastEmit = now;
    const elapsedSec = Math.max(0.2, (now - startedAt) / 1000);
    onProgress({
      done_files: doneFiles,
      total_files: totalFiles,
      bytes_done: bytesDone,
      bytes_total: bytesTotal,
      bps: Math.round(bytesTransferred / elapsedSec),
      current_file: [...activeFiles][0] ?? null,
    });
  };

  if (missingShards.length > 0) {
    emitProgress(true);
    let cursor = 0;
    const workers = Math.max(1, Math.min(Number(concurrency) || 2, missingShards.length));
    await Promise.all(Array.from({ length: workers }, async () => {
      for (;;) {
        const idx = cursor++;
        if (idx >= missingShards.length) return;
        const shard = missingShards[idx];
        const dest = join(dir, shard);
        activeFiles.add(shard);
        emitProgress(false);
        const alreadyCounted = knownSizes.has(shard);
        const pre = preCredited.get(shard) || 0;
        let resumedHandled = false;
        try {
          const ok = await downloadFileResumable(`${baseUrl}/${shard}`, dest, {
            fetchFn,
            signal,
            token,
            expectedBytes: knownSizes.get(shard) || 0,
            ...await checked(shard),
            onBytes(delta, total, isResumedCredit) {
              if (isResumedCredit) {
                resumedHandled = true;
                const diff = delta - pre;
                if (diff !== 0) bytesDone = Math.max(0, bytesDone + diff);
              } else {
                if (pre > 0 && !resumedHandled) {
                  // Server ignored Range and restarted from 0: back out pre-credited `.part` bytes.
                  resumedHandled = true;
                  bytesDone = Math.max(0, bytesDone - pre);
                }
                if (delta > 0) {
                  bytesDone += delta;
                  bytesTransferred += delta;
                }
              }
              if (total > 0 && !alreadyCounted) bytesTotal += total;
              emitProgress(false);
            },
          });
          if (!ok) throw new Error(`Missing required shard ${shard} in ${repo}@${revision}`);
          downloaded.push(shard);
          doneFiles++;
        } finally {
          activeFiles.delete(shard);
          emitProgress(true);
        }
      }
    }));
  }

  return finishStageDownload({ dir, plan, downloaded, skipped, includeTokenizer, baseUrl, fetchFn, signal, token, checked });
}

async function finishStageDownload({ dir, plan, downloaded, skipped, includeTokenizer, baseUrl, fetchFn, signal, token, checked }) {
  // 4. Optional tokenizer files on Stage 0 in parallel (skip any 404s since models use different formats).
  if (includeTokenizer) {
    await Promise.all(TOKENIZER_FILES.map(async tf => {
      const dest = join(dir, tf);
      if (await existsNonEmpty(dest)) {
        skipped++;
        return;
      }
      let ok = await downloadFileResumable(`${baseUrl}/${tf}`, dest, { fetchFn, signal, token, ...await checked(tf) });
      if (!ok && tf === 'chat_template.jinja') {
        ok = await downloadFileResumable(`${baseUrl}/tokenizer-compat/${tf}`, dest, { fetchFn, signal, token, ...await checked(`tokenizer-compat/${tf}`) });
      }
      if (ok) downloaded.push(tf);
    }));
  }

  return {
    dir,
    shards: plan.shards,
    totalShards: plan.totalShards,
    savedRatio: plan.savedRatio,
    downloaded,
    skipped,
  };
}

const MAX_REMOTE_SAFETENSORS_HEADER = 32 * 1024 * 1024;
const RANGE_MERGE_GAP_BYTES = 64 * 1024;
const RANGE_CHUNK_BYTES = 32 * 1024 * 1024;

async function fetchRangeBytes(url: string, start: number, endInclusive: number, expectedTotalSize: number, { fetchFn, signal, token }) {
  const headers: Record<string, string> = { 'user-agent': USER_AGENT, range: `bytes=${start}-${endInclusive}` };
  if (token) headers.authorization = `Bearer ${token}`;
  const res = await fetchFn(url, { headers, redirect: 'follow', signal });
  if (res.status !== 206) {
    await res.body?.cancel?.().catch?.(() => {});
    return null;
  }
  if (expectedTotalSize > 0) {
    const cr = res.headers?.get?.('content-range') || '';
    const m = /\/(\d+)$/.exec(cr);
    if (!m || Number(m[1]) !== expectedTotalSize) {
      await res.body?.cancel?.().catch?.(() => {});
      throw new Error(`Content-Range total size mismatch for ${basename(url)} (expected ${expectedTotalSize}, got ${cr})`);
    }
  }
  const buf = Buffer.from(await res.arrayBuffer());
  if (buf.length !== endInclusive - start + 1) {
    throw new Error(`Short Range response for ${basename(url)}: got ${buf.length}, expected ${endInclusive - start + 1}`);
  }
  return buf;
}

async function fetchRemoteSafetensorsHeader(url: string, expectedTotalSize: number, opts) {
  const probeEnd = expectedTotalSize > 0 ? Math.min(expectedTotalSize - 1, 131_071) : 131_071;
  const first = await fetchRangeBytes(url, 0, probeEnd, expectedTotalSize, opts);
  if (!first || first.length < 8) return null;
  const headerLen = Number(first.readBigUInt64LE(0));
  if (!Number.isSafeInteger(headerLen) || headerLen <= 1 || headerLen > MAX_REMOTE_SAFETENSORS_HEADER) return null;
  const dataOffset = 8 + headerLen;
  let headerBuf: Buffer;
  if (first.length >= dataOffset) {
    headerBuf = first.subarray(8, dataOffset);
  } else {
    const rest = await fetchRangeBytes(url, first.length, dataOffset - 1, expectedTotalSize, opts);
    if (!rest) return null;
    headerBuf = Buffer.concat([first.subarray(8), rest]);
  }
  const parsed = JSON.parse(headerBuf.toString('utf8'));
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
  return { dataOffset, tensors: parsed as Record<string, any> };
}

// Downloads ONLY the needed tensors of each `[startLayer, endLayer)` range via HTTP Range from
// remote safetensors shards and writes valid local `stage-{start}-{end}.safetensors` bundles.
// Returns the written filenames when range-slicing succeeded, or null to fall back to full shards.
async function tryRangeSlicedRanges({
  dir,
  sliceRanges,
  baseUrl,
  resolvedIndex,
  numLayers,
  tieWordEmbeddings,
  hybridLayerPattern,
  safePlanShards,
  digests,
  fetchFn,
  signal,
  token,
  onProgress,
}): Promise<string[] | null> {
  // If all full shards are already local on disk, skip remote slicing entirely.
  const localChecks = await Promise.all(safePlanShards.map(s => existsNonEmpty(join(dir, s))));
  if (localChecks.every(Boolean)) return null;

  const weightMap = resolvedIndex.weight_map as Record<string, string>;
  const hasMtp = Object.keys(weightMap).some(k => {
    const low = k.toLowerCase();
    return low.startsWith('mtp.') || low.startsWith('mtp_');
  });
  const sublayerBlocks = blocksOfSublayers(hybridLayerPattern);

  // Plan tensors per range; only slice ranges whose `stage-{s}-{e}.safetensors` is not already present.
  const digestMap = await digests();
  const opts = { fetchFn, signal, token };
  const headerCache = new Map<string, { shardSize: number; url: string; dataOffset: number; tensors: Record<string, any> }>();
  const uniqueTouchedShards = new Set<string>();
  let totalNeededBytes = 0;

  type TensorSlice = { name: string; dtype: string; shape: number[]; begin: number; end: number };
  type ShardPlanEntry = { shard: string; url: string; shardSize: number; dataOffset: number; tensors: TensorSlice[] };
  type RangePlan = { startLayer: number; endLayer: number; slicedName: string; slicedDest: string; neededBytes: number; entries: ShardPlanEntry[] };
  const pendingPlans: RangePlan[] = [];
  let alreadyDoneFiles = 0;

  for (const r of sliceRanges) {
    const slicedName = `stage-${r.startLayer}-${r.endLayer}.safetensors`;
    const slicedDest = join(dir, slicedName);
    if (await existsNonEmpty(slicedDest)) {
      alreadyDoneFiles++;
      continue;
    }
    const keysByShard = new Map<string, string[]>();
    for (const [key, shard] of Object.entries(weightMap)) {
      if (!isSafeFilename(shard)) continue;
      if (!tensorNeededForStage(key, { startLayer: r.startLayer, endLayer: r.endLayer, numLayers, tieWordEmbeddings, hasMtp, sublayerBlocks })) continue;
      if (!keysByShard.has(shard)) keysByShard.set(shard, []);
      keysByShard.get(shard)!.push(key);
    }
    if (keysByShard.size < 1) return null;

    let rangeNeededBytes = 0;
    const entries: ShardPlanEntry[] = [];
    for (const [shard, keys] of [...keysByShard.entries()].sort(([a], [b]) => a.localeCompare(b))) {
      uniqueTouchedShards.add(shard);
      let cached = headerCache.get(shard);
      if (!cached) {
        const listed = digestMap.get(shard);
        const shardSize = listed?.size ?? 0;
        if (!listed?.sha256 || shardSize <= 0) return null;
        const url = `${baseUrl}/${shard}`;
        const hdr = await fetchRemoteSafetensorsHeader(url, shardSize, opts);
        if (!hdr) return null;
        cached = { shardSize, url, dataOffset: hdr.dataOffset, tensors: hdr.tensors };
        headerCache.set(shard, cached);
      }
      const shardTensors: TensorSlice[] = [];
      for (const name of keys) {
        const meta = cached.tensors[name];
        if (!meta || !Array.isArray(meta.data_offsets) || meta.data_offsets.length !== 2) return null;
        const [begin, end] = meta.data_offsets;
        if (!Number.isSafeInteger(begin) || !Number.isSafeInteger(end) || end < begin) return null;
        rangeNeededBytes += end - begin;
        shardTensors.push({ name, dtype: meta.dtype, shape: meta.shape, begin, end });
      }
      shardTensors.sort((a, b) => a.begin - b.begin);
      entries.push({ shard, url: cached.url, shardSize: cached.shardSize, dataOffset: cached.dataOffset, tensors: shardTensors });
    }
    totalNeededBytes += rangeNeededBytes;
    pendingPlans.push({ startLayer: r.startLayer, endLayer: r.endLayer, slicedName, slicedDest, neededBytes: rangeNeededBytes, entries });
  }

  let totalShardBytes = 0;
  for (const shard of uniqueTouchedShards) {
    totalShardBytes += headerCache.get(shard)?.shardSize ?? 0;
  }

  // Only slice if we save at least 35% vs downloading the full shards.
  if (totalNeededBytes <= 0 || totalShardBytes <= 0 || totalNeededBytes >= totalShardBytes * 0.65) return null;

  // Check free disk space against the sliced output size.
  const fsInfo = await statfs(dir).catch(() => null);
  if (fsInfo) {
    const availBytes = Number(fsInfo.bavail) * Number(fsInfo.bsize);
    if (Number.isFinite(availBytes) && availBytes > 0 && totalNeededBytes + 64 * 1024 * 1024 > availBytes) {
      throw new Error(`Not enough free disk space for sliced stage (need ${(totalNeededBytes / (1024 ** 3)).toFixed(1)} GB, ${(availBytes / (1024 ** 3)).toFixed(1)} GB free)`);
    }
  }

  const startedAt = Date.now();
  let bytesDone = 0;
  let doneFiles = alreadyDoneFiles;
  const totalFiles = sliceRanges.length;
  let lastEmit = 0;
  const emit = (currentFile: string, force = false) => {
    if (!onProgress) return;
    const now = Date.now();
    if (!force && now - lastEmit < 250) return;
    lastEmit = now;
    const elapsedSec = Math.max(0.2, (now - startedAt) / 1000);
    onProgress({
      done_files: doneFiles,
      total_files: totalFiles,
      bytes_done: bytesDone,
      bytes_total: totalNeededBytes,
      bps: Math.round(bytesDone / elapsedSec),
      current_file: currentFile,
    });
  };

  const writtenNames: string[] = [];
  for (const rp of pendingPlans) {
    // Build deterministic output safetensors header in the exact order tensors will be written.
    const outHeader: Record<string, any> = { __metadata__: { format: 'pt', uswarm_stage: `${rp.startLayer}-${rp.endLayer}` } };
    let outOffset = 0;
    for (const entry of rp.entries) {
      for (const t of entry.tensors) {
        const len = t.end - t.begin;
        outHeader[t.name] = { dtype: t.dtype, shape: t.shape, data_offsets: [outOffset, outOffset + len] };
        outOffset += len;
      }
    }
    const headerJson = Buffer.from(JSON.stringify(outHeader), 'utf8');
    const lenPrefix = Buffer.alloc(8);
    lenPrefix.writeBigUInt64LE(BigInt(headerJson.length), 0);

    const partPath = `${rp.slicedDest}.part`;
    const out = createWriteStream(partPath);
    let streamErr: Error | null = null;
    out.on('error', err => { streamErr = err; });
    const writeBuf = (buf: Buffer) => {
      if (streamErr) return Promise.reject(streamErr);
      if (out.write(buf)) return Promise.resolve();
      return new Promise<void>((res, rej) => {
        const onDrain = () => { out.off('error', onErr); res(); };
        const onErr = (err: Error) => { out.off('drain', onDrain); rej(err); };
        out.once('drain', onDrain);
        out.once('error', onErr);
      });
    };

    try {
      await writeBuf(lenPrefix);
      await writeBuf(headerJson);
      emit(`${rp.slicedName} ← ${rp.entries[0].shard}`, true);

      for (const entry of rp.entries) {
        // Group sorted tensors into bounded contiguous Range spans (<= RANGE_CHUNK_BYTES each).
        const groups: { spanStart: number; spanEnd: number; items: TensorSlice[] }[] = [];
        for (const t of entry.tensors) {
          if (t.end === t.begin) continue;
          const last = groups[groups.length - 1];
          if (last && t.begin - last.spanEnd <= RANGE_MERGE_GAP_BYTES && t.end - last.spanStart <= RANGE_CHUNK_BYTES) {
            last.spanEnd = Math.max(last.spanEnd, t.end);
            last.items.push(t);
          } else {
            groups.push({ spanStart: t.begin, spanEnd: t.end, items: [t] });
          }
        }
        for (const grp of groups) {
          const spanLen = grp.spanEnd - grp.spanStart;
          if (spanLen <= RANGE_CHUNK_BYTES) {
            const buf = await fetchRangeBytes(entry.url, entry.dataOffset + grp.spanStart, entry.dataOffset + grp.spanEnd - 1, entry.shardSize, opts);
            if (!buf) throw new Error(`Remote shard ${entry.shard} rejected Range request`);
            for (const t of grp.items) {
              await writeBuf(buf.subarray(t.begin - grp.spanStart, t.end - grp.spanStart));
              bytesDone += t.end - t.begin;
            }
            emit(`${rp.slicedName} ← ${entry.shard}`, false);
          } else {
            // Single giant tensor (> 32 MiB, e.g. tok_embeddings): stream in RANGE_CHUNK_BYTES slices.
            for (const t of grp.items) {
              for (let pos = t.begin; pos < t.end; pos += RANGE_CHUNK_BYTES) {
                const endPos = Math.min(t.end, pos + RANGE_CHUNK_BYTES);
                const buf = await fetchRangeBytes(entry.url, entry.dataOffset + pos, entry.dataOffset + endPos - 1, entry.shardSize, opts);
                if (!buf) throw new Error(`Remote shard ${entry.shard} rejected Range request`);
                await writeBuf(buf);
                bytesDone += endPos - pos;
                emit(`${rp.slicedName} ← ${entry.shard}`, false);
              }
            }
          }
        }
      }
      await new Promise<void>((res, rej) => {
        out.end(() => res());
        out.once('error', rej);
      });
      await rename(partPath, rp.slicedDest);
      doneFiles++;
      writtenNames.push(rp.slicedName);
      emit(rp.slicedName, true);
    } catch (e) {
      out.destroy();
      await rm(partPath, { force: true }).catch(() => {});
      throw e;
    }
  }
  return writtenNames;
}

async function folderStats(dirPath, { followSymlinks = false } = {}) {
  let bytes = 0;
  let newestMtime = 0;
  let hasSafetensors = false;
  let hasPartialSafetensors = false;
  let hasSymlinkDir = false;
  const visited = new Set<string>();
  const walk = async current => {
    if (followSymlinks) {
      try {
        const real = await realpath(current);
        if (visited.has(real)) return;
        visited.add(real);
      } catch {
        return;
      }
    }
    let entries;
    try {
      entries = await readdir(current, { withFileTypes: true });
    } catch {
      return;
    }
    for (const ent of entries) {
      const full = join(current, ent.name);
      if (ent.isDirectory()) {
        await walk(full);
      } else if (ent.isFile()) {
        try {
          const st = await stat(full);
          bytes += st.size;
          if (st.mtimeMs > newestMtime) newestMtime = st.mtimeMs;
          if (ent.name.endsWith('.safetensors') && st.size > 0) hasSafetensors = true;
          else if (ent.name.endsWith('.safetensors.part') && st.size > 0) hasPartialSafetensors = true;
        } catch {}
      } else if (ent.isSymbolicLink()) {
        try {
          const st = await stat(full);
          if (st.isDirectory()) {
            hasSymlinkDir = true;
            if (followSymlinks) await walk(full);
          } else if (followSymlinks && st.isFile()) {
            bytes += st.size;
            if (st.mtimeMs > newestMtime) newestMtime = st.mtimeMs;
            if (ent.name.endsWith('.safetensors') && st.size > 0) hasSafetensors = true;
            else if (ent.name.endsWith('.safetensors.part') && st.size > 0) hasPartialSafetensors = true;
          }
        } catch {}
      }
    }
  };
  await walk(dirPath);
  return { bytes, newestMtime, hasSafetensors, hasPartialSafetensors, hasSymlinkDir };
}

function repoFromSlug(slug) {
  if (typeof slug !== 'string') return null;
  const raw = slug.startsWith('models--') ? slug.slice('models--'.length) : slug;
  const idx = raw.indexOf('--');
  if (idx <= 0 || idx === raw.length - 2) return null;
  const repo = `${raw.slice(0, idx)}/${raw.slice(idx + 2).replace(/--/g, '-')}`;
  return /^[\w.-]+\/[\w.-]+$/.test(repo) ? repo : null;
}

const NON_LLM_MODEL_TYPES = new Set([
  'whisper', 'clap', 'silero_vad', 'smart_turn', 'audio-spectrogram-transformer',
  'modernbert', 'bert', 'roberta', 'deberta', 'deberta-v2', 'electra', 'distilbert',
  'wav2vec2', 'hubert', 'bark', 'kokoro', 'parakeet', 'clip', 'siglip', 'encodec',
  'dac', 'speecht5', 'musicgen', 'vits', 'seamless_m4t',
]);

const NON_LLM_ARCH_RE = /(?:ForMaskedLM|ForSequenceClassification|ForTokenClassification|ForAudioClassification|ForImageClassification|ForSpeechSeq2Seq|ForCTC|ClapModel|ClipModel|Whisper|TTS|Speech|Audio|Embedding|Rerank|EncoderModel)/i;
const CAUSAL_LLM_ARCH_RE = /(?:ForCausalLM|LMHeadModel|ForConditionalGeneration|ForTextGeneration|ForMultimodalLM)/i;

// Returns true if a Hugging Face `config.json` / `params.json` describes a splittable decoder LLM
// (excluding TTS, STT, VAD, audio classifiers, and masked-LM / embedding encoders).
function isSplittableLlmConfig(raw: any): boolean {
  if (!raw || typeof raw !== 'object') return false;
  const topType = String(raw.model_type || '').toLowerCase();
  if (topType && (NON_LLM_MODEL_TYPES.has(topType) || /(_tts|-tts|^tts_|whisper|vad|clap|audio|speech|parakeet|kokoro)/.test(topType))) {
    return false;
  }
  const archs = Array.isArray(raw.architectures) ? raw.architectures.map(String) : [];
  if (archs.length > 0) {
    if (archs.every(a => NON_LLM_ARCH_RE.test(a))) return false;
    if (!archs.some(a => CAUSAL_LLM_ARCH_RE.test(a) && !NON_LLM_ARCH_RE.test(a))) return false;
  }
  const cfg = raw.text_config && typeof raw.text_config === 'object' ? raw.text_config : raw;
  const subType = String(cfg.model_type || '').toLowerCase();
  if (subType && (NON_LLM_MODEL_TYPES.has(subType) || /(_tts|-tts|^tts_|whisper|vad|clap|audio|speech|parakeet|kokoro)/.test(subType))) {
    return false;
  }
  if (raw.istftnet || raw.n_mels || raw.multispeaker || raw.mel_bins) return false;
  const hasHybrid = typeof cfg.hybrid_layer_pattern === 'string' && cfg.hybrid_layer_pattern.length > 0;
  const numLayers = Number(cfg.num_hidden_layers ?? cfg.n_layer ?? cfg.num_layers ?? cfg.n_layers ?? 0);
  const hasHidden = Number(cfg.hidden_size ?? cfg.dim ?? cfg.n_embd ?? 0) > 0;
  const hasVocab = Number(cfg.vocab_size ?? 0) > 0;
  return (hasHybrid || (Number.isInteger(numLayers) && numLayers >= 1)) && (hasHidden || hasVocab || archs.length > 0);
}

// Reads the first `config.json` or `params.json` found in a model folder (or its `snapshots/*`),
// returning `null` if none exists.
async function readAnyModelConfig(modelDir: string): Promise<any | null> {
  const candidates = [modelDir];
  try {
    const snaps = await readdir(join(modelDir, 'snapshots'), { withFileTypes: true });
    for (const s of snaps) {
      if (s.isDirectory() || s.isSymbolicLink()) candidates.push(join(modelDir, 'snapshots', s.name));
    }
  } catch {}
  for (const dir of candidates) {
    for (const fn of ['config.json', 'params.json']) {
      try {
        return JSON.parse(await readFile(join(dir, fn), 'utf8'));
      } catch {}
    }
  }
  return null;
}

// Lists up to `limit` Hugging Face repo IDs that ALREADY have `.safetensors` (or `.safetensors.part`)
// shards cached on disk (following symlinked snapshots and HF Hub blobs), ordered completed-first
// then most-recently-used first, so peers can advertise warm models for 0-second pool boot.
export async function listCachedShardRepos(dirs, limit = 16) {
  const roots = (Array.isArray(dirs) ? dirs : [dirs]).filter(Boolean);
  const found = new Map(); // lowercase repo -> { repo, mtime, complete }
  const scanRoot = async (rootDir, prefixOnly) => {
    let entries;
    try {
      entries = await readdir(rootDir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const ent of entries) {
      if (!ent.isDirectory() && !ent.isSymbolicLink()) continue;
      if (prefixOnly && !ent.name.startsWith('models--')) continue;
      const repo = repoFromSlug(ent.name);
      if (!repo) continue;
      const full = join(rootDir, ent.name);
      const info = await folderStats(full, { followSymlinks: true });
      if (!info.hasSafetensors && !info.hasPartialSafetensors) continue;
      // For `models--*` caches (especially ~/.cache/huggingface/hub), ignore non-LLM models
      // (TTS, STT, VAD, audio classifiers, masked-LM encoders) that cannot run in GPU Pool.
      if (prefixOnly) {
        const cfg = await readAnyModelConfig(full);
        if (cfg) {
          if (!isSplittableLlmConfig(cfg)) continue;
        } else if (!info.hasPartialSafetensors) {
          continue;
        }
      }
      const key = repo.toLowerCase();
      const prev = found.get(key);
      const complete = info.hasSafetensors;
      if (!prev || (complete && !prev.complete) || (complete === prev.complete && info.newestMtime > prev.mtime)) {
        found.set(key, { repo, mtime: info.newestMtime, complete });
      }
    }
  };
  for (const r of roots) {
    await scanRoot(join(r, 'pipeline-shards'), false);
    await scanRoot(r, true);
  }
  return [...found.values()]
    .sort((a, b) => (Number(b.complete) - Number(a.complete)) || (b.mtime - a.mtime))
    .slice(0, limit)
    .map(item => item.repo);
}

// Automatically enforces an LRU disk cap on µSwarm's own auto-downloaded layer shard cache
// (`<modelsDir>/pipeline-shards/*`, and the `<modelsDir>/models--*` folders a shard download made,
// marked with POOL_SHARDS_MARKER) without ever touching a Hugging Face cache's own folders,
// owner-symlinked external model directories, or standalone `.gguf` files.
export async function enforceShardDiskCap({ modelsDir, maxBytes, preserveDir = null }) {
  if (!modelsDir || !Number.isFinite(maxBytes) || maxBytes <= 0) {
    return { totalBytes: 0, evicted: [] };
  }
  const keepResolved = preserveDir ? resolve(preserveDir) : null;
  const buckets = [];
  const collect = async (rootDir, prefixOnly) => {
    let entries;
    try {
      entries = await readdir(rootDir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const ent of entries) {
      if (!ent.isDirectory()) continue;
      if (prefixOnly && !ent.name.startsWith('models--')) continue;
      const full = resolve(join(rootDir, ent.name));
      if (prefixOnly && !(await markedForPools(full))) continue;
      const st = await folderStats(full, { followSymlinks: false });
      // Never auto-evict a folder containing an owner-managed symlink to an external model directory.
      if (st.hasSymlinkDir) continue;
      const preserved = Boolean(keepResolved && (keepResolved === full || keepResolved.startsWith(full + '/') || keepResolved.startsWith(full + '\\')));
      buckets.push({ path: full, name: ent.name, bytes: st.bytes, mtime: st.newestMtime, preserved });
    }
  };
  await collect(join(modelsDir, 'pipeline-shards'), false);
  await collect(modelsDir, true);

  let totalBytes = buckets.reduce((sum, b) => sum + b.bytes, 0);
  if (totalBytes <= maxBytes) return { totalBytes, evicted: [] };

  // Evict least-recently-used shard folders first, skipping the currently active `preserveDir`.
  const candidates = buckets.filter(b => !b.preserved).sort((a, b) => a.mtime - b.mtime);
  const evicted = [];
  for (const item of candidates) {
    if (totalBytes <= maxBytes) break;
    await rm(item.path, { recursive: true, force: true }).catch(() => {});
    totalBytes = Math.max(0, totalBytes - item.bytes);
    evicted.push(item.name);
  }
  return { totalBytes, evicted };
}

// Deletes µSwarm's own cached layer shards (`<modelsDir>/pipeline-shards/*` and `<modelsDir>/models--*`)
// except those of `keepRepos`, the repositories a running pool uses; bulk clear (no `repo`) never
// touches `~/.cache/huggingface` or standalone files. When `repo` is explicitly given (e.g. right-click
// Delete from disk), that repository's folder in `modelsDir` AND `hfCacheDir` (`models--*`) is deleted
// (removing symlinks in-place without touching external symlink targets).
export async function clearShardCache({
  modelsDir,
  hfCacheDir = null,
  keepRepos = [],
  repo: targetRepo = null,
}: {
  modelsDir: string;
  hfCacheDir?: string | null;
  keepRepos?: string[];
  repo?: string | null;
}) {
  const keep = new Set(keepRepos.filter(Boolean).map(repo => String(repo).toLowerCase()));
  const want = typeof targetRepo === 'string' && targetRepo.trim() ? targetRepo.trim().toLowerCase() : null;
  const removed: string[] = [];
  const kept: string[] = [];
  let freedBytes = 0;
  if (!modelsDir && !(want && hfCacheDir)) return { removed, kept, freed_bytes: 0 };
  const clear = async (rootDir, prefixOnly) => {
    if (!rootDir) return;
    let entries;
    try {
      entries = await readdir(rootDir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const ent of entries) {
      if (!ent.isDirectory() && !ent.isSymbolicLink()) continue;
      if (prefixOnly && !ent.name.startsWith('models--')) continue;
      const repo = repoFromSlug(ent.name);
      if (want && (!repo || repo.toLowerCase() !== want)) continue;
      if (prefixOnly && !want && !(await markedForPools(join(rootDir, ent.name)))) continue;
      if (repo && keep.has(repo.toLowerCase())) {
        kept.push(repo);
        continue;
      }
      const full = join(rootDir, ent.name);
      const { bytes } = await folderStats(full, { followSymlinks: false });
      await rm(full, { recursive: true, force: true });
      freedBytes += bytes;
      removed.push(repo ?? ent.name);
    }
  };
  if (modelsDir) {
    await clear(join(modelsDir, 'pipeline-shards'), false);
    await clear(modelsDir, true);
  }
  if (want && hfCacheDir && resolve(hfCacheDir) !== resolve(modelsDir || '')) {
    await clear(hfCacheDir, true);
  }
  return { removed: [...new Set(removed)], kept: [...new Set(kept)], freed_bytes: freedBytes };
}
