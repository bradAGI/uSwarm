// What a model folder holds (layer count, size, repository and revision), how many bytes its weights
// take at a given quantization, and where a helper finds the snapshot a head asked for.

import { readdir, readFile, realpath, stat } from 'node:fs/promises';
import { basename, isAbsolute, join, relative, resolve, sep } from 'node:path';

import { ClusterError } from '../../cluster/cluster-error.ts';
import { isRepoId } from '../../models/hf-snapshot.ts';

// Maps each sublayer character of a Mistral 5 `hybrid_layer_pattern` (e.g. `M-M-M*EMEM...`)
// to its decoder block index (each `M` or `*` starts a new block; `-` / `E` attach to it).
export function blocksOfSublayers(pattern: string): number[] {
  const blocks: number[] = [];
  let block = -1;
  for (const ch of pattern) {
    if (ch === 'M' || ch === '*') block++;
    blocks.push(block);
  }
  return blocks;
}

export function countHybridBlocks(pattern: string): number {
  let blocks = 0;
  for (const ch of pattern) if (ch === 'M' || ch === '*') blocks++;
  return blocks;
}

// Extracts `{ repo, revision }` if `dirPath` is inside a standard Hugging Face cache snapshot
// (`.../models--org--repo/snapshots/<rev>`), else derives a clean local repo id + dir name.
export async function describeModelDir(dirPath) {
  const real = await realpath(dirPath);
  let rawConfig;
  try {
    rawConfig = JSON.parse(await readFile(join(real, 'config.json'), 'utf8'));
  } catch (e) {
    if (e?.code !== 'ENOENT') throw e;
    rawConfig = JSON.parse(await readFile(join(real, 'params.json'), 'utf8'));
  }
  const config = rawConfig.text_config && typeof rawConfig.text_config === 'object' ? rawConfig.text_config : rawConfig;
  const hybridBlocks = typeof config.hybrid_layer_pattern === 'string' && config.hybrid_layer_pattern.length > 0 && config.num_hidden_layers === undefined
    ? countHybridBlocks(config.hybrid_layer_pattern)
    : 0;
  const numLayers = hybridBlocks > 0
    ? hybridBlocks
    : Number(config.num_hidden_layers ?? config.n_layer ?? config.num_layers ?? config.n_layers);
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
  for (const idxName of ['model.safetensors.index.json', 'consolidated.safetensors.index.json']) {
    try {
      const idx = JSON.parse(await readFile(join(real, idxName), 'utf8'));
      if (Number(idx?.metadata?.total_size) > 0) {
        totalBytes = Number(idx.metadata.total_size);
        break;
      }
    } catch {}
  }
  if (!totalBytes) {
    try {
      const files = await readdir(real);
      for (const f of files) {
        if (f.endsWith('.safetensors')) totalBytes += (await stat(join(real, f))).size;
      }
    } catch {}
  }
  const modelName = repo || basename(real);
  const onDiskBits = diskWeightBits(config, rawConfig);
  const pleVocab = Number(config.ngram_vocab_size_base || 0);
  const pleDim = Number(config.ple_embed_dim || 0);
  // Qwen4 / Gemma-style sharded PLE n-gram tables are CPU-offloaded by default (0 GB VRAM).
  const rawPleBytes = pleVocab > 0 && pleDim > 0 ? Math.round(pleVocab * pleDim * (onDiskBits / 8)) : 0;
  const offloadedBytes = totalBytes > 0 && rawPleBytes > 0 ? Math.min(rawPleBytes, Math.floor(totalBytes * 0.6)) : 0;
  const gpuBytes = Math.max(0, totalBytes - offloadedBytes);
  const isMoe = isMoeModel({ config, rawConfig });
  return { dir: real, repo, revision, modelName, numLayers, hiddenSize: Number(config.hidden_size ?? config.dim) || 0, totalBytes, gpuBytes, offloadedBytes, onDiskBits, isMoe, config, rawConfig };
}

export function isMoeModel(modelInfo): boolean {
  const cfg = modelInfo?.config && typeof modelInfo.config === 'object' ? modelInfo.config : (modelInfo?.rawConfig || {});
  const n = Number(cfg.num_experts ?? cfg.n_routed_experts ?? cfg.num_local_experts ?? cfg.moe?.num_experts ?? 0);
  return Number.isFinite(n) && n >= 8;
}

export function diskWeightBits(config, rawConfig) {
  const mlxBits = Number(rawConfig?.quantization?.bits || config?.quantization?.bits);
  if (mlxBits > 0 && mlxBits <= 8) return mlxBits;
  if (rawConfig?.converted?.PackMxfp4RoutedExperts === true || rawConfig?.moe?.experts_fake_quant === 'mxfp4' || config?.moe?.experts_fake_quant === 'mxfp4') {
    return 4;
  }
  const qcfg = rawConfig?.quantization_config || config?.quantization_config;
  if (qcfg && typeof qcfg === 'object') {
    const method = String(qcfg.quant_method || '').toLowerCase();
    if (method === 'fp8') return 8;
    if (method === 'compressed-tensors') {
      const g0 = qcfg.config_groups && (Object.values(qcfg.config_groups)[0] as any);
      const bits = Number(g0?.weights?.num_bits);
      return bits > 0 ? bits : 4;
    }
    const bits = Number(qcfg.bits);
    if (bits > 0 && bits <= 8) return bits;
  }
  return 16;
}

export function effectiveModelBytes(modelInfo, quantizeBits) {
  // Use GPU-resident weight bytes when available (excludes CPU-offloaded PLE tables that take 0 GB VRAM).
  const gpuBase = Number(modelInfo?.gpuBytes) > 0 ? Number(modelInfo.gpuBytes) : (Number(modelInfo?.totalBytes) || 0);
  if (!gpuBase) return 0;
  const onDisk = diskWeightBits(modelInfo.config, modelInfo.rawConfig);
  const target = Number(quantizeBits) || 0;
  if (target > 0 && target < onDisk) {
    return Math.round(gpuBase * (target / onDisk) * 1.08);
  }
  return gpuBase;
}

// Safely resolves a remote helper's local model directory for `{ repo, revision }`.
// Never accepts arbitrary paths from a peer: checks only explicitly allowed local roots.
function isInsideRoot(candidate: string, root: string): boolean {
  const rel = relative(resolve(root), resolve(candidate));
  return Boolean(rel && rel.split(sep)[0] !== '..' && !isAbsolute(rel));
}

// Total bytes of completed or in-progress `.safetensors` shards already on disk in `dirPath`.
// Used to prefer a warm snapshot over an empty metadata-only folder (e.g. `pipeline-shards/.../main`
// created by a Head start alongside a warm `models--.../snapshots/<sha>` downloaded as a Helper).
export async function cachedShardBytes(dirPath: string): Promise<number> {
  let bytes = 0;
  try {
    const files = await readdir(dirPath);
    for (const f of files) {
      if (f.endsWith('.safetensors') || f.endsWith('.safetensors.part')) {
        const st = await stat(join(dirPath, f)).catch(() => null);
        if (st?.isFile()) bytes += st.size;
      }
    }
  } catch {}
  return bytes;
}

export async function resolveHelperModelDir({ repo, revision, configuredDir, modelsDir, hfCacheDir }) {
  const candidates = [];
  if (configuredDir) candidates.push(configuredDir);
  const safeRev = typeof revision === 'string' && /^[A-Za-z0-9._-]+$/.test(revision) && revision !== '.' && revision !== '..' ? revision : null;
  const hasDotSegment = (s: string) => s.split('/').some(seg => seg === '.' || seg === '..');
  if (typeof repo === 'string' && isRepoId(repo) && !hasDotSegment(repo) && safeRev) {
    const pushInside = (root: string, ...parts: string[]) => {
      const candidate = join(root, ...parts);
      if (isInsideRoot(candidate, root)) candidates.push(candidate);
    };
    const safeRepoDir = `models--${repo.replace('/', '--')}`;
    const flatRepo = repo.replace('/', '--');
    const resolveRef = async base => {
      try {
        const refPath = join(base, safeRepoDir, 'refs', safeRev);
        if (!isInsideRoot(refPath, base)) return;
        const ref = (await readFile(refPath, 'utf8')).trim();
        if (/^[A-Za-z0-9._-]+$/.test(ref) && ref !== '.' && ref !== '..') pushInside(base, safeRepoDir, 'snapshots', ref);
      } catch {}
    };
    const pushSnapshots = async (base: string) => {
      if (safeRev !== 'main') return;
      try {
        const snapRoot = join(base, safeRepoDir, 'snapshots');
        if (!isInsideRoot(snapRoot, base)) return;
        const entries = await readdir(snapRoot);
        for (const entry of entries) {
          if (/^[A-Za-z0-9._-]+$/.test(entry) && entry !== '.' && entry !== '..') {
            pushInside(base, safeRepoDir, 'snapshots', entry);
          }
        }
      } catch {}
    };
    if (hfCacheDir) {
      pushInside(hfCacheDir, safeRepoDir, 'snapshots', safeRev);
      await resolveRef(hfCacheDir);
      await pushSnapshots(hfCacheDir);
    }
    if (modelsDir) {
      pushInside(modelsDir, 'pipeline-shards', flatRepo, safeRev);
      pushInside(modelsDir, safeRepoDir, 'snapshots', safeRev);
      await resolveRef(modelsDir);
      await pushSnapshots(modelsDir);
      pushInside(modelsDir, flatRepo);
      const leaf = basename(repo);
      if (leaf && leaf !== '.' && leaf !== '..') pushInside(modelsDir, leaf);
    }
  }
  let best = null;
  let bestBytes = -1;
  const seen = new Set<string>();
  for (const cand of candidates) {
    try {
      const info = await describeModelDir(cand);
      if (seen.has(info.dir)) continue;
      seen.add(info.dir);
      if (repo && info.repo && info.repo !== repo) continue;
      if (revision && revision !== 'main' && info.revision && info.revision !== revision) continue;
      const bytes = await cachedShardBytes(info.dir);
      if (best === null || bytes > bestBytes) {
        best = info;
        bestBytes = bytes;
      }
    } catch {}
  }
  if (best) return best;
  throw new ClusterError(404, `Matching model snapshot (${repo ?? 'local'}${revision ? `@${revision.slice(0, 8)}` : ''}) not found on this helper`);
}
