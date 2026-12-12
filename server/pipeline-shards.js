// Per-layer .safetensors shard planner & selective downloader for multi-peer pipelines.
// Allows each helper peer to download ONLY config.json + the .safetensors shards covering
// its assigned layer slice [startLayer, endLayer), cutting disk & download size by 50–75%.

import { createWriteStream } from 'node:fs';
import { mkdir, rename, rm, stat } from 'node:fs/promises';
import { basename, join, resolve } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';

const HF_ORIGIN = 'https://huggingface.co';
const TOKENIZER_FILES = [
  'tokenizer.json',
  'tokenizer_config.json',
  'special_tokens_map.json',
  'vocab.json',
  'merges.txt',
  'tokenizer.model',
];

function isSafeFilename(name) {
  return typeof name === 'string' && name.length > 0 && !name.includes('..') && !name.includes('/') && !name.includes('\\');
}

function parseLayerIndex(tensorKey) {
  // Matches `model.layers.14.*`, `language_model.model.layers.14.*`, `transformer.h.14.*`, `layers.14.*`
  const m = /(?:^|\.)(?:layers|h)\.(\d+)\./.exec(tensorKey);
  return m ? Number(m[1]) : null;
}

// Pure function: given `weight_map` from `model.safetensors.index.json`, returns ONLY the shard
// filenames required by a stage owning layers `[startLayer, endLayer)`.
export function shardsForLayerRange(indexData, { startLayer, endLayer, numLayers, tieWordEmbeddings = false }) {
  const weightMap = indexData?.weight_map;
  if (!weightMap || typeof weightMap !== 'object') {
    return { shards: ['model.safetensors'], totalShards: 1, savedRatio: 0 };
  }
  const isFirst = startLayer === 0;
  const isLast = endLayer >= numLayers;
  const needEmbed = isFirst || (isLast && tieWordEmbeddings);
  const allShards = new Set();
  const needed = new Set();

  for (const [key, shard] of Object.entries(weightMap)) {
    if (!isSafeFilename(shard)) continue;
    allShards.add(shard);
    const layerIdx = parseLayerIndex(key);
    if (layerIdx !== null) {
      if (layerIdx >= startLayer && layerIdx < endLayer) needed.add(shard);
      continue;
    }
    const low = key.toLowerCase();
    if (low.includes('embed_tokens') || low.includes('wte')) {
      if (needEmbed) needed.add(shard);
      continue;
    }
    if (low.includes('lm_head') || low.endsWith('.norm.weight') || low.endsWith('.norm.bias') || low.includes('hyper_connection_mixer') || low.includes('ln_f')) {
      if (isLast) needed.add(shard);
      continue;
    }
    // Skip vision-only tower shards on text-only pipeline splits (e.g. Kimi K2.5 MoonViT).
    if (low.startsWith('vision_tower.') || low.startsWith('visual.') || low.startsWith('vision_model.')) {
      continue;
    }
    // Small global metadata / rotary / MTP tensors: include on first/last stage if present.
    if (isFirst || isLast) needed.add(shard);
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

async function downloadFileAtomic(url, destPath, { fetchFn = fetch, signal = null, token = null } = {}) {
  const headers = { 'user-agent': 'Sidecar/3.1' };
  if (token) headers.authorization = `Bearer ${token}`;
  const res = await fetchFn(url, { headers, redirect: 'follow', signal });
  if (!res.ok) {
    if (res.status === 404) return false;
    throw new Error(`Shard download HTTP ${res.status} for ${basename(destPath)}`);
  }
  const partPath = `${destPath}.part-${Date.now()}`;
  try {
    await pipeline(Readable.fromWeb(res.body), createWriteStream(partPath));
    await rename(partPath, destPath);
    return true;
  } catch (err) {
    await rm(partPath, { force: true }).catch(() => {});
    throw err;
  }
}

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
  if (!repo || !/^[\w.-]+\/[\w.-]+$/.test(repo)) {
    throw new Error(`Invalid Hugging Face repository id: ${repo}`);
  }
  const dir = resolve(targetDir);
  await mkdir(dir, { recursive: true });
  const baseUrl = `${origin.replace(/\/$/, '')}/${repo}/resolve/${encodeURIComponent(revision)}`;

  const cfgPath = join(dir, 'config.json');
  if (!(await existsNonEmpty(cfgPath))) {
    const ok = await downloadFileAtomic(`${baseUrl}/config.json`, cfgPath, { fetchFn, signal, token });
    if (!ok) throw new Error(`Missing config.json in ${repo}@${revision}`);
  }
  const idxPath = join(dir, 'model.safetensors.index.json');
  if (!(await existsNonEmpty(idxPath))) {
    await downloadFileAtomic(`${baseUrl}/model.safetensors.index.json`, idxPath, { fetchFn, signal, token });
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
  numLayers,
  tieWordEmbeddings = false,
  includeTokenizer = false,
  indexData = null,
  fetchFn = fetch,
  signal = null,
  token = null,
  origin = HF_ORIGIN,
}) {
  if (!repo || !/^[\w.-]+\/[\w.-]+$/.test(repo)) {
    throw new Error(`Invalid Hugging Face repository id: ${repo}`);
  }
  const dir = resolve(targetDir);
  await mkdir(dir, { recursive: true });
  const baseUrl = `${origin.replace(/\/$/, '')}/${repo}/resolve/${encodeURIComponent(revision)}`;

  const downloaded = [];
  let skipped = 0;

  // 1. Ensure config.json
  const cfgPath = join(dir, 'config.json');
  if (!(await existsNonEmpty(cfgPath))) {
    const ok = await downloadFileAtomic(`${baseUrl}/config.json`, cfgPath, { fetchFn, signal, token });
    if (!ok) throw new Error(`Missing config.json in ${repo}@${revision}`);
    downloaded.push('config.json');
  } else {
    skipped++;
  }

  // 2. Determine minimal shard list from model.safetensors.index.json (if sharded)
  let resolvedIndex = indexData;
  const idxPath = join(dir, 'model.safetensors.index.json');
  if (!resolvedIndex) {
    if (!(await existsNonEmpty(idxPath))) {
      const ok = await downloadFileAtomic(`${baseUrl}/model.safetensors.index.json`, idxPath, { fetchFn, signal, token });
      if (ok) downloaded.push('model.safetensors.index.json');
    } else {
      skipped++;
    }
    if (await existsNonEmpty(idxPath)) {
      const { readFile } = await import('node:fs/promises');
      resolvedIndex = JSON.parse(await readFile(idxPath, 'utf8'));
    }
  }

  const plan = shardsForLayerRange(resolvedIndex, { startLayer, endLayer, numLayers, tieWordEmbeddings });

  // 3. Download ONLY missing shards for this stage's layer slice!
  for (const shard of plan.shards) {
    if (!isSafeFilename(shard)) continue;
    const dest = join(dir, shard);
    if (await existsNonEmpty(dest)) {
      skipped++;
      continue;
    }
    const ok = await downloadFileAtomic(`${baseUrl}/${shard}`, dest, { fetchFn, signal, token });
    if (!ok) throw new Error(`Missing required shard ${shard} in ${repo}@${revision}`);
    downloaded.push(shard);
  }

  // 4. Optional tokenizer files on Stage 0 (skip any 404s since models use different tokenizer formats).
  if (includeTokenizer) {
    for (const tf of TOKENIZER_FILES) {
      const dest = join(dir, tf);
      if (await existsNonEmpty(dest)) {
        skipped++;
        continue;
      }
      const ok = await downloadFileAtomic(`${baseUrl}/${tf}`, dest, { fetchFn, signal, token });
      if (ok) downloaded.push(tf);
    }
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
