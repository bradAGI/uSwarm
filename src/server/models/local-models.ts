// The model files already on this machine, found by a bounded scan: Hugging Face snapshots of
// `.safetensors` weights (for the pipeline) and `.gguf` files (for llama-server), in the Hugging
// Face cache, the models folder and LM Studio's folders.
import { existsSync } from 'node:fs';
import { readdir, readFile, realpath, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { basename, join } from 'node:path';

import { hubCacheDir } from './hf-snapshot.ts';

const MAX_SCAN_DIRS = 400;
const MAX_RESULTS = 100;

function repoFromSnapshotPath(dirPath) {
  const parts = dirPath.split(/[\\/]/);
  const snapIdx = parts.lastIndexOf('snapshots');
  if (snapIdx >= 1 && snapIdx + 1 < parts.length && parts[snapIdx - 1].startsWith('models--')) {
    return {
      repo: parts[snapIdx - 1].slice('models--'.length).replace(/--/g, '/'),
      revision: parts[snapIdx + 1],
    };
  }
  return { repo: null, revision: null };
}

async function inspectSnapshotDir(dirPath, entries) {
  const names = new Set(entries.map(e => e.name));
  const configFile = names.has('config.json') ? 'config.json' : names.has('params.json') ? 'params.json' : null;
  if (!configFile) return null;
  const hasSafetensors =
    names.has('model.safetensors.index.json') ||
    names.has('consolidated.safetensors.index.json') ||
    entries.some(e => (e.isFile() || e.isSymbolicLink()) && e.name.endsWith('.safetensors'));
  if (!hasSafetensors) return null;

  let rawConfig;
  try {
    rawConfig = JSON.parse(await readFile(join(dirPath, configFile), 'utf8'));
  } catch {
    return null;
  }
  const cfg = rawConfig?.text_config && typeof rawConfig.text_config === 'object' ? rawConfig.text_config : rawConfig;
  const layers = Number(cfg?.num_hidden_layers ?? cfg?.n_layers);
  if (!Number.isInteger(layers) || layers < 1) return null;

  let sizeBytes = 0;
  const indexFile = names.has('model.safetensors.index.json')
    ? 'model.safetensors.index.json'
    : names.has('consolidated.safetensors.index.json')
      ? 'consolidated.safetensors.index.json'
      : null;
  if (indexFile) {
    try {
      const idx = JSON.parse(await readFile(join(dirPath, indexFile), 'utf8'));
      if (Number(idx?.metadata?.total_size) > 0) sizeBytes = Number(idx.metadata.total_size);
    } catch {}
  }
  if (!sizeBytes) {
    for (const e of entries) {
      if (e.name.endsWith('.safetensors')) {
        try {
          sizeBytes += (await stat(join(dirPath, e.name))).size;
        } catch {}
      }
    }
  }

  let resolved = dirPath;
  try {
    resolved = await realpath(dirPath);
  } catch {}
  const { repo, revision } = repoFromSnapshotPath(dirPath);
  const resolvedMeta = repo ? { repo, revision } : repoFromSnapshotPath(resolved);
  const finalRepo = resolvedMeta.repo || null;
  const label = finalRepo || basename(dirPath);
  return {
    path: dirPath,
    label,
    repo: finalRepo,
    revision: resolvedMeta.revision || null,
    layers,
    size_bytes: sizeBytes,
    format: 'safetensors',
  };
}

// Fast bounded scan for local `.safetensors` model snapshots and `.gguf` files across the Hugging Face
// cache, the node's downloaded models directory, and common local model directories.
export async function discoverLocalModels({
  modelsDir = null,
  hfCacheDir = hubCacheDir(),
  extraRoots = [],
} = {}) {
  const snapshots = [];
  const ggufs = [];
  const seenSnapshots = new Set();
  const seenGgufs = new Set();

  const home = homedir();
  const candidateRoots = [
    ...(hfCacheDir ? [{ dir: hfCacheDir, maxDepth: 3 }] : []),
    ...(modelsDir ? [{ dir: modelsDir, maxDepth: 3 }] : []),
    { dir: join(home, '.lmstudio', 'models'), maxDepth: 3 },
    { dir: join(home, '.cache', 'lm-studio', 'models'), maxDepth: 3 },
    ...extraRoots.filter(Boolean).map(dir => ({ dir, maxDepth: 3 })),
  ];

  let visitedDirs = 0;
  const seenDirs = new Set();

  async function walk(dirPath, depth, maxDepth) {
    if (visitedDirs >= MAX_SCAN_DIRS) return;
    if (snapshots.length >= MAX_RESULTS && ggufs.length >= MAX_RESULTS) return;
    let real;
    try {
      real = await realpath(dirPath);
    } catch {
      return;
    }
    if (seenDirs.has(real)) return;
    seenDirs.add(real);
    visitedDirs++;

    let entries;
    try {
      entries = await readdir(dirPath, { withFileTypes: true });
    } catch {
      return;
    }

    const snap = await inspectSnapshotDir(dirPath, entries);
    if (snap && !seenSnapshots.has(real)) {
      seenSnapshots.add(real);
      snapshots.push(snap);
      return; // Don't recurse inside a model snapshot directory.
    }

    for (const entry of entries) {
      if (entry.name.startsWith('.') || entry.name === 'blobs' || entry.name === 'refs' || entry.name === '.locks') {
        continue;
      }
      const full = join(dirPath, entry.name);
      if (entry.name.toLowerCase().endsWith('.gguf') && ggufs.length < MAX_RESULTS) {
        try {
          const st = await stat(full);
          if (st.isFile() && st.size > 0) {
            const realFile = await realpath(full).catch(() => full);
            if (!seenGgufs.has(realFile)) {
              seenGgufs.add(realFile);
              ggufs.push({
                path: full,
                label: entry.name,
                size_bytes: st.size,
                format: 'gguf',
              });
            }
          }
        } catch {}
      } else if (depth < maxDepth && entry.isDirectory()) {
        await walk(full, depth + 1, maxDepth);
      }
    }
  }

  for (const root of candidateRoots) {
    if (!root.dir || !existsSync(root.dir)) continue;
    await walk(root.dir, 0, root.maxDepth);
  }

  // Sort snapshots largest-first (main pooled models at top), GGUFs by name.
  snapshots.sort((a, b) => (b.size_bytes - a.size_bytes) || a.label.localeCompare(b.label));
  ggufs.sort((a, b) => a.label.localeCompare(b.label));
  return { snapshots, ggufs };
}
