// Scans `models_dir` on disk so local `.gguf`, split `.gguf`, `.rad`, `.safetensors`,
// MLX snapshots, and LoRA folders can be verified and seeded over iroh QUIC even when no
// inference engine currently has them loaded in memory.
import { EventEmitter } from 'node:events';
import { readdir, stat } from 'node:fs/promises';
import { join } from 'node:path';

import { modelIdOf } from '../engines/engine-registry.ts';
import { log } from '../core/logger.ts';

const SHARD_NAME = /-(\d{5})-of-(\d{5})\.gguf$/i;
const MODEL_FILE_EXT = /\.(?:gguf|rad|safetensors)$/i;
const MAX_LIBRARY_ENTRIES = 256;

// Finds the first shard (`-00001-of-NNNNN.gguf`) inside a split-GGUF subdirectory, or null.
async function firstGgufShardIn(dirPath) {
  let names;
  try {
    names = (await readdir(dirPath)).sort();
  } catch {
    return null;
  }
  for (const name of names) {
    const match = SHARD_NAME.exec(name);
    if (match && Number(match[1]) === 1) return join(dirPath, name);
  }
  return null;
}

export class ModelLibrary extends EventEmitter {
  #defaultDir;
  #settings;
  #facts;
  #models = [];
  #scanning = null;
  #rescan = false;

  constructor({ defaultDir, settings, facts }) {
    super();
    this.#defaultDir = defaultDir;
    this.#settings = settings;
    this.#facts = facts;
  }

  modelsDir() {
    return this.#settings.get('models_dir') || this.#defaultDir;
  }

  models() {
    return this.#models;
  }

  find(modelId) {
    return this.#models.find(m => m.model_id === modelId) ?? null;
  }

  // Scans `models_dir` one run at a time; concurrent callers coalesce into a single follow-up pass.
  async scan() {
    if (this.#scanning) {
      this.#rescan = true;
      return this.#scanning;
    }
    this.#scanning = this.#runScan().finally(() => {
      this.#scanning = null;
      if (this.#rescan) {
        this.#rescan = false;
        this.scan().catch(e => log.error('[library] rescan failed:', e));
      }
    });
    return this.#scanning;
  }

  async #runScan() {
    const dir = this.modelsDir();
    let names;
    try {
      names = (await readdir(dir)).sort();
    } catch (e) {
      if (e.code === 'ENOENT' || e.code === 'ENOTDIR') {
        this.#replace([]);
        return this.#models;
      }
      throw e;
    }

    const found = new Map();
    for (const name of names) {
      if (found.size >= MAX_LIBRARY_ENTRIES) break;
      if (!name || name.startsWith('.') || name.endsWith('.part') || name.endsWith('.part.json')) continue;
      const entryPath = join(dir, name);
      let info;
      try {
        info = await stat(entryPath);
      } catch {
        continue;
      }

      let facts = null;
      if (info.isDirectory()) {
        facts = await this.#facts.ofModelFile(entryPath);
        if (!facts.source) {
          const shard = await firstGgufShardIn(entryPath);
          if (shard) facts = await this.#facts.ofModelFile(shard);
        }
      } else if (info.isFile() && MODEL_FILE_EXT.test(name)) {
        const shard = SHARD_NAME.exec(name);
        // Only scan shard 1 of a split GGUF set sitting directly in `models_dir`.
        if (shard && Number(shard[1]) !== 1) continue;
        facts = await this.#facts.ofModelFile(entryPath);
      } else {
        continue;
      }

      if (!facts?.source) continue;
      const modelId = modelIdOf(facts.fingerprint, name);
      if (found.has(modelId)) continue;
      found.set(modelId, {
        model_id: modelId,
        name,
        facts,
        fingerprint: facts.fingerprint,
        verified: Boolean(facts.fingerprint),
        hashing: facts.hashing,
        capabilities: { chat: false, completions: false, embeddings: false, tools: false, images: false, thinking: false },
        sampling: [],
        seeded_only: true,
      });
    }

    this.#replace([...found.values()]);
    return this.#models;
  }

  #replace(next) {
    const same = next.length === this.#models.length
      && next.every((m, i) => m.model_id === this.#models[i].model_id
        && m.name === this.#models[i].name
        && m.verified === this.#models[i].verified
        && m.hashing === this.#models[i].hashing);
    this.#models = next;
    if (!same) this.emit('changed');
  }
}
