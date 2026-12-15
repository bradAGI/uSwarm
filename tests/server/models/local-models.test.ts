import assert from 'node:assert/strict';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import { discoverLocalModels } from '../../../src/server/models/local-models.ts';

test('discoverLocalModels finds HF .safetensors snapshots (including VLM text_config) and .gguf files', async t => {
  const root = await mkdtemp(join(tmpdir(), 'sidecar-discover-'));
  t.after(() => rm(root, { recursive: true, force: true }));

  const hfCache = join(root, 'hf-hub');
  const qwenSnap = join(hfCache, 'models--Qwen--Qwen3-32B', 'snapshots', '11223344');
  await mkdir(qwenSnap, { recursive: true });
  await writeFile(join(qwenSnap, 'config.json'), JSON.stringify({ num_hidden_layers: 64, hidden_size: 5120 }));
  await writeFile(join(qwenSnap, 'model.safetensors.index.json'), JSON.stringify({ metadata: { total_size: 18_400_000_000 }, weight_map: {} }));

  const kimiSnap = join(hfCache, 'models--moonshotai--Kimi-K2.5', 'snapshots', 'aabbccdd');
  await mkdir(kimiSnap, { recursive: true });
  await writeFile(join(kimiSnap, 'config.json'), JSON.stringify({ model_type: 'kimi_k25', text_config: { num_hidden_layers: 61, hidden_size: 7168 } }));
  await writeFile(join(kimiSnap, 'model-00001.safetensors'), Buffer.alloc(64));

  const modelsDir = join(root, 'models');
  await mkdir(modelsDir, { recursive: true });
  await writeFile(join(modelsDir, 'Qwen3-4B-Q4_K_M.gguf'), Buffer.alloc(128));

  // LM Studio's folders are looked for in the home folder: an empty one here, not the machine's own.
  const saved = { HOME: process.env.HOME, USERPROFILE: process.env.USERPROFILE };
  t.after(() => {
    for (const [name, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
  });
  Object.assign(process.env, { HOME: join(root, 'home'), USERPROFILE: join(root, 'home') });
  const found = await discoverLocalModels({ modelsDir, hfCacheDir: hfCache });
  assert.equal(found.snapshots.length, 2);
  assert.equal(found.snapshots[0].repo, 'Qwen/Qwen3-32B');
  assert.equal(found.snapshots[0].layers, 64);
  assert.equal(found.snapshots[0].size_bytes, 18_400_000_000);
  assert.equal(found.snapshots[1].repo, 'moonshotai/Kimi-K2.5');
  assert.equal(found.snapshots[1].layers, 61);
  assert.equal(found.ggufs.length, 1);
  assert.equal(found.ggufs[0].label, 'Qwen3-4B-Q4_K_M.gguf');
});
