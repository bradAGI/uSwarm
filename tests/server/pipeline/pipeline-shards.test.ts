// What a helper's shard download promises when the index or the download is not what it should be.
// The index (`model.safetensors.index.json`) comes from the repository a head names, so a shard name
// in it is untrusted: one that is not a plain file name is never fetched or written. A download cut
// short is never promoted to the shard's name, so a later start resumes it instead of loading half a
// shard. (Which shards a layer range needs, and resuming, are in tests/server/pipeline/pipeline.test.ts.)
import assert from 'node:assert/strict';
import { readdir, stat } from 'node:fs/promises';
import { join } from 'node:path';
import test from 'node:test';

import { ensureStageShards } from '../../../src/server/pipeline/pipeline-shards.ts';
import { scratchDir } from '../../support/helpers.ts';

const CONFIG = JSON.stringify({ num_hidden_layers: 2 });

// A repository served by `fetchFn`: `files` by name, and every URL asked for, in order.
function repository(files: Record<string, Response | (() => Response)>) {
  const asked: string[] = [];
  const fetchFn = async (url: string) => {
    const name = decodeURIComponent(new URL(url).pathname.split('/resolve/main/')[1] ?? '');
    asked.push(name);
    const file = files[name];
    return typeof file === 'function' ? file() : file ?? new Response('not found', { status: 404 });
  };
  return { asked, fetchFn };
}

test('a shard name in the index that is not a plain file name is never fetched or written', async () => {
  const dir = await scratchDir();
  const index = {
    weight_map: {
      'model.embed_tokens.weight': 'model-00001-of-00002.safetensors',
      'model.layers.0.self_attn.q_proj.weight': '../../escaped.safetensors',
      'model.layers.1.self_attn.q_proj.weight': 'sub/dir.safetensors',
      'lm_head.weight': 'model-00002-of-00002.safetensors',
    },
  };
  const { asked, fetchFn } = repository({
    'config.json': () => new Response(CONFIG),
    'model.safetensors.index.json': () => new Response(JSON.stringify(index)),
    'model-00001-of-00002.safetensors': () => new Response(Buffer.alloc(64, 1)),
    'model-00002-of-00002.safetensors': () => new Response(Buffer.alloc(64, 2)),
  });
  await ensureStageShards({ repo: 'TestOrg/Hostile', targetDir: dir, startLayer: 0, endLayer: 2, numLayers: 2, fetchFn });
  assert.deepEqual(asked.filter(name => name.endsWith('.safetensors')).sort(), ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors']);
  assert.deepEqual((await readdir(dir)).sort(), ['config.json', 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors', 'model.safetensors.index.json']);
  assert.deepEqual(await readdir(join(dir, '..')).then(names => names.filter(name => name === 'escaped.safetensors')), []);
});

test('a shard whose download stops short is kept as a partial file, never under its own name', async () => {
  const dir = await scratchDir();
  const index = { weight_map: { 'model.layers.0.mlp.weight': 'model-00001-of-00001.safetensors' } };
  // The server says the shard is 100 bytes and sends 40.
  const { fetchFn } = repository({
    'config.json': () => new Response(CONFIG),
    'model.safetensors.index.json': () => new Response(JSON.stringify(index)),
    'model-00001-of-00001.safetensors': () => new Response(Buffer.alloc(40, 3), { headers: { 'content-length': '100' } }),
  });
  await assert.rejects(
    ensureStageShards({ repo: 'TestOrg/Cut', targetDir: dir, startLayer: 0, endLayer: 1, numLayers: 1, fetchFn }),
    /Incomplete shard download for model-00001-of-00001\.safetensors \(40\/100 bytes\)/,
  );
  await assert.rejects(stat(join(dir, 'model-00001-of-00001.safetensors')), { code: 'ENOENT' });
  assert.equal((await stat(join(dir, 'model-00001-of-00001.safetensors.part'))).size, 40);
});

test('a repository id that is not owner/name is refused before anything is fetched', async () => {
  const dir = await scratchDir();
  const { asked, fetchFn } = repository({});
  for (const repo of ['../etc', 'just-a-name', 'a/b/c', 'a/b?x=1', '']) {
    await assert.rejects(ensureStageShards({ repo, targetDir: dir, startLayer: 0, endLayer: 1, numLayers: 1, fetchFn }), /Invalid Hugging Face repository id/);
  }
  assert.deepEqual(asked, []);
});
