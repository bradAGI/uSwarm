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
import { hubTree } from '../../support/hub-tree.ts';

const CONFIG = Buffer.from(JSON.stringify({ num_hidden_layers: 2 }));

// A repository served by `fetchFn` as the hub serves it: `files` by name at /resolve/main/, and the
// tree API listing each with its digests. `served` may send other bytes than the ones listed, as a
// tampered transfer would; `tree: false` is a hub that does not list. Every URL asked for, in order.
function repository(files: Record<string, Buffer>, { served = files, tree = true }: { served?: Record<string, Buffer | Response>; tree?: boolean } = {}) {
  const asked: string[] = [];
  const fetchFn = async (url: string) => {
    const { pathname } = new URL(url);
    if (pathname.includes('/tree/')) {
      asked.push('(tree)');
      if (!tree) return new Response('unavailable', { status: 503 });
      return Response.json(hubTree(files));
    }
    const name = decodeURIComponent(pathname.split('/resolve/main/')[1] ?? '');
    asked.push(name);
    const body = served[name];
    if (body instanceof Response) return body;
    return body ? new Response(new Uint8Array(body)) : new Response('not found', { status: 404 });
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
    'config.json': CONFIG,
    'model.safetensors.index.json': Buffer.from(JSON.stringify(index)),
    'model-00001-of-00002.safetensors': Buffer.alloc(64, 1),
    'model-00002-of-00002.safetensors': Buffer.alloc(64, 2),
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
  const files = {
    'config.json': CONFIG,
    'model.safetensors.index.json': Buffer.from(JSON.stringify(index)),
    'model-00001-of-00001.safetensors': Buffer.alloc(100, 3),
  };
  const { fetchFn } = repository(files, { served: { ...files, 'model-00001-of-00001.safetensors': new Response(Buffer.alloc(40, 3), { headers: { 'content-length': '100' } }) } });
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

test('a shard whose bytes are not the ones Hugging Face lists is deleted, never used, and fetched afresh next time', async () => {
  const dir = await scratchDir();
  const index = { weight_map: { 'model.layers.0.mlp.weight': 'model-00001-of-00001.safetensors' } };
  const files = {
    'config.json': CONFIG,
    'model.safetensors.index.json': Buffer.from(JSON.stringify(index)),
    'model-00001-of-00001.safetensors': Buffer.alloc(100, 3),
  };
  // Same size, other bytes: a tampered or corrupted transfer.
  const tampered = repository(files, { served: { ...files, 'model-00001-of-00001.safetensors': Buffer.alloc(100, 4) } });
  await assert.rejects(
    ensureStageShards({ repo: 'TestOrg/Tampered', targetDir: dir, startLayer: 0, endLayer: 1, numLayers: 1, fetchFn: tampered.fetchFn }),
    /SHA-256 of model-00001-of-00001\.safetensors does not match Hugging Face's/,
  );
  assert.deepEqual((await readdir(dir)).filter(name => name.startsWith('model-')), [], 'neither the shard nor a partial file of it is kept');

  const honest = repository(files);
  await ensureStageShards({ repo: 'TestOrg/Tampered', targetDir: dir, startLayer: 0, endLayer: 1, numLayers: 1, fetchFn: honest.fetchFn });
  assert.equal((await stat(join(dir, 'model-00001-of-00001.safetensors'))).size, 100);
});

test('a config that is not the hub\'s copy is refused, and so are weights the hub gives no SHA-256 for', async () => {
  const index = { weight_map: { 'model.layers.0.mlp.weight': 'model-00001-of-00001.safetensors' } };
  const files = { 'config.json': CONFIG, 'model.safetensors.index.json': Buffer.from(JSON.stringify(index)), 'model-00001-of-00001.safetensors': Buffer.alloc(10, 1) };
  const badConfig = repository(files, { served: { ...files, 'config.json': Buffer.from(JSON.stringify({ num_hidden_layers: 99 })) } });
  await assert.rejects(
    ensureStageShards({ repo: 'TestOrg/BadConfig', targetDir: await scratchDir(), startLayer: 0, endLayer: 1, numLayers: 1, fetchFn: badConfig.fetchFn }),
    /config\.json does not match Hugging Face's copy/,
  );
  // A listing that gives the shard only a git blob id, as for a file not kept in LFS.
  const unhashed = repository(files);
  const fetchFn = async (url: string) => {
    const answer = await unhashed.fetchFn(url);
    if (!url.includes('/tree/')) return answer;
    return Response.json((await answer.json()).map(({ lfs: _lfs, ...entry }) => entry));
  };
  await assert.rejects(
    ensureStageShards({ repo: 'TestOrg/NoLfs', targetDir: await scratchDir(), startLayer: 0, endLayer: 1, numLayers: 1, fetchFn }),
    /Hugging Face lists no SHA-256 for model-00001-of-00001\.safetensors/,
  );
});

test('when Hugging Face does not list the files, nothing is downloaded', async () => {
  const dir = await scratchDir();
  const { asked, fetchFn } = repository({ 'config.json': CONFIG }, { tree: false });
  await assert.rejects(
    ensureStageShards({ repo: 'TestOrg/Unlisted', targetDir: dir, startLayer: 0, endLayer: 1, numLayers: 1, fetchFn }),
    /did not list the files of TestOrg\/Unlisted@main \(HTTP 503\), so no shard is downloaded unchecked/,
  );
  assert.deepEqual(asked, ['(tree)']);
  assert.deepEqual(await readdir(dir), []);
});
