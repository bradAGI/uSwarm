// What a helper's shard download promises when the index or the download is not what it should be.
// The index (`model.safetensors.index.json`) comes from the repository a head names, so a shard name
// in it is untrusted: one that is not a plain file name is never fetched or written. A download cut
// short is never promoted to the shard's name, so a later start resumes it instead of loading half a
// shard. (Which shards a layer range needs, and resuming, are in tests/server/pipeline/pipeline.test.ts.)
import assert from 'node:assert/strict';
import { mkdir, readFile, readdir, stat, utimes, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import test from 'node:test';

import { describeModelDir } from '../../../src/server/pipeline/cluster/model-dir.ts';
import { POOL_SHARDS_MARKER, clearShardCache, enforceShardDiskCap, ensureStageShards, hasAllStageShards, tensorNeededForStage } from '../../../src/server/pipeline/pipeline-shards.ts';
import { scratchDir } from '../../support/helpers.ts';
import { hubTree } from '../../support/hub-tree.ts';

const CONFIG = Buffer.from(JSON.stringify({ num_hidden_layers: 2 }));

// A repository served by `fetchFn` as the hub serves it: `files` by name at /resolve/main/, and the
// tree API listing each with its digests. `served` may send other bytes than the ones listed, as a
// tampered transfer would; `tree: false` is a hub that does not list. Every URL asked for, in order.
function repository(files: Record<string, Buffer>, { served = files, tree = true }: { served?: Record<string, Buffer | Response>; tree?: boolean } = {}) {
  const asked: string[] = [];
  const fetchFn = async (url: string, init?: RequestInit) => {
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
    if (!body) return new Response('not found', { status: 404 });
    const rangeHdr = (init?.headers as Record<string, string> | undefined)?.range ?? (init?.headers as Record<string, string> | undefined)?.Range;
    const rm = typeof rangeHdr === 'string' ? /^bytes=(\d+)-(\d+)$/.exec(rangeHdr) : null;
    if (rm) {
      const start = Number(rm[1]);
      const end = Math.min(body.length - 1, Number(rm[2]));
      const slice = body.subarray(start, end + 1);
      return new Response(new Uint8Array(slice), {
        status: 206,
        headers: { 'content-range': `bytes ${start}-${end}/${body.length}`, 'content-length': String(slice.length) },
      });
    }
    return new Response(new Uint8Array(body));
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

// Clearing the shard cache deletes the layer shards pools downloaded into the models folder:
// everything under `pipeline-shards/`, and the `models--<org>--<name>` folders a shard download made
// (marked with POOL_SHARDS_MARKER), except those of a pool in use. What else the models folder holds
// is the owner's and stays: a Hugging Face cache's own `models--` folders, a model file, a Library
// download (named `<org>-<name>-<commit>`), any other folder.
async function placed(modelsDir: string, files: Record<string, number>) {
  for (const [path, bytes] of Object.entries(files)) {
    await mkdir(join(modelsDir, path, '..'), { recursive: true });
    await writeFile(join(modelsDir, path), Buffer.alloc(bytes, 1));
  }
}
const filesLeft = async (dir: string) => (await readdir(dir, { recursive: true })).map(path => path.replaceAll('\\', '/')).filter(path => /\.\w+$/.test(path) && !path.endsWith(POOL_SHARDS_MARKER)).sort();

test('clearing the shard cache removes only pool shards no pool uses, never a Hugging Face cache\'s own folders, and says exactly what it freed', async () => {
  const modelsDir = await scratchDir();
  await placed(modelsDir, {
    'pipeline-shards/org--staged/model-00001-of-00002.safetensors': 100,
    'models--org--old/snapshots/abc/model-00001-of-00002.safetensors': 200,
    'models--org--old/snapshots/abc/config.json': 5,
    [`models--org--old/${POOL_SHARDS_MARKER}`]: 0,
    'models--Org--InUse/snapshots/def/model-00001-of-00001.safetensors': 300,
    [`models--Org--InUse/${POOL_SHARDS_MARKER}`]: 0,
    // Downloaded by the owner's other tools into the same Hugging Face cache: no marker.
    'models--meta-llama--Llama-3.2-1B/snapshots/ghi/model.safetensors': 400,
    'standalone.gguf': 40,
    'Qwen-Qwen3-4B-GGUF-1a2b3c4d/Qwen3-4B-Q4_K_M.gguf': 50,
    'notes/readme.txt': 7,
  });

  const cleared = await clearShardCache({ modelsDir, keepRepos: ['org/inuse'] });
  assert.deepEqual({ ...cleared, removed: [...cleared.removed].sort() }, { removed: ['org/old', 'org/staged'], kept: ['Org/InUse'], freed_bytes: 305 });
  assert.deepEqual(await filesLeft(modelsDir), [
    'Qwen-Qwen3-4B-GGUF-1a2b3c4d/Qwen3-4B-Q4_K_M.gguf',
    'models--Org--InUse/snapshots/def/model-00001-of-00001.safetensors',
    'models--meta-llama--Llama-3.2-1B/snapshots/ghi/model.safetensors',
    'notes/readme.txt',
    'standalone.gguf',
  ]);
  // Nothing to clear is nothing freed, and no models folder clears nothing.
  assert.deepEqual(await clearShardCache({ modelsDir, keepRepos: ['org/inuse'] }), { removed: [], kept: ['Org/InUse'], freed_bytes: 0 });
  assert.deepEqual(await clearShardCache({ modelsDir: '' }), { removed: [], kept: [], freed_bytes: 0 });
});

test('the disk cap evicts the oldest pool shards first and never a Hugging Face cache\'s own folder, however old', async () => {
  const modelsDir = await scratchDir();
  await placed(modelsDir, {
    'models--someone--theirs/snapshots/a/model.safetensors': 500,
    'models--org--older/snapshots/b/model.safetensors': 300,
    [`models--org--older/${POOL_SHARDS_MARKER}`]: 0,
    'models--org--newer/snapshots/c/model.safetensors': 300,
    [`models--org--newer/${POOL_SHARDS_MARKER}`]: 0,
  });
  // The owner's folder is the oldest of all; the pools' "older" is older than "newer".
  const age = async (path: string, secondsAgo: number) => {
    const when = new Date(Date.now() - secondsAgo * 1000);
    await utimes(join(modelsDir, path), when, when);
  };
  await age('models--someone--theirs/snapshots/a/model.safetensors', 3000);
  await age('models--org--older/snapshots/b/model.safetensors', 2000);
  await age('models--org--newer/snapshots/c/model.safetensors', 1000);
  // The pools' shards hold 600 bytes; a cap of 400 evicts the older and keeps the newer.
  const { evicted, totalBytes } = await enforceShardDiskCap({ modelsDir, maxBytes: 400 });
  assert.deepEqual([evicted, totalBytes], [['models--org--older'], 300]);
  assert.deepEqual(await filesLeft(modelsDir), ['models--org--newer/snapshots/c/model.safetensors', 'models--someone--theirs/snapshots/a/model.safetensors']);
});

test('a shard download marks the models-- folder it makes as the pools\', and never one that was there before', async () => {
  const modelsDir = await scratchDir();
  const index = { weight_map: { 'model.layers.0.mlp.weight': 'model-00001-of-00001.safetensors' } };
  const files = { 'config.json': CONFIG, 'model.safetensors.index.json': Buffer.from(JSON.stringify(index)), 'model-00001-of-00001.safetensors': Buffer.alloc(10, 1) };
  const download = (repo: string) => ensureStageShards({
    repo, targetDir: join(modelsDir, `models--${repo.replace('/', '--')}`, 'snapshots', 'main'), startLayer: 0, endLayer: 1, numLayers: 1, fetchFn: repository(files).fetchFn,
  });
  await download('TestOrg/Fresh');
  assert.equal((await stat(join(modelsDir, 'models--TestOrg--Fresh', POOL_SHARDS_MARKER))).isFile(), true);
  // A folder the owner's own cache already had is topped up with shards, and stays the owner's.
  await mkdir(join(modelsDir, 'models--TestOrg--Theirs', 'snapshots', 'main'), { recursive: true });
  await download('TestOrg/Theirs');
  await assert.rejects(stat(join(modelsDir, 'models--TestOrg--Theirs', POOL_SHARDS_MARKER)), { code: 'ENOENT' });
  assert.deepEqual((await clearShardCache({ modelsDir })).removed, ['TestOrg/Fresh']);
  assert.equal((await stat(join(modelsDir, 'models--TestOrg--Theirs', 'snapshots', 'main', 'model-00001-of-00001.safetensors'))).isFile(), true);
});

test('Mistral 5 params.json models count hybrid blocks, flag MoE/MXFP4, and Range-slice scattered shards into stage-s-e.safetensors', async () => {
  const mkSafetensors = (tensors: Record<string, Buffer>) => {
    const hdr: Record<string, any> = {};
    const parts: Buffer[] = [];
    let off = 0;
    for (const [name, data] of Object.entries(tensors)) {
      hdr[name] = { dtype: 'U8', shape: [data.length], data_offsets: [off, off + data.length] };
      parts.push(data);
      off += data.length;
    }
    const hBuf = Buffer.from(JSON.stringify(hdr), 'utf8');
    const len = Buffer.alloc(8);
    len.writeBigUInt64LE(BigInt(hBuf.length), 0);
    return Buffer.concat([len, hBuf, ...parts]);
  };

  // 4-block hybrid pattern: M- (block 0: sub 0,1), *E (block 1: sub 2,3), ME (block 2: sub 4,5), M- (block 3: sub 6,7).
  const params = {
    dim: 3072,
    n_layers: 8,
    hybrid_layer_pattern: 'M-*EMEM-',
    moe: { num_experts: 512, num_experts_per_tok: 10, experts_fake_quant: 'mxfp4' },
    residual: { wide_residual: { num_residuals: 3, retention: { max_forget: 0.1 } } },
    converted: { PackMxfp4RoutedExperts: true },
  };
  // Scatter block 0 tensors across 3 large shards filled mostly with later blocks so Range slicing saves >80%.
  const s1 = mkSafetensors({ 'layers.0.attention.wq.weight': Buffer.alloc(16, 11), 'layers.4.experts.0.w1.weight': Buffer.alloc(4096, 1) });
  const s2 = mkSafetensors({ 'layers.1.ffn.ffn.w1.weight': Buffer.alloc(16, 22), 'layers.6.attention.wq.weight': Buffer.alloc(4096, 2) });
  const s3 = mkSafetensors({ 'tok_embeddings.weight': Buffer.alloc(32, 33), 'layers.7.ffn.ffn.w1.weight': Buffer.alloc(4096, 3), 'output.weight': Buffer.alloc(32, 44) });
  const index = {
    metadata: { total_size: s1.length + s2.length + s3.length },
    weight_map: {
      'layers.0.attention.wq.weight': 'consolidated-00001-of-00003.safetensors',
      'layers.4.experts.0.w1.weight': 'consolidated-00001-of-00003.safetensors',
      'layers.1.ffn.ffn.w1.weight': 'consolidated-00002-of-00003.safetensors',
      'layers.6.attention.wq.weight': 'consolidated-00002-of-00003.safetensors',
      'tok_embeddings.weight': 'consolidated-00003-of-00003.safetensors',
      'layers.7.ffn.ffn.w1.weight': 'consolidated-00003-of-00003.safetensors',
      'output.weight': 'consolidated-00003-of-00003.safetensors',
    },
  };
  const files = {
    'params.json': Buffer.from(JSON.stringify(params)),
    'consolidated.safetensors.index.json': Buffer.from(JSON.stringify(index)),
    'tekken.json': Buffer.from('{"config":{"default_num_special_tokens":1000},"vocab":[],"special_tokens":[]}'),
    'consolidated-00001-of-00003.safetensors': s1,
    'consolidated-00002-of-00003.safetensors': s2,
    'consolidated-00003-of-00003.safetensors': s3,
  };
  const dir = await scratchDir();
  const { fetchFn } = repository(files);
  const res = await ensureStageShards({
    repo: 'mistralai/TestChonk',
    targetDir: dir,
    startLayer: 0,
    endLayer: 1,
    numLayers: 4,
    includeTokenizer: true,
    fetchFn,
  });
  assert.ok(res.downloaded.includes('stage-0-1.safetensors'));
  assert.ok(res.downloaded.includes('tekken.json'));
  assert.equal(await hasAllStageShards({ dir, startLayer: 0, endLayer: 1, numLayers: 4 }), true);

  // Verify the sliced stage file holds ONLY block 0 + tok_embeddings, not block 2/3 or output.weight.
  const sliced = await readFile(join(dir, 'stage-0-1.safetensors'));
  const hLen = Number(sliced.readBigUInt64LE(0));
  const hdr = JSON.parse(sliced.subarray(8, 8 + hLen).toString('utf8'));
  const names = Object.keys(hdr).filter(k => k !== '__metadata__').sort();
  assert.deepEqual(names, ['layers.0.attention.wq.weight', 'layers.1.ffn.ffn.w1.weight', 'tok_embeddings.weight']);

  const info = await describeModelDir(dir);
  assert.deepEqual([info.numLayers, info.hiddenSize, info.isMoe, info.onDiskBits], [4, 3072, true, 4]);

  // Mistral 5 native MTP weights (`mtp_*`) and shared `tok_embeddings.weight` belong on the last stage.
  assert.equal(tensorNeededForStage('mtp_linear.weight', { startLayer: 0, endLayer: 2, numLayers: 4, hasMtp: true }), false);
  assert.equal(tensorNeededForStage('mtp_linear.weight', { startLayer: 2, endLayer: 4, numLayers: 4, hasMtp: true }), true);
  assert.equal(tensorNeededForStage('mtp_layers.0.experts.0.w1.weight', { startLayer: 2, endLayer: 4, numLayers: 4, hasMtp: true }), true);
  assert.equal(tensorNeededForStage('tok_embeddings.weight', { startLayer: 2, endLayer: 4, numLayers: 4, hasMtp: true }), true);

  // Split (Head + Tail) with extraRanges across only 2 giant shards still Range-slices BOTH stages
  // instead of pulling full shards (e.g. ~10 GB instead of 38 GB on NemoChonk-Flash).
  const ht1 = mkSafetensors({ 'layers.0.attention.wq.weight': Buffer.alloc(16, 1), 'layers.1.ffn.ffn.w1.weight': Buffer.alloc(16, 2), 'layers.4.experts.0.w1.weight': Buffer.alloc(8192, 9) });
  const ht2 = mkSafetensors({ 'tok_embeddings.weight': Buffer.alloc(32, 3), 'layers.6.attention.wq.weight': Buffer.alloc(16, 4), 'layers.7.ffn.ffn.w1.weight': Buffer.alloc(16, 5), 'output.weight': Buffer.alloc(32, 6), 'layers.5.experts.0.w1.weight': Buffer.alloc(8192, 8) });
  const htIndex = {
    metadata: { total_size: ht1.length + ht2.length },
    weight_map: {
      'layers.0.attention.wq.weight': 'consolidated-00001-of-00002.safetensors',
      'layers.1.ffn.ffn.w1.weight': 'consolidated-00001-of-00002.safetensors',
      'layers.4.experts.0.w1.weight': 'consolidated-00001-of-00002.safetensors',
      'tok_embeddings.weight': 'consolidated-00002-of-00002.safetensors',
      'layers.6.attention.wq.weight': 'consolidated-00002-of-00002.safetensors',
      'layers.7.ffn.ffn.w1.weight': 'consolidated-00002-of-00002.safetensors',
      'output.weight': 'consolidated-00002-of-00002.safetensors',
      'layers.5.experts.0.w1.weight': 'consolidated-00002-of-00002.safetensors',
    },
  };
  const htDir = await scratchDir();
  const htRes = await ensureStageShards({
    repo: 'mistralai/TestChonkHT',
    targetDir: htDir,
    startLayer: 0,
    endLayer: 1,
    extraRanges: [{ start_layer: 3, end_layer: 4 }],
    numLayers: 4,
    includeTokenizer: false,
    fetchFn: repository({
      'params.json': Buffer.from(JSON.stringify(params)),
      'consolidated.safetensors.index.json': Buffer.from(JSON.stringify(htIndex)),
      'consolidated-00001-of-00002.safetensors': ht1,
      'consolidated-00002-of-00002.safetensors': ht2,
    }).fetchFn,
  });
  assert.ok(htRes.downloaded.includes('stage-0-1.safetensors'));
  assert.ok(htRes.downloaded.includes('stage-3-4.safetensors'));
  const headSliced = await readFile(join(htDir, 'stage-0-1.safetensors'));
  const headHdr = JSON.parse(headSliced.subarray(8, 8 + Number(headSliced.readBigUInt64LE(0))).toString('utf8'));
  assert.deepEqual(Object.keys(headHdr).filter(k => k !== '__metadata__').sort(), ['layers.0.attention.wq.weight', 'layers.1.ffn.ffn.w1.weight', 'tok_embeddings.weight']);
  const tailSliced = await readFile(join(htDir, 'stage-3-4.safetensors'));
  const tailHdr = JSON.parse(tailSliced.subarray(8, 8 + Number(tailSliced.readBigUInt64LE(0))).toString('utf8'));
  assert.deepEqual(Object.keys(tailHdr).filter(k => k !== '__metadata__').sort(), ['layers.6.attention.wq.weight', 'layers.7.ffn.ffn.w1.weight', 'output.weight']);
});
