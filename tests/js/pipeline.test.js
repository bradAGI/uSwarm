import assert from 'node:assert/strict';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import {
  IROH_CHUNK_BYTES,
  OP_FORWARD,
  PIPELINE_MAGIC,
  computeLayerSplits,
  encodeFrame,
  planReplicas,
  toByteArray,
} from '../../server/pipeline-wire.js';
import { DEFAULT_STAGE_SERVER } from '../../server/pipeline-cluster.js';
import { ALONE, request, startNode, startRelay, stateWhen } from './helpers.js';

const ROOT = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const MOCK_WORKER = [process.execPath, join(ROOT, 'tests/pipeline-mock-worker.mjs')];

async function createFakeSnapshot(baseDir, repo = 'TestOrg/TestModel-32B', revision = 'abcdef0123456789', numLayers = 28) {
  const dir = join(baseDir, `models--${repo.replace('/', '--')}`, 'snapshots', revision);
  await mkdir(dir, { recursive: true });
  await writeFile(join(dir, 'config.json'), JSON.stringify({
    model_type: 'qwen3',
    num_hidden_layers: numLayers,
    hidden_size: 32,
    vocab_size: 100,
    max_position_embeddings: 4096,
  }));
  // Minimal valid safetensors header so ModelFacts recognizes it cleanly.
  const header = Buffer.from(JSON.stringify({
    'model.embed_tokens.weight': { dtype: 'BF16', shape: [4, 4], data_offsets: [0, 32] },
  }));
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(header.length));
  await writeFile(join(dir, 'model.safetensors'), Buffer.concat([len, header, Buffer.alloc(32)]));
  return dir;
}

test('computeLayerSplits distributes layers proportionally to GPU bandwidth/VRAM', () => {
  // Heterogeneous 3-GPU pipeline: M4 Max (500 GB/s) + RTX 5090 (1600 GB/s) + RX 7900 XTX (950 GB/s)
  const splits = computeLayerSplits(64, [
    { bandwidth_gbps: 500, vram_mb: 36000 },
    { bandwidth_gbps: 1600, vram_mb: 32000 },
    { bandwidth_gbps: 950, vram_mb: 24000 },
  ]);
  assert.equal(splits.length, 3);
  assert.equal(splits[0].start_layer, 0);
  assert.equal(splits[2].end_layer, 64);
  assert.equal(splits[0].end_layer, splits[1].start_layer);
  assert.equal(splits[1].end_layer, splits[2].start_layer);
  const counts = splits.map(s => s.end_layer - s.start_layer);
  // Fastest GPU (stage 1) gets strictly more layers than stage 2, which gets more than stage 0.
  assert.ok(counts[1] > counts[2] && counts[2] > counts[0], `Expected monotonic layer counts, got ${counts}`);
  assert.equal(counts.reduce((a, b) => a + b, 0), 64);

  // Explicit 2-stage split honors manual split point.
  assert.deepEqual(computeLayerSplits(28, [{}, {}], 10), [
    { start_layer: 0, end_layer: 10 },
    { start_layer: 10, end_layer: 28 },
  ]);

  // Replica planning scales out horizontally once a model fits in K stages instead of deepening the ring.
  assert.deepEqual(planReplicas(['h1', 'h2'], 2), [['h1'], ['h2']]);
  assert.deepEqual(planReplicas(['h1', 'h2', 'h3', 'h4'], 3), [['h1', 'h2'], ['h3', 'h4']]);
  assert.deepEqual(planReplicas(['h1', 'h2'], 0), [['h1', 'h2']]);
});

test('pipeline-wire encodes binary frames cleanly and converts buffers without Array.from', () => {
  assert.equal(PIPELINE_MAGIC.toString('ascii'), 'SP01');
  assert.equal(IROH_CHUNK_BYTES, 64 * 1024);
  const payload = Buffer.from([1, 2, 3, 4, 255]);
  const arr = toByteArray(payload);
  assert.deepEqual(arr, [1, 2, 3, 4, 255]);
  const frame = encodeFrame(OP_FORWARD, { session_id: 's1', seq_len: 1 }, payload);
  assert.equal(frame.readUInt8(0), OP_FORWARD);
  assert.equal(frame.readUInt32BE(6), payload.length);
});

test('two paired Sidecar nodes run a 2-stage pipeline over iroh QUIC with streaming SSE, speculative verify, and clean teardown', async t => {
  const relay = await startRelay(t);
  const cacheDir = await mkdtemp(join(tmpdir(), 'sidecar-pipeline-cache-'));
  t.after(() => rm(cacheDir, { recursive: true, force: true }));
  const snapshotDir = await createFakeSnapshot(cacheDir);

  const helper = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'HelperGPU', pipeline_helper: true }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });
  const head = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'HeadMac', pipeline_model_dir: snapshotDir }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });

  const helperId = helper.sidecar.peerId;
  await stateWhen(head, s => s.peers.some(p => p.peer_id === helperId));

  // Unpaired node cannot start a pipeline using helper.
  const badStart = await request(head, 'POST', '/api/pipeline/start', { helpers: [helperId] });
  assert.equal(badStart.status, 403);

  // Pair helper and head using Sidecar's existing HMAC pairing flow.
  await request(helper, 'POST', '/api/cluster/pairing', {});
  const code = helper.sidecar.state().cluster.pairing.code;
  assert.equal((await request(head, 'POST', '/api/cluster/pair', { peer_id: helperId, code })).status, 200);
  assert.equal((await request(head, 'PUT', '/api/settings', { pipeline_helpers: [helperId] })).status, 200);

  // Start the 2-stage pipeline across real iroh QUIC!
  const started = await request(head, 'POST', '/api/pipeline/start', {});
  assert.equal(started.status, 200, JSON.stringify(started.body));
  const pState = started.body.pipeline;
  assert.equal(pState.status, 'running');
  assert.equal(pState.stages.length, 2);
  assert.equal(pState.stages[0].start_layer, 0);
  assert.equal(pState.stages[1].end_layer, 28);
  assert.equal(pState.stages[0].end_layer, pState.stages[1].start_layer);
  assert.equal(helper.sidecar.state().pipeline.helping.length, 1);

  // Verify Sidecar's EngineRegistry automatically discovered the pipeline engine & its model!
  await stateWhen(head, s => s.engines.some(e => e.url === pState.url && e.models.length > 0));
  const listedEngine = head.sidecar.state().engines.find(e => e.url === pState.url);
  assert.equal(listedEngine.cluster?.mode, 'pipeline');
  assert.equal(listedEngine.models[0].name, 'TestOrg/TestModel-32B');

  // Stream a real chat completion through Sidecar's OpenAI-compatible pipeline engine!
  const chatRes = await fetch(`${pState.url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model: 'TestOrg/TestModel-32B',
      messages: [{ role: 'user', content: 'Hello pipeline' }],
      max_tokens: 16,
      stream: true,
    }),
  });
  assert.equal(chatRes.status, 200);
  const sseText = await chatRes.text();
  let assembled = '';
  let usage = null;
  for (const line of sseText.split('\n')) {
    if (!line.startsWith('data: ') || line === 'data: [DONE]') continue;
    const chunk = JSON.parse(line.slice(6));
    assembled += chunk.choices?.[0]?.delta?.content ?? '';
    if (chunk.usage) usage = chunk.usage;
  }
  assert.equal(assembled, 'Sidecar runs fast across GPUs!');
  assert.equal(usage.completion_tokens, 6);

  // Also test with speculative head-node drafting enabled (draft_dir)!
  assert.equal((await request(head, 'POST', '/api/pipeline/stop', {})).status, 200);
  await stateWhen(helper, s => s.pipeline.helping.length === 0);

  const startedSpec = await request(head, 'POST', '/api/pipeline/start', { draftDir: snapshotDir });
  assert.equal(startedSpec.status, 200, JSON.stringify(startedSpec.body));
  assert.equal(startedSpec.body.pipeline.speculative, true);

  const specRes = await fetch(`${startedSpec.body.pipeline.url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model: 'TestOrg/TestModel-32B',
      messages: [{ role: 'user', content: 'Speculative test' }],
      max_tokens: 16,
      stream: false,
    }),
  });
  assert.equal(specRes.status, 200);
  const specJson = await specRes.json();
  assert.equal(specJson.choices[0].message.content, 'Sidecar runs fast across GPUs!');

  // Clean stop removes the engine from Sidecar.
  const stopped = await request(head, 'POST', '/api/pipeline/stop', {});
  assert.equal(stopped.status, 200);
  assert.equal(stopped.body.pipeline.status, 'stopped');
  assert.ok(!stopped.body.engines.some(e => e.url === startedSpec.body.pipeline.url));
});

test('3-stage multi-GPU pipeline spans 3 paired Sidecar nodes over iroh QUIC and tears down cleanly when a helper drops', async t => {
  const relay = await startRelay(t);
  const cacheDir = await mkdtemp(join(tmpdir(), 'sidecar-pipeline3-'));
  t.after(() => rm(cacheDir, { recursive: true, force: true }));
  const snapshotDir = await createFakeSnapshot(cacheDir, 'TestOrg/Giant-70B', '1122334455667788', 30);

  const helper1 = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'GPU1', pipeline_helper: true }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });
  const helper2 = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'GPU2', pipeline_helper: true }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });
  const head = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'Head', pipeline_model_dir: snapshotDir }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });

  const h1Id = helper1.sidecar.peerId;
  const h2Id = helper2.sidecar.peerId;
  await stateWhen(head, s =>
    s.peers.some(p => p.peer_id === h1Id)
    && s.peers.some(p => p.peer_id === h2Id),
  );

  for (const h of [helper1, helper2]) {
    await request(h, 'POST', '/api/cluster/pairing', {});
    const code = h.sidecar.state().cluster.pairing.code;
    assert.equal((await request(head, 'POST', '/api/cluster/pair', { peer_id: h.sidecar.peerId, code })).status, 200);
  }
  await request(head, 'PUT', '/api/settings', { pipeline_helpers: [h1Id, h2Id] });

  const started = await request(head, 'POST', '/api/pipeline/start', {});
  assert.equal(started.status, 200, JSON.stringify(started.body));
  assert.equal(started.body.pipeline.stages.length, 3);
  assert.equal(started.body.pipeline.stages[0].start_layer, 0);
  assert.equal(started.body.pipeline.stages[2].end_layer, 30);

  const res = await fetch(`${started.body.pipeline.url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'TestOrg/Giant-70B', messages: [{ role: 'user', content: '3 stages' }], max_tokens: 16 }),
  });
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.choices[0].message.content, 'Sidecar runs fast across GPUs!');

  // Also verify parallel multi-replica scale-out: 2 helpers with stagesPerReplica=2 run 2 parallel 2-stage replicas!
  assert.equal((await request(head, 'POST', '/api/pipeline/stop', {})).status, 200);
  const startedReplicas = await request(head, 'POST', '/api/pipeline/start', { stagesPerReplica: 2 });
  assert.equal(startedReplicas.status, 200, JSON.stringify(startedReplicas.body));
  assert.equal(startedReplicas.body.pipeline.replicas, 2);
  const [r1, r2] = await Promise.all([
    fetch(`${startedReplicas.body.pipeline.url}/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'TestOrg/Giant-70B', messages: [{ role: 'user', content: 'req 1' }], max_tokens: 16 }),
    }).then(r => r.json()),
    fetch(`${startedReplicas.body.pipeline.url}/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'TestOrg/Giant-70B', messages: [{ role: 'user', content: 'req 2' }], max_tokens: 16 }),
    }).then(r => r.json()),
  ]);
  assert.equal(r1.choices[0].message.content, 'Sidecar runs fast across GPUs!');
  assert.equal(r2.choices[0].message.content, 'Sidecar runs fast across GPUs!');
  assert.ok(head.sidecar.state().pipeline.metrics?.tokens_per_second > 0);

  // Dropping helper2 automatically tears down the pipeline with a clear status.
  await helper2.close();
  await stateWhen(head, s => s.pipeline.status === 'failed');
  assert.match(head.sidecar.state().pipeline.error, /disconnected/i);
});

const LIVE_MLX_PY = process.env.SIDECAR_PIPELINE_MLX_PYTHON;
const LIVE_TORCH_PY = process.env.SIDECAR_PIPELINE_TORCH_PYTHON;
const LIVE_MODEL_DIR = process.env.SIDECAR_PIPELINE_MODEL;

test('LIVE cross-vendor Apple MLX Stage 0 -> PyTorch Stage 1 over two real Sidecar nodes (iroh QUIC)', {
  skip: !(LIVE_MLX_PY && LIVE_TORCH_PY && LIVE_MODEL_DIR) ? 'set SIDECAR_PIPELINE_MLX_PYTHON, SIDECAR_PIPELINE_TORCH_PYTHON, SIDECAR_PIPELINE_MODEL' : false,
}, async t => {
  const relay = await startRelay(t);
  const helper = await startNode(t, {
    ...ALONE,
    nostr_relays: [relay.url],
    nickname: 'TorchPeer',
    pipeline_helper: true,
    pipeline_backend: 'torch',
    pipeline_model_dir: LIVE_MODEL_DIR,
  }, undefined, {
    pipelineWorkerCommand: [LIVE_TORCH_PY, DEFAULT_STAGE_SERVER],
  });
  const head = await startNode(t, {
    ...ALONE,
    nostr_relays: [relay.url],
    nickname: 'AppleMLXHead',
    pipeline_backend: 'mlx',
    pipeline_model_dir: LIVE_MODEL_DIR,
    pipeline_wire_dtype: 'auto',
  }, undefined, {
    pipelineWorkerCommand: [LIVE_MLX_PY, DEFAULT_STAGE_SERVER],
  });

  const helperId = helper.sidecar.peerId;
  await stateWhen(head, s => s.peers.some(p => p.peer_id === helperId));
  await request(helper, 'POST', '/api/cluster/pairing', {});
  const code = helper.sidecar.state().cluster.pairing.code;
  assert.equal((await request(head, 'POST', '/api/cluster/pair', { peer_id: helperId, code })).status, 200);
  await request(head, 'PUT', '/api/settings', { pipeline_helpers: [helperId] });

  const started = await request(head, 'POST', '/api/pipeline/start', {});
  assert.equal(started.status, 200, JSON.stringify(started.body));
  const { stages, url } = started.body.pipeline;
  assert.equal(stages[0].backend, 'mlx');
  assert.equal(stages[1].backend, 'torch');

  // Call through Sidecar's own /v1/chat/completions or directly against the pipeline engine!
  const chatRes = await fetch(`${url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model: started.body.pipeline.model,
      messages: [{ role: 'user', content: 'Explain what a motorcycle sidecar is in one short sentence.' }],
      max_tokens: 24,
      temperature: 0,
      chat_template_kwargs: { enable_thinking: false },
    }),
  });
  assert.equal(chatRes.status, 200);
  const body = await chatRes.json();
  const reply = body.choices[0].message.content;
  assert.ok(reply.length > 10, `Expected real model reply, got: ${JSON.stringify(reply)}`);
  assert.match(reply.toLowerCase(), /sidecar|motorcycle|wheel|attach/);
  assert.ok(body.usage.completion_tokens > 0);
  const m = head.sidecar.state().pipeline.metrics;
  t.diagnostic(`LIVE Apple MLX [${stages[0].start_layer}..${stages[0].end_layer}] -> iroh QUIC -> PyTorch [${stages[1].start_layer}..${stages[1].end_layer}] (${m?.tokens_per_second} tok/s, ${m?.first_token_ms}ms TTFT) reply: ${JSON.stringify(reply)}`);

  assert.equal((await request(head, 'POST', '/api/pipeline/stop', {})).status, 200);

  // Also benchmark LIVE Apple MLX Q4 + speculative drafting over real iroh QUIC!
  const startedSpec = await request(head, 'POST', '/api/pipeline/start', {
    draftDir: LIVE_MODEL_DIR,
    quantizeBits: 4,
  });
  assert.equal(startedSpec.status, 200, JSON.stringify(startedSpec.body));
  const specRes = await fetch(`${startedSpec.body.pipeline.url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model: startedSpec.body.pipeline.model,
      messages: [{ role: 'user', content: 'Explain what a motorcycle sidecar is in two short sentences.' }],
      max_tokens: 32,
      temperature: 0,
      chat_template_kwargs: { enable_thinking: false },
    }),
  });
  assert.equal(specRes.status, 200);
  const specBody = await specRes.json();
  const sm = head.sidecar.state().pipeline.metrics;
  assert.ok(specBody.choices[0].message.content.length > 10);
  t.diagnostic(`LIVE SPECULATIVE (k=5, Q4 MLX -> iroh QUIC -> PyTorch): ${sm?.tokens_per_second} tok/s, ${sm?.first_token_ms}ms TTFT, accept=${Math.round((sm?.speculative_accept_rate ?? 0) * 100)}%`);
  assert.equal((await request(head, 'POST', '/api/pipeline/stop', {})).status, 200);
});
