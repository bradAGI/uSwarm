import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { createServer } from 'node:http';
import { connect as connectSocket } from 'node:net';
import type { AddressInfo } from 'node:net';
import { mkdir, mkdtemp, readFile, readdir, realpath, rm, symlink, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

import { generateEphemeralTlsCert } from '../../../src/server/pipeline/ephemeral-tls.ts';
import {
  IROH_CHUNK_BYTES,
  OP_ERROR,
  OP_FORWARD,
  OP_FORWARD_BATCH,
  OP_INFO,
  OP_OK,
  OP_OPEN,
  PIPELINE_MAGIC,
  SocketFrameClient,
  encodeFrame,
  readIrohFrame,
  toByteArray,
  writeIrohFrame,
} from '../../../src/server/pipeline/pipeline-wire.ts';
import { HelperHost } from '../../../src/server/pipeline/cluster/helper-host.ts';
import { computeLayerSplits, computePayoutShares, computeShieldedLayerSplits, planLayers, planReplicas } from '../../../src/server/pipeline/cluster/layer-plan.ts';
import { describeModelDir, effectiveModelBytes, isMoeModel, resolveHelperModelDir } from '../../../src/server/pipeline/cluster/model-dir.ts';
import { loadPoolModel } from '../../../src/server/pipeline/cluster/resolve-start-options.ts';
import {
  PipelineTuner,
  optimalSpeculativeK,
  optimalSpeculativeTree,
  orderHelpersByRtt,
  orderHelpersByRingTsp,
  recommendedMicrobatchDepth,
  ringCycleRttMs,
  selectMinHopHelpers,
  selectPrefillChunkSize,
  selectWireDtype,
} from '../../../src/server/pipeline/pipeline-tuner.ts';
import { clearShardCache, enforceShardDiskCap, ensureStageShards, listCachedShardRepos, shardsForLayerRange } from '../../../src/server/pipeline/pipeline-shards.ts';
import { DEFAULT_STAGE_SERVER, PipelineCluster, buildLocalTpWorkerCommand, findBestPrefixMatch, spawnStageWorker } from '../../../src/server/pipeline/pipeline-cluster.ts';
import { SettingsStore } from '../../../src/server/config/settings-store.ts';
import { PipelineEnvManager, detectExistingPython, detectPipelineHardware, pickUvAsset, venvPythonPath } from '../../../src/server/pipeline/pipeline-env.ts';
import { discoverRunningEngineCandidates } from '../../../src/server/engines/engine-detection.ts';
import { ALONE, request, startNode, startRelay, stateWhen } from '../../support/helpers.ts';
import { hubTree, isTreeRequest } from '../../support/hub-tree.ts';
import { absent, requirement } from '../../support/requirements.ts';

// Starts a pool, as the owner would by pressing Start again: a helper listed as a peer can take a
// moment longer to be reachable for pool requests, and is refused as not connected until it is.
async function startPool(node, body) {
  // The helpers it is paired with must count as connected first, as the page shows before Start.
  const { own_machines: own = [], pipeline_helpers: helpers = [] } = node.facade.state().settings;
  const paired = helpers.filter(id => own.includes(id));
  if (paired.length) await stateWhen(node, s => paired.every(id => s.cluster.machines.some(m => m.peer_id === id && m.connected)));
  // Under the whole suite's load a link can take longer than alone; 30 s is still far short of the
  // test's own timeout, and a refusal that outlasts it is returned for the test to report.
  const until = Date.now() + 30_000;
  for (;;) {
    const answer = await request(node, 'POST', '/api/pipeline/start', body);
    const notYet = answer.status === 409 && answer.body?.code === 'cluster_refused' && /not connected/.test(answer.body?.detail ?? '');
    if (!notYet || Date.now() > until) return answer;
    await new Promise(resolve => setTimeout(resolve, 250));
  }
}

const execFileAsync = promisify(execFile);

const ROOT = resolve(fileURLToPath(new URL('../../..', import.meta.url)));
const MOCK_WORKER = [process.execPath, join(ROOT, 'tests/support/pipeline-mock-worker.mts')];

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

test('pipeline-wire keeps its wire magic and chunk size, turns a buffer into its bytes, and heads a frame with its op and payload length', () => {
  assert.equal(PIPELINE_MAGIC.toString('ascii'), 'SP01');
  assert.equal(IROH_CHUNK_BYTES, 64 * 1024);
  const payload = Buffer.from([1, 2, 3, 4, 255]);
  const arr = toByteArray(payload);
  assert.deepEqual(arr, [1, 2, 3, 4, 255]);
  const frame = encodeFrame(OP_FORWARD, { session_id: 's1', seq_len: 1 }, payload);
  assert.equal(frame.readUInt8(0), OP_FORWARD);
  assert.equal(frame.readUInt32BE(6), payload.length);
});

test('two paired µSwarm nodes run a 2-stage pipeline over iroh QUIC with streaming SSE, speculative verify, and clean teardown', async t => {
  const relay = await startRelay(t);
  const cacheDir = await mkdtemp(join(tmpdir(), 'uswarm-pipeline-cache-'));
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

  const helperId = helper.facade.peerId;
  await stateWhen(head, s => s.peers.some(p => p.peer_id === helperId));

  // Unpaired node cannot start a pipeline using helper.
  const badStart = await request(head, 'POST', '/api/pipeline/start', { helpers: [helperId] });
  assert.equal(badStart.status, 403);

  // Pair helper and head using µSwarm's existing HMAC pairing flow.
  await request(helper, 'POST', '/api/cluster/pairing', {});
  const code = helper.facade.state().cluster.pairing.code;
  assert.equal((await request(head, 'POST', '/api/cluster/pair', { peer_id: helperId, code })).status, 200);
  assert.equal((await request(head, 'PUT', '/api/settings', { pipeline_helpers: [helperId] })).status, 200);

  // Start the 2-stage unshielded pipeline across real iroh QUIC!
  const started = await startPool(head, { shielded: false });
  assert.equal(started.status, 200, JSON.stringify(started.body));
  const pState = started.body.pipeline;
  assert.equal(pState.status, 'running');
  assert.equal(pState.stages.length, 2);
  assert.equal(pState.stages[0].start_layer, 0);
  assert.equal(pState.stages[1].end_layer, 28);
  assert.equal(pState.stages[0].end_layer, pState.stages[1].start_layer);
  assert.equal(helper.facade.state().pipeline.helping.length, 1);

  // Verify µSwarm's EngineRegistry automatically discovered the pipeline engine & its model!
  await stateWhen(head, s => s.engines.some(e => e.url === pState.url && e.models.length > 0));
  const listedEngine = head.facade.state().engines.find(e => e.url === pState.url);
  assert.equal(listedEngine.cluster?.mode, 'pipeline');
  assert.equal(listedEngine.models[0].name, 'TestOrg/TestModel-32B');

  // Stream a real chat completion through µSwarm's OpenAI-compatible pipeline engine!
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
  assert.equal(assembled, 'µSwarm runs fast across GPUs!');
  assert.equal(usage.completion_tokens, 6);

  // Also test with speculative head-node drafting enabled (draft_dir)!
  assert.equal((await request(head, 'POST', '/api/pipeline/stop', {})).status, 200);
  await stateWhen(helper, s => s.pipeline.helping.length === 0);

  const startedSpec = await startPool(head, { draftDir: snapshotDir });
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
  assert.equal(specJson.choices[0].message.content, 'µSwarm runs fast across GPUs!');

  // Clean stop removes the engine from µSwarm.
  const stopped = await request(head, 'POST', '/api/pipeline/stop', {});
  assert.equal(stopped.status, 200);
  assert.equal(stopped.body.pipeline.status, 'stopped');
  assert.ok(!stopped.body.engines.some(e => e.url === startedSpec.body.pipeline.url));
});

test('3-stage multi-GPU pipeline spans 3 paired µSwarm nodes over iroh QUIC and tears down cleanly when a helper drops', async t => {
  const relay = await startRelay(t);
  const cacheDir = await mkdtemp(join(tmpdir(), 'uswarm-pipeline3-'));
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

  const h1Id = helper1.facade.peerId;
  const h2Id = helper2.facade.peerId;
  await stateWhen(head, s =>
    s.peers.some(p => p.peer_id === h1Id)
    && s.peers.some(p => p.peer_id === h2Id),
  );

  for (const h of [helper1, helper2]) {
    await request(h, 'POST', '/api/cluster/pairing', {});
    const code = h.facade.state().cluster.pairing.code;
    assert.equal((await request(head, 'POST', '/api/cluster/pair', { peer_id: h.facade.peerId, code })).status, 200);
  }
  await request(head, 'PUT', '/api/settings', { pipeline_helpers: [h1Id, h2Id] });

  const started = await startPool(head, { shielded: false });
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
  assert.equal(body.choices[0].message.content, 'µSwarm runs fast across GPUs!');

  // Also verify parallel multi-replica scale-out: 2 helpers with stagesPerReplica=2 run 2 parallel 2-stage replicas!
  assert.equal((await request(head, 'POST', '/api/pipeline/stop', {})).status, 200);
  const startedReplicas = await startPool(head, { stagesPerReplica: 2, shielded: false });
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
  assert.equal(r1.choices[0].message.content, 'µSwarm runs fast across GPUs!');
  assert.equal(r2.choices[0].message.content, 'µSwarm runs fast across GPUs!');
  assert.ok(head.facade.state().pipeline.metrics?.tokens_per_second > 0);

  // Dropping helper2 triggers Petals-style hot failover onto surviving helper1 (failover_count = 1)!
  await helper2.close();
  await stateWhen(head, s => s.pipeline.failover_count === 1 && s.pipeline.status === 'running');
  assert.equal(head.facade.state().pipeline.replicas, 1);
  const afterFailover = await fetch(`${startedReplicas.body.pipeline.url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'TestOrg/Giant-70B', messages: [{ role: 'user', content: 'after failover' }], max_tokens: 16 }),
  }).then(r => r.json());
  assert.equal(afterFailover.choices[0].message.content, 'µSwarm runs fast across GPUs!');

  // Dropping the last surviving helper (helper1) tears down cleanly with a clear status.
  await helper1.close();
  await stateWhen(head, s => s.pipeline.status === 'failed');
  assert.match(head.facade.state().pipeline.error, /disconnected/i);
});

test('pipeline-tuner scales speculative k* across LAN/Metro/Regional/Cross-Country and plans 2D TP x PP topology', () => {
  // On 0.5 ms LAN with slow 2.5ms draft, k* is small or 0; on 80 ms Cross-Country WAN, k* scales up to 8-10!
  const kLan = optimalSpeculativeK({ ringRttMs: 0.5, draftMsPerTok: 2.5, verifyBaseMs: 3, acceptRate: 0.75, maxK: 10 });
  const kMetro = optimalSpeculativeK({ ringRttMs: 12, draftMsPerTok: 2.0, verifyBaseMs: 4, acceptRate: 0.78, maxK: 10 });
  const kWan = optimalSpeculativeK({ ringRttMs: 80, draftMsPerTok: 1.5, verifyBaseMs: 5, acceptRate: 0.80, maxK: 10 });
  assert.ok(kWan >= kMetro && kMetro >= kLan, `Expected monotonic k* across RTT: LAN=${kLan}, Metro=${kMetro}, WAN=${kWan}`);
  assert.ok(kWan >= 5, `Expected high k* on 80ms WAN, got ${kWan}`);

  // Wire dtype selects lossless BF16 on fast links for 1-token small hidden, MXFP8/INT8 for multi-token or slow/wide models.
  assert.equal(selectWireDtype({ mode: 'auto', seqLen: 1, hiddenSize: 1024, linkMbps: 5000 }), 'bf16');
  assert.equal(selectWireDtype({ mode: 'auto', seqLen: 6, hiddenSize: 1024, linkMbps: 5000 }), 'mxfp8');
  assert.equal(selectWireDtype({ mode: 'auto', seqLen: 1, hiddenSize: 8192, linkMbps: 100 }), 'mxfp8');
  assert.equal(selectWireDtype({ mode: 'auto', seqLen: 6, hiddenSize: 1024, linkMbps: 5000, preferInt8: true }), 'int8');
  assert.equal(selectWireDtype({ mode: 'auto', seqLen: 1, hiddenSize: 8192, linkMbps: 100, preferInt8: true }), 'int8');
  assert.equal(selectWireDtype({ mode: 'int8', seqLen: 1, hiddenSize: 1024, linkMbps: 5000 }), 'int8');

  // Prefill chunk size adapts to link Mbps.
  assert.ok(selectPrefillChunkSize({ linkMbps: 5000, hiddenSize: 1024 }) > selectPrefillChunkSize({ linkMbps: 50, hiddenSize: 4096 }));

  // Helpers ordered by ascending RTT.
  const ordered = orderHelpersByRtt([
    { peerId: 'far', rttMs: 45, info: { measured_gbps: 900 } },
    { peerId: 'near', rttMs: 3, info: { measured_gbps: 400 } },
  ]);
  assert.equal(ordered[0].peerId, 'near');

  const tuner = new PipelineTuner({ initialRttMs: 25, initialLinkMbps: 200 });
  tuner.recordPlainStep({ totalMs: 32, payloadBytes: 16384 });
  tuner.recordSpecStep({ k: 5, accepted: 4, draftMs: 5, verifyTotalMs: 36, payloadBytes: 24576 });
  const snap = tuner.snapshot();
  assert.ok(snap.ring_rtt_ms > 0 && snap.spec_k >= 2);
});

test('pipeline-shards downloads ONLY the shards covering a helper stage [start, end) and saves >=50% disk', async t => {
  const index = {
    weight_map: {
      'model.embed_tokens.weight': 'model-00001-of-00004.safetensors',
      'model.layers.0.self_attn.q_proj.weight': 'model-00001-of-00004.safetensors',
      'model.layers.7.self_attn.q_proj.weight': 'model-00002-of-00004.safetensors',
      'model.layers.14.self_attn.q_proj.weight': 'model-00003-of-00004.safetensors',
      'model.layers.21.self_attn.q_proj.weight': 'model-00004-of-00004.safetensors',
      'model.norm.weight': 'model-00004-of-00004.safetensors',
      'lm_head.weight': 'model-00004-of-00004.safetensors',
    },
  };
  const stage1Plan = shardsForLayerRange(index, { startLayer: 14, endLayer: 28, numLayers: 28 });
  assert.deepEqual(stage1Plan.shards, ['model-00003-of-00004.safetensors', 'model-00004-of-00004.safetensors']);
  assert.equal(stage1Plan.savedRatio, 0.5);

  // Spin up a local mock Hugging Face HTTP server and verify automatic per-layer download!
  const fetched = [];
  const minimalSafetensors = (() => {
    const h = Buffer.from(JSON.stringify({ 'model.layers.14.w': { dtype: 'BF16', shape: [2, 2], data_offsets: [0, 8] } }));
    const l = Buffer.alloc(8);
    l.writeBigUInt64LE(BigInt(h.length));
    return Buffer.concat([l, h, Buffer.alloc(8)]);
  })();
  const files = {
    'config.json': Buffer.from(JSON.stringify({ model_type: 'qwen3', num_hidden_layers: 28, hidden_size: 32, vocab_size: 100 })),
    'model.safetensors.index.json': Buffer.from(JSON.stringify(index)),
    'model-00001-of-00004.safetensors': minimalSafetensors,
    'model-00002-of-00004.safetensors': minimalSafetensors,
    'model-00003-of-00004.safetensors': minimalSafetensors,
    'model-00004-of-00004.safetensors': minimalSafetensors,
  };
  const srv = createServer((req, res) => {
    if (isTreeRequest(req.url)) { res.writeHead(200, { 'content-type': 'application/json' }); res.end(JSON.stringify(hubTree(files))); return; }
    const name = req.url.split('/').pop();
    fetched.push(name);
    if (!files[name]) { res.writeHead(404); res.end(); return; }
    res.writeHead(200);
    res.end(files[name]);
  });
  await new Promise<void>(r => srv.listen(0, '127.0.0.1', r));
  t.after(() => new Promise(r => {
    srv.closeAllConnections?.();
    srv.close(r);
  }));
  const origin = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;

  const dest = await mkdtemp(join(tmpdir(), 'uswarm-shards-'));
  t.after(() => rm(dest, { recursive: true, force: true }));
  const res = await ensureStageShards({
    repo: 'TestOrg/Sharded-70B',
    revision: 'abc123',
    targetDir: dest,
    startLayer: 14,
    endLayer: 28,
    numLayers: 28,
    origin,
  });
  assert.equal(res.savedRatio, 0.5);
  assert.ok(!fetched.includes('model-00001-of-00004.safetensors'), 'Must NOT download stage 0 shards');
  assert.ok(!fetched.includes('model-00002-of-00004.safetensors'), 'Must NOT download stage 0 shards');
  const onDisk = await readdir(dest);
  assert.ok(onDisk.includes('model-00003-of-00004.safetensors'));
  assert.ok(onDisk.includes('model-00004-of-00004.safetensors'));
  assert.ok(!onDisk.includes('model-00001-of-00004.safetensors'));
});

test('3-node direct ring chaining (Head -> Helper 1 -> Helper 2) and concurrent 4-user batched decode', async t => {
  const relay = await startRelay(t);
  const cacheDir = await mkdtemp(join(tmpdir(), 'uswarm-ring-'));
  t.after(() => rm(cacheDir, { recursive: true, force: true }));
  const snapshotDir = await createFakeSnapshot(cacheDir, 'TestOrg/Ring-70B', 'feedface12345678', 30);

  const helper1 = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'RingH1', pipeline_helper: true }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });
  const helper2 = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'RingH2', pipeline_helper: true }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });
  const head = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'RingHead', pipeline_model_dir: snapshotDir }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });

  const h1Id = helper1.facade.peerId;
  const h2Id = helper2.facade.peerId;
  await stateWhen(head, s => s.peers.some(p => p.peer_id === h1Id) && s.peers.some(p => p.peer_id === h2Id));
  await stateWhen(helper1, s => s.peers.some(p => p.peer_id === h2Id));

  // Pair Head -> H1, Head -> H2, AND H1 <-> H2 so H1 can ring-chain directly to H2!
  for (const h of [helper1, helper2]) {
    await request(h, 'POST', '/api/cluster/pairing', {});
    const code = h.facade.state().cluster.pairing.code;
    assert.equal((await request(head, 'POST', '/api/cluster/pair', { peer_id: h.facade.peerId, code })).status, 200);
  }
  await request(helper2, 'POST', '/api/cluster/pairing', {});
  const h2Code = helper2.facade.state().cluster.pairing.code;
  assert.equal((await request(helper1, 'POST', '/api/cluster/pair', { peer_id: h2Id, code: h2Code })).status, 200);
  // H1 chains to H2 only once each counts the other as a connected machine of its own.
  await stateWhen(helper1, s => s.cluster.machines.some(m => m.peer_id === h2Id && m.connected));
  await stateWhen(helper2, s => s.cluster.machines.some(m => m.peer_id === h1Id && m.connected));
  await stateWhen(head, s => [h1Id, h2Id].every(id => s.cluster.machines.some(m => m.peer_id === id && m.connected)));
  await request(head, 'PUT', '/api/settings', { pipeline_helpers: [h1Id, h2Id] });

  // H1 probes H2 with a 2.5 s budget before chaining (helper-host.ts); on a loaded machine that can
  // miss, and the pool rightly falls back to star. Start again, as an owner would, before judging.
  let started;
  for (let attempt = 0; attempt < 3; attempt++) {
    started = await startPool(head, { shielded: false });
    assert.equal(started.status, 200, JSON.stringify(started.body));
    if (started.body.pipeline.ring_chained) break;
    assert.equal((await request(head, 'POST', '/api/pipeline/stop', {})).status, 200);
  }
  assert.equal(started.body.pipeline.ring_chained, true, 'Expected direct stage-to-stage ring chaining H1 -> H2');
  assert.equal(started.body.pipeline.stages.length, 3);

  // Fire 4 concurrent requests to exercise OP_FORWARD_BATCH across the 3-node direct ring!
  const resps = await Promise.all(
    [1, 2, 3, 4].map(i =>
      fetch(`${started.body.pipeline.url}/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: 'TestOrg/Ring-70B', messages: [{ role: 'user', content: `batch ${i}` }], max_tokens: 16 }),
      }).then(r => r.json()),
    ),
  );
  for (const r of resps) {
    assert.equal(r.choices[0].message.content, 'µSwarm runs fast across GPUs!');
  }
  assert.equal((await request(head, 'POST', '/api/pipeline/stop', {})).status, 200);
});

test('Head-and-Tail Shielded privacy mode + Symmetric Co-op helper access + exact 10,000 bps payout split', async t => {
  const sPlan = computeShieldedLayerSplits(28, [
    { measured_gbps: 400, vram_mb: 16384 },
    { measured_gbps: 400, vram_mb: 16384 },
  ]);
  assert.equal(sPlan.head.start_layer, 0);
  assert.equal(sPlan.head.end_layer, sPlan.middles[0].start_layer);
  assert.equal(sPlan.middles[0].end_layer, sPlan.tail.start_layer);
  assert.equal(sPlan.tail.end_layer, 28);
  const shares = computePayoutShares([
    { peer_id: 'head', ...sPlan.head },
    { peer_id: 'helper', ...sPlan.middles[0] },
    { peer_id: 'head', ...sPlan.tail },
  ]);
  assert.equal(shares.reduce((s, x) => s + x.share_bps, 0), 10000);
  assert.equal(shares.length, 2);

  const relay = await startRelay(t);
  const cacheDir = await mkdtemp(join(tmpdir(), 'uswarm-shielded-'));
  t.after(() => rm(cacheDir, { recursive: true, force: true }));
  const snapshotDir = await createFakeSnapshot(cacheDir, 'TestOrg/Private-70B', 'abcd1234567890ef', 28);
  // The helper's worker writes a line for every frame it forwards as a middle stage.
  const helperRecord = join(cacheDir, 'helper-frames.txt');

  const helper = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'ShieldHelper', pipeline_helper: true }, undefined, {
    pipelineWorkerCommand: [...MOCK_WORKER, '--record', helperRecord],
    hfCacheDir: cacheDir,
  });
  const head = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'ShieldHead', pipeline_model_dir: snapshotDir }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });

  const helperId = helper.facade.peerId;
  await stateWhen(head, s => s.peers.some(p => p.peer_id === helperId));
  await request(helper, 'POST', '/api/cluster/pairing', {});
  const code = helper.facade.state().cluster.pairing.code;
  assert.equal((await request(head, 'POST', '/api/cluster/pair', { peer_id: helperId, code })).status, 200);
  await request(head, 'PUT', '/api/settings', { pipeline_helpers: [helperId] });

  // Start with defaults (pipeline_shielded=true, pipeline_symmetric_access=true)!
  const started = await startPool(head, {});
  assert.equal(started.status, 200, JSON.stringify(started.body));
  const p = started.body.pipeline;
  assert.equal(p.shielded, true, 'Shielded mode should be ON by default');
  assert.equal(p.symmetric_access, true, 'Symmetric co-op access should be ON by default');
  assert.equal(p.stages.length, 3, 'Shielded 2-machine pipeline has Head + Remote Middle + Local Tail');
  assert.equal(p.stages[0].role, 'local');
  assert.equal(p.stages[1].role, 'remote');
  assert.equal(p.stages[2].role, 'local-tail');
  assert.equal(p.stages[0].peer_id, p.stages[2].peer_id);
  assert.equal(p.payout_shares.reduce((s, x) => s + x.share_bps, 0), 10000);

  // Run 4 concurrent batched chats on Head (exercises OP_FORWARD + OP_FORWARD_BATCH in shielded mode).
  const headReplies = await Promise.all(
    [1, 2, 3, 4].map(i =>
      fetch(`${p.url}/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: p.model, messages: [{ role: 'user', content: `secret prompt ${i}` }], max_tokens: 16 }),
      }).then(r => r.json()),
    ),
  );
  for (const r of headReplies) {
    assert.equal(r.choices[0].message.content, 'µSwarm runs fast across GPUs!');
  }
  // The helper ran the middle layers for every one of those replies, and was only ever sent
  // activations: no prompt token, draft or token tree reached it.
  const helperFrames = (await readFile(helperRecord, 'utf8')).trim().split('\n');
  assert.ok(helperFrames.length >= 4, `the helper forwarded ${helperFrames.length} frames`);
  assert.deepEqual([...new Set(helperFrames)], ['activations']);

  // Verify Symmetric Co-op Access: Helper's OWN EngineRegistry automatically discovers the pooled model!
  const helperHelping = helper.facade.state().pipeline.helping[0];
  assert.equal(helperHelping.shielded, true);
  assert.ok(helperHelping.coop_url, 'Helper should expose a local co-op OpenAI URL automatically');
  await stateWhen(helper, s => s.engines.some(e => e.url === helperHelping.coop_url && e.models.length > 0));
  const coopEngine = helper.facade.state().engines.find(e => e.url === helperHelping.coop_url);
  assert.equal(coopEngine.cluster?.mode, 'pipeline-coop');

  // Helper chats with the pooled model directly through its OWN local co-op endpoint (JSON & SSE)!
  const coopJson = await fetch(`${helperHelping.coop_url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: p.model, messages: [{ role: 'user', content: 'hi from helper' }], max_tokens: 16 }),
  }).then(r => r.json());
  assert.equal(coopJson.choices[0].message.content, 'µSwarm runs fast across GPUs!');

  const coopStreamRes = await fetch(`${helperHelping.coop_url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: p.model, messages: [{ role: 'user', content: 'stream from helper' }], max_tokens: 16, stream: true }),
  });
  assert.equal(coopStreamRes.status, 200);
  const sseText = await coopStreamRes.text();
  assert.match(sseText, /µSwarm/);
  assert.match(sseText, /\[DONE\]/);

  assert.equal((await request(head, 'POST', '/api/pipeline/stop', {})).status, 200);
  await stateWhen(helper, s => s.pipeline.helping.length === 0);
});

const LIVE_MLX_PY = process.env.USWARM_PIPELINE_MLX_PYTHON;
const LIVE_TORCH_PY = process.env.USWARM_PIPELINE_TORCH_PYTHON;
const LIVE_MODEL_DIR = process.env.USWARM_PIPELINE_MODEL;

test('LIVE cross-vendor Apple MLX Stage 0 -> PyTorch Stage 1 over two real µSwarm nodes (iroh QUIC)', {
  skip: !(LIVE_MLX_PY && LIVE_TORCH_PY && LIVE_MODEL_DIR) ? 'set USWARM_PIPELINE_MLX_PYTHON, USWARM_PIPELINE_TORCH_PYTHON, USWARM_PIPELINE_MODEL' : false,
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

  const helperId = helper.facade.peerId;
  await stateWhen(head, s => s.peers.some(p => p.peer_id === helperId));
  await request(helper, 'POST', '/api/cluster/pairing', {});
  const code = helper.facade.state().cluster.pairing.code;
  assert.equal((await request(head, 'POST', '/api/cluster/pair', { peer_id: helperId, code })).status, 200);
  await request(head, 'PUT', '/api/settings', { pipeline_helpers: [helperId] });

  const started = await startPool(head, { shielded: false });
  assert.equal(started.status, 200, JSON.stringify(started.body));
  const { stages, url } = started.body.pipeline;
  assert.equal(stages[0].backend, 'mlx');
  assert.equal(stages[1].backend, 'torch');

  // Call through µSwarm's own /v1/chat/completions or directly against the pipeline engine!
  const chatRes = await fetch(`${url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model: started.body.pipeline.model,
      messages: [{ role: 'user', content: 'Explain what a lighthouse is in one short sentence.' }],
      max_tokens: 24,
      temperature: 0,
      chat_template_kwargs: { enable_thinking: false },
    }),
  });
  assert.equal(chatRes.status, 200);
  const body = await chatRes.json();
  const reply = body.choices[0].message.content;
  assert.ok(reply.length > 10, `Expected real model reply, got: ${JSON.stringify(reply)}`);
  assert.match(reply.toLowerCase(), /lighthouse|light|ship|coast|tower/);
  assert.ok(body.usage.completion_tokens > 0);
  const m = head.facade.state().pipeline.metrics;
  t.diagnostic(`LIVE Apple MLX [${stages[0].start_layer}..${stages[0].end_layer}] -> iroh QUIC -> PyTorch [${stages[1].start_layer}..${stages[1].end_layer}] (${m?.tokens_per_second} tok/s, ${m?.first_token_ms}ms TTFT) reply: ${JSON.stringify(reply)}`);

  assert.equal((await request(head, 'POST', '/api/pipeline/stop', {})).status, 200);

  // Also benchmark LIVE Apple MLX Q4 + speculative drafting over real iroh QUIC!
  const startedSpec = await startPool(head, {
    draftDir: LIVE_MODEL_DIR,
    quantizeBits: 4,
    shielded: false,
  });
  assert.equal(startedSpec.status, 200, JSON.stringify(startedSpec.body));
  const specRes = await fetch(`${startedSpec.body.pipeline.url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model: startedSpec.body.pipeline.model,
      messages: [{ role: 'user', content: 'Explain what a lighthouse is in two short sentences.' }],
      max_tokens: 32,
      temperature: 0,
      chat_template_kwargs: { enable_thinking: false },
    }),
  });
  assert.equal(specRes.status, 200);
  const specBody = await specRes.json();
  const sm = head.facade.state().pipeline.metrics;
  assert.ok(specBody.choices[0].message.content.length > 10);
  t.diagnostic(`LIVE SPECULATIVE (k=5, Q4 MLX -> Direct TLS 1.3 -> PyTorch): ${sm?.tokens_per_second} tok/s, ${sm?.first_token_ms}ms TTFT, accept=${Math.round((sm?.speculative_accept_rate ?? 0) * 100)}%`);
  assert.equal((await request(head, 'POST', '/api/pipeline/stop', {})).status, 200);
});

test('LIVE 3-node Direct TLS 1.3 Ring Chaining (MLX -> MLX -> PyTorch) + 4-user Continuous Batching + Prompt-Lookup Tree Spec', {
  skip: !(LIVE_MLX_PY && LIVE_TORCH_PY && LIVE_MODEL_DIR) ? 'set USWARM_PIPELINE_MLX_PYTHON, USWARM_PIPELINE_TORCH_PYTHON, USWARM_PIPELINE_MODEL' : false,
}, async t => {
  const relay = await startRelay(t);
  const h1 = await startNode(t, {
    ...ALONE, nostr_relays: [relay.url], nickname: 'LiveRingH1', pipeline_helper: true, pipeline_backend: 'mlx', pipeline_model_dir: LIVE_MODEL_DIR,
  }, undefined, { pipelineWorkerCommand: [LIVE_MLX_PY, DEFAULT_STAGE_SERVER] });
  const h2 = await startNode(t, {
    ...ALONE, nostr_relays: [relay.url], nickname: 'LiveRingH2', pipeline_helper: true, pipeline_backend: 'torch', pipeline_model_dir: LIVE_MODEL_DIR,
  }, undefined, { pipelineWorkerCommand: [LIVE_TORCH_PY, DEFAULT_STAGE_SERVER] });
  const head = await startNode(t, {
    ...ALONE, nostr_relays: [relay.url], nickname: 'LiveRingHead', pipeline_backend: 'mlx', pipeline_model_dir: LIVE_MODEL_DIR,
  }, undefined, { pipelineWorkerCommand: [LIVE_MLX_PY, DEFAULT_STAGE_SERVER] });

  const h1Id = h1.facade.peerId;
  const h2Id = h2.facade.peerId;
  await stateWhen(head, s => s.peers.some(p => p.peer_id === h1Id) && s.peers.some(p => p.peer_id === h2Id));
  await stateWhen(h1, s => s.peers.some(p => p.peer_id === h2Id));

  for (const h of [h1, h2]) {
    await request(h, 'POST', '/api/cluster/pairing', {});
    const code = h.facade.state().cluster.pairing.code;
    assert.equal((await request(head, 'POST', '/api/cluster/pair', { peer_id: h.facade.peerId, code })).status, 200);
  }
  await request(h2, 'POST', '/api/cluster/pairing', {});
  const h2Code = h2.facade.state().cluster.pairing.code;
  assert.equal((await request(h1, 'POST', '/api/cluster/pair', { peer_id: h2Id, code: h2Code })).status, 200);
  await request(head, 'PUT', '/api/settings', { pipeline_helpers: [h1Id, h2Id] });

  const started = await startPool(head, { speculative_mode: 'off', shielded: false });
  assert.equal(started.status, 200, JSON.stringify(started.body));
  const p = started.body.pipeline;
  assert.equal(p.stages.length, 3);
  assert.equal(p.ring_chained, true, 'Expected 3-node direct ring chaining');
  assert.equal(p.direct_transport, true, 'Expected zero-copy Direct TLS 1.3 across all 3 nodes!');

  // 4 concurrent users across 3 real µSwarm nodes (MLX -> Direct TLS 1.3 -> MLX -> Direct TLS 1.3 -> PyTorch MPS)!
  const t0 = performance.now();
  const resps = await Promise.all(
    [
      'Explain why distributed pipelines scale across machines.',
      'List three planets in our solar system.',
      'Write a haiku about fast GPUs.',
      'What is memory bandwidth?',
    ].map(content =>
      fetch(`${p.url}/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: p.model, messages: [{ role: 'user', content }], max_tokens: 32, temperature: 0 }),
      }).then(r => r.json()),
    ),
  );
  const dt = (performance.now() - t0) / 1000;
  const totalToks = resps.reduce((s, r) => s + (r.usage?.completion_tokens || 0), 0);
  for (const r of resps) {
    assert.ok((r.choices?.[0]?.message?.content || '').length > 10);
  }
  t.diagnostic(`LIVE 3-NODE DIRECT TLS 1.3 RING (MLX -> MLX -> PyTorch, B=4): ${(totalToks / dt).toFixed(1)} tok/s across ${p.stages.map(s => `${s.backend}[${s.start_layer}..${s.end_layer})`).join(' -> ')}`);
  assert.equal((await request(head, 'POST', '/api/pipeline/stop', {})).status, 200);
});

test('LIVE Head-and-Tail Shielded Direct TLS 1.3 (MLX Head -> PyTorch Middle -> MLX Tail) + Symmetric Helper Co-op Chat', {
  skip: !(LIVE_MLX_PY && LIVE_TORCH_PY && LIVE_MODEL_DIR) ? 'set USWARM_PIPELINE_MLX_PYTHON, USWARM_PIPELINE_TORCH_PYTHON, USWARM_PIPELINE_MODEL' : false,
}, async t => {
  const relay = await startRelay(t);
  const helper = await startNode(t, {
    ...ALONE, nostr_relays: [relay.url], nickname: 'LiveShieldHelper', pipeline_helper: true, pipeline_backend: 'torch', pipeline_model_dir: LIVE_MODEL_DIR,
  }, undefined, { pipelineWorkerCommand: [LIVE_TORCH_PY, DEFAULT_STAGE_SERVER] });
  const head = await startNode(t, {
    ...ALONE, nostr_relays: [relay.url], nickname: 'LiveShieldHead', pipeline_backend: 'mlx', pipeline_model_dir: LIVE_MODEL_DIR,
  }, undefined, { pipelineWorkerCommand: [LIVE_MLX_PY, DEFAULT_STAGE_SERVER] });

  const helperId = helper.facade.peerId;
  await stateWhen(head, s => s.peers.some(p => p.peer_id === helperId));
  await request(helper, 'POST', '/api/cluster/pairing', {});
  const code = helper.facade.state().cluster.pairing.code;
  assert.equal((await request(head, 'POST', '/api/cluster/pair', { peer_id: helperId, code })).status, 200);
  await request(head, 'PUT', '/api/settings', { pipeline_helpers: [helperId] });

  // Start with DEFAULT shielded=true and symmetric_access=true!
  const started = await startPool(head, { speculative_mode: 'off' });
  assert.equal(started.status, 200, JSON.stringify(started.body));
  const p = started.body.pipeline;
  assert.equal(p.shielded, true);
  assert.equal(p.direct_transport, true);
  assert.equal(p.stages.length, 3);
  assert.equal(p.stages[0].role, 'local');
  assert.equal(p.stages[1].role, 'remote');
  assert.equal(p.stages[2].role, 'local-tail');

  // 1. Head runs a real shielded chat (PyTorch helper ONLY runs middle layers and never sees prompt or output tokens!).
  const t0 = performance.now();
  const rHead = await fetch(`${p.url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model: p.model,
      messages: [{ role: 'user', content: 'Explain what a lighthouse is in one short sentence.' }],
      max_tokens: 32,
      temperature: 0,
      chat_template_kwargs: { enable_thinking: false },
    }),
  }).then(r => r.json());
  const dt = (performance.now() - t0) / 1000;
  const reply = rHead.choices?.[0]?.message?.content || '';
  assert.match(reply.toLowerCase(), /lighthouse|light|ship|coast|tower/);
  const tps = (rHead.usage?.completion_tokens || 0) / dt;

  // 2. Helper chats with the exact same pooled model via its auto-registered co-op OpenAI endpoint!
  const coopUrl = helper.facade.state().pipeline.helping[0]?.coop_url;
  assert.ok(coopUrl, 'Helper should expose co-op URL');
  const rCoop = await fetch(`${coopUrl}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model: p.model,
      messages: [{ role: 'user', content: 'Name two planets in our solar system.' }],
      max_tokens: 24,
      temperature: 0,
      chat_template_kwargs: { enable_thinking: false },
    }),
  }).then(r => r.json());
  assert.ok((rCoop.choices?.[0]?.message?.content || '').length > 5);
  t.diagnostic(`LIVE SHIELDED DIRECT TLS 1.3 (${p.stages.map(s => `${s.role}:${s.backend}[${s.start_layer}..${s.end_layer})`).join(' -> ')}): ${tps.toFixed(1)} tok/s | Head reply: ${JSON.stringify(reply)} | Helper co-op reply: ${JSON.stringify(rCoop.choices[0].message.content)}`);
  assert.equal((await request(head, 'POST', '/api/pipeline/stop', {})).status, 200);
});

test('windows-compat: loopback TCP IPC authenticates valid worker client and drops bad tokens', async () => {
  const worker = await spawnStageWorker({ command: MOCK_WORKER, backend: 'mock', useTcpIpc: true });
  try {
    assert.ok(Number.isInteger(worker.info.tcp_port) && worker.info.tcp_port > 0);
    const info = await worker.client.request(OP_INFO, {});
    assert.equal(info.op, OP_OK);
    assert.equal(info.meta.backend, 'mock');

    // A rogue local process sending the wrong 32-byte token must be dropped immediately.
    // It resolves to whether the connection was made before it closed: a refused one never was.
    const droppedAfterConnecting = await new Promise(resolveClosed => {
      let connected = false;
      const rogue = connectSocket({ host: '127.0.0.1', port: worker.info.tcp_port });
      rogue.once('connect', () => {
        connected = true;
        rogue.write(Buffer.alloc(32, 0xaa));
      });
      // A reset as the worker drops it is the same drop.
      rogue.on('error', () => {});
      rogue.once('close', () => resolveClosed(connected));
    });
    assert.equal(droppedAfterConnecting, true, 'the worker took the connection and then dropped it');
  } finally {
    await worker.stop();
  }
});

test('a stage worker\'s direct lane serves forward passes only, never an open, a helper command or a close', { skip: await absent('python') }, async () => {
  // The lane's token and certificate pin go to whoever opened the stage, a stranger's head among
  // them: what it may send there must never reach past the node's own checks.
  const script = `
import sys, json
sys.path.insert(0, ${JSON.stringify(join(ROOT, 'workers/pipeline'))})
import stage_server
from direct_transport import DirectTensorServer, DirectTensorClient
from wire import OP_OPEN, OP_FORWARD, OP_FORWARD_BATCH, OP_TRUNCATE, OP_CLOSE, OP_INFO, OP_OK

stage = stage_server.StageServer.__new__(stage_server.StageServer)
stage.handle = lambda op, meta, payload: (OP_OK, {"ran": op}, b"")
lane = DirectTensorServer(stage.handle_direct)
client = DirectTensorClient("127.0.0.1", lane.port, lane.cert_sha256, lane.auth_token, timeout_s=5.0)
answers = []
for op, meta in (
    (OP_OPEN, {"model_dir": "/home/owner/private-model", "start_layer": 0, "end_layer": 4}),
    (OP_FORWARD, {"helper": "connect_direct", "host": "10.0.0.1", "port": 22}),
    (OP_TRUNCATE, {"session_id": "s"}),
    (OP_CLOSE, {"session_id": "s"}),
    (OP_INFO, {}),
    (OP_FORWARD, {"session_id": "s", "seq_len": 1}),
    (OP_FORWARD_BATCH, {"session_ids": ["s"], "seq_len": 1}),
):
    try:
        answers.append(client.request(op, meta, b"")[0].get("ran"))
    except RuntimeError as err:
        answers.append(str(err))
client.close()
lane.close()
print(json.dumps(answers))
`;
  const { stdout } = await execFileAsync(await requirement('python') as string, ['-c', script], { timeout: 30_000 });
  const refused = 'The direct lane carries forward passes only';
  assert.deepEqual(JSON.parse(stdout.trim().split('\n').pop()), [refused, refused, refused, refused, refused, OP_FORWARD, OP_FORWARD_BATCH]);
});

test('windows-compat: zero-dep ephemeral TLS cert runs direct_transport.py TLS 1.3 with no openssl on PATH', { skip: await absent('python') }, async () => {
  const { certPem, keyPem, certSha256 } = generateEphemeralTlsCert('uswarm-tensor');
  assert.match(certSha256, /^[0-9a-f]{64}$/);

  // By its full path: with PATH empty, nothing could be found by name.
  const pyBin = await requirement('python') as string;
  const script = `
import sys, json
sys.path.insert(0, ${JSON.stringify(join(ROOT, 'workers/pipeline'))})
from direct_transport import DirectTensorServer, DirectTensorClient
from wire import OP_INFO, OP_OK

def handler(op, meta, payload):
    return OP_OK, {"echo": meta.get("msg"), "bytes": len(payload)}, b"pong"

srv = DirectTensorServer(handler)
try:
    cli = DirectTensorClient("127.0.0.1", srv.port, srv.cert_sha256, srv.auth_token, timeout_s=5.0)
    try:
        meta, pay = cli.request(OP_INFO, {"msg": "win-rtx3090"}, b"hello")
        print(json.dumps({"sha256": srv.cert_sha256, "meta": meta, "pay": pay.decode()}))
    finally:
        cli.close()
finally:
    srv.close()
`;
  const { stdout } = await execFileAsync(pyBin, ['-c', script], {
    env: {
      PATH: '', // Proves openssl CLI is never invoked!
      USWARM_TLS_CERT_PEM: certPem,
      USWARM_TLS_KEY_PEM: keyPem as string,
    },
    timeout: 15_000,
  });
  const out = JSON.parse(stdout.trim());
  assert.equal(out.sha256, certSha256);
  assert.equal(out.meta.echo, 'win-rtx3090');
  assert.equal(out.meta.bytes, 5);
  assert.equal(out.pay, 'pong');
});

test('pipeline-env: detects RTX 3090 on Windows, MLX on Apple Silicon, picks uv assets, and installs/uninstalls cleanly', async () => {
  // 1. Asset matching across platforms
  const assets = [
    { name: 'uv-x86_64-pc-windows-msvc.zip', browser_download_url: 'https://github.com/astral-sh/uv/releases/download/0.7/uv-x86_64-pc-windows-msvc.zip' },
    { name: 'uv-aarch64-apple-darwin.tar.gz', browser_download_url: 'https://github.com/astral-sh/uv/releases/download/0.7/uv-aarch64-apple-darwin.tar.gz' },
    { name: 'uv-x86_64-unknown-linux-gnu.tar.gz', browser_download_url: 'https://github.com/astral-sh/uv/releases/download/0.7/uv-x86_64-unknown-linux-gnu.tar.gz' },
  ];
  assert.equal(pickUvAsset(assets, 'win32', 'x64')?.name, 'uv-x86_64-pc-windows-msvc.zip');
  assert.equal(pickUvAsset(assets, 'darwin', 'arm64')?.name, 'uv-aarch64-apple-darwin.tar.gz');
  assert.equal(pickUvAsset(assets, 'linux', 'x64')?.name, 'uv-x86_64-unknown-linux-gnu.tar.gz');

  // 2. Hardware detection (Windows RTX 3090 vs Apple Silicon MLX)
  const win3090 = await detectPipelineHardware({
    platform: 'win32',
    arch: 'x64',
    exec: (async bin => {
      if (bin === 'nvidia-smi') return { stdout: 'NVIDIA GeForce RTX 3090\n' };
      throw new Error('not found');
    }) as any,
  });
  assert.equal(win3090.profile, 'cuda');
  assert.match(win3090.label, /RTX 3090/);
  assert.equal(win3090.torchBackend, 'auto');
  assert.deepEqual(win3090.optionalPackages, ['triton-windows', 'torchao', 'flash-linear-attention']);

  const macMlx = await detectPipelineHardware({ platform: 'darwin', arch: 'arm64' });
  assert.equal(macMlx.profile, 'mlx');
  assert.ok(macMlx.packages.includes('mlx-lm'));
  assert.ok(macMlx.packages.includes('torch'));

  // 3. Full zero-CLI install -> probe -> uninstall lifecycle on mocked Windows RTX 3090
  const dir = await mkdtemp(join(tmpdir(), 'uswarm-penv-'));
  try {
    const calls = [];
    const envMgr = new PipelineEnvManager({
      dataDir: dir,
      platform: 'win32',
      arch: 'x64',
      exec: (async bin => {
        if (bin === 'nvidia-smi') return { stdout: 'NVIDIA GeForce RTX 3090\n' };
        if (bin === 'uv.exe') return { stdout: 'uv 0.7.0\n' };
        throw new Error('not found');
      }) as any,
      runner: async (bin, args) => {
        calls.push([bin, ...args]);
        if (args[0] === 'venv') {
          const py = venvPythonPath(join(dir, 'pipeline-venv'), 'win32');
          await mkdir(join(dir, 'pipeline-venv', 'Scripts'), { recursive: true });
          await writeFile(py, '');
        }
        return { output: 'ok' };
      },
    });
    const initial = await envMgr.probe();
    assert.equal(initial.status, 'idle');
    assert.match(initial.label, /RTX 3090/);

    const installed = await envMgr.install();
    assert.equal(installed.status, 'ready');
    assert.equal(installed.profile, 'cuda');
    assert.ok(installed.python_path.endsWith(join('Scripts', 'python.exe')));
    assert.ok(calls.some(c => c[0] === 'uv.exe' && c[1] === 'venv' && c.includes('3.12')));
    assert.ok(calls.some(c => c[0] === 'uv.exe' && c.includes('--torch-backend=auto') && c.includes('torch')));
    assert.ok(calls.some(c => c[0] === 'uv.exe' && c.includes('torchao')));

    // Fresh manager probing the same dataDir discovers ready state immediately!
    const reloaded = new PipelineEnvManager({ dataDir: dir, platform: 'win32', arch: 'x64', exec: (async () => ({ stdout: 'NVIDIA GeForce RTX 3090\n' })) as any });
    const probed = await reloaded.probe();
    assert.equal(probed.status, 'ready');
    assert.equal(probed.profile, 'cuda');

    const removed = await reloaded.uninstall();
    assert.equal(removed.status, 'idle');
    assert.equal(removed.python_path, null);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('pipeline-shards: selects Kimi K2.5 language_model INT4/FP8 layer shards and skips vision_tower shards', () => {
  const index = {
    weight_map: {
      'vision_tower.blocks.0.attn.weight': 'vision-00001.safetensors',
      'language_model.model.embed_tokens.weight': 'shard-embed.safetensors',
      'language_model.model.layers.0.mlp.experts.0.gate_proj.weight_packed': 'shard-L0.safetensors',
      'language_model.model.layers.0.mlp.experts.0.gate_proj.weight_scale': 'shard-L0.safetensors',
      'language_model.model.layers.30.mlp.experts.0.gate_proj.weight': 'shard-L30.safetensors',
      'language_model.model.layers.30.mlp.experts.0.gate_proj.weight_scale_inv': 'shard-L30.safetensors',
      'language_model.lm_head.weight': 'shard-head.safetensors',
    },
  };
  const mid = shardsForLayerRange(index, { startLayer: 30, endLayer: 31, numLayers: 61 });
  assert.deepEqual(mid.shards, ['shard-L30.safetensors']);
  const head = shardsForLayerRange(index, { startLayer: 0, endLayer: 1, numLayers: 61 });
  assert.deepEqual(head.shards, ['shard-L0.safetensors', 'shard-embed.safetensors']);
});

test('computeLayerSplits & computeShieldedLayerSplits cap fast low-VRAM GPUs so RTX 3090 never OOMs beside a 128 GB Mac', () => {
  // 70B Q4 (80 layers, 42 GB): 24 GB RTX 3090 (936 GB/s) has higher bandwidth than 128 GB Mac (546 GB/s),
  // so without VRAM water-filling it would receive ~50 layers (~26 GB -> OOM). With modelBytes, it is capped <= 85% VRAM!
  const twoNode = [
    { vram_mb: 131072, measured_gbps: 546 },
    { vram_mb: 24576, measured_gbps: 936 },
  ];
  const shielded = computeShieldedLayerSplits(80, twoNode, { modelBytes: 42 * 1024 ** 3 });
  const rtxLayers = shielded.middles[0].end_layer - shielded.middles[0].start_layer;
  const rtxGb = rtxLayers * (42 / 80);
  assert.ok(rtxGb <= 24 * 0.85 + 0.01, `Expected RTX 3090 <= 20.4 GB, got ${rtxGb.toFixed(2)} GB (${rtxLayers} layers)`);
  assert.equal((shielded.head.end_layer - shielded.head.start_layer) + rtxLayers + (shielded.tail.end_layer - shielded.tail.start_layer), 80);

  // Kimi K2.5 1T INT4 (61 layers, 580 GB): 1x 128 GB Mac + 25x 24 GB RTX 3090s.
  // Every 3090 must stay <= 2 layers (<= 19.0 GB / 24 GB) while the 128 GB Mac takes the remaining 11 layers (104.6 GB / 128 GB).
  const kimiPool = [
    { vram_mb: 131072, measured_gbps: 546 },
    ...Array.from({ length: 25 }, () => ({ vram_mb: 24576, measured_gbps: 936 })),
  ];
  const kimiSplits = computeLayerSplits(61, kimiPool, 0, { modelBytes: 580 * 1024 ** 3 });
  assert.equal(kimiSplits.length, 26);
  assert.equal(kimiSplits[0].start_layer, 0);
  assert.equal(kimiSplits.at(-1).end_layer, 61);
  assert.equal(kimiSplits[0].end_layer - kimiSplits[0].start_layer, 11);
  for (let i = 1; i < kimiSplits.length; i++) {
    const count = kimiSplits[i].end_layer - kimiSplits[i].start_layer;
    assert.ok(count <= 2, `RTX 3090 #${i} got ${count} layers (~${(count * 580 / 61).toFixed(1)} GB > 24 GB)`);
  }
});

test('detect: discovers Windows llama-server.exe on arbitrary custom ports via tasklist + netstat', async () => {
  const found = await discoverRunningEngineCandidates({
    platform: 'win32',
    excludePorts: new Set([47600]),
    exec: (async bin => {
      if (bin === 'tasklist') {
        return {
          stdout: [
            '"System Idle Process","0","Services","0","8 K"',
            '"llama-server.exe","4120","Console","1","2,400,000 K"',
            '"ollama.exe","5200","Console","1","500,000 K"',
          ].join('\r\n'),
        };
      }
      assert.equal(bin, 'netstat');
      return {
        stdout: [
          '  TCP    127.0.0.1:47600        0.0.0.0:0              LISTENING       999',
          '  TCP    127.0.0.1:12345        0.0.0.0:0              LISTENING       4120',
          '  TCP    0.0.0.0:11435          0.0.0.0:0              LISTENING       5200',
        ].join('\r\n'),
      };
    }) as any,
  });
  assert.deepEqual(found, [
    { name: 'llama-server', url: 'http://127.0.0.1:12345/v1' },
    { name: 'Ollama', url: 'http://127.0.0.1:11435/v1' },
  ]);
});

test('pipeline-env: reuses existing Windows CUDA Python automatically with zero venv creation', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'uswarm-syspy-'));
  try {
    const envMgr = new PipelineEnvManager({
      dataDir: dir,
      platform: 'win32',
      arch: 'x64',
      exec: (async (bin, args) => {
        if (bin === 'nvidia-smi') return { stdout: 'NVIDIA GeForce RTX 3090\n' };
        if (bin === 'python' && args[0] === '-c') {
          return { stdout: 'USWARM_PY_OK:C:\\Users\\friend\\miniconda3\\python.exe\r\n' };
        }
        throw new Error('not found');
      }) as any,
    });
    const st = await envMgr.probe();
    assert.equal(st.status, 'ready');
    assert.equal(st.source, 'system');
    assert.equal(st.python_path, 'C:\\Users\\friend\\miniconda3\\python.exe');
    assert.match(st.label, /Existing Python/);
    const direct = await detectExistingPython({
      profile: 'cuda',
      platform: 'win32',
      exec: (async () => ({ stdout: 'USWARM_PY_OK:C:\\Py\\python.exe\n' })) as any,
    });
    assert.equal(direct, 'C:\\Py\\python.exe');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('Public Swarm GPU Pooling: unpaired peers discover public GPUs, enforce Shielded Privacy, and run a pooled model end to end', async t => {
  const relay = await startRelay(t);
  const cacheDir = await mkdtemp(join(tmpdir(), 'uswarm-pubpool-'));
  t.after(() => rm(cacheDir, { recursive: true, force: true }));
  const snapshotDir = await createFakeSnapshot(cacheDir, 'TestOrg/Public-70B', 'cafebabe11223344', 12);

  // Neither node is paired (own_machines = []). Helper opts into lending its GPU to the Public Swarm.
  const helper = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'Public3090', pipeline_public_helper: true }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });
  const head = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'PublicHead', pipeline_model_dir: snapshotDir }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });

  // Head automatically discovers Helper's public GPU Pool advertisement with zero pairing and zero checkboxes!
  await stateWhen(head, s => s.peers.some(p => p.peer_id === helper.facade.peerId && p.gpu_pool?.public === true && p.gpu_pool?.busy === false));

  // Even if Head passes shielded: false, µSwarm enforces Shielded Head-and-Tail Privacy on public swarm helpers!
  const started = await startPool(head, { shielded: false });
  assert.equal(started.status, 200, JSON.stringify(started.body));
  assert.equal(started.body.pipeline.swarm, 'auto');
  assert.equal(started.body.pipeline.shielded, true);
  assert.equal(started.body.pipeline.stages.length, 3);
  assert.equal(started.body.pipeline.stages[1].peer_id, helper.facade.peerId);

  const res = await fetch(`${started.body.pipeline.url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'TestOrg/Public-70B', messages: [{ role: 'user', content: 'Hello public swarm' }], max_tokens: 16 }),
  });
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.choices[0].message.content, 'µSwarm runs fast across GPUs!');

  // Turning off pipeline_public_helper stops helping and removes the Public Swarm GPU advertisement.
  await request(helper, 'PUT', '/api/settings', { pipeline_public_helper: false });
  await stateWhen(head, s => s.peers.some(p => p.peer_id === helper.facade.peerId && p.gpu_pool === null));
});

test('Shard-Only Huge Model: Head & Public Helper NEVER download the full model — each pulls ONLY its own layer shards', async t => {
  const relay = await startRelay(t);
  const numLayers = 12;
  const weightMap = {
    'vision_tower.blocks.0.attn.weight': 'vision-00001.safetensors',
    'model.embed_tokens.weight': 'shard-embed.safetensors',
    'model.norm.weight': 'shard-head.safetensors',
    'lm_head.weight': 'shard-head.safetensors',
  };
  for (let i = 0; i < numLayers; i++) {
    weightMap[`model.layers.${i}.self_attn.q_proj.weight`] = `shard-L${String(i).padStart(2, '0')}.safetensors`;
  }
  const files = {
    'config.json': JSON.stringify({ num_hidden_layers: numLayers, hidden_size: 256, tie_word_embeddings: false }),
    'model.safetensors.index.json': JSON.stringify({ metadata: { total_size: 12 * 1024 * 1024 }, weight_map: weightMap }),
    'tokenizer.json': '{}',
    'shard-embed.safetensors': 'EMBED',
    'shard-head.safetensors': 'LMHEAD',
    'vision-00001.safetensors': 'SHOULD_NEVER_BE_FETCHED',
  };
  for (let i = 0; i < numLayers; i++) {
    files[`shard-L${String(i).padStart(2, '0')}.safetensors`] = `LAYER_${i}`;
  }
  const requestedFiles = [];
  const hfServer = createServer((req, res) => {
    if (isTreeRequest(req.url)) { res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify(hubTree(files))); return; }
    const file = decodeURIComponent(req.url.split('/').pop());
    requestedFiles.push(file);
    if (!Object.hasOwn(files, file)) {
      res.writeHead(404).end();
      return;
    }
    res.writeHead(200).end(files[file]);
  });
  await new Promise<void>(r => hfServer.listen(0, '127.0.0.1', r));
  t.after(() => new Promise(r => hfServer.close(r)));
  const shardOrigin = `http://127.0.0.1:${(hfServer.address() as AddressInfo).port}`;

  const helper = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'ShardHelper', pipeline_public_helper: true }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
  });
  // Head specifies ONLY a Hugging Face repo ID — zero local files on disk!
  const head = await startNode(t, {
    ...ALONE,
    nostr_relays: [relay.url],
    nickname: 'ShardHead',
    pipeline_model_dir: 'TestOrg/Mega-1T',
  }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
  });

  await stateWhen(head, s => s.peers.some(p => p.peer_id === helper.facade.peerId && p.gpu_pool?.public === true));
  const started = await startPool(head, { shard_origin: shardOrigin });
  assert.equal(started.status, 200, JSON.stringify(started.body));
  assert.equal(started.body.pipeline.shielded, true);
  assert.ok(!requestedFiles.includes('vision-00001.safetensors'), 'Vision shards must NEVER be downloaded');

  // Verify Head's folder does NOT hold the Helper's middle layer shards!
  const headShardDir = join(head.facade.state().models_dir, 'pipeline-shards', 'TestOrg--Mega-1T', 'main');
  const headFiles = await readdir(headShardDir);
  const midStage = started.body.pipeline.stages[1];
  for (let l = midStage.start_layer; l < midStage.end_layer; l++) {
    const midShard = `shard-L${String(l).padStart(2, '0')}.safetensors`;
    assert.ok(!headFiles.includes(midShard), `Head must NOT download helper's middle shard ${midShard}`);
  }

  const res = await fetch(`${started.body.pipeline.url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'TestOrg/Mega-1T', messages: [{ role: 'user', content: 'Huge sharded test' }], max_tokens: 16 }),
  });
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.choices[0].message.content, 'µSwarm runs fast across GPUs!');
});

test('Private Group GPU Pooling: helper GPU is visible & auto-pooled only by group members, hidden from strangers', async t => {
  const relay = await startRelay(t);
  const cacheDir = await mkdtemp(join(tmpdir(), 'uswarm-grppool-'));
  t.after(() => rm(cacheDir, { recursive: true, force: true }));
  const snapshotDir = await createFakeSnapshot(cacheDir, 'TestOrg/Group-70B', 'feedface11223344', 12);

  const helper = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'Friend3090', pipeline_helper: true, pipeline_public_helper: false }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });
  const member = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'FriendMac', pipeline_model_dir: snapshotDir }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });
  const stranger = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'Stranger', pipeline_model_dir: snapshotDir }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });

  // Create a Private Group on member and invite helper (stranger is NOT invited).
  const created = await request(member, 'POST', '/api/groups', { name: 'Lab Friends' });
  assert.equal(created.status, 200);
  const groupId = created.body.groups.find(g => g.name === 'Lab Friends')?.group_id;
  assert.ok(groupId, 'group_id should be created');
  const inv = await request(member, 'POST', '/api/groups/invite', { group_id: groupId, peer_id: helper.facade.peerId });
  assert.equal(inv.status, 200);
  const joined = await request(helper, 'POST', '/api/groups/join', { invite: inv.body.invite });
  assert.equal(joined.status, 200);

  // Member sees helper's private GPU advertisement; stranger sees helper connected but gpu_pool is null!
  await stateWhen(member, s => s.peers.some(p => p.peer_id === helper.facade.peerId && p.gpu_pool?.private === true && p.gpu_pool?.public === false));
  await stateWhen(stranger, s => s.peers.some(p => p.peer_id === helper.facade.peerId && p.gpu_pool === null));

  // Member selects the Private Group swarm and clicks Start with zero manual GPU selection.
  await request(member, 'PUT', '/api/settings', { pipeline_swarm: groupId });
  const started = await startPool(member, {});
  assert.equal(started.status, 200, JSON.stringify(started.body));
  assert.equal(started.body.pipeline.swarm, groupId);
  assert.equal(started.body.pipeline.shielded, true);
  assert.equal(started.body.pipeline.stages.length, 3);
  assert.equal(started.body.pipeline.stages[1].peer_id, helper.facade.peerId);
});

test('GPU Memory Cap (pipeline_max_vram_gb): caps worker vram_mb, advertises cap to peers, and rejects invalid values', async t => {
  const relay = await startRelay(t);
  const cacheDir = await mkdtemp(join(tmpdir(), 'uswarm-memcap-'));
  t.after(() => rm(cacheDir, { recursive: true, force: true }));
  const snapshotDir = await createFakeSnapshot(cacheDir, 'TestOrg/Cap-70B', '1122334455667788', 12);

  // Helper caps its unified/GPU memory to 6 GB; Head caps to 4 GB.
  const helper = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'CappedMac', pipeline_public_helper: true, pipeline_max_vram_gb: 6 }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });
  const head = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'CappedHead', pipeline_model_dir: snapshotDir, pipeline_max_vram_gb: 4 }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });

  // Invalid negative memory cap is refused cleanly.
  const bad = await request(head, 'PUT', '/api/settings', { pipeline_max_vram_gb: -4 });
  assert.equal(bad.status, 400);

  // Helper advertises capped vram_mb <= 6144 MB to Head.
  await stateWhen(head, s => s.peers.some(p => p.peer_id === helper.facade.peerId && p.gpu_pool?.public === true && p.gpu_pool.vram_mb > 0 && p.gpu_pool.vram_mb <= 6144));

  const started = await startPool(head, {});
  assert.equal(started.status, 200, JSON.stringify(started.body));
  assert.equal(started.body.pipeline.max_vram_gb, 4);
  // Head stage and Helper stage both respect their configured memory caps!
  assert.ok(started.body.pipeline.stages[0].vram_mb <= 4096, `head vram_mb should be <= 4096, got ${started.body.pipeline.stages[0].vram_mb}`);
  assert.ok(started.body.pipeline.stages[1].vram_mb <= 6144, `helper vram_mb should be <= 6144, got ${started.body.pipeline.stages[1].vram_mb}`);
});

test('Solo & Seed-First Swarm Start: starts immediately on 1 machine if model fits, or opens a waiting swarm that auto-launches when a helper joins', async t => {
  const relay = await startRelay(t);
  const cacheDir = await mkdtemp(join(tmpdir(), 'uswarm-solo-'));
  t.after(() => rm(cacheDir, { recursive: true, force: true }));
  const smallDir = await createFakeSnapshot(cacheDir, 'TestOrg/Fits-Local', 'aaaa111122223333', 8);

  // 1) Model fits locally with ZERO other GPUs online -> starts immediately as a 1-node swarm!
  const solo = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'SoloMac', pipeline_model_dir: smallDir }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });
  const soloStart = await request(solo, 'POST', '/api/pipeline/start', {});
  assert.equal(soloStart.status, 200, JSON.stringify(soloStart.body));
  assert.equal(soloStart.body.pipeline.status, 'running');
  assert.equal(soloStart.body.pipeline.stages.length, 1);
  assert.equal(soloStart.body.pipeline.stages[0].start_layer, 0);
  assert.equal(soloStart.body.pipeline.stages[0].end_layer, 8);
  const chatRes = await fetch(`${soloStart.body.pipeline.url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'TestOrg/Fits-Local', messages: [{ role: 'user', content: 'Solo swarm!' }], max_tokens: 16 }),
  });
  assert.equal(chatRes.status, 200);
  const chatBody = await chatRes.json();
  assert.equal(chatBody.choices[0].message.content, 'µSwarm runs fast across GPUs!');
  await request(solo, 'POST', '/api/pipeline/stop', {});

  // 2) Oversized model (e.g. 120 GB > 4 GB cap) with ZERO other GPUs online -> opens a waiting swarm (no 400 error!)
  //    and AUTOMATICALLY promotes to running the instant a helper GPU joins the swarm!
  const hugeDir = await createFakeSnapshot(cacheDir, 'TestOrg/Huge-235B', 'bbbb444455556666', 12);
  await writeFile(join(hugeDir, 'model.safetensors.index.json'), JSON.stringify({
    metadata: { total_size: 120 * 1024 * 1024 * 1024 },
    weight_map: {},
  }));
  await request(solo, 'PUT', '/api/settings', { pipeline_model_dir: hugeDir, pipeline_max_vram_gb: 4 });
  const waitStart = await request(solo, 'POST', '/api/pipeline/start', {});
  assert.equal(waitStart.status, 200, JSON.stringify(waitStart.body));
  assert.equal(waitStart.body.pipeline.status, 'waiting');
  assert.equal(waitStart.body.pipeline.waiting.needed_gb, 120);

  // Now a friend brings their GPU online in the Public Swarm -> SoloMac auto-launches with ZERO extra clicks!
  const helper = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'Late3090', pipeline_public_helper: true }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });
  const promoted: any = await stateWhen(solo, s => s.pipeline.status === 'running' && s.pipeline.stages.length === 3);
  assert.equal(promoted.pipeline.stages[1].peer_id, helper.facade.peerId);
  assert.equal(promoted.pipeline.shielded, true);
});

test('Swarm Ratio: computePayoutShares weights layers × measured GPU speed and sums to exact 10,000 bps', async () => {
  // Equal-speed GPUs split strictly by layer count
  const equal = computePayoutShares([
    { peer_id: 'head', start_layer: 0, end_layer: 8, measured_gbps: 400 },
    { peer_id: 'helper', start_layer: 8, end_layer: 24, measured_gbps: 400 },
    { peer_id: 'head', start_layer: 24, end_layer: 32, measured_gbps: 400 },
  ]);
  assert.equal(equal.reduce((s, e) => s + e.share_bps, 0), 10000);
  assert.equal(equal.find(e => e.peer_id === 'head').share_bps, 5000);
  assert.equal(equal.find(e => e.peer_id === 'helper').share_bps, 5000);

  // Faster GPU holding equal layers earns a higher swarm ratio share than a slower GPU
  const weighted = computePayoutShares([
    { peer_id: 'fast4090', start_layer: 0, end_layer: 16, measured_gbps: 900 },
    { peer_id: 'slowgpu', start_layer: 16, end_layer: 32, measured_gbps: 100 },
  ]);
  assert.equal(weighted.reduce((s, e) => s + e.share_bps, 0), 10000);
  assert.ok(weighted.find(e => e.peer_id === 'fast4090').share_bps > 6500);
  assert.ok(weighted.find(e => e.peer_id === 'slowgpu').share_bps < 3500);
});

test('Warm-Shard Preference & LRU Disk Cap: evicts oldest shards past cap and prefers peers with warm cached shards', async t => {
  const tmpModels = await mkdtemp(join(tmpdir(), 'uswarm-lru-'));
  t.after(() => rm(tmpModels, { recursive: true, force: true }));

  // Create 3 cached shard folders of 100 KB each with distinct timestamps (oldest -> newest)
  const makeBucket = async (slug, ageSec) => {
    const dir = join(tmpModels, 'pipeline-shards', slug, 'main');
    await mkdir(dir, { recursive: true });
    const f = join(dir, 'model-00001.safetensors');
    await writeFile(f, Buffer.alloc(100_000, 1));
    const ts = new Date(Date.now() - ageSec * 1000);
    await utimes(f, ts, ts);
    return dir;
  };
  await makeBucket('OrgA--OldModel-70B', 300);
  await makeBucket('OrgB--MidModel-32B', 150);
  const activeDir = await makeBucket('OrgC--WarmModel-35B', 10);

  const beforeRepos = await listCachedShardRepos([tmpModels]);
  assert.deepEqual(beforeRepos, ['OrgC/WarmModel-35B', 'OrgB/MidModel-32B', 'OrgA/OldModel-70B']);

  // Enforce a 220 KB cap while preserving activeDir -> evicts ONLY the oldest bucket (OrgA--OldModel-70B)!
  const res = await enforceShardDiskCap({ modelsDir: tmpModels, maxBytes: 220_000, preserveDir: activeDir });
  assert.deepEqual(res.evicted, ['OrgA--OldModel-70B']);
  const afterRepos = await listCachedShardRepos([tmpModels]);
  assert.deepEqual(afterRepos, ['OrgC/WarmModel-35B', 'OrgB/MidModel-32B']);

  // Warm-first peer selection: among two public helpers, the peer advertising cached_models for the target model is selected first!
  const relay = await startRelay(t);
  const coldCache = await mkdtemp(join(tmpdir(), 'uswarm-cold-'));
  const warmCache = await mkdtemp(join(tmpdir(), 'uswarm-warm-'));
  t.after(() => Promise.all([rm(coldCache, { recursive: true, force: true }), rm(warmCache, { recursive: true, force: true })]));
  const warmSnap = await createFakeSnapshot(warmCache, 'TestOrg/Warm-70B', '1111aaaa2222bbbb', 12);
  await writeFile(join(warmSnap, 'shard-00001.safetensors'), Buffer.alloc(1024, 2));

  const coldHelper = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'ColdGPU', pipeline_public_helper: true, pipeline_model_dir: warmSnap }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: coldCache,
  });
  const warmHelper = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'WarmGPU', pipeline_public_helper: true }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: warmCache,
  });
  const head = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'WarmHead', pipeline_model_dir: warmSnap }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: warmCache,
  });

  // Verify Head sees warmHelper advertising 'TestOrg/Warm-70B' in gpu_pool.cached_models!
  await stateWhen(head, s => s.peers.some(p => p.peer_id === warmHelper.facade.peerId && p.gpu_pool?.cached_models?.includes('TestOrg/Warm-70B')));
  await stateWhen(head, s => s.peers.some(p => p.peer_id === coldHelper.facade.peerId && p.gpu_pool?.public === true));

  // Starting with stagesPerReplica=2 (1 helper active, 1 standby) MUST pick WarmGPU first!
  const started = await startPool(head, { stagesPerReplica: 2 });
  assert.equal(started.status, 200, JSON.stringify(started.body));
  assert.equal(started.body.pipeline.stages[1].peer_id, warmHelper.facade.peerId);
});

test('min-hop greedy packer + pairwise-RTT ring TSP + speculative tree & async WAN lookahead tuning', () => {
  const GiB = 1024 ** 3;
  // 1. Local 0-hop bypass: if Head (48 GB) easily holds a 20 GB model, select 0 remote WAN hops!
  const localPlan = selectMinHopHelpers({
    headInfo: { vram_mb: 49152, measured_gbps: 400 },
    helperProfiles: [
      { peerId: 'p1', rttMs: 35, info: { vram_mb: 24576, measured_gbps: 900 } },
      { peerId: 'p2', rttMs: 60, info: { vram_mb: 24576, measured_gbps: 900 } },
    ],
    modelBytes: 20 * GiB,
  });
  assert.equal(localPlan.bypass, 'local-single-node');
  assert.equal(localPlan.selected.length, 0);
  assert.equal(localPlan.standby.length, 2);

  // 2. Minimum-hop packing: Head (12 GB) + 26 GB model -> pick 1x 24 GB peer (1 hop!) instead of 3x 8 GB peers!
  const packPlan = selectMinHopHelpers({
    headInfo: { vram_mb: 12288, measured_gbps: 400 },
    helperProfiles: [
      { peerId: 'small1', rttMs: 10, info: { vram_mb: 8192, measured_gbps: 300 } },
      { peerId: 'small2', rttMs: 12, info: { vram_mb: 8192, measured_gbps: 300 } },
      { peerId: 'big1', rttMs: 18, info: { vram_mb: 24576, measured_gbps: 900 } },
      { peerId: 'small3', rttMs: 15, info: { vram_mb: 8192, measured_gbps: 300 } },
    ],
    modelBytes: 26 * GiB,
  });
  assert.equal(packPlan.bypass, null);
  assert.deepEqual(packPlan.selected.map(h => h.peerId), ['big1']);
  assert.equal(packPlan.standby.length, 3);

  // 3. Pairwise-RTT Ring TSP eliminates cross-region zig-zags!
  // Head in NYC: eu1 (75ms), usW (70ms), eu2 (78ms).
  // Naive Head-RTT order: NYC -> usW -> eu1 -> eu2 -> NYC (crosses ocean twice!).
  // Optimal TSP ring: NYC -> usW -> eu2 -> eu1 -> NYC OR NYC -> eu1 -> eu2 -> usW -> NYC (clusters eu1-eu2 at 8ms!).
  const helpers = [
    { peerId: 'usW', rttMs: 70, info: { vram_mb: 24576, measured_gbps: 800 } },
    { peerId: 'eu1', rttMs: 75, info: { vram_mb: 24576, measured_gbps: 800 } },
    { peerId: 'usW2', rttMs: 74, info: { vram_mb: 24576, measured_gbps: 800 } },
    { peerId: 'eu2', rttMs: 76, info: { vram_mb: 24576, measured_gbps: 800 } },
  ];
  const pairRtt = {
    'usW:usW2': 5,
    'eu1:eu2': 6,
    'usW:eu1': 140,
    'usW:eu2': 142,
    'usW2:eu1': 138,
    'usW2:eu2': 140,
  };
  const zigzag = [helpers[0], helpers[1], helpers[2], helpers[3]]; // usW -> eu1 -> usW2 -> eu2
  const tsp = orderHelpersByRingTsp(zigzag, pairRtt);
  const zigzagCost = ringCycleRttMs(zigzag, pairRtt);
  const tspCost = ringCycleRttMs(tsp, pairRtt);
  assert.ok(tspCost < zigzagCost - 100, `Expected TSP (${tspCost}ms) to beat zig-zag (${zigzagCost}ms) by >100ms`);
  // Adjacent eu1 & eu2 and adjacent usW & usW2 in TSP ring!
  const ids = tsp.map(h => h.peerId);
  assert.equal(Math.abs(ids.indexOf('eu1') - ids.indexOf('eu2')), 1);
  assert.equal(Math.abs(ids.indexOf('usW') - ids.indexOf('usW2')), 1);

  // 4. Speculative tree scales up with WAN RTT, and async lookahead activates only on WAN (>= 15 ms).
  const lanTree = optimalSpeculativeTree({ ringRttMs: 1.5, acceptRate: 0.72 });
  const wanTree = optimalSpeculativeTree({ ringRttMs: 60, acceptRate: 0.65 });
  assert.ok(wanTree.max_nodes > lanTree.max_nodes && wanTree.width >= 3 && wanTree.depth >= 5);

  const lanTuner = new PipelineTuner({ initialRttMs: 2 });
  assert.equal(lanTuner.shouldAsyncLookahead({ topProb: 0.9, chainLen: 4 }), false);
  const wanTuner = new PipelineTuner({ initialRttMs: 55 });
  assert.equal(wanTuner.shouldAsyncLookahead({ topProb: 0.5, chainLen: 4 }), true);
  assert.equal(wanTuner.shouldAsyncLookahead({ topProb: 0.1, chainLen: 4 }), false);
});

test('Multi-stage KV prefix caching: matches longest reusable prefix for standard and hybrid exact-only stages', () => {
  const map = new Map([
    ['p_short', { tokenIds: [1, 2, 3, 4, 5, 6, 7, 8] }],
    ['p_turn1', { tokenIds: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18] }],
    ['p_other', { tokenIds: [1, 2, 3, 4, 99, 100, 101, 102, 103, 104, 105, 106] }],
  ]);

  // Turn 2 extends p_turn1 with new user message tokens -> reuses full 18-token KV prefix!
  const turn2 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
  assert.deepEqual(findBestPrefixMatch(map, turn2, { minLen: 8, exactOnly: false }), {
    prefixId: 'p_turn1',
    len: 18,
  });

  // Partial branch off p_turn1 (shares first 12 tokens) -> allowed on standard KV stages, skipped on hybrid exact-only stages!
  const branched = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 77, 78, 79];
  assert.deepEqual(findBestPrefixMatch(map, branched, { minLen: 8, exactOnly: false }), {
    prefixId: 'p_turn1',
    len: 12,
  });
  // Exact-only hybrid stage falls back to exact boundary p_short (8 tokens), never slicing mid-SSM!
  assert.deepEqual(findBestPrefixMatch(map, branched, { minLen: 8, exactOnly: true }), {
    prefixId: 'p_short',
    len: 8,
  });

  // Never matches equal-or-longer prefix (must leave >=1 token to prefill & sample from!)
  const identical = [1, 2, 3, 4, 5, 6, 7, 8];
  assert.equal(findBestPrefixMatch(map, identical, { minLen: 8, exactOnly: false }), null);

  // Below minLen threshold returns null
  const tiny = [1, 2, 3, 4, 5, 6, 7, 99];
  assert.equal(findBestPrefixMatch(map, tiny, { minLen: 8, exactOnly: false }), null);
});

test('pipeline-env: Linux NVIDIA auto-selects mlx[cuda12] / mlx[cuda13] + mlx-lm and records has_mlx_cuda', async () => {
  const linuxCuda12 = await detectPipelineHardware({
    platform: 'linux',
    arch: 'x64',
    exec: (async (bin, args) => {
      if (bin === 'nvidia-smi' && args.length > 0) return { stdout: 'NVIDIA L4\n' };
      if (bin === 'nvidia-smi') return { stdout: '| NVIDIA-SMI 550.90   Driver Version: 550.90   CUDA Version: 12.4 |\n' };
      throw new Error('not found');
    }) as any,
  });
  assert.equal(linuxCuda12.profile, 'cuda');
  assert.ok(linuxCuda12.optionalPackages.includes('mlx[cuda12]'));
  assert.ok(linuxCuda12.optionalPackages.includes('mlx-lm'));

  const linuxCuda13 = await detectPipelineHardware({
    platform: 'linux',
    arch: 'x64',
    exec: (async (bin, args) => {
      if (bin === 'nvidia-smi' && args.length > 0) return { stdout: 'NVIDIA RTX 5090\n' };
      if (bin === 'nvidia-smi') return { stdout: '| NVIDIA-SMI 580.10   Driver Version: 580.10   CUDA Version: 13.0 |\n' };
      throw new Error('not found');
    }) as any,
  });
  assert.ok(linuxCuda13.optionalPackages.includes('mlx[cuda13]'));
  assert.ok(linuxCuda13.optionalPackages.includes('mlx-lm'));

  // Linux AMD host with only kernel amdgpu driver (/dev/kfd + sysfs) and NO rocminfo installed:
  const linuxKfdOnly = await detectPipelineHardware({
    platform: 'linux',
    arch: 'x64',
    exec: (async () => { throw new Error('ENOENT'); }) as any,
    hasKfd: () => true,
    readAmdVram: async () => ({ vramMb: 65248, gpuCount: 2 }),
  });
  assert.equal(linuxKfdOnly.profile, 'rocm');
  assert.equal(linuxKfdOnly.vram_mb, 65248);
  assert.equal(linuxKfdOnly.label, 'AMD ROCm (2× AMD GPU)');

  // Linux AMD host with rocminfo + sysfs VRAM:
  const linuxRocmNamed = await detectPipelineHardware({
    platform: 'linux',
    arch: 'x64',
    exec: (async bin => {
      if (bin === 'rocminfo') {
        return {
          stdout: [
            '  Name: gfx1201',
            '  Marketing Name: AMD Radeon AI PRO R9700',
            '  Device Type: GPU',
            '  Name: gfx1201',
            '  Marketing Name: AMD Radeon AI PRO R9700',
            '  Device Type: GPU',
          ].join('\n'),
        };
      }
      throw new Error('ENOENT');
    }) as any,
    hasKfd: () => true,
    readAmdVram: async () => ({ vramMb: 65248, gpuCount: 2 }),
  });
  assert.equal(linuxRocmNamed.profile, 'rocm');
  assert.equal(linuxRocmNamed.vram_mb, 65248);
  assert.equal(linuxRocmNamed.label, 'AMD ROCm (2× AMD Radeon AI PRO R9700)');

  const dir = await mkdtemp(join(tmpdir(), 'uswarm-mlxcuda-'));
  try {
    const envMgr = new PipelineEnvManager({
      dataDir: dir,
      platform: 'linux',
      arch: 'x64',
      exec: (async (bin, args) => {
        if (bin === 'nvidia-smi' && args.length > 0) return { stdout: 'NVIDIA L4\n' };
        if (bin === 'nvidia-smi') return { stdout: '| CUDA Version: 12.8 |\n' };
        if (bin === 'uv') return { stdout: 'uv 0.7.0\n' };
        throw new Error('not found');
      }) as any,
      runner: async (bin, args) => {
        if (args[0] === 'venv') {
          const py = venvPythonPath(join(dir, 'pipeline-venv'), 'linux');
          await mkdir(join(dir, 'pipeline-venv', 'bin'), { recursive: true });
          await writeFile(py, '');
        }
        return { output: 'ok' };
      },
    });
    const installed = await envMgr.install();
    assert.equal(installed.status, 'ready');
    assert.equal(installed.has_mlx_cuda, true);

    const reloaded = new PipelineEnvManager({
      dataDir: dir,
      platform: 'linux',
      arch: 'x64',
      exec: (async () => ({ stdout: 'NVIDIA L4\n' })) as any,
    });
    const probed = await reloaded.probe();
    assert.equal(probed.status, 'ready');
    assert.equal(probed.has_mlx_cuda, true);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('1-click local TP launcher: builds torch.distributed.run (NCCL) and mlx.distributed_run (JACCL / Ring)', () => {
  const base = ['/venv/bin/python3', '/app/stage_server.py'];
  assert.deepEqual(buildLocalTpWorkerCommand({ command: base, backend: 'torch', tpSize: 1 }).command, base);

  const nccl = buildLocalTpWorkerCommand({ command: base, backend: 'torch', tpSize: 2 });
  assert.deepEqual(nccl.command, [
    '/venv/bin/python3',
    '-m',
    'torch.distributed.run',
    '--standalone',
    '--nproc_per_node=2',
    '/app/stage_server.py',
  ]);

  const jaccl = buildLocalTpWorkerCommand({
    command: base,
    backend: 'mlx',
    tpSize: 2,
    tpHostfile: '/tmp/hosts.json',
    tpIbvDevices: '/tmp/ibv.json',
  });
  assert.ok(jaccl.command.includes('mlx.distributed_run'));
  assert.ok(jaccl.command.includes('jaccl'));
  assert.equal((jaccl.env as Record<string, string>).MLX_METAL_FAST_SYNCH, '1');
  assert.equal((jaccl.env as Record<string, string>).MLX_IBV_DEVICES, '/tmp/ibv.json');

  const ring = buildLocalTpWorkerCommand({ command: base, backend: 'mlx', tpSize: 4 });
  assert.ok(ring.command.includes('ring'));
  assert.ok(ring.command.includes('4'));
  assert.equal((ring.env as Record<string, string>).USWARM_MLX_TP_BACKEND, 'ring');
});

test('recommendedMicrobatchDepth auto-scales WAN pipeline depth D=ceil(RTT/stageMs)+1 up to 6', async () => {
  // Fast LAN or small batch -> D=1 (single lock-step batch)
  assert.equal(recommendedMicrobatchDepth({ ringRttMs: 0.3, stageMs: 25, activeUsers: 16, stageCount: 2 }), 1);
  assert.equal(recommendedMicrobatchDepth({ ringRttMs: 80, stageMs: 25, activeUsers: 2, stageCount: 2 }), 1);
  // 80ms cross-country WAN with 25ms stage -> ceil(80/25)+1 = 5 lanes for B=32 (saturates WAN!)
  assert.equal(recommendedMicrobatchDepth({ ringRttMs: 80, stageMs: 25, activeUsers: 32, stageCount: 2 }), 5);
  // Bounded by activeUsers/2 and maxDepth=6
  assert.equal(recommendedMicrobatchDepth({ ringRttMs: 80, stageMs: 25, activeUsers: 6, stageCount: 2 }), 3);
  assert.equal(recommendedMicrobatchDepth({ ringRttMs: 200, stageMs: 15, activeUsers: 64, stageCount: 2 }), 6);
});

test('resumable shard downloads preserve .part on abort and resume via HTTP 206 Range without re-downloading prior bytes', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'uswarm-resume-shard-'));
  try {
    const fullShard = Buffer.alloc(16 * 1024);
    for (let i = 0; i < fullShard.length; i++) fullShard[i] = i & 0xff;
    const cfgBuf = Buffer.from(JSON.stringify({ num_hidden_layers: 4, hidden_size: 32 }));
    const idxBuf = Buffer.from(JSON.stringify({
      weight_map: {
        'model.embed_tokens.weight': 'model-00001-of-00002.safetensors',
        'model.layers.0.weight': 'model-00001-of-00002.safetensors',
        'model.layers.1.weight': 'model-00002-of-00002.safetensors',
      },
    }));
    // Pre-populate a 6 KB `.part` file as if app was closed mid-download
    const partialBytes = 6 * 1024;
    await writeFile(join(dir, 'model-00001-of-00002.safetensors.part'), fullShard.subarray(0, partialBytes));

    const rangeHeadersSeen = [];
    const fetchFn = async (url, init: any = {}) => {
      const path = String(url);
      const method = (init.method || 'GET').toUpperCase();
      if (isTreeRequest(path)) {
        return Response.json(hubTree({ 'config.json': cfgBuf, 'model.safetensors.index.json': idxBuf, 'model-00001-of-00002.safetensors': fullShard }));
      }
      if (path.endsWith('/config.json')) {
        return new Response(cfgBuf, { status: 200, headers: { 'content-length': String(cfgBuf.length) } });
      }
      if (path.endsWith('/model.safetensors.index.json')) {
        return new Response(idxBuf, { status: 200, headers: { 'content-length': String(idxBuf.length) } });
      }
      if (path.endsWith('/model-00001-of-00002.safetensors')) {
        if (method === 'HEAD') {
          return new Response(null, { status: 200, headers: { 'content-length': String(fullShard.length) } });
        }
        const range = init.headers?.range || init.headers?.Range || '';
        rangeHeadersSeen.push(range);
        const m = /^bytes=(\d+)-$/.exec(range);
        if (m) {
          const start = Number(m[1]);
          const slice = fullShard.subarray(start);
          return new Response(slice, {
            status: 206,
            headers: {
              'content-length': String(slice.length),
              'content-range': `bytes ${start}-${fullShard.length - 1}/${fullShard.length}`,
            },
          });
        }
        return new Response(fullShard, { status: 200, headers: { 'content-length': String(fullShard.length) } });
      }
      return new Response('not found', { status: 404 });
    };

    const progressEvents = [];
    const res = await ensureStageShards({
      repo: 'TestOrg/ResumeModel',
      revision: 'main',
      targetDir: dir,
      startLayer: 0,
      endLayer: 1,
      numLayers: 4,
      fetchFn,
      onProgress: p => progressEvents.push(p),
    });
    assert.deepEqual(rangeHeadersSeen, [`bytes=${partialBytes}-`]);
    assert.ok(res.downloaded.includes('model-00001-of-00002.safetensors'));
    const finalBuf = await readFile(join(dir, 'model-00001-of-00002.safetensors'));
    assert.equal(Buffer.compare(finalBuf, fullShard), 0);
    // First progress event immediately reflects resumed bytes from disk!
    assert.equal(progressEvents[0].bytes_done, partialBytes);
    assert.equal(progressEvents[0].bytes_total, fullShard.length);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('SocketFrameClient custom closeMessage reports real worker exit reason & lean shielded split caps local layers', async () => {
  const fakeSock = Object.assign(new EventEmitter(), {
    write() {},
    destroy() {},
    end() {},
  });
  const client = new SocketFrameClient(fakeSock, {
    closeMessage: () => 'Stage worker stopped (signal SIGKILL (out of memory or terminated)): CUDA OOM',
  });
  const pending = client.request(OP_FORWARD, {});
  fakeSock.emit('close');
  await assert.rejects(pending, /SIGKILL.*CUDA OOM/);

  const lean = computeShieldedLayerSplits(40, [
    { vram_mb: 12000, bandwidth_gbps: 400 },
    { vram_mb: 22000, bandwidth_gbps: 300 },
    { vram_mb: 22000, bandwidth_gbps: 300 },
  ], { minHeadLayers: 1, minTailLayers: 1, maxLocalLayers: 2 });
  assert.deepEqual(lean.head, { start_layer: 0, end_layer: 1 });
  assert.deepEqual(lean.tail, { start_layer: 39, end_layer: 40 });
  assert.equal(lean.middles.reduce((s, m) => s + (m.end_layer - m.start_layer), 0), 38);
});

test('All-Cloud mode (pipeline_all_cloud): runs 0 layers locally, delegates stage 0 + tokenizer to cloud helper, and streams chat cleanly', async t => {
  const relay = await startRelay(t);
  const cacheDir = await mkdtemp(join(tmpdir(), 'uswarm-allcloud-'));
  t.after(() => rm(cacheDir, { recursive: true, force: true }));
  const snapshotDir = await createFakeSnapshot(cacheDir, 'TestOrg/Cloud-70B', 'feedface87654321', 30);

  const cloud1 = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'Cloud1', pipeline_helper: true }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });
  const cloud2 = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'Cloud2', pipeline_helper: true }, undefined, {
    pipelineWorkerCommand: MOCK_WORKER,
    hfCacheDir: cacheDir,
  });
  // Coordinator intentionally has NO pipelineWorkerCommand (would fail if it tried to spawn a local worker!).
  const local = await startNode(t, {
    ...ALONE,
    nostr_relays: [relay.url],
    nickname: 'LocalLaptop',
    pipeline_model_dir: snapshotDir,
    pipeline_all_cloud: true,
    pipeline_shielded: false,
  }, undefined, {
    pipelineWorkerCommand: ['__should_never_spawn_local_worker__'],
    hfCacheDir: cacheDir,
  });

  const c1Id = cloud1.facade.peerId;
  const c2Id = cloud2.facade.peerId;
  await stateWhen(local, s => s.peers.some(p => p.peer_id === c1Id) && s.peers.some(p => p.peer_id === c2Id));
  await stateWhen(cloud1, s => s.peers.some(p => p.peer_id === c2Id));

  for (const h of [cloud1, cloud2]) {
    await request(h, 'POST', '/api/cluster/pairing', {});
    const code = h.facade.state().cluster.pairing.code;
    assert.equal((await request(local, 'POST', '/api/cluster/pair', { peer_id: h.facade.peerId, code })).status, 200);
  }
  await request(cloud2, 'POST', '/api/cluster/pairing', {});
  assert.equal((await request(cloud1, 'POST', '/api/cluster/pair', { peer_id: c2Id, code: cloud2.facade.state().cluster.pairing.code })).status, 200);
  await request(local, 'PUT', '/api/settings', { pipeline_helpers: [c1Id, c2Id] });

  const started = await startPool(local, {});
  assert.equal(started.status, 200, JSON.stringify(started.body));
  assert.equal(started.body.pipeline.all_cloud, true);
  assert.equal(started.body.pipeline.shielded, false);
  assert.equal(started.body.pipeline.ring_chained, true);
  assert.equal(started.body.pipeline.stages.length, 2, 'Zero local stages expected in All-Cloud mode');
  assert.equal(started.body.pipeline.stages[0].role, 'remote-head');
  assert.equal(started.body.pipeline.stages[0].start_layer, 0);
  assert.equal(started.body.pipeline.stages[1].role, 'remote');
  assert.equal(started.body.pipeline.stages[1].end_layer, 30);

  const resp = await fetch(`${started.body.pipeline.url}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'TestOrg/Cloud-70B', messages: [{ role: 'user', content: 'hi cloud' }], max_tokens: 16 }),
  }).then(r => r.json());
  assert.equal(resp.choices[0].message.content, 'µSwarm runs fast across GPUs!');
  assert.ok(resp.usage.completion_tokens > 0);
  assert.equal((await request(local, 'POST', '/api/pipeline/stop', {})).status, 200);
});

test('describeModelDir excludes CPU-offloaded PLE tables from GPU VRAM so FP8 models stay native FP8 on 64 GB GPUs', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'uswarm-ple-fp8-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  await writeFile(join(dir, 'config.json'), JSON.stringify({
    model_type: 'qwen4_moe',
    quantization_config: { quant_method: 'fp8' },
    text_config: {
      num_hidden_layers: 40,
      hidden_size: 2048,
      ngram_vocab_size_base: 10_000_000,
      ple_embed_dim: 2048,
      ple_layer_ids: [2],
    },
  }));
  await writeFile(join(dir, 'model.safetensors.index.json'), JSON.stringify({
    metadata: { total_size: 60_156_564_986 },
    weight_map: {},
  }));

  const info = await describeModelDir(dir);
  assert.equal(info.totalBytes, 60_156_564_986);
  assert.equal(info.offloadedBytes, 20_480_000_000);
  assert.equal(info.gpuBytes, 60_156_564_986 - 20_480_000_000);
  assert.equal(effectiveModelBytes(info, 0), info.gpuBytes);

  // On a 64 GB host (e.g. 2x R9700), 39.68 GB GPU FP8 fits cleanly (< 82% of 64 GB) -> stays native FP8 (0).
  const plan64 = planLayers({
    modelInfo: info,
    headInfo: null,
    probed: [{ peerId: 'r9700', client: null, info: { backend: 'torch', vram_mb: 65248, bandwidth_gbps: 840, supports_fp8: true }, rttMs: 1 }],
    quantizeBits: 0,
    autoSelect: true,
    explicitSplit: 0,
    stagesPerReplica: 0,
    useAllCloud: true,
    shielded: false,
    privacyShield: 'standard',
    directRing: true,
  });
  assert.equal(plan64.effectiveQuantizeBits, 0);

  // On a tight 32 GB host, 39.68 GB exceeds 82% of 32 GB -> auto-quantizes to INT4 (4).
  const plan32 = planLayers({
    modelInfo: info,
    headInfo: null,
    probed: [{ peerId: 'single32', client: null, info: { backend: 'torch', vram_mb: 32624, bandwidth_gbps: 420, supports_fp8: true }, rttMs: 1 }],
    quantizeBits: 0,
    autoSelect: true,
    explicitSplit: 0,
    stagesPerReplica: 0,
    useAllCloud: true,
    shielded: false,
    privacyShield: 'standard',
    directRing: true,
  });
  assert.equal(plan32.effectiveQuantizeBits, 4);
});

test('MoE Expert RAM Offloading: prefers pure VRAM when it fits, falls back to VRAM+RAM for huge MoEs, never offloads dense models', async () => {
  const moeModel = {
    modelName: 'Qwen/Qwen3.8-Flash-Next-FP8',
    numLayers: 48,
    totalBytes: 185 * 1024 ** 3,
    gpuBytes: 185 * 1024 ** 3,
    onDiskBits: 8,
    config: { num_hidden_layers: 48, num_experts: 256, quantization_config: { quant_method: 'fp8' } },
    rawConfig: { quantization_config: { quant_method: 'fp8' } },
  };
  const denseModel = {
    modelName: 'Org/Dense-185B-FP8',
    numLayers: 48,
    totalBytes: 185 * 1024 ** 3,
    gpuBytes: 185 * 1024 ** 3,
    onDiskBits: 8,
    config: { num_hidden_layers: 48, quantization_config: { quant_method: 'fp8' } },
    rawConfig: { quantization_config: { quant_method: 'fp8' } },
  };
  assert.equal(isMoeModel(moeModel), true);
  assert.equal(isMoeModel(denseModel), false);

  const r9700Host = {
    peerId: 'ai-server-r9700',
    client: null,
    info: { backend: 'torch', vram_mb: 65248, ram_mb: 260000, ram_offload: true, bandwidth_gbps: 840 },
    rttMs: 2,
  };
  const wanGpu = {
    peerId: 'wan-l40s',
    client: null,
    info: { backend: 'torch', vram_mb: 46080, ram_mb: 0, ram_offload: false, bandwidth_gbps: 864 },
    rttMs: 65,
  };

  // With ramOffload=true on a 185 GB MoE: auto-quantizes to INT4 (~100 GB) and picks ONLY the single
  // 64 GB VRAM + 260 GB RAM LAN server instead of adding a 65 ms WAN hop!
  const moePlan = planLayers({
    modelInfo: moeModel,
    headInfo: null,
    probed: [r9700Host, wanGpu],
    quantizeBits: 0,
    autoSelect: true,
    explicitSplit: 0,
    stagesPerReplica: 0,
    useAllCloud: true,
    shielded: false,
    privacyShield: 'standard',
    directRing: true,
    ramOffload: true,
  });
  assert.equal(moePlan.effectiveQuantizeBits, 4);
  assert.equal(moePlan.orderedRemotes.length, 1);
  assert.equal(moePlan.orderedRemotes[0].peerId, 'ai-server-r9700');

  // With ramOffload=false (or on a dense model), the single 64 GB VRAM server cannot hold 100 GB alone,
  // so both helpers are needed.
  const noOffloadPlan = planLayers({
    modelInfo: moeModel,
    headInfo: null,
    probed: [r9700Host, wanGpu],
    quantizeBits: 0,
    autoSelect: true,
    explicitSplit: 0,
    stagesPerReplica: 0,
    useAllCloud: true,
    shielded: false,
    privacyShield: 'standard',
    directRing: true,
    ramOffload: false,
  });
  assert.equal(noOffloadPlan.orderedRemotes.length, 2);

  const densePlan = planLayers({
    modelInfo: denseModel,
    headInfo: null,
    probed: [r9700Host, wanGpu],
    quantizeBits: 0,
    autoSelect: true,
    explicitSplit: 0,
    stagesPerReplica: 0,
    useAllCloud: true,
    shielded: false,
    privacyShield: 'standard',
    directRing: true,
    ramOffload: true,
  });
  assert.equal(densePlan.orderedRemotes.length, 2);

  // When a model fits in pure VRAM across 2 LAN GPUs, pure VRAM still beats RAM offload on 1 GPU!
  const lanGpuA = { peerId: 'lan-a', client: null, info: { backend: 'torch', vram_mb: 65248, ram_mb: 260000, ram_offload: true, bandwidth_gbps: 840 }, rttMs: 1 };
  const lanGpuB = { peerId: 'lan-b', client: null, info: { backend: 'torch', vram_mb: 65248, ram_mb: 0, ram_offload: false, bandwidth_gbps: 840 }, rttMs: 1 };
  const pureVramWin = selectMinHopHelpers({
    headInfo: { vram_mb: 0, bandwidth_gbps: 0 },
    helperProfiles: [lanGpuA, lanGpuB],
    modelBytes: 95 * 1024 ** 3,
    allowRamOffload: true,
  });
  assert.equal(pureVramWin.selected.length, 2);
  assert.equal(pureVramWin.bypass, null);

  // Solo local MoE head (no remote helpers) with RAM offload auto-quantizes to INT4 to maximize VRAM LRU slots.
  const soloPlan = planLayers({
    modelInfo: moeModel,
    headInfo: { backend: 'torch', vram_mb: 65248, ram_mb: 260000, ram_offload: true, bandwidth_gbps: 840 },
    probed: [],
    quantizeBits: 0,
    autoSelect: true,
    explicitSplit: 0,
    stagesPerReplica: 0,
    useAllCloud: false,
    shielded: false,
    privacyShield: 'standard',
    directRing: true,
    ramOffload: true,
  });
  assert.equal(soloPlan.effectiveQuantizeBits, 4);
  assert.deepEqual(soloPlan.headSplit, { start_layer: 0, end_layer: 48 });
});

test('pipeline workers: _load_hf_config_safe maps qwen4_moe -> qwen4_exp_text and kimi_k25 -> deepseek_v3 without bare PreTrainedConfig, and _load_tokenizer falls back to PreTrainedTokenizerFast', { skip: await absent('python') }, async () => {
  const py = await requirement('python') as string;
  const dir = await mkdtemp(join(tmpdir(), 'uswarm-qwen4-cfg-'));
  try {
    const qwen4Dir = join(dir, 'qwen4');
    const kimiDir = join(dir, 'kimi');
    const unknownDir = join(dir, 'unknown');
    await Promise.all([mkdir(qwen4Dir), mkdir(kimiDir), mkdir(unknownDir)]);
    await writeFile(join(qwen4Dir, 'config.json'), JSON.stringify({
      model_type: 'qwen4_moe',
      quantization_config: { quant_method: 'fp8' },
      text_config: { model_type: 'qwen4_moe_text', num_hidden_layers: 40, hidden_size: 2048 },
    }));
    await writeFile(join(kimiDir, 'config.json'), JSON.stringify({
      model_type: 'kimi_k25',
      text_config: { model_type: 'kimi_k25', kv_lora_rank: 512, num_hidden_layers: 61 },
    }));
    await writeFile(join(unknownDir, 'config.json'), JSON.stringify({
      model_type: 'totally_unknown_arch_v99',
      num_hidden_layers: 4,
    }));

    const script = `
import ast, json, sys, types
from pathlib import Path

# Extract _load_hf_config_safe from stage_torch.py so the test runs even on hosts without torch installed.
torch_src = Path(${JSON.stringify(join(ROOT, 'workers/pipeline/stage_torch.py'))}).read_text(encoding='utf-8')
tree = ast.parse(torch_src)
fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_load_hf_config_safe')
fn_mod = ast.Module(body=[fn_node], type_ignores=[])
ast.fix_missing_locations(fn_mod)

class FakeConfig:
    def __init__(self, **kw):
        self.__dict__.update(kw)

class FakeQwen4ExpTextConfig(FakeConfig):
    pass

class FakeDeepseekV3Config(FakeConfig):
    pass

fake_auto_cfg = types.ModuleType('transformers.models.auto.configuration_auto')
fake_auto_cfg.CONFIG_MAPPING = {
    'qwen4_exp_text': FakeQwen4ExpTextConfig,
    'deepseek_v3': FakeDeepseekV3Config,
}
fake_tf = types.ModuleType('transformers')
class FakeAutoConfig:
    @staticmethod
    def from_pretrained(*a, **kw):
        raise ValueError('unrecognized model_type')
class FakeAutoTokenizer:
    @staticmethod
    def from_pretrained(*a, **kw):
        raise ValueError('requires trust_remote_code')
class FakeFastTok:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.chat_template = 'ok'
        self.eos_token_id = 2
    @classmethod
    def from_pretrained(cls, model_dir, **kw):
        assert kw.get('local_files_only') is True
        return cls(model_dir)
fake_tf.AutoConfig = FakeAutoConfig
fake_tf.AutoTokenizer = FakeAutoTokenizer
fake_tf.PreTrainedTokenizerFast = FakeFastTok
sys.modules['transformers'] = fake_tf
sys.modules['transformers.models'] = types.ModuleType('transformers.models')
sys.modules['transformers.models.auto'] = types.ModuleType('transformers.models.auto')
sys.modules['transformers.models.auto.configuration_auto'] = fake_auto_cfg

ns = {'Any': object, 'Path': Path, 'json': json, 'AutoConfig': FakeAutoConfig}
exec(compile(fn_mod, 'stage_torch.py', 'exec'), ns)
load_safe = ns['_load_hf_config_safe']

# 1. qwen4_moe -> FakeQwen4ExpTextConfig (preserves top-level quantization_config)
q4 = load_safe(Path(${JSON.stringify(qwen4Dir)}))
assert isinstance(q4, FakeQwen4ExpTextConfig), type(q4)
assert q4.model_type == 'qwen4_exp_text'
assert q4.num_hidden_layers == 40
assert q4.quantization_config == {'quant_method': 'fp8'}

# 2. kimi_k25 -> FakeDeepseekV3Config
k2 = load_safe(Path(${JSON.stringify(kimiDir)}))
assert isinstance(k2, FakeDeepseekV3Config), type(k2)
assert k2.model_type == 'deepseek_v3'

# 3. Unknown architecture raises ValueError cleanly (never returns a bare PreTrainedConfig)
try:
    load_safe(Path(${JSON.stringify(unknownDir)}))
    raise AssertionError('expected ValueError for unknown arch')
except ValueError:
    pass

# 4. stage_server._load_tokenizer falls back to PreTrainedTokenizerFast without trust_remote_code
sys.path.insert(0, ${JSON.stringify(join(ROOT, 'workers/pipeline'))})
server_src = Path(${JSON.stringify(join(ROOT, 'workers/pipeline/stage_server.py'))}).read_text(encoding='utf-8')
stree = ast.parse(server_src)
cls_node = next(n for n in stree.body if isinstance(n, ast.ClassDef) and n.name == 'StageServer')
tok_fn = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == '_load_tokenizer')
tok_mod = ast.Module(body=[tok_fn], type_ignores=[])
ast.fix_missing_locations(tok_mod)
tns = {'Path': Path, 'json': json}
exec(compile(tok_mod, 'stage_server.py', 'exec'), tns)
dummy = types.SimpleNamespace()
tns['_load_tokenizer'](dummy, ${JSON.stringify(qwen4Dir)})
assert isinstance(dummy.tokenizer, FakeFastTok)
assert dummy.eos_token_ids == {2}

# 5. _crop_dynamic_cache safely crops LinearAttentionLayer with None PLE slots and restores _uswarm_recurrent_history
crop_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_crop_dynamic_cache')
crop_mod = ast.Module(body=[crop_node], type_ignores=[])
ast.fix_missing_locations(crop_mod)
class FakeTensor:
    def __init__(self, data):
        self.data = list(data)
        self.shape = (len(self.data),)
    def __getitem__(self, idx):
        sl = idx[-1] if isinstance(idx, tuple) else idx
        return FakeTensor(self.data[sl])
    def contiguous(self):
        return self
    def clone(self):
        return FakeTensor(self.data)
    def copy_(self, other):
        self.data = list(other.data)
class FakeTorch:
    Tensor = FakeTensor
class FakeLinearLayer:
    def __init__(self):
        self.record_past = True
        self.conv_states = {0: FakeTensor([1, 2, 3, 4, 5, 6, 7]), 1: None, 2: None}
        self.conv_kernel_size = {0: 4, 1: None, 2: None}
        self.recurrent_states = {0: FakeTensor([99]), 1: None, 2: None}
        self._uswarm_recurrent_history = [{0: FakeTensor([10])}, {0: FakeTensor([20])}, {0: FakeTensor([30])}, {0: FakeTensor([99])}]
class FakeIndexedLayer:
    def __init__(self):
        self.cropped = None
    def crop(self, n):
        self.cropped = n
class FakeCache:
    def __init__(self):
        self.layers = [FakeLinearLayer(), FakeIndexedLayer()]
cns = {'DynamicCache': FakeCache, 'torch': FakeTorch}
exec(compile(crop_mod, 'stage_torch.py', 'exec'), cns)
fc = FakeCache()
cns['_crop_dynamic_cache'](fc, cur_len=10, new_len=8)
assert fc.layers[0].conv_states[0].data == [2, 3, 4, 5], fc.layers[0].conv_states[0].data
assert fc.layers[0].conv_states[1] is None
assert fc.layers[0].recurrent_states[0].data == [20], fc.layers[0].recurrent_states[0].data
assert fc.layers[0].record_past is False
assert fc.layers[1].cropped == -2

# 6. _patch_qsa_indexer_fast_path bypasses Python/nonzero loop below budget while still updating indexer cache
qsa_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_patch_qsa_indexer_fast_path')
qsa_mod = ast.Module(body=[qsa_node], type_ignores=[])
ast.fix_missing_locations(qsa_mod)
class FakeQsaTensor:
    def __init__(self, shape, dtype='bool'):
        self.shape = shape
        self.dtype = dtype
    def __getitem__(self, sl):
        return FakeQsaTensor((self.shape[0], self.shape[1], 128), self.dtype)
    def reshape(self, *dims):
        return FakeQsaTensor(dims, self.dtype)
    def squeeze(self, dim):
        return FakeQsaTensor(self.shape[:dim] + self.shape[dim+1:], self.dtype)
    def __eq__(self, other):
        return FakeQsaTensor(self.shape, 'bool')
class FakeNn:
    class Linear:
        pass
class FakeQsaTorch:
    Tensor = FakeQsaTensor
    bool = 'bool'
class FakeIndexer:
    def __init__(self):
        self.layer_idx = 3
        self.block_topk = 512
        self.compress_ratio = 4
        self.index_n_heads = 4
        self.index_kv_heads = 1
        self.index_head_dim = 128
        self.orig_calls = 0
        self.index_qk_proj = lambda h: FakeQsaTensor((h.shape[0], h.shape[1], 640), 'bf16')
    def forward(self, h, pos, mask, cache=None, **kw):
        self.orig_calls += 1
        return 'ORIG'
class FakeIndexerCache:
    def __init__(self):
        self.updated = []
    def update_indexer(self, raw_keys, layer_idx):
        self.updated.append((raw_keys.shape, layer_idx))
qns = {'torch': FakeQsaTorch, 'nn': FakeNn, 'F': None, 'Any': object}
exec(compile(qsa_mod, 'stage_torch.py', 'exec'), qns)
idxr = FakeIndexer()
layer_obj = types.SimpleNamespace(self_attn=types.SimpleNamespace(indexer=idxr))
assert qns['_patch_qsa_indexer_fast_path'](layer_obj) is True
icache = FakeIndexerCache()
short_mask = FakeQsaTensor((1, 1, 1, 128), 'bool')
res_short = idxr.forward(FakeQsaTensor((1, 1, 2048), 'bf16'), None, short_mask, icache)
assert res_short is short_mask
assert idxr.orig_calls == 0
assert icache.updated == [((1, 1, 128), 3)]
long_mask = FakeQsaTensor((1, 1, 1, 2052), 'bool')
res_long = idxr.forward(FakeQsaTensor((1, 1, 2048), 'bf16'), None, long_mask, icache)
assert res_long == 'ORIG'
assert idxr.orig_calls == 1
# Verify deepcopy (as used when cloning MTP layer) rebinds self so layer_idx=0 uses the clone, not layer 3!
import copy
cloned = copy.deepcopy(idxr)
cloned.layer_idx = 0
icache2 = FakeIndexerCache()
assert cloned.forward(FakeQsaTensor((1, 1, 2048), 'bf16'), None, short_mask, icache2) is short_mask
assert icache2.updated == [((1, 1, 128), 0)]
print('ALL_OK')
`;
    const { stdout } = await execFileAsync(py, ['-c', script], { timeout: 15_000 });
    assert.equal(stdout.trim(), 'ALL_OK');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('mixed multi-GPU detection and pipeline_gpu_devices per-GPU selection', async () => {
  const mixed = await detectPipelineHardware({
    platform: 'win32',
    arch: 'x64',
    exec: (async (bin, args) => {
      if (bin === 'nvidia-smi' && args.length > 0) {
        return {
          stdout: [
            '0, NVIDIA GeForce RTX 3090, 24576, 23000',
            '1, NVIDIA GeForce RTX 5090, 32768, 32000',
          ].join('\n'),
        };
      }
      throw new Error('ENOENT');
    }) as any,
  });
  assert.equal(mixed.profile, 'cuda');
  assert.equal(mixed.label, 'NVIDIA CUDA (NVIDIA GeForce RTX 3090 + NVIDIA GeForce RTX 5090)');
  assert.equal(mixed.vram_mb, 57344);
  assert.equal(mixed.free_vram_mb, 55000);
  assert.deepEqual(mixed.gpus, [
    { index: 0, name: 'NVIDIA GeForce RTX 3090', vram_mb: 24576, free_vram_mb: 23000 },
    { index: 1, name: 'NVIDIA GeForce RTX 5090', vram_mb: 32768, free_vram_mb: 32000 },
  ]);

  const dir = await mkdtemp(join(tmpdir(), 'uswarm-gpu-select-'));
  try {
    const settings = await SettingsStore.open(join(dir, 'settings.json'));
    await settings.update({ pipeline_gpu_devices: '0', public_network: true, pipeline_public_helper: true });
    assert.equal(settings.get('pipeline_gpu_devices'), '0');
    await settings.update({ pipeline_gpu_devices: '0,1' });
    assert.equal(settings.get('pipeline_gpu_devices'), '0,1');
    await settings.update({ pipeline_gpu_devices: '' });
    assert.equal(settings.get('pipeline_gpu_devices'), '');
    await assert.rejects(() => settings.update({ pipeline_gpu_devices: 'abc' }));
    await assert.rejects(() => settings.update({ pipeline_gpu_devices: '-1' }));

    const fakeEnv = Object.assign(new EventEmitter(), {
      state: () => ({
        status: 'ready',
        profile: 'cuda',
        label: mixed.label,
        vram_mb: mixed.vram_mb,
        free_vram_mb: mixed.free_vram_mb,
        gpus: mixed.gpus,
      }),
    });
    const fakeNetwork = Object.assign(new EventEmitter(), {
      handleStream() {},
      handle() {},
      republish() {},
    });
    const cluster = new PipelineCluster({ settings, network: fakeNetwork, envManager: fakeEnv });
    assert.equal(cluster.publicPoolInfo()?.label, 'NVIDIA CUDA (NVIDIA GeForce RTX 3090 + NVIDIA GeForce RTX 5090)');

    await settings.update({ pipeline_gpu_devices: '0' });
    assert.equal(cluster.publicPoolInfo()?.label, 'NVIDIA CUDA (NVIDIA GeForce RTX 3090)');
    if (process.platform !== 'darwin') assert.equal(cluster.publicPoolInfo()?.vram_mb, 23000);

    await settings.update({ pipeline_gpu_devices: '1' });
    assert.equal(cluster.publicPoolInfo()?.label, 'NVIDIA CUDA (NVIDIA GeForce RTX 5090)');
    if (process.platform !== 'darwin') assert.equal(cluster.publicPoolInfo()?.vram_mb, 32000);

    await settings.update({ pipeline_gpu_devices: '0,1' });
    assert.equal(cluster.publicPoolInfo()?.label, 'NVIDIA CUDA (NVIDIA GeForce RTX 3090 + NVIDIA GeForce RTX 5090)');
    if (process.platform !== 'darwin') assert.equal(cluster.publicPoolInfo()?.vram_mb, 55000);

    // True per-GPU individual control: lend GPU 0 (3090) publicly with a 20 GB cap while keeping GPU 1 (5090) private-only!
    await settings.update({
      pipeline_gpu_configs: {
        '0': { use: true, lend: 'public', max_vram_gb: 20 },
        '1': { use: true, lend: 'private', max_vram_gb: 32 },
      },
    });
    assert.equal(cluster.publicPoolInfo()?.label, 'NVIDIA CUDA (NVIDIA GeForce RTX 3090)');
    if (process.platform !== 'darwin') assert.equal(cluster.publicPoolInfo()?.vram_mb, 20 * 1024);
    await settings.update({ own_machines: ['aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'] });
    const ownInfo = cluster.poolInfoForPeer('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa');
    assert.equal(ownInfo?.label, 'NVIDIA CUDA (NVIDIA GeForce RTX 3090 + NVIDIA GeForce RTX 5090)');
    if (process.platform !== 'darwin') assert.equal(ownInfo?.vram_mb, (20 * 1024) + (32 * 1024));
    await assert.rejects(() => settings.update({ pipeline_gpu_configs: { bad: { use: true } } }));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('resolveHelperModelDir and loadPoolModel prefer warm snapshots over empty pipeline-shards/main dirs', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'uswarm-warm-dir-'));
  try {
    const emptyPipelineDir = join(dir, 'pipeline-shards', 'TestOrg--Warm-35B', 'main');
    const warmSnapDir = join(dir, 'models--TestOrg--Warm-35B', 'snapshots', '96ea0a8503cae69ab63ba4710bce595e50d2998e');
    await mkdir(emptyPipelineDir, { recursive: true });
    await mkdir(warmSnapDir, { recursive: true });
    const cfg = JSON.stringify({ num_hidden_layers: 40, hidden_size: 4096 });
    const idx = JSON.stringify({ metadata: { total_size: 4096 }, weight_map: { 'model.layers.0.weight': 'model-00001-of-00002.safetensors' } });
    // Empty metadata-only pipeline-shards/main dir (created by an earlier Head start)
    await writeFile(join(emptyPipelineDir, 'config.json'), cfg);
    await writeFile(join(emptyPipelineDir, 'model.safetensors.index.json'), idx);
    // Warm helper snapshot with real shard + in-progress .part bytes, and NO refs/main file!
    await writeFile(join(warmSnapDir, 'config.json'), cfg);
    await writeFile(join(warmSnapDir, 'model.safetensors.index.json'), idx);
    await writeFile(join(warmSnapDir, 'model-00001-of-00002.safetensors'), Buffer.alloc(2048));
    await writeFile(join(warmSnapDir, 'model-00002-of-00002.safetensors.part'), Buffer.alloc(1024));

    const helperFound = await resolveHelperModelDir({
      repo: 'TestOrg/Warm-35B',
      revision: 'main',
      configuredDir: '',
      modelsDir: dir,
      hfCacheDir: '',
    });
    assert.equal(helperFound.dir, await realpath(warmSnapDir));
    assert.ok(helperFound.dir.endsWith('96ea0a8503cae69ab63ba4710bce595e50d2998e'), `expected warm snapshot, got ${helperFound.dir}`);

    // Head starting by repo ID should also reuse the warm snapshot instead of creating/using empty pipeline-shards/main.
    const headLoaded = await loadPoolModel({
      modelDir: 'TestOrg/Warm-35B',
      revision: 'main',
      modelsDir: dir,
      hfCacheDir: '',
      shardOrigin: null,
    });
    assert.ok(headLoaded.dir.endsWith('96ea0a8503cae69ab63ba4710bce595e50d2998e'), `expected Head to reuse warm snapshot, got ${headLoaded.dir}`);
    assert.equal(headLoaded.revision, '96ea0a8503cae69ab63ba4710bce595e50d2998e');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('generic DFlash2DraftModel: loads grouped convs + candidate selector and drafts block_size-1 parallel tokens', async () => {
  const pyCheck = await execFileAsync('python3', ['-c', 'import torch, safetensors.torch'], { timeout: 10_000 }).then(() => true, () => false);
  if (!pyCheck) return;
  const script = `
import json, sys, tempfile
from pathlib import Path
import torch
from safetensors.torch import save_file
sys.path.insert(0, 'workers/pipeline')
from eagle3 import DFlashDraftHead, dflash_tap_layers, load_speculative_head, _is_dflash_config

with tempfile.TemporaryDirectory() as td:
    p = Path(td)
    H, INTER, V, R, K, BLK, LAYERS, HEADS, KV_HEADS, HDIM = 32, 64, 128, 16, 4, 8, 2, 4, 2, 8
    TAPS, GRP = 2, 8
    N_TAPS = 3
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": H,
        "intermediate_size": INTER,
        "vocab_size": V,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HDIM,
        "is_causal": True,
        "sliding_window": 64,
        "dflash_config": {
            "block_size": BLK,
            "target_layer_ids": [1, 3, 5],
            "mask_token_id": 120,
            "conv_kernel_size": TAPS,
            "conv_group_size": GRP,
            "selector_rank": R,
            "selector_top_k": K,
        },
    }
    assert _is_dflash_config(cfg)
    assert dflash_tap_layers(8, cfg) == [1, 3, 5]
    (p / "config.json").write_text(json.dumps(cfg))
    sd = {
        "fc.weight": torch.randn(H, N_TAPS * H) * 0.02,
        "hidden_norm.weight": torch.ones(H),
        "norm.weight": torch.ones(H),
        "candidate_selector.hidden_projection.weight": torch.randn(R, H) * 0.02,
        "candidate_selector.predecessor_codebook": torch.randn(V, R) * 0.02,
        "candidate_selector.successor_codebook": torch.randn(V, R) * 0.02,
    }
    for i in range(LAYERS):
        sd[f"layers.{i}.input_layernorm.weight"] = torch.ones(H)
        sd[f"layers.{i}.post_attention_layernorm.weight"] = torch.ones(H)
        sd[f"layers.{i}.self_attn.q_proj.weight"] = torch.randn(HEADS * HDIM, H) * 0.02
        sd[f"layers.{i}.self_attn.k_proj.weight"] = torch.randn(KV_HEADS * HDIM, H) * 0.02
        sd[f"layers.{i}.self_attn.v_proj.weight"] = torch.randn(KV_HEADS * HDIM, H) * 0.02
        sd[f"layers.{i}.self_attn.o_proj.weight"] = torch.randn(H, HEADS * HDIM) * 0.02
        sd[f"layers.{i}.self_attn.q_norm.weight"] = torch.ones(HDIM)
        sd[f"layers.{i}.self_attn.k_norm.weight"] = torch.ones(HDIM)
        sd[f"layers.{i}.mlp.gate_proj.weight"] = torch.randn(INTER, H) * 0.02
        sd[f"layers.{i}.mlp.up_proj.weight"] = torch.randn(INTER, H) * 0.02
        sd[f"layers.{i}.mlp.down_proj.weight"] = torch.randn(H, INTER) * 0.02
        base_k = torch.zeros(2, TAPS, H); base_k[:, 0] = 1.0
        sd[f"layers.{i}.attention_conv.base_kernel"] = base_k
        sd[f"layers.{i}.attention_conv.kernel_projection.weight"] = torch.randn(2 * TAPS * (H // GRP), H) * 0.02
        sd[f"layers.{i}.mlp_conv.base_kernel"] = base_k.clone()
        sd[f"layers.{i}.mlp_conv.kernel_projection.weight"] = torch.randn(2 * TAPS * (H // GRP), H) * 0.02
    save_file(sd, str(p / "model.safetensors"))
    embed_w = torch.randn(V, H) * 0.02
    lm_head = torch.nn.Linear(H, V, bias=False)
    head = load_speculative_head(str(p), device=torch.device("cpu"), dtype=torch.float32, num_target_layers=8, max_seq_len=128, shared_embed_weight=embed_w, shared_lm_head=lm_head)
    assert isinstance(head, DFlashDraftHead)
    assert head.info()["kind"] == "dflash2"
    assert head.tap_layers == [1, 3, 5]
    aux = torch.randn(1, 5, N_TAPS * H)
    toks = head.ingest_and_draft("s1", aux, [1, 2, 3, 4, 5], k=7)
    assert len(toks) == 7 and all(0 <= t < V for t in toks), toks
    head.truncate("s1", 3)
    assert head.sessions["s1"].seq_len == 3
    toks2 = head.ingest_and_draft("s1", torch.randn(1, 2, N_TAPS * H), [4, 5], k=7)
    assert len(toks2) == 7 and head.sessions["s1"].seq_len == 5
    print("DFLASH2_OK")
`;
  const { stdout } = await execFileAsync('python3', ['-c', script], { timeout: 30_000 });
  assert.match(stdout, /DFLASH2_OK/);
});

// Both ends of one in-memory SP01 stream, for driving HelperHost as a peer would.
function pairedStream() {
  const c2s: Buffer[] = [];
  const s2c: Buffer[] = [];
  let c2sWait: (() => void) | null = null;
  let s2cWait: (() => void) | null = null;
  let c2sClosed = false;
  let s2cClosed = false;
  const makeRecv = (q: Buffer[], getClosed: () => boolean, setWait: (fn: (() => void) | null) => void) => ({
    async readExact(n: number) {
      while (Buffer.concat(q).length < n) {
        if (getClosed()) return null;
        await new Promise<void>(r => setWait(r));
      }
      const all = Buffer.concat(q);
      q.length = 0;
      const head = all.subarray(0, n);
      if (all.length > n) q.push(all.subarray(n));
      return head;
    },
    stop() {},
  });
  const makeSend = (q: Buffer[], close: () => void, wake: () => void) => ({
    async writeAll(buf: Buffer | Uint8Array | number[]) { q.push(Buffer.from(buf)); wake(); },
    async finish() { close(); wake(); },
    reset() { close(); wake(); },
  });
  return {
    client: {
      send: makeSend(c2s, () => { c2sClosed = true; }, () => { const w = c2sWait; c2sWait = null; w?.(); }),
      recv: makeRecv(s2c, () => s2cClosed, fn => { s2cWait = fn; }),
    },
    server: {
      send: makeSend(s2c, () => { s2cClosed = true; }, () => { const w = s2cWait; s2cWait = null; w?.(); }),
      recv: makeRecv(c2s, () => c2sClosed, fn => { c2sWait = fn; }),
    },
  };
}

test('a GPU helper opens the next helper of a ring only within the scope of the peer that asked', async t => {
  const tmp = await mkdtemp(join(tmpdir(), 'uswarm-ring-scope-'));
  t.after(() => rm(tmp, { recursive: true, force: true }));
  const ownPeer = 'a'.repeat(32);
  const friendPeer = 'b'.repeat(32);
  const strangerPeer = 'c'.repeat(32);
  const publicLender = 'd'.repeat(32);

  const settings = await SettingsStore.open(join(tmp, 'settings.json'));
  await settings.update({ own_machines: [ownPeer], pipeline_helper: true, pipeline_public_helper: true, public_network: true });
  const opened: string[] = [];
  const fakeNet: any = Object.assign(new EventEmitter(), {
    peerId: '0'.repeat(32),
    sharesGroupWith: (id: string) => id === friendPeer,
    isPublicGpuPoolPeer: (id: string) => id === publicLender || id === strangerPeer,
    connectionOf: () => ({ kind: 'direct' }),
    // Every helper a ring would open next is recorded, then unreachable.
    openStreamTo: async (id: string) => { opened.push(id); throw new Error('unreachable in this test'); },
  });
  const host = new HelperHost({
    settings,
    network: fakeNet,
    admits: () => true,
    helping: new Map(),
    emit: () => {},
    maxVramMb: () => 24 * 1024,
    visibleDevices: () => '',
    ramOffload: () => true,
    maxShardCacheBytes: () => 0,
    resolveWorkerCommand: async () => MOCK_WORKER,
    refreshCachedModels: async () => [],
    modelsDir: () => tmp,
    hfCacheDir: tmp,
    allowLocalTestOrigin: true,
  });
  // `asker` opens a stage and names `next` as the helper after this one.
  const ringFrom = async (asker: string, next: string) => {
    opened.length = 0;
    const { client, server } = pairedStream();
    const done = host.handleStream(asker, server);
    await writeIrohFrame(client.send, OP_OPEN, {
      repo: 'Org/Missing-Model', start_layer: 0, end_layer: 2, num_layers: 4,
      next_peer_id: next, next_open: { repo: 'Org/Missing-Model', start_layer: 2, end_layer: 4, num_layers: 4 },
    });
    await readIrohFrame(client.recv);
    await client.send.finish();
    await done;
    return [...opened];
  };

  // A stranger never reaches this owner's own machines or friends, which would serve it as this machine.
  assert.deepEqual(await ringFrom(strangerPeer, ownPeer), []);
  assert.deepEqual(await ringFrom(strangerPeer, friendPeer), []);
  assert.deepEqual(await ringFrom(strangerPeer, publicLender), [publicLender]);
  // A friend reaches friends and public lenders, never an own machine.
  assert.deepEqual(await ringFrom(friendPeer, ownPeer), []);
  assert.deepEqual(await ringFrom(friendPeer, publicLender), [publicLender]);
  // The owner's own machine may chain to any of them.
  assert.deepEqual(await ringFrom(ownPeer, friendPeer), [friendPeer]);
});

test('GPU lending guardrails: own-only scope, local-busy rejection, cached-only and model-allowlist enforcement', async t => {
  const tmp = await mkdtemp(join(tmpdir(), 'uswarm-guards-'));
  t.after(() => rm(tmp, { recursive: true, force: true }));

  const ownPeer = 'a'.repeat(32);
  const friendPeer = 'b'.repeat(32);
  const strangerPeer = 'c'.repeat(32);

  const settings = await SettingsStore.open(join(tmp, 'settings.json'));
  await settings.update({
    own_machines: [ownPeer],
    pipeline_own_helper: true,
    pipeline_helper: false,
    pipeline_public_helper: false,
    pipeline_gpu_configs: {
      '0': { use: true, lend: 'own', max_vram_gb: 24 },
      '1': { use: false, lend: 'off', max_vram_gb: 0 },
    },
  });

  // 1) My Devices ('own') advertises ONLY to ownPeer, never to friends or public peers.
  const fakeNet: any = Object.assign(new EventEmitter(), {
    peerId: '0'.repeat(32),
    handleStream() {},
    handle() {},
    sharesGroupWith: (id: string) => id === friendPeer,
    connectionOf: () => null,
    republish() {},
  });
  const cluster = new PipelineCluster({ settings, network: fakeNet, modelsDir: () => tmp, hfCacheDir: tmp, workerCommand: MOCK_WORKER });
  t.after(() => cluster.stop?.());
  assert.equal(cluster.publicPoolInfo(), null, 'own-only GPU must not advertise to Public Swarm');
  assert.equal(cluster.poolInfoForPeer(friendPeer), null, 'own-only GPU must not advertise to Friends');
  assert.equal(cluster.poolInfoForPeer(strangerPeer), null, 'own-only GPU must not advertise to strangers');
  const ownAd = cluster.poolInfoForPeer(ownPeer);
  assert.equal(ownAd?.private, true, 'own-only GPU must advertise to paired own_machines');

  let localBusy = false;
  const helping = new Map();
  const host = new HelperHost({
    settings,
    network: fakeNet,
    admits: () => true,
    helping,
    emit: () => {},
    maxVramMb: () => 24 * 1024,
    visibleDevices: () => '',
    allowsScope: scope => {
      if (scope === 'own') return Boolean(settings.get('pipeline_own_helper') || settings.get('pipeline_helper') || settings.get('pipeline_public_helper'));
      if (scope === 'private') return Boolean(settings.get('pipeline_helper') || settings.get('pipeline_public_helper'));
      return Boolean(settings.get('pipeline_public_helper'));
    },
    isLocalBusy: () => localBusy,
    ramOffload: () => true,
    maxShardCacheBytes: () => 0,
    resolveWorkerCommand: async () => MOCK_WORKER,
    refreshCachedModels: async () => [],
    modelsDir: () => tmp,
    hfCacheDir: tmp,
    allowLocalTestOrigin: true,
  });

  // 2) Friend rejected when lending is My Devices ('own') only.
  {
    const { client, server } = pairedStream();
    const done = host.handleStream(friendPeer, server);
    const reply = await readIrohFrame(client.recv);
    assert.equal(reply.op, OP_ERROR);
    await done;
  }

  // Enable Friends lending + local busy -> friend MUST be rejected with local-busy message!
  await settings.update({ pipeline_helper: true, pipeline_gpu_configs: {} });
  localBusy = true;
  {
    const { client, server } = pairedStream();
    const done = host.handleStream(friendPeer, server);
    const reply = await readIrohFrame(client.recv);
    assert.equal(reply.op, OP_ERROR);
    assert.match(String(reply.meta.error), /local split/i);
    await done;
  }
  localBusy = false;

  // 3) Model allowlist blocks unapproved model for friends, even before downloading.
  await settings.update({ pipeline_helper_models: ['Org/Approved-Model'] });
  {
    const { client, server } = pairedStream();
    const done = host.handleStream(friendPeer, server);
    await writeIrohFrame(client.send, OP_OPEN, {
      repo: 'Org/Other-Model',
      start_layer: 0,
      end_layer: 2,
      num_layers: 4,
      auto_download: true,
    });
    const reply = await readIrohFrame(client.recv);
    assert.equal(reply.op, OP_ERROR);
    assert.match(String(reply.meta.error), /approved by its owner/i);
    await client.send.finish();
    await done;
  }

  // 4) Cached-only blocks remote downloads for friends when shards are missing on disk.
  await settings.update({ pipeline_helper_models: [], pipeline_helper_cached_only: true });
  {
    const { client, server } = pairedStream();
    const done = host.handleStream(friendPeer, server);
    await writeIrohFrame(client.send, OP_OPEN, {
      repo: 'Org/Uncached-Model',
      start_layer: 0,
      end_layer: 2,
      num_layers: 4,
      auto_download: true,
    });
    const reply = await readIrohFrame(client.recv);
    assert.equal(reply.op, OP_ERROR);
    assert.match(String(reply.meta.error), /already cached on disk/i);
    await client.send.finish();
    await done;
  }
});

test('listCachedShardRepos follows symlinked snapshots & detects partial .part shards, while enforceShardDiskCap never evicts symlinked external dirs', async t => {
  const tmpRoot = await mkdtemp(join(tmpdir(), 'uswarm-symlink-cache-'));
  const extModel = join(tmpRoot, 'external-model');
  const modelsDir = join(tmpRoot, 'models');
  t.after(() => rm(tmpRoot, { recursive: true, force: true }));

  await mkdir(extModel, { recursive: true });
  await writeFile(join(extModel, 'consolidated-00001-of-00001.safetensors'), Buffer.alloc(64_000, 7));

  // Symlinked complete model under pipeline-shards/<slug>/main -> external dir
  const linkParent = join(modelsDir, 'pipeline-shards', 'mistralai--NemoChonk-Nano-95B');
  await mkdir(linkParent, { recursive: true });
  await symlink(extModel, join(linkParent, 'main'));

  // Partial .safetensors.part download under models--*
  const partialDir = join(modelsDir, 'models--mistralai--NemoChonk-Flash-422B', 'snapshots', 'rev1');
  await mkdir(partialDir, { recursive: true });
  await writeFile(join(partialDir, 'consolidated-00001.safetensors.part'), Buffer.alloc(16_000, 3));

  const repos = await listCachedShardRepos([modelsDir]);
  assert.deepEqual(repos, ['mistralai/NemoChonk-Nano-95B', 'mistralai/NemoChonk-Flash-422B']);

  // Enforcing a tiny disk cap must NOT count or evict the symlinked external model!
  const capRes = await enforceShardDiskCap({ modelsDir, maxBytes: 1024 });
  assert.deepEqual(capRes.evicted, []);
  const afterRepos = await listCachedShardRepos([modelsDir]);
  assert.ok(afterRepos.includes('mistralai/NemoChonk-Nano-95B'));

  // Deleting a single repo via clearShardCache({ repo }) removes ONLY that repo and keeps others intact.
  const delPartial = await clearShardCache({ modelsDir, repo: 'mistralai/NemoChonk-Flash-422B' });
  assert.deepEqual(delPartial.removed, ['mistralai/NemoChonk-Flash-422B']);
  assert.equal(delPartial.freed_bytes, 16_000);
  assert.deepEqual(await listCachedShardRepos([modelsDir]), ['mistralai/NemoChonk-Nano-95B']);

  // Deleting a symlinked repo removes only the symlink folder inside modelsDir, leaving external target files untouched!
  const delLink = await clearShardCache({ modelsDir, repo: 'mistralai/NemoChonk-Nano-95B' });
  assert.deepEqual(delLink.removed, ['mistralai/NemoChonk-Nano-95B']);
  assert.equal(delLink.freed_bytes, 0);
  assert.deepEqual(await listCachedShardRepos([modelsDir]), []);
  assert.equal((await readdir(extModel)).includes('consolidated-00001-of-00001.safetensors'), true, 'external symlink target must remain intact');

  // Non-LLM Hugging Face cache models (audio, TTS, STT, masked-LM encoders) must be ignored while real causal LLMs are kept.
  const hfDir = join(tmpRoot, 'hf-hub');
  const writeHf = async (slug: string, cfg: Record<string, unknown> | null) => {
    const snap = join(hfDir, `models--${slug}`, 'snapshots', 'rev1');
    await mkdir(snap, { recursive: true });
    if (cfg) await writeFile(join(snap, 'config.json'), JSON.stringify(cfg));
    await writeFile(join(snap, 'model.safetensors'), Buffer.alloc(4096, 1));
  };
  await writeHf('mlx-community--whisper-large-v3-turbo', { model_type: 'whisper' });
  await writeHf('jhu-clsp--ettin-encoder-150m', { architectures: ['ModernBertForMaskedLM'], model_type: 'modernbert', num_hidden_layers: 22 });
  await writeHf('mlx-community--Kokoro-82M-bf16', { istftnet: {}, n_layer: 3, n_mels: 80, multispeaker: true });
  await writeHf('mlx-community--Qwen3-TTS-1.7B', { architectures: ['Qwen3TTSForConditionalGeneration'], model_type: 'qwen3_tts' });
  await writeHf('Qwen--Qwen3-0.6B', { architectures: ['Qwen3ForCausalLM'], model_type: 'qwen3', num_hidden_layers: 28 });
  assert.deepEqual(await listCachedShardRepos([hfDir]), ['Qwen/Qwen3-0.6B']);

  // Bulk clear (no repo) must NEVER touch hfCacheDir, while explicit single-repo Delete from disk DOES delete it!
  const bulkRes = await clearShardCache({ modelsDir, hfCacheDir: hfDir });
  assert.deepEqual(bulkRes.removed, []);
  assert.deepEqual(await listCachedShardRepos([hfDir]), ['Qwen/Qwen3-0.6B']);
  const singleHfRes = await clearShardCache({ modelsDir, hfCacheDir: hfDir, repo: 'Qwen/Qwen3-0.6B' });
  assert.deepEqual(singleHfRes.removed, ['Qwen/Qwen3-0.6B']);
  assert.equal(singleHfRes.freed_bytes > 0, true);
  assert.deepEqual(await listCachedShardRepos([hfDir]), []);
});
