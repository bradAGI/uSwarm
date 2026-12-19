// Direct P2P model file downloads over secondary iroh QUIC streams: unit checks, end-to-end
// single-peer and multi-peer transfers, SHA-256 verification, and access-control enforcement.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash, randomBytes } from 'node:crypto';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { copyFile, mkdir, readdir, readFile, stat, symlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { isSafeBundleFileName, ModelTransfers, TransferError, pieceSizeFor, safeModelDirName, safeModelFileName } from '../../../src/server/transfer/model-transfers.ts';
import {
  ALONE, MODEL, MODEL_FINGERPRINT, MODEL_ID,
  pinned, publicly, scratchDir, sha256OfFile, startDht, startKeyedEngine, startNode, startRelay, stateWhen, writtenGguf,
} from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';

const TIMEOUT_MS = 120_000;

async function postJson(baseUrl, path, body) {
  const res = await fetch(`${baseUrl}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return { status: res.status, body: await res.json() };
}

test('safeModelFileName sanitizes paths and picks the right extension', () => {
  const sha = 'a'.repeat(64);
  assert.equal(safeModelFileName('../../etc/passwd', sha, 'gguf'), `etc-passwd-${sha.slice(0, 8)}.gguf`);
  assert.equal(safeModelFileName('Qwen/Qwen3-8B.gguf', sha, 'gguf'), `Qwen-Qwen3-8B-${sha.slice(0, 8)}.gguf`);
  assert.equal(safeModelFileName('flash.rad', sha, 'rad'), `flash-${sha.slice(0, 8)}.rad`);
  assert.equal(safeModelFileName('...', sha, 'gguf'), `model-${sha.slice(0, 8)}.gguf`);
});

test('pieceSizeFor scales piece size with file size', () => {
  assert.equal(pieceSizeFor(1024), 2 * 1024 * 1024);
  assert.equal(pieceSizeFor(8 * 1024 * 1024 * 1024), 2 * 1024 * 1024);
  assert.equal(pieceSizeFor(12 * 1024 * 1024 * 1024), 4 * 1024 * 1024);
  assert.equal(pieceSizeFor(40 * 1024 * 1024 * 1024), 8 * 1024 * 1024);
});

test('ModelTransfers rejects non-sha256 fingerprints, missing peers, and unknown cancels', async () => {
  const dir = await scratchDir();
  const settings = { get: () => '' };
  const transfers = new ModelTransfers({ defaultDir: dir, settings });

  assert.throws(
    () => transfers.startDownload({ modelId: 'm1', name: 'm1', format: 'gguf', sha256: 'not-a-sha', fileBytes: 100, getPeers: () => [] }),
    err => err instanceof TransferError && err.status === 400,
  );
  assert.throws(
    () => transfers.startDownload({ modelId: 'm1', name: 'm1', format: 'gguf', sha256: 'b'.repeat(64), fileBytes: 100, getPeers: () => [] }),
    err => err instanceof TransferError && err.status === 409,
  );
  await assert.rejects(
    () => transfers.cancel('missing'),
    err => err instanceof TransferError && err.status === 404,
  );
});

test('ModelTransfers detects a poisoned piece, bans the bad peer, and completes from an honest peer', async () => {
  const dir = await scratchDir();
  const payload = randomBytes(64 * 1024);
  const sha = createHash('sha256').update(payload).digest('hex');
  const pieceSha = sha;

  // `piecesAsked` counts the pieces the peer was asked for.
  function mockPeer(remotePeerId, { corruptPiece = false } = {}) {
    const peer = {
      remotePeerId,
      piecesAsked: 0,
      link: {
        async openStream() {
          const sent = [];
          let replyBuf = null;
          let readOffset = 0;
          return {
            send: {
              async writeAll(arr) { sent.push(Buffer.from(arr)); },
              async finish() {
                const raw = Buffer.concat(sent);
                const len = raw.readUInt32BE(0);
                const req = JSON.parse(raw.subarray(4, 4 + len).toString('utf8'));
                let body;
                if (req.op === 'manifest') {
                  body = Buffer.from(JSON.stringify({ sha256: sha, size: payload.length, piece_size: 2 * 1024 * 1024, pieces: [pieceSha] }));
                } else {
                  peer.piecesAsked++;
                  body = corruptPiece ? Buffer.alloc(payload.length, 0x42) : payload;
                }
                const head = Buffer.alloc(5);
                head.writeUInt8(0, 0);
                head.writeUInt32BE(body.length, 1);
                replyBuf = Buffer.concat([head, body]);
              },
            },
            recv: {
              async readExact(n) {
                const chunk = replyBuf.subarray(readOffset, readOffset + n);
                readOffset += n;
                return Array.from(chunk);
              },
              async stop() {},
            },
          };
        },
      },
    };
    return peer;
  }

  const bad = mockPeer('badpeer1111111111111111111111111', { corruptPiece: true });
  const good = mockPeer('goodpeer222222222222222222222222', { corruptPiece: false });
  const transfers = new ModelTransfers({ defaultDir: dir, settings: { get: () => '' } });

  transfers.startDownload({
    modelId: 'm-poison',
    name: 'test-model',
    format: 'gguf',
    sha256: sha,
    fileBytes: payload.length,
    getPeers: () => [bad, good],
  });

  await new Promise<void>((resolve, reject) => {
    const check = () => {
      const [entry] = transfers.list();
      if (entry.status === 'completed') resolve();
      else if (entry.status === 'failed') reject(new Error(entry.error));
    };
    transfers.on('changed', check);
    check();
  });

  const [entry] = transfers.list();
  assert.equal(entry.status, 'completed');
  assert.ok(entry.path.startsWith(dir));
  const saved = await readFile(entry.path);
  assert.ok(saved.equals(payload));
  // The least loaded peer is asked first, so the bad one sent its piece first; once caught it was asked no more.
  assert.deepEqual([bad.piecesAsked, good.piecesAsked], [1, 1]);
});

test('a peer downloads a verified GGUF model directly over iroh QUIC and respects share_model_files', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay, downloadDir] = await Promise.all([
    startKeyedEngine(t, '', 'stories260k', MODEL),
    startRelay(t),
    scratchDir(),
  ]);

  const seeder = await startNode(t, { ...pinned(relay), engines: [engine.url], ...publicly(engine), share_model_files: true });
  const downloader = await startNode(t, { ...pinned(relay), models_dir: downloadDir });

  // Downloader sees the shared model advertised as downloadable.
  const { network_models: [offered] } = await stateWhen(
    downloader,
    s => s.network_models.some(m => m.model_id === MODEL_ID && m.downloadable),
  );
  assert.equal(offered.model_id, MODEL_ID);
  assert.equal(offered.downloadable, true);
  assert.equal(offered.offers[0].downloadable, true);

  // Trigger the P2P download via the HTTP API.
  const started = await postJson(downloader.url, '/api/models/download', { model_id: MODEL_ID });
  assert.equal(started.status, 200);

  // Wait for completion and SHA-256 verification.
  const finishedState = await stateWhen(
    downloader,
    s => s.downloads.some(d => d.model_id === MODEL_ID && (d.status === 'completed' || d.status === 'failed')),
  );
  const dl = finishedState.downloads.find(d => d.model_id === MODEL_ID);
  assert.equal(dl.status, 'completed', dl.error ?? 'expected completed');
  assert.ok(dl.path.startsWith(downloadDir));
  assert.equal(await sha256OfFile(dl.path), MODEL_FINGERPRINT.value);
  const [origBytes, dlBytes] = await Promise.all([readFile(MODEL), readFile(dl.path)]);
  assert.ok(dlBytes.equals(origBytes));

  // Dismiss removes the finished entry from state.
  const dismissed = await postJson(downloader.url, '/api/models/download/dismiss', { model_id: MODEL_ID });
  assert.equal(dismissed.status, 200);
  assert.equal(dismissed.body.downloads.length, 0);

  // A file of the owner's own under the name a download would take is never saved over.
  const owners = Buffer.from('the owner\'s own file, not the model');
  await writeFile(dl.path, owners);
  assert.equal((await postJson(downloader.url, '/api/models/download', { model_id: MODEL_ID })).status, 200);
  const kept = (await stateWhen(
    downloader,
    s => s.downloads.some(d => d.model_id === MODEL_ID && (d.status === 'completed' || d.status === 'failed')),
  )).downloads.find(d => d.model_id === MODEL_ID);
  assert.equal(kept.status, 'failed');
  assert.match(kept.error, /already exists/);
  assert.ok((await readFile(dl.path)).equals(owners));
  await postJson(downloader.url, '/api/models/download/dismiss', { model_id: MODEL_ID });

  // Turning off `share_model_files` stops advertising the file and refuses downloads.
  await seeder.facade.updateSettings({ share_model_files: false });
  await stateWhen(
    downloader,
    s => s.network_models.some(m => m.model_id === MODEL_ID && m.downloadable === false),
  );
  const refused = await postJson(downloader.url, '/api/models/download', { model_id: MODEL_ID });
  assert.equal(refused.status, 409);

  // Sharing the files again makes the model downloadable again.
  await seeder.facade.updateSettings({ share_model_files: true });
  await stateWhen(
    downloader,
    s => s.network_models.some(m => m.model_id === MODEL_ID && m.downloadable === true),
  );
  // Stop sharing the model altogether -> unauthorized peer sees neither network nor swarm listing and cannot download it.
  await seeder.facade.updateSettings({ shared_models: [] });
  await stateWhen(downloader, s => s.network_models.length === 0 && s.swarm_models.length === 0);
  const unshared = await postJson(downloader.url, '/api/models/download', { model_id: MODEL_ID });
  assert.equal(unshared.status, 404);
});

test('multi-piece multi-peer P2P download fetches pieces from two seeders in parallel and verifies whole-file SHA-256', { timeout: TIMEOUT_MS }, async t => {
  // Pad a real GGUF to ~4.5 MiB so it spans 3 pieces (pieceSizeFor = 2 MiB).
  const srcDir = await scratchDir();
  const bigFile = join(srcDir, 'padded-stories.gguf');
  await copyFile(MODEL, bigFile);
  const baseStat = await stat(bigFile);
  const targetBytes = 4_500_000;
  const pad = randomBytes(targetBytes - baseStat.size);
  await writeFile(bigFile, Buffer.concat([await readFile(bigFile), pad]));
  const bigSha = await sha256OfFile(bigFile);

  const [engine1, engine2, relay, downloadDir] = await Promise.all([
    startKeyedEngine(t, '', 'padded-stories', bigFile),
    startKeyedEngine(t, '', 'padded-stories', bigFile),
    startRelay(t),
    scratchDir(),
  ]);

  const [seeder1, seeder2] = await Promise.all([
    startNode(t, { ...pinned(relay), engines: [engine1.url], ...publicly(engine1), share_model_files: true }),
    startNode(t, { ...pinned(relay), engines: [engine2.url], ...publicly(engine2), share_model_files: true }),
  ]);
  const modelId = seeder1.facade.state().engines[0].models[0].model_id;
  assert.equal(modelId, seeder2.facade.state().engines[0].models[0].model_id);

  const downloader = await startNode(t, { ...pinned(relay), models_dir: downloadDir });
  await stateWhen(
    downloader,
    s => s.network_models.some(m => m.model_id === modelId && m.offers.filter(o => o.downloadable).length === 2),
  );

  const started = await postJson(downloader.url, '/api/models/download', { model_id: modelId });
  assert.equal(started.status, 200);

  const done = await stateWhen(
    downloader,
    s => s.downloads.some(d => d.model_id === modelId && (d.status === 'completed' || d.status === 'failed')),
  );
  const dl = done.downloads.find(d => d.model_id === modelId);
  assert.equal(dl.status, 'completed', dl.error ?? 'expected completed');
  assert.equal(dl.pieces_total, 3);
  assert.equal(dl.pieces_done, 3);
  assert.equal(dl.downloaded_bytes, targetBytes);
  assert.equal(await sha256OfFile(dl.path), bigSha);
});

test('isSafeBundleFileName and safeModelDirName allow static MLX files and block scripts/pickles', () => {
  for (const ok of ['config.json', 'model.safetensors', 'model-00001-of-00002.safetensors', 'tokenizer.json', 'tokenizer.model', 'README.md', 'LICENSE', 'LICENSE.txt', 'chat_template.jinja']) {
    assert.equal(isSafeBundleFileName(ok), true, `expected ${ok} allowed`);
  }
  for (const bad of ['modeling.py', 'setup.sh', 'pytorch_model.bin', 'weights.pt', 'weights.pkl', 'lib.dylib', '../config.json', 'sub/config.json', '.hidden.json', '']) {
    assert.equal(isSafeBundleFileName(bad), false, `expected ${bad} rejected`);
  }
  assert.equal(
    safeModelDirName('mlx-community/SmolLM-135M-Instruct-4bit', `mlx-community/smollm-135m-instruct-4bit@${'f'.repeat(40)}`),
    'mlx-community-SmolLM-135M-Instruct-4bit-ffffffff',
  );
});

function makeSafetensors(tensorBytes = 4096) {
  const header = Buffer.from(JSON.stringify({
    'model.layers.0.weight': { dtype: 'U32', shape: [tensorBytes / 4], data_offsets: [0, tensorBytes] },
  }), 'utf8');
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(header.length), 0);
  return Buffer.concat([len, header, randomBytes(tensorBytes)]);
}

// A real Hugging Face cache holding one MLX snapshot, served by a seeder, and a downloader that can
// reach a stand-in hub listing `hubFiles` for that repository at that commit.
const canLink = !(await absent('symlinks'));

async function mlxSnapshotOnOffer(t, { hubFiles = null, hubReachable = true }: { hubFiles?: ((files: Record<string, Buffer>) => Record<string, Buffer>) | null; hubReachable?: boolean } = {}) {
  const repoId = 'mlx-community/SmolTest-4bit';
  const commit = '0123456789abcdef0123456789abcdef01234567';
  const hubCache = await scratchDir();
  const repoDir = join(hubCache, `models--${repoId.replaceAll('/', '--')}`);
  const blobsDir = join(repoDir, 'blobs');
  const snapDir = join(repoDir, 'snapshots', commit);
  await mkdir(join(repoDir, 'refs'), { recursive: true });
  await mkdir(blobsDir, { recursive: true });
  await mkdir(snapDir, { recursive: true });
  await writeFile(join(repoDir, 'refs', 'main'), `${commit}\n`);

  const files = {
    'config.json': Buffer.from(JSON.stringify({
      model_type: 'llama',
      max_position_embeddings: 8192,
      quantization: { group_size: 64, bits: 4 },
    }), 'utf8'),
    'tokenizer.json': Buffer.from(JSON.stringify({ version: '1.0', model: {} }), 'utf8'),
    'README.md': Buffer.from('---\nlicense: mit\n---\n# SmolTest\n', 'utf8'),
    'model.safetensors': makeSafetensors(32 * 1024),
  };
  // Hugging Face's cache layout: blobs in blobs/, and in snapshots/<commit>/ a link to each, or a
  // copy where links cannot be made (as huggingface_hub does on Windows without them).
  for (const [name, buf] of Object.entries(files)) {
    const hash = createHash('sha256').update(buf).digest('hex');
    await writeFile(join(blobsDir, hash), buf);
    await (canLink ? symlink(join('..', '..', 'blobs', hash), join(snapDir, name)) : writeFile(join(snapDir, name), buf));
  }
  // Place forbidden files in the snapshot directory to verify they are never served or downloaded.
  await writeFile(join(snapDir, 'modeling_custom.py'), 'print("pwned")\n');
  await writeFile(join(snapDir, 'pytorch_model.bin'), Buffer.from([1, 2, 3, 4]));

  const listed = hubFiles ? hubFiles(files) : files;
  const hub = await startMockHfHub(t, {
    [repoId.toLowerCase()]: {
      commit,
      files: Object.fromEntries(Object.entries(listed).map(([name, body]) => [
        name,
        { body, ...(name.endsWith('.safetensors') ? { lfsSha: createHash('sha256').update(body).digest('hex') } : {}) },
      ])),
    },
  });

  const [engine, relay, downloadDir] = await Promise.all([
    startKeyedEngine(t, '', repoId),
    startRelay(t),
    scratchDir(),
  ]);

  const seeder = await startNode(t, { ...pinned(relay), engines: [engine.url], shared_models: [repoId], share_model_files: true }, undefined, { hubCache });
  const [own] = seeder.facade.state().engines[0].models;
  assert.equal(own.fingerprint?.kind, 'hf-revision');
  assert.equal(own.facts.format, 'safetensors');
  assert.equal(own.shared, true);

  const downloader = await startNode(t, { ...pinned(relay), models_dir: downloadDir }, undefined, { hubUrl: hubReachable ? hub.url : 'http://127.0.0.1:1' });
  const { network_models: [offered] } = await stateWhen(
    downloader,
    s => s.network_models.some(m => m.model_id === own.model_id && m.downloadable),
  );
  assert.equal(offered.fingerprint.kind, 'hf-revision');
  assert.equal(offered.downloadable, true);
  return { files, own, downloader, downloadDir };
}

const finishedDownload = async (downloader, modelId) => {
  const done = await stateWhen(
    downloader,
    s => s.downloads.some(d => d.model_id === modelId && (d.status === 'completed' || d.status === 'failed')),
  );
  return done.downloads.find(d => d.model_id === modelId);
};

test('a peer downloads a verified MLX safetensors snapshot folder over iroh QUIC and excludes unsafe files', { timeout: TIMEOUT_MS }, async t => {
  const { files, own, downloader, downloadDir } = await mlxSnapshotOnOffer(t);

  const started = await postJson(downloader.url, '/api/models/download', { model_id: own.model_id });
  assert.equal(started.status, 200);

  const dl = await finishedDownload(downloader, own.model_id);
  assert.equal(dl.status, 'completed', dl.error ?? 'expected completed');
  assert.equal(dl.kind, 'dir');
  assert.equal(dl.files_total, 4);
  assert.ok(dl.path.startsWith(downloadDir));

  const savedNames = (await readdir(dl.path)).sort();
  assert.deepEqual(savedNames, ['README.md', 'config.json', 'model.safetensors', 'tokenizer.json']);
  for (const name of savedNames) assert.ok((await readFile(join(dl.path, name))).equals(files[name]), name);
});

test('a snapshot whose files are not what the hub lists at its commit is never downloaded from peers', { timeout: TIMEOUT_MS }, async t => {
  // The seeder's weights are its own: the hub lists other weights for that repository and commit.
  const { own, downloader, downloadDir } = await mlxSnapshotOnOffer(t, { hubFiles: files => ({ ...files, 'model.safetensors': makeSafetensors(32 * 1024) }) });

  const started = await postJson(downloader.url, '/api/models/download', { model_id: own.model_id });
  assert.equal(started.status, 200);

  const dl = await finishedDownload(downloader, own.model_id);
  assert.equal(dl.status, 'failed');
  assert.deepEqual(await readdir(downloadDir), []);
});

test('a snapshot is not downloaded from peers when the hub cannot be asked what it holds', { timeout: TIMEOUT_MS }, async t => {
  const { own, downloader } = await mlxSnapshotOnOffer(t, { hubReachable: false });
  const refused = await postJson(downloader.url, '/api/models/download', { model_id: own.model_id });
  assert.equal(refused.status, 502);
  assert.match(refused.body.error?.message ?? refused.body.detail ?? '', /not downloaded from peers/);
  assert.deepEqual(downloader.facade.state().downloads, []);
});

test('a peer downloads a split multi-part GGUF (sha256-parts) over iroh QUIC', { timeout: TIMEOUT_MS }, async t => {
  const srcDir = await scratchDir();
  const shard1 = join(srcDir, 'split-model-00001-of-00002.gguf');
  const shard2 = join(srcDir, 'split-model-00002-of-00002.gguf');
  await writtenGguf(shard1, {
    metadata: { 'general.architecture': 'llama', 'general.name': 'SplitTest', 'split.no': 0, 'split.count': 2, 'split.tensors.count': 2 },
    tensors: [['token_embd.weight', 2048]],
  });
  await writtenGguf(shard2, {
    metadata: { 'general.architecture': 'llama', 'general.name': 'SplitTest', 'split.no': 1, 'split.count': 2, 'split.tensors.count': 2 },
    tensors: [['output.weight', 2048]],
  });

  const [engine, relay, downloadDir] = await Promise.all([
    startKeyedEngine(t, '', 'split-model', shard1),
    startRelay(t),
    scratchDir(),
  ]);

  const seeder = await startNode(t, { ...pinned(relay), engines: [engine.url], ...publicly(engine), share_model_files: true });
  const [own] = seeder.facade.state().engines[0].models;
  assert.equal(own.fingerprint?.kind, 'sha256-parts');
  assert.equal(own.facts.format, 'gguf');

  const downloader = await startNode(t, { ...pinned(relay), models_dir: downloadDir });
  await stateWhen(downloader, s => s.network_models.some(m => m.model_id === own.model_id && m.downloadable));

  const started = await postJson(downloader.url, '/api/models/download', { model_id: own.model_id });
  assert.equal(started.status, 200);

  const done = await stateWhen(
    downloader,
    s => s.downloads.some(d => d.model_id === own.model_id && (d.status === 'completed' || d.status === 'failed')),
  );
  const dl = done.downloads.find(d => d.model_id === own.model_id);
  assert.equal(dl.status, 'completed', dl.error ?? 'expected completed');
  assert.equal(dl.kind, 'parts');
  assert.equal(dl.files_total, 2);

  const saved = (await readdir(dl.path)).sort();
  assert.deepEqual(saved, ['split-model-00001-of-00002.gguf', 'split-model-00002-of-00002.gguf']);
  assert.ok((await readFile(join(dl.path, saved[0]))).equals(await readFile(shard1)));
  assert.ok((await readFile(join(dl.path, saved[1]))).equals(await readFile(shard2)));
});

test('a peer downloads a local standalone safetensors directory (outside HF cache) over iroh QUIC', { timeout: TIMEOUT_MS }, async t => {
  const localDir = await scratchDir();
  const configBytes = Buffer.from(JSON.stringify({ model_type: 'qwen2', max_position_embeddings: 32768, quantization: { group_size: 64, bits: 4 } }));
  const tokenizerBytes = Buffer.from(JSON.stringify({ version: '1.0' }));
  const readmeBytes = Buffer.from('---\nlicense: apache-2.0\n---\n# Abliterated Local\n');
  const weightsBytes = makeSafetensors(16 * 1024);
  await writeFile(join(localDir, 'config.json'), configBytes);
  await writeFile(join(localDir, 'tokenizer.json'), tokenizerBytes);
  await writeFile(join(localDir, 'README.md'), readmeBytes);
  await writeFile(join(localDir, 'model.safetensors'), weightsBytes);
  await writeFile(join(localDir, 'evil.py'), 'import os\n');

  const [engine, relay, downloadDir] = await Promise.all([
    startKeyedEngine(t, '', localDir),
    startRelay(t),
    scratchDir(),
  ]);

  const seeder = await startNode(t, { ...pinned(relay), engines: [engine.url], shared_models: [localDir], share_model_files: true });
  // Under load the engine can answer too late for the first listing, which then describes the model
  // from the engine alone; the next listing reads the folder. What is asserted is the folder's facts.
  const [own] = (await stateWhen(seeder, s => s.engines[0]?.models[0]?.fingerprint)).engines[0].models;
  assert.equal(own.fingerprint.kind, 'sha256-parts');
  assert.equal(own.facts.source, 'safetensors-dir');
  assert.equal(own.facts.format, 'safetensors');
  assert.equal(own.shared, true);

  const downloader = await startNode(t, { ...pinned(relay), models_dir: downloadDir });
  await stateWhen(downloader, s => s.network_models.some(m => m.model_id === own.model_id && m.downloadable));

  const started = await postJson(downloader.url, '/api/models/download', { model_id: own.model_id });
  assert.equal(started.status, 200);

  const done = await stateWhen(
    downloader,
    s => s.downloads.some(d => d.model_id === own.model_id && (d.status === 'completed' || d.status === 'failed')),
  );
  const dl = done.downloads.find(d => d.model_id === own.model_id);
  assert.equal(dl.status, 'completed', dl.error ?? 'expected completed');
  assert.deepEqual((await readdir(dl.path)).sort(), ['README.md', 'config.json', 'model.safetensors', 'tokenizer.json']);
  assert.ok((await readFile(join(dl.path, 'model.safetensors'))).equals(weightsBytes));
});

test('a peer downloads a LoRA adapter folder (adapter_config.json + adapter_model.safetensors) and a standalone .safetensors file over iroh QUIC', { timeout: TIMEOUT_MS }, async t => {
  const loraDir = await scratchDir();
  const adapterCfg = Buffer.from(JSON.stringify({ peft_type: 'LORA', r: 16, lora_alpha: 32, base_model_name_or_path: 'Qwen/Qwen3-8B' }));
  const adapterWeights = makeSafetensors(8 * 1024);
  const readme = Buffer.from('---\nlicense: mit\n---\n# My LoRA\n');
  await writeFile(join(loraDir, 'adapter_config.json'), adapterCfg);
  await writeFile(join(loraDir, 'adapter_model.safetensors'), adapterWeights);
  await writeFile(join(loraDir, 'README.md'), readme);

  const singleDir = await scratchDir();
  const singleFile = join(singleDir, 'solo-lora.safetensors');
  const singleWeights = makeSafetensors(8 * 1024);
  await writeFile(singleFile, singleWeights);
  await writeFile(join(singleDir, 'README.md'), readme);

  const [loraEngine, singleEngine, relay, downloadDir] = await Promise.all([
    startKeyedEngine(t, '', loraDir),
    startKeyedEngine(t, '', 'solo-lora', '', { root: singleFile }),
    startRelay(t),
    scratchDir(),
  ]);

  const seeder = await startNode(t, {
    ...pinned(relay),
    engines: [loraEngine.url, singleEngine.url],
    shared_models: [loraDir, 'solo-lora'],
    share_model_files: true,
  });
  const models = seeder.facade.state().engines.flatMap(e => e.models);
  const loraModel = models.find(m => m.name === loraDir);
  const singleModel = models.find(m => m.name === 'solo-lora');
  assert.equal(loraModel.fingerprint?.kind, 'sha256-parts');
  assert.equal(loraModel.facts.format, 'safetensors');
  assert.deepEqual(loraModel.facts.base_models, ['Qwen/Qwen3-8B']);
  assert.equal(singleModel.fingerprint?.kind, 'sha256');
  assert.equal(singleModel.facts.source, 'safetensors-file');
  assert.equal(singleModel.facts.format, 'safetensors');

  const downloader = await startNode(t, { ...pinned(relay), models_dir: downloadDir });
  await stateWhen(
    downloader,
    s => s.network_models.some(m => m.model_id === loraModel.model_id && m.downloadable)
      && s.network_models.some(m => m.model_id === singleModel.model_id && m.downloadable),
  );

  // Download LoRA folder
  assert.equal((await postJson(downloader.url, '/api/models/download', { model_id: loraModel.model_id })).status, 200);
  const loraDone = await stateWhen(
    downloader,
    s => s.downloads.some(d => d.model_id === loraModel.model_id && (d.status === 'completed' || d.status === 'failed')),
  );
  const loraDl = loraDone.downloads.find(d => d.model_id === loraModel.model_id);
  assert.equal(loraDl.status, 'completed', loraDl.error ?? 'expected completed');
  assert.deepEqual((await readdir(loraDl.path)).sort(), ['README.md', 'adapter_config.json', 'adapter_model.safetensors']);
  assert.ok((await readFile(join(loraDl.path, 'adapter_model.safetensors'))).equals(adapterWeights));

  // Download standalone .safetensors file
  assert.equal((await postJson(downloader.url, '/api/models/download', { model_id: singleModel.model_id })).status, 200);
  const singleDone = await stateWhen(
    downloader,
    s => s.downloads.some(d => d.model_id === singleModel.model_id && (d.status === 'completed' || d.status === 'failed')),
  );
  const singleDl = singleDone.downloads.find(d => d.model_id === singleModel.model_id);
  assert.equal(singleDl.status, 'completed', singleDl.error ?? 'expected completed');
  assert.ok(singleDl.path.endsWith('.safetensors'));
  assert.ok((await readFile(singleDl.path)).equals(singleWeights));
});

test('a node with zero engines seeds models directly from models_dir and downloaded models auto-enter seeded_models', { timeout: TIMEOUT_MS }, async t => {
  const [relay, seederModelsDir, downloaderModelsDir] = await Promise.all([
    startRelay(t),
    scratchDir(),
    scratchDir(),
  ]);

  // Drop an MLX/safetensors model folder with MIT license directly into seeder's models_dir (no engine running!).
  const folder = join(seederModelsDir, 'open-local-mlx');
  await mkdir(folder, { recursive: true });
  const configBytes = Buffer.from(JSON.stringify({ model_type: 'llama', max_position_embeddings: 4096, quantization: { group_size: 64, bits: 4 } }));
  const readmeBytes = Buffer.from('---\nlicense: mit\n---\n# Open Local MLX\n');
  const weightsBytes = makeSafetensors(16 * 1024);
  await writeFile(join(folder, 'config.json'), configBytes);
  await writeFile(join(folder, 'README.md'), readmeBytes);
  await writeFile(join(folder, 'model.safetensors'), weightsBytes);

  // Zero engines on seeder! File seeding is opt-in, so enable share_model_files + seed_models_dir.
  const seeder = await startNode(t, { ...pinned(relay), engines: [], models_dir: seederModelsDir, share_model_files: true, seed_models_dir: true });
  const seederState = await stateWhen(seeder, s => s.seeded_models.some(m => m.verified && m.seeding_publicly));
  const [seeded] = seederState.seeded_models;
  assert.equal(seeded.seeded_only, true);
  assert.equal(seeded.seeding_publicly, true);

  const downloader = await startNode(t, { ...pinned(relay), engines: [], models_dir: downloaderModelsDir, share_model_files: true, seed_models_dir: true });
  await stateWhen(downloader, s => s.network_models.some(m => m.model_id === seeded.model_id && m.downloadable));

  assert.equal((await postJson(downloader.url, '/api/models/download', { model_id: seeded.model_id })).status, 200);
  const done = await stateWhen(
    downloader,
    s => s.downloads.some(d => d.model_id === seeded.model_id && (d.status === 'completed' || d.status === 'failed')),
  );
  const dl = done.downloads.find(d => d.model_id === seeded.model_id);
  assert.equal(dl.status, 'completed', dl.error ?? 'expected completed');
  assert.ok((await readFile(join(dl.path, 'model.safetensors'))).equals(weightsBytes));

  // Downloader automatically rescans models_dir on completion so the downloaded model appears in its own seeded_models!
  const reseeded = await stateWhen(downloader, s => s.seeded_models.some(m => m.model_id === seeded.model_id && m.verified));
  assert.equal(reseeded.seeded_models[0].seeding_publicly, true);
});

test('swarm-wide Nostr seed index and on-demand Mainline DHT lookup discover and download models across peers', { timeout: TIMEOUT_MS }, async t => {
  const [relay, dhtBootstrap, seederModelsDir, downloaderModelsDir] = await Promise.all([
    startRelay(t),
    startDht(t, 2),
    scratchDir(),
    scratchDir(),
  ]);

  const folder = join(seederModelsDir, 'swarm-mlx-model');
  await mkdir(folder, { recursive: true });
  const configBytes = Buffer.from(JSON.stringify({ model_type: 'qwen2', max_position_embeddings: 8192 }));
  const readmeBytes = Buffer.from('---\nlicense: apache-2.0\n---\n# Swarm Model\n');
  const weightsBytes = makeSafetensors(12 * 1024);
  await writeFile(join(folder, 'config.json'), configBytes);
  await writeFile(join(folder, 'README.md'), readmeBytes);
  await writeFile(join(folder, 'model.safetensors'), weightsBytes);

  const seeder = await startNode(t, { ...ALONE, nostr_relays: [relay.url], dht_bootstrap: dhtBootstrap, engines: [], models_dir: seederModelsDir, share_model_files: true, seed_models_dir: true });
  const { seeded_models: [seeded] } = await stateWhen(seeder, s => s.seeded_models.some(m => m.verified && m.seeding_publicly));

  // Downloader starts on the same local DHT + Nostr relay and issues POST /api/models/find.
  const downloader = await startNode(t, { ...ALONE, nostr_relays: [relay.url], dht_bootstrap: dhtBootstrap, engines: [], models_dir: downloaderModelsDir });
  const found = await postJson(downloader.url, '/api/models/find', { query: seeded.model_id });
  assert.equal(found.status, 200);
  assert.equal(found.body.dht_queried, true);

  await stateWhen(downloader, s => s.network_models.some(m => m.model_id === seeded.model_id && m.downloadable));
  assert.equal((await postJson(downloader.url, '/api/models/download', { model_id: seeded.model_id })).status, 200);
  const done = await stateWhen(
    downloader,
    s => s.downloads.some(d => d.model_id === seeded.model_id && (d.status === 'completed' || d.status === 'failed')),
  );
  assert.equal(done.downloads.find(d => d.model_id === seeded.model_id).status, 'completed');
});

// Local mock Hugging Face Hub HTTP server for deterministic, offline testing of HF HTTPS pulls.
async function startMockHfHub(t, repos: Record<string, any>) {
  let resolveRequests = 0;
  const server = createServer((req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1');
    if (url.pathname === '/api/models') {
      const search = (url.searchParams.get('search') ?? '').toLowerCase();
      const filter = (url.searchParams.get('filter') ?? '').toLowerCase();
      const list = Object.entries(repos)
        .filter(([id, repo]) => (!search || id.includes(search)) && (!filter || (repo.tags ?? []).includes(filter)))
        .map(([id, repo]) => ({
          id: repo.id ?? id,
          downloads: repo.downloads ?? 1000,
          likes: repo.likes ?? 42,
          gated: Boolean(repo.gated),
          tags: repo.tags ?? [],
          pipeline_tag: repo.pipeline_tag ?? 'text-generation',
          lastModified: '2026-12-01T00:00:00.000Z',
        }));
      return res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(list));
    }
    const revMatch = /^\/api\/models\/([^/]+\/[^/]+)\/revision\/([^/]+)$/.exec(url.pathname);
    if (revMatch) {
      const repo = repos[revMatch[1].toLowerCase()];
      if (!repo) return res.writeHead(404).end('not found');
      return res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ sha: repo.commit }));
    }
    const treeMatch = /^\/api\/models\/([^/]+\/[^/]+)\/tree\/([^/]+)$/.exec(url.pathname);
    if (treeMatch) {
      const repo = repos[treeMatch[1].toLowerCase()];
      if (!repo) return res.writeHead(404).end('not found');
      const entries = Object.entries(repo.files).map(([name, info]: [string, any]) => ({
        type: 'file',
        path: name,
        size: info.body.length,
        oid: createHash('sha1').update(`blob ${info.body.length}\0`).update(info.body).digest('hex'),
        ...(info.lfsSha ? { lfs: { oid: info.lfsSha, size: info.body.length } } : {}),
      }));
      return res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(entries));
    }
    const fileMatch = /^\/([^/]+\/[^/]+)\/resolve\/([^/]+)\/(.+)$/.exec(url.pathname);
    if (fileMatch) {
      const repo = repos[fileMatch[1].toLowerCase()];
      const file = repo?.files[decodeURIComponent(fileMatch[3])];
      if (!file) return res.writeHead(404).end('not found');
      resolveRequests++;
      return res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': String(file.body.length) }).end(file.body);
    }
    res.writeHead(404).end('not found');
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise(resolve => server.close(resolve)));
  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    resolveRequests: () => resolveRequests,
  };
}

test('HF HTTPS pull verifies LFS SHA-256, blocks unsafe files, and auto-seeds P2P over iroh QUIC', { timeout: TIMEOUT_MS }, async t => {
  const commit = 'b'.repeat(40);
  const configBytes = Buffer.from(JSON.stringify({ model_type: 'llama', max_position_embeddings: 4096, quantization: { group_size: 64, bits: 4 } }));
  const readmeBytes = Buffer.from('---\nlicense: mit\n---\n# Mock MLX\n');
  const weightsBytes = makeSafetensors(16 * 1024);
  const weightsSha = createHash('sha256').update(weightsBytes).digest('hex');

  const hub = await startMockHfHub(t, {
    'mlx-community/mock-tiny-mlx': {
      commit,
      files: {
        'config.json': { body: configBytes },
        'README.md': { body: readmeBytes },
        'model.safetensors': { body: weightsBytes, lfsSha: weightsSha },
        'evil.py': { body: Buffer.from('import os; os.system("pwn")') },
        'pytorch_model.bin': { body: randomBytes(128) },
      },
    },
  });

  const [relay, modelsDirA, modelsDirB] = await Promise.all([startRelay(t), scratchDir(), scratchDir()]);
  const nodeA = await startNode(t, { ...pinned(relay), engines: [], models_dir: modelsDirA, share_model_files: true, seed_models_dir: true }, undefined, { hubUrl: hub.url });

  // Inspect endpoint must filter out .py and .bin files.
  const listedRes = await fetch(`${nodeA.url}/api/models/hf-files?repo=mlx-community/mock-tiny-mlx`);
  assert.equal(listedRes.status, 200);
  const listed = await listedRes.json();
  assert.equal(listed.kind, 'safetensors-bundle');
  assert.deepEqual(listed.files.map(f => f.name), ['README.md', 'config.json', 'model.safetensors']);

  // Pull from HF HTTPS on nodeA.
  const pull = await postJson(nodeA.url, '/api/models/pull-hf', { repo: 'mlx-community/mock-tiny-mlx' });
  assert.equal(pull.status, 200);
  assert.equal(pull.body.source, 'huggingface');

  const doneA = await stateWhen(
    nodeA,
    s => s.downloads.some(d => d.model_id === pull.body.model_id && (d.status === 'completed' || d.status === 'failed')),
  );
  const dlA = doneA.downloads.find(d => d.model_id === pull.body.model_id);
  assert.equal(dlA.status, 'completed', dlA.error ?? 'expected completed');
  assert.equal(dlA.source, 'huggingface');
  const savedFiles = (await readdir(dlA.path)).sort();
  assert.deepEqual(savedFiles, ['README.md', 'config.json', 'model.safetensors']);

  // Node A automatically scans models_dir and seeds it publicly to the P2P swarm!
  const seededA = await stateWhen(nodeA, s => s.seeded_models.some(m => m.verified && m.seeding_publicly));
  const [seeded] = seededA.seeded_models;

  // Node B joins the swarm (no HF Hub access) and downloads the exact same bundle P2P from Node A over iroh QUIC.
  const nodeB = await startNode(t, { ...pinned(relay), engines: [], models_dir: modelsDirB }, undefined, { hubUrl: 'http://127.0.0.1:1' });
  await stateWhen(nodeB, s => s.network_models.some(m => m.model_id === seeded.model_id && m.downloadable));
  assert.equal((await postJson(nodeB.url, '/api/models/download', { model_id: seeded.model_id })).status, 200);
  const doneB = await stateWhen(
    nodeB,
    s => s.downloads.some(d => d.model_id === seeded.model_id && (d.status === 'completed' || d.status === 'failed')),
  );
  const dlB = doneB.downloads.find(d => d.model_id === seeded.model_id);
  assert.equal(dlB.status, 'completed', dlB.error ?? 'expected completed');
  assert.equal(dlB.source, 'p2p');
  assert.ok((await readFile(join(dlB.path, 'model.safetensors'))).equals(weightsBytes));
});

test('HF HTTPS pull rejects tampered LFS checksums and requires explicit file pick on multi-GGUF repos', { timeout: TIMEOUT_MS }, async t => {
  const dir = await scratchDir();
  const gguf1Path = join(dir, 'model-Q4_K_M.gguf');
  const gguf2Path = join(dir, 'model-Q8_0.gguf');
  await writtenGguf(gguf1Path, {
    metadata: { 'general.architecture': 'llama', 'general.license': 'mit' },
    tensors: [['token_embd.weight', 1024]],
  });
  await writtenGguf(gguf2Path, {
    metadata: { 'general.architecture': 'llama', 'general.license': 'mit' },
    tensors: [['token_embd.weight', 2048]],
  });
  const [gguf1, gguf2] = await Promise.all([readFile(gguf1Path), readFile(gguf2Path)]);
  const gguf1Sha = createHash('sha256').update(gguf1).digest('hex');
  const gguf2Sha = createHash('sha256').update(gguf2).digest('hex');
  const badWeights = makeSafetensors(4096);

  const hub = await startMockHfHub(t, {
    'unsloth/multi-quant-gguf': {
      commit: 'c'.repeat(40),
      files: {
        'model-Q4_K_M.gguf': { body: gguf1, lfsSha: gguf1Sha },
        'model-Q8_0.gguf': { body: gguf2, lfsSha: gguf2Sha },
      },
    },
    'bad-org/tampered-mlx': {
      commit: 'd'.repeat(40),
      files: {
        'config.json': { body: Buffer.from('{"model_type":"llama"}') },
        'model.safetensors': { body: badWeights, lfsSha: '0'.repeat(64) },
      },
    },
  });

  const modelsDir = await scratchDir();
  const node = await startNode(t, { ...ALONE, engines: [], models_dir: modelsDir }, undefined, { hubUrl: hub.url });

  // Multi-GGUF repo without `file` returns 409 immediately so users never accidentally pull every quant.
  const ambiguous = await postJson(node.url, '/api/models/pull-hf', { repo: 'unsloth/multi-quant-gguf' });
  assert.equal(ambiguous.status, 409);

  // Picking one GGUF file succeeds, verifies SHA-256 + GGUF magic, and auto-seeds.
  const picked = await postJson(node.url, '/api/models/pull-hf', { repo: 'unsloth/multi-quant-gguf', file: 'model-Q4_K_M.gguf' });
  assert.equal(picked.status, 200);
  const doneGguf = await stateWhen(
    node,
    s => s.downloads.some(d => d.model_id === picked.body.model_id && (d.status === 'completed' || d.status === 'failed')),
  );
  const dlGguf = doneGguf.downloads.find(d => d.model_id === picked.body.model_id);
  assert.equal(dlGguf.status, 'completed', dlGguf.error ?? 'expected completed');
  assert.ok((await readFile(dlGguf.path)).equals(gguf1));

  // Tampered LFS file fails SHA-256 verification and leaves no corrupted bundle behind.
  const tampered = await postJson(node.url, '/api/models/pull-hf', { repo: 'bad-org/tampered-mlx' });
  assert.equal(tampered.status, 200);
  const doneBad = await stateWhen(
    node,
    s => s.downloads.some(d => d.model_id === tampered.body.model_id && (d.status === 'completed' || d.status === 'failed')),
  );
  const dlBad = doneBad.downloads.find(d => d.model_id === tampered.body.model_id);
  assert.equal(dlBad.status, 'failed');
  assert.match(dlBad.error, /SHA-256 verification failed/i);
  const entries = await readdir(modelsDir);
  assert.ok(!entries.some(name => name.includes('tampered-mlx')));
});

test('pull-hf prefers the µSwarm P2P swarm over Hugging Face HTTPS and supports allow_hf_fallback', { timeout: TIMEOUT_MS }, async t => {
  const repo = 'mlx-community/swarm-first-mlx';
  const commit = 'e'.repeat(40);
  const configBytes = Buffer.from(JSON.stringify({ model_type: 'llama', max_position_embeddings: 4096, quantization: { group_size: 64, bits: 4 } }));
  const readmeBytes = Buffer.from('---\nlicense: mit\n---\n# Swarm First\n');
  const weightsBytes = makeSafetensors(12 * 1024);
  const weightsSha = createHash('sha256').update(weightsBytes).digest('hex');

  const hub = await startMockHfHub(t, {
    [repo]: {
      commit,
      files: {
        'config.json': { body: configBytes },
        'README.md': { body: readmeBytes },
        'model.safetensors': { body: weightsBytes, lfsSha: weightsSha },
      },
    },
  });

  const [relay, hubCache, modelsDirFallback, modelsDirSwarm] = await Promise.all([
    startRelay(t), scratchDir(), scratchDir(), scratchDir(),
  ]);
  const repoDir = join(hubCache, `models--${repo.replace('/', '--')}`);
  const snapDir = join(repoDir, 'snapshots', commit);
  await mkdir(join(repoDir, 'refs'), { recursive: true });
  await mkdir(snapDir, { recursive: true });
  await writeFile(join(repoDir, 'refs', 'main'), `${commit}\n`);
  await writeFile(join(snapDir, 'config.json'), configBytes);
  await writeFile(join(snapDir, 'README.md'), readmeBytes);
  await writeFile(join(snapDir, 'model.safetensors'), weightsBytes);

  const engine = await startKeyedEngine(t, '', repo);
  // Seeder initially shares inference only (share_model_files: false).
  const seeder = await startNode(
    t,
    { ...pinned(relay), engines: [engine.url], shared_models: [repo], share_model_files: false },
    undefined,
    { hubCache },
  );
  const modelId = seeder.facade.state().engines[0].models[0].model_id;

  // Node B sees the model with downloadable: false, uses allow_hf_fallback: true -> pulls from HF HTTPS!
  const fallbackNode = await startNode(t, { ...pinned(relay), engines: [], models_dir: modelsDirFallback }, undefined, { hubUrl: hub.url });
  await stateWhen(fallbackNode, s => s.network_models.some(m => m.model_id === modelId && !m.downloadable));
  const fbRes = await postJson(fallbackNode.url, '/api/models/download', { model_id: modelId, allow_hf_fallback: true });
  assert.equal(fbRes.status, 200);
  const doneFb = await stateWhen(
    fallbackNode,
    s => s.downloads.some(d => d.model_id === modelId && (d.status === 'completed' || d.status === 'failed')),
  );
  assert.equal(doneFb.downloads.find(d => d.model_id === modelId).status, 'completed');
  assert.equal(doneFb.downloads.find(d => d.model_id === modelId).source, 'huggingface');
  const fetchesBeforeP2p = hub.resolveRequests();
  assert.ok(fetchesBeforeP2p >= 3);

  // Now Seeder turns share_model_files back on; Node C calls pull-hf -> gets it from the µSwarm P2P swarm with 0 HF file fetches!
  await seeder.facade.updateSettings({ share_model_files: true });
  const swarmNode = await startNode(t, { ...pinned(relay), engines: [], models_dir: modelsDirSwarm }, undefined, { hubUrl: hub.url });
  await stateWhen(swarmNode, s => s.network_models.some(m => m.model_id === modelId && m.downloadable));
  const p2pPull = await postJson(swarmNode.url, '/api/models/pull-hf', { repo, revision: commit });
  assert.equal(p2pPull.status, 200);
  assert.equal(p2pPull.body.source, 'p2p');
  const doneSwarm = await stateWhen(
    swarmNode,
    s => s.downloads.some(d => d.model_id === modelId && (d.status === 'completed' || d.status === 'failed')),
  );
  assert.equal(doneSwarm.downloads.find(d => d.model_id === modelId).status, 'completed');
  assert.equal(doneSwarm.downloads.find(d => d.model_id === modelId).source, 'p2p');
  assert.equal(hub.resolveRequests(), fetchesBeforeP2p, 'Swarm-first pull should not fetch weights from Hugging Face');
});

test('GET /api/models/discover merges live µSwarm P2P swarm seeders with Hugging Face search', { timeout: TIMEOUT_MS }, async t => {
  const repo = 'mlx-community/discover-mlx';
  const commit = 'f'.repeat(40);
  const configBytes = Buffer.from(JSON.stringify({ model_type: 'llama', max_position_embeddings: 4096 }));
  const readmeBytes = Buffer.from('---\nlicense: mit\n---\n# Discover MLX\n');
  const weightsBytes = makeSafetensors(8 * 1024);

  const hub = await startMockHfHub(t, {
    [repo]: {
      id: repo,
      commit,
      downloads: 54000,
      likes: 120,
      tags: ['mlx', 'safetensors', 'license:mit'],
      files: {
        'config.json': { body: configBytes },
        'README.md': { body: readmeBytes },
        'model.safetensors': { body: weightsBytes },
      },
    },
    'unsloth/qwen3-8b-gguf': {
      id: 'unsloth/Qwen3-8B-GGUF',
      commit: 'a'.repeat(40),
      downloads: 99000,
      likes: 310,
      tags: ['gguf', 'license:apache-2.0'],
      files: {},
    },
  });

  const [relay, hubCache] = await Promise.all([startRelay(t), scratchDir()]);
  const repoDir = join(hubCache, `models--${repo.replace('/', '--')}`);
  const snapDir = join(repoDir, 'snapshots', commit);
  await mkdir(join(repoDir, 'refs'), { recursive: true });
  await mkdir(snapDir, { recursive: true });
  await writeFile(join(repoDir, 'refs', 'main'), `${commit}\n`);
  await writeFile(join(snapDir, 'config.json'), configBytes);
  await writeFile(join(snapDir, 'README.md'), readmeBytes);
  await writeFile(join(snapDir, 'model.safetensors'), weightsBytes);

  const engine = await startKeyedEngine(t, '', repo);
  const seeder = await startNode(t, { ...pinned(relay), engines: [engine.url], shared_models: [repo], share_model_files: true }, undefined, { hubCache });
  const modelId = seeder.facade.state().engines[0].models[0].model_id;

  const browser = await startNode(t, { ...pinned(relay), engines: [] }, undefined, { hubUrl: hub.url });
  await stateWhen(browser, s => s.network_models.some(m => m.model_id === modelId && m.downloadable));

  const res = await fetch(`${browser.url}/api/models/discover?format=all&sort=downloads`);
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.hf_error, null);
  assert.equal(body.items.length, 2);
  // Swarm-seeded model is surfaced first with live P2P seeder count!
  assert.equal(body.items[0].repo, repo);
  assert.equal(body.items[0].swarm_downloadable, true);
  assert.equal(body.items[0].swarm_peers, 1);
  assert.equal(body.items[0].swarm_model_id, modelId);
  assert.equal(body.items[1].repo, 'unsloth/Qwen3-8B-GGUF');
  assert.equal(body.items[1].swarm_downloadable, false);
  assert.equal(body.items[1].format, 'gguf');

  // Filtering by gguf returns only the GGUF entry.
  const ggufOnly = await (await fetch(`${browser.url}/api/models/discover?format=gguf`)).json();
  assert.deepEqual(ggufOnly.items.map(i => i.repo), ['unsloth/Qwen3-8B-GGUF']);

  // Filtering by source=swarm returns only live µSwarm P2P swarm models (skipping HF).
  const swarmOnly = await (await fetch(`${browser.url}/api/models/discover?source=swarm`)).json();
  assert.deepEqual(swarmOnly.items.map(i => i.repo), [repo]);
  assert.equal(swarmOnly.items[0].swarm_downloadable, true);

  // Filtering by source=hf returns Hugging Face models (enriched with swarm availability).
  const hfOnly = await (await fetch(`${browser.url}/api/models/discover?source=hf`)).json();
  assert.equal(hfOnly.items.length, 2);
});
