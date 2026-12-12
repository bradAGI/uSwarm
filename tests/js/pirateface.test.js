import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import { shardsForLayerRange } from '../../server/pipeline-shards.js';
import {
  PirateFaceManager,
  hfWebSeedUrl,
  isSafeTorrentModelFile,
  loadIndexFromDir,
  parseMagnetLine,
  parseRawMagnet,
} from '../../server/pirateface.js';

const HASH_A = 'a'.repeat(40);
const HASH_B = 'b'.repeat(40);
const COMMIT_A = '1'.repeat(40);

test('parseMagnetLine accepts trusted pirateface.co magnets and rejects untrusted web seeds', () => {
  const valid = `magnet:?xt=urn:btih:${HASH_A}&ws=${encodeURIComponent(`https://pirateface.co/api/ws/Qwen/Qwen3-32B/${COMMIT_A}`)}&tr=udp%3A%2F%2Fevil.example%3A9999`;
  const parsed = parseMagnetLine(valid, '2026-12-07');
  assert.ok(parsed);
  assert.equal(parsed.repo, 'Qwen/Qwen3-32B');
  assert.equal(parsed.commit, COMMIT_A);
  assert.equal(parsed.infohash, HASH_A);
  assert.equal(parsed.build, '2026-12-07');
  assert.ok(!parsed.magnet.includes('evil.example'), 'untrusted trackers are stripped');
  assert.ok(parsed.magnet.includes('tracker.pirateface.co'));

  // Untrusted ws host rejected
  assert.equal(parseMagnetLine(`magnet:?xt=urn:btih:${HASH_A}&ws=${encodeURIComponent('https://evil.example/api/ws/Qwen/Qwen3-32B')}`), null);
  // Multiple ws rejected
  assert.equal(parseMagnetLine(`magnet:?xt=urn:btih:${HASH_A}&ws=https://pirateface.co/api/ws/Qwen/A&ws=https://pirateface.co/api/ws/Qwen/B`), null);
  // Traversal rejected
  assert.equal(parseMagnetLine(`magnet:?xt=urn:btih:${HASH_A}&ws=https://pirateface.co/api/ws/Qwen/..`), null);
});

test('parseRawMagnet parses pasted magnet links cleanly', () => {
  const raw = parseRawMagnet(`magnet:?xt=urn:btih:${HASH_B.toUpperCase()}&dn=My-Model-Q4.gguf&tr=udp%3A%2F%2Ftracker.opentrackr.org%3A1337%2Fannounce`);
  assert.ok(raw);
  assert.equal(raw.infohash, HASH_B);
  assert.equal(raw.name, 'My-Model-Q4.gguf');
  assert.equal(raw.trackers.length, 1);
  assert.equal(parseRawMagnet('https://example.com/file.gguf'), null);
  assert.equal(parseRawMagnet('magnet:?dn=no-hash'), null);
});

test('isSafeTorrentModelFile enforces static-file safety allowlist', () => {
  assert.equal(isSafeTorrentModelFile('model-q4_k_m.gguf'), true);
  assert.equal(isSafeTorrentModelFile('Qwen3/model-00001-of-00004.safetensors'), true);
  assert.equal(isSafeTorrentModelFile('Qwen4/tiktoken.model'), true);
  assert.equal(isSafeTorrentModelFile('Qwen4/chat_template.jinja'), true);
  assert.equal(isSafeTorrentModelFile('Qwen4/config.json'), true);
  assert.equal(isSafeTorrentModelFile('Qwen4/modeling_qwen4.py'), false);
  assert.equal(isSafeTorrentModelFile('malware.exe'), false);
  assert.equal(isSafeTorrentModelFile('weights.bin'), false);
  assert.equal(isSafeTorrentModelFile('payload.pkl'), false);
  assert.equal(isSafeTorrentModelFile('../escape.gguf'), false);
});

test('loadIndexFromDir applies weekly shards in order and honors removed-*.txt', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'sidecar-pf-shards-'));
  t.after(() => rm(dir, { recursive: true, force: true }));

  await writeFile(join(dir, '2026-11-30.txt'), [
    `magnet:?xt=urn:btih:${HASH_A}&ws=https://pirateface.co/api/ws/Org/KeepModel/${COMMIT_A}`,
    `magnet:?xt=urn:btih:${HASH_B}&ws=https://pirateface.co/api/ws/Org/RemovedModel/${COMMIT_A}`,
  ].join('\n'));
  await writeFile(join(dir, '2026-12-07.txt'), '');
  await writeFile(join(dir, 'removed-2026-12-07.txt'), `${HASH_B}\n`);

  const loaded = await loadIndexFromDir(dir);
  assert.equal(loaded.build, '2026-12-07');
  assert.equal(loaded.entries.size, 1);
  assert.equal(loaded.entries.get('org/keepmodel')?.infohash, HASH_A);
  assert.equal(loaded.entries.get('org/removedmodel'), undefined);
});

test('PirateFaceManager downloads via BitTorrent, verifies SHA-256, excludes unsafe files, and saves into models_dir', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'sidecar-pf-mgr-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const modelsDir = join(dir, 'models');
  const payload = Buffer.from('GGUF_MOCK_WEIGHTS_1234567890');
  const expectedSha = createHash('sha256').update(payload).digest('hex');

  let deselectedUnsafe = false;
  let readyInfo = null;
  const addedWebSeeds = [];

  // Minimal mock WebTorrent client that writes a real file + a disallowed .py file and emits metadata + done.
  const createMockClient = () => ({
    async get() { return null; },
    add(_input, { path: destDir }) {
      const torrent = new EventEmitter();
      torrent.infoHash = HASH_A;
      torrent.name = 'tiny-gguf';
      torrent.magnetURI = `magnet:?xt=urn:btih:${HASH_A}`;
      torrent.downloadSpeed = 12_000_000;
      torrent.uploadSpeed = 0;
      torrent.numPeers = 3;
      torrent.addWebSeed = url => { addedWebSeeds.push(url); };
      const safeFile = {
        name: 'tiny-q4.gguf',
        path: 'tiny-q4.gguf',
        length: payload.length,
        downloaded: payload.length,
        done: true,
        deselect() {},
      };
      const unsafeFile = {
        name: 'evil.py',
        path: 'evil.py',
        length: 64,
        downloaded: 0,
        done: false,
        deselect() { deselectedUnsafe = true; },
      };
      torrent.files = [safeFile, unsafeFile];
      setImmediate(async () => {
        await mkdir(destDir, { recursive: true });
        await writeFile(join(destDir, 'tiny-q4.gguf'), payload);
        torrent.emit('metadata');
        torrent.emit('download');
        torrent.emit('done');
      });
      return torrent;
    },
    remove() {},
    destroy(cb) { cb?.(); },
  });

  const mockFetch = async () => ({
    ok: true,
    async json() {
      return {
        repoId: 'Org/Tiny-GGUF',
        revision: COMMIT_A,
        seeders: 4,
        leechers: 1,
        infohash: HASH_A,
        magnet: `magnet:?xt=urn:btih:${HASH_A}&ws=https://pirateface.co/api/ws/Org/Tiny-GGUF/${COMMIT_A}`,
        files: [{ path: 'tiny-q4.gguf', sha256: expectedSha }],
      };
    },
  });

  const pf = new PirateFaceManager({
    dataDir: dir,
    modelsDir,
    fetchFn: mockFetch,
    createClient: createMockClient,
    onModelReady: info => { readyInfo = info; },
  });
  t.after(() => pf.close());
  await pf.init();

  await pf.download({ repo: 'Org/Tiny-GGUF' });
  await new Promise(resolve => {
    const check = () => {
      const dl = pf.listDownloads()[0];
      if (dl && (dl.status === 'completed' || dl.status === 'failed')) {
        pf.off('changed', check);
        resolve();
      }
    };
    pf.on('changed', check);
    check();
  });

  const dl = pf.listDownloads()[0];
  assert.equal(dl.status, 'completed', dl.error);
  assert.equal(deselectedUnsafe, true, 'unsafe .py file must be deselected');
  assert.equal(addedWebSeeds.length, 1, 'Hugging Face HTTP web-seed attached');
  assert.ok(addedWebSeeds[0].includes(`Org/Tiny-GGUF/resolve/${COMMIT_A}/`), addedWebSeeds[0]);
  assert.equal(dl.path, join(modelsDir, `tiny-q4-${HASH_A.slice(0, 8)}.gguf`));
  assert.equal(readyInfo?.path, dl.path);
  assert.deepEqual(await readFile(dl.path), payload);
});

test('hfWebSeedUrl builds direct HF URLs for single-file torrents and strips root folder for multi-file torrents via localhost 302 redirector', async t => {
  const single = hfWebSeedUrl({
    hubUrl: 'https://huggingface.co',
    repo: 'Qwen/Qwen3-32B',
    revision: COMMIT_A,
    files: [{ name: 'model.gguf', path: 'model.gguf' }],
    torrentName: 'model.gguf',
  });
  assert.equal(single, `https://huggingface.co/Qwen/Qwen3-32B/resolve/${COMMIT_A}/model.gguf`);

  const multi = hfWebSeedUrl({
    hubUrl: 'https://huggingface.co',
    repo: 'Qwen/Qwen3-32B',
    revision: COMMIT_A,
    files: [
      { name: 'config.json', path: 'Qwen3-32B/config.json' },
      { name: 'model-00001.safetensors', path: 'Qwen3-32B/model-00001.safetensors' },
    ],
    torrentName: 'Qwen3-32B',
    proxyOrigin: 'http://127.0.0.1:43210',
  });
  assert.equal(multi, `http://127.0.0.1:43210/hf/Qwen/Qwen3-32B/${COMMIT_A}/strip/Qwen3-32B/`);

  // Verify real localhost 302 redirector strips `<torrent.name>/` and redirects straight to hubUrl!
  const dir = await mkdtemp(join(tmpdir(), 'sidecar-pf-ws-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  let capturedWs = null;
  const pf = new PirateFaceManager({
    dataDir: dir,
    modelsDir: join(dir, 'models'),
    hubUrl: 'https://huggingface.co',
    fetchFn: async () => ({
      ok: true,
      async json() {
        return {
          repoId: 'Qwen/Qwen3-32B',
          revision: COMMIT_A,
          infohash: HASH_B,
          magnet: `magnet:?xt=urn:btih:${HASH_B}&ws=https://pirateface.co/api/ws/Qwen/Qwen3-32B/${COMMIT_A}`,
        };
      },
    }),
    createClient: () => ({
      async get() { return null; },
      add() {
        const torrent = new EventEmitter();
        torrent.infoHash = HASH_B;
        torrent.name = 'Qwen3-32B';
        torrent.files = [
          { name: 'config.json', path: 'Qwen3-32B/config.json', length: 10, downloaded: 0, done: false, deselect() {} },
          { name: 'model.safetensors', path: 'Qwen3-32B/model.safetensors', length: 10, downloaded: 0, done: false, deselect() {} },
        ];
        torrent.addWebSeed = url => { capturedWs = url; };
        setImmediate(() => torrent.emit('metadata'));
        return torrent;
      },
      remove() {},
      destroy(cb) { cb?.(); },
    }),
  });
  t.after(() => pf.close());
  await pf.init();
  await pf.download({ repo: 'Qwen/Qwen3-32B' });
  await new Promise(r => setTimeout(r, 30));
  assert.ok(capturedWs && capturedWs.startsWith('http://127.0.0.1:'), `expected localhost proxy web-seed, got ${capturedWs}`);

  // Simulate exact WebTorrent multi-file GET request: `<wsUrl><requestedFile.path>`
  const res = await fetch(`${capturedWs}Qwen3-32B/config.json`, { redirect: 'manual' });
  assert.equal(res.status, 302);
  assert.equal(res.headers.get('location'), `https://huggingface.co/Qwen/Qwen3-32B/resolve/${COMMIT_A}/config.json`);
});

test('PirateFaceManager.syncSeeding auto-seeds matching local models verify-only and stops immediately when maySeed turns false', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'sidecar-pf-seed-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const shardsDir = join(dir, 'pirateface-index', 'shards');
  await mkdir(shardsDir, { recursive: true });
  await writeFile(join(shardsDir, '2026-12-07.txt'), `magnet:?xt=urn:btih:${HASH_A}&ws=https://pirateface.co/api/ws/Qwen/Qwen3-32B/${COMMIT_A}\n`);
  const localDir = join(dir, 'models', 'qwen3-local');
  await mkdir(localDir, { recursive: true });
  await writeFile(join(localDir, 'config.json'), '{}');

  let allowSeed = true;
  let deselectedCount = 0;
  let removedCount = 0;
  const pf = new PirateFaceManager({
    dataDir: dir,
    modelsDir: join(dir, 'models'),
    maySeed: () => allowSeed,
    createClient: () => ({
      async get() { return null; },
      add() {
        const torrent = new EventEmitter();
        torrent.infoHash = HASH_A;
        torrent.name = 'Qwen3-32B';
        torrent.files = [{ name: 'config.json', path: 'Qwen3-32B/config.json', deselect() { deselectedCount++; } }];
        setImmediate(() => torrent.emit('metadata'));
        return torrent;
      },
      remove() { removedCount++; },
      destroy(cb) { cb?.(); },
    }),
  });
  t.after(() => pf.close());
  await pf.init();

  await pf.syncSeeding([{ repo: 'Qwen/Qwen3-32B', path: localDir, shareable: true }]);
  await new Promise(r => setTimeout(r, 40));
  assert.equal(pf.indexStatus().seeding_count, 1);
  assert.equal(deselectedCount, 1, 'auto-seeding deselects files so it never downloads missing pieces');

  // Flipping maySeed to false (e.g. Relay-only privacy mode or Pause sharing) stops all BitTorrent seeds!
  allowSeed = false;
  await pf.syncSeeding([{ repo: 'Qwen/Qwen3-32B', path: localDir, shareable: true }]);
  assert.equal(pf.indexStatus().seeding_count, 0);
  assert.equal(removedCount, 1);
});

test('shardsForLayerRange skips Qwen4 model.visual shards and puts mtp + embed_tokens on last stage', () => {
  const indexData = {
    weight_map: {
      'model.language_model.embed_tokens.weight': 'shard-embed.safetensors',
      'model.language_model.layers.0.self_attn.q_proj.weight': 'shard-L0.safetensors',
      'model.language_model.layers.20.self_attn.q_proj.weight': 'shard-L20.safetensors',
      'model.language_model.layers.39.self_attn.q_proj.weight': 'shard-L39.safetensors',
      'model.language_model.hyper_connection_mixer.weight': 'shard-head.safetensors',
      'lm_head.weight': 'shard-head.safetensors',
      'mtp.layers.0.mlp.experts.weight': 'shard-mtp.safetensors',
      'model.visual.blocks.0.attn.weight': 'shard-vision.safetensors',
    },
  };
  const stage0 = shardsForLayerRange(indexData, { startLayer: 0, endLayer: 20, numLayers: 40 });
  assert.ok(stage0.shards.includes('shard-embed.safetensors'));
  assert.ok(stage0.shards.includes('shard-L0.safetensors'));
  assert.ok(!stage0.shards.includes('shard-vision.safetensors'), 'vision shard skipped');
  assert.ok(!stage0.shards.includes('shard-mtp.safetensors'), 'mtp shard stays off Stage 0');

  const stage1 = shardsForLayerRange(indexData, { startLayer: 20, endLayer: 40, numLayers: 40 });
  assert.ok(stage1.shards.includes('shard-L20.safetensors'));
  assert.ok(stage1.shards.includes('shard-L39.safetensors'));
  assert.ok(stage1.shards.includes('shard-head.safetensors'));
  assert.ok(stage1.shards.includes('shard-mtp.safetensors'), 'mtp shard included on last stage');
  assert.ok(stage1.shards.includes('shard-embed.safetensors'), 'embed_tokens included on last stage for Native MTP');
  assert.ok(!stage1.shards.includes('shard-vision.safetensors'), 'vision shard skipped on last stage');
});

test('PirateFaceManager.enrichCounts fetches live seeders/leechers concurrently and reuses cache', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'sidecar-pf-enrich-'));
  t.after(() => rm(dir, { recursive: true, force: true }));

  const counts = {
    'Qwen/Qwen3-32B': { infohash: HASH_A, repoId: 'Qwen/Qwen3-32B', seeders: 11, leechers: 3, magnet: `magnet:?xt=urn:btih:${HASH_A}` },
    'Org/Small': { infohash: HASH_B, repoId: 'Org/Small', seeders: 2, leechers: 0, magnet: `magnet:?xt=urn:btih:${HASH_B}` },
  };
  let fetchCalls = 0;
  const pf = new PirateFaceManager({
    dataDir: dir,
    modelsDir: join(dir, 'models'),
    fetchFn: async url => {
      fetchCalls++;
      const repo = new URL(url).searchParams.get('repo');
      const data = counts[repo];
      if (!data) return { ok: false, status: 404, async json() { return {}; } };
      return { ok: true, status: 200, async json() { return data; } };
    },
  });
  t.after(() => pf.close());

  const first = await pf.enrichCounts(['Qwen/Qwen3-32B', 'Org/Small', 'Org/Missing', 'Qwen/Qwen3-32B'], { concurrency: 3, timeoutMs: 2_000 });
  assert.equal(fetchCalls, 3, 'deduplicates repeated repos in one batch');
  assert.deepEqual(first.get('qwen/qwen3-32b')?.seeders, 11);
  assert.deepEqual(first.get('qwen/qwen3-32b')?.leechers, 3);
  assert.deepEqual(first.get('org/small')?.seeders, 2);
  assert.deepEqual(first.get('org/small')?.leechers, 0);
  assert.equal(first.has('org/missing'), false);

  // Second call reuses cache (including cached 404 misses) with 0 network calls
  fetchCalls = 0;
  const second = await pf.enrichCounts(['Qwen/Qwen3-32B', 'Org/Small', 'Org/Missing'], { concurrency: 3, timeoutMs: 2_000 });
  assert.equal(fetchCalls, 0);
  assert.equal(second.get('qwen/qwen3-32b')?.seeders, 11);
  assert.equal(second.get('org/small')?.seeders, 2);
  assert.equal(second.has('org/missing'), false);
});
