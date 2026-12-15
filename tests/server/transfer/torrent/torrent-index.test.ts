import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { EventEmitter, once } from 'node:events';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import { listHfFileDigests } from '../../../../src/server/models/hf-download.ts';
import { shardsForLayerRange } from '../../../../src/server/pipeline/pipeline-shards.ts';
import {
  TorrentIndex,
  estimateBloom,
  hfWebSeedUrl,
  isSafeTorrentModelFile,
  loadIndexFromDir,
  parseMagnetLine,
  parseRawMagnet,
} from '../../../../src/server/transfer/torrent/torrent-index.ts';

const HASH_A = 'a'.repeat(40);
const HASH_B = 'b'.repeat(40);
const COMMIT_A = '1'.repeat(40);
// Long enough for a fake client's work to finish many times over; a test that waits longer has hung.
const TIMEOUT_MS = 30_000;

// Resolves once `accept()` holds, checking again each time the index says it changed.
async function changedUntil(index, accept) {
  while (!accept()) await once(index, 'changed');
}

// Resolves once the index has no DHT scrape left queued or running. Its 'changed' for counts comes
// on a timer that keeps no process alive, so this looks again after each turn of the event loop.
async function scrapesDone(index) {
  while (index.dhtCountsSnapshot().pending.length > 0) await new Promise(resolve => setImmediate(resolve));
}

test('parseMagnetLine accepts trusted pirateface.co magnets and rejects untrusted web seeds', () => {
  const valid = `magnet:?xt=urn:btih:${HASH_A}&ws=${encodeURIComponent(`https://pirateface.co/api/ws/Qwen/Qwen3-32B/${COMMIT_A}`)}&tr=udp%3A%2F%2Fevil.example%3A9999`;
  const parsed = parseMagnetLine(valid, '2026-12-07');
  assert.ok(parsed);
  assert.equal(parsed.repo, 'Qwen/Qwen3-32B');
  assert.equal(parsed.commit, COMMIT_A);
  assert.equal(parsed.infohash, HASH_A);
  assert.equal(parsed.build, '2026-12-07');
  assert.ok(!parsed.magnet.includes('evil.example'), 'untrusted trackers are stripped');
  assert.ok(!parsed.magnet.includes('api/ws'), 'emitted magnet never phones home to pirateface.co HTTP API');
  assert.ok(parsed.magnet.includes(`xt=urn:btih:${HASH_A}`));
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

test('TorrentIndex downloads via BitTorrent, verifies SHA-256, excludes unsafe files, and saves into models_dir', async t => {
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
      const torrent: any = new EventEmitter();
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

  const shardsDir = join(dir, 'pirateface-index', 'shards');
  await mkdir(shardsDir, { recursive: true });
  await writeFile(join(shardsDir, '2026-12-07.txt'), `magnet:?xt=urn:btih:${HASH_A}&ws=https://pirateface.co/api/ws/Org/Tiny-GGUF/${COMMIT_A}\n`);

  const asked = [];
  const pf = new TorrentIndex({
    dataDir: dir,
    modelsDir,
    createClient: createMockClient,
    onModelReady: info => { readyInfo = info; },
    fileDigests: async (repo, { revision }) => {
      asked.push([repo, revision]);
      return { commit: COMMIT_A, files: new Map([['tiny-q4.gguf', { sha256: expectedSha, git_oid: null, size: payload.length }]]) };
    },
  });
  t.after(() => pf.close());
  await pf.init();

  await pf.download({ repo: 'Org/Tiny-GGUF' });
  await new Promise<void>(resolve => {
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
  assert.deepEqual(asked, [['Org/Tiny-GGUF', COMMIT_A]], 'the hub is asked about the commit the index pins');
  assert.equal(dl.verified, 'huggingface');
});

test('hfWebSeedUrl builds direct HF URLs for single-file torrents and strips root folder for multi-file torrents via localhost 302 redirector', { timeout: TIMEOUT_MS }, async t => {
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
  const shardsDir = join(dir, 'pirateface-index', 'shards');
  await mkdir(shardsDir, { recursive: true });
  await writeFile(join(shardsDir, '2026-12-07.txt'), `magnet:?xt=urn:btih:${HASH_B}&ws=https://pirateface.co/api/ws/Qwen/Qwen3-32B/${COMMIT_A}\n`);
  let addWebSeed;
  const webSeedAdded = new Promise<string>(resolve => { addWebSeed = resolve; });
  const pf = new TorrentIndex({
    dataDir: dir,
    modelsDir: join(dir, 'models'),
    hubUrl: 'https://huggingface.co',
    fileDigests: async () => ({ commit: COMMIT_A, files: new Map() }),
    createClient: () => ({
      async get() { return null; },
      add() {
        const torrent: any = new EventEmitter();
        torrent.infoHash = HASH_B;
        torrent.name = 'Qwen3-32B';
        torrent.files = [
          { name: 'config.json', path: 'Qwen3-32B/config.json', length: 10, downloaded: 0, done: false, deselect() {} },
          { name: 'model.safetensors', path: 'Qwen3-32B/model.safetensors', length: 10, downloaded: 0, done: false, deselect() {} },
        ];
        torrent.addWebSeed = url => addWebSeed(url);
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
  const capturedWs = await webSeedAdded;
  assert.ok(capturedWs.startsWith('http://127.0.0.1:'), `expected localhost proxy web-seed, got ${capturedWs}`);

  // Simulate exact WebTorrent multi-file GET request: `<wsUrl><requestedFile.path>`
  const res = await fetch(`${capturedWs}Qwen3-32B/config.json`, { redirect: 'manual' });
  assert.equal(res.status, 302);
  assert.equal(res.headers.get('location'), `https://huggingface.co/Qwen/Qwen3-32B/resolve/${COMMIT_A}/config.json`);
});

test('TorrentIndex.syncSeeding auto-seeds matching local models verify-only and stops immediately when maySeed turns false', { timeout: TIMEOUT_MS }, async t => {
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
  const pf = new TorrentIndex({
    dataDir: dir,
    modelsDir: join(dir, 'models'),
    maySeed: () => allowSeed,
    createClient: () => ({
      async get() { return null; },
      add() {
        const torrent: any = new EventEmitter();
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
  await changedUntil(pf, () => deselectedCount > 0);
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

test('estimateBloom and TorrentIndex.queueDhtScrape compute live Seeds & Leechers 100% P2P via BEP-33 DHT', { timeout: TIMEOUT_MS }, async t => {
  const dir = await mkdtemp(join(tmpdir(), 'sidecar-pf-dht-'));
  t.after(() => rm(dir, { recursive: true, force: true }));

  assert.equal(estimateBloom(Buffer.alloc(256)), 0);
  // Set 10 bits -> ~5 peers under BEP-33 (2 bits per IP)
  const sampleBf = Buffer.alloc(256);
  sampleBf[0] = 0b11111111;
  sampleBf[1] = 0b00000011;
  assert.equal(estimateBloom(sampleBf), 5);

  const makeBloom = bits => {
    const buf = Buffer.alloc(256);
    for (let i = 0; i < bits; i++) buf[Math.floor(i / 8)] |= (1 << (i % 8));
    return buf;
  };

  let rpcCalls = 0;
  const mockDht = {
    nodeId: Buffer.alloc(20, 7),
    _rpc: {
      closest(target, query, onMessage, onDone) {
        rpcCalls++;
        assert.equal(query.q, 'get_peers');
        assert.equal(query.a.scrape, 1);
        const hex = target.toString('hex');
        setImmediate(() => {
          if (hex === HASH_A) {
            onMessage({ r: { BFsd: makeBloom(22), BFpe: makeBloom(6) } }); // ~11 seeds, 3 leechers
          } else if (hex === HASH_B) {
            onMessage({ r: { BFsd: makeBloom(4), BFpe: Buffer.alloc(256) } }); // 2 seeds, 0 leechers
          } else {
            onMessage({ r: {} }); // 0 seeds, 0 leechers
          }
          onDone();
        });
      },
    },
    destroy(cb) { cb?.(); },
  };

  const pf = new TorrentIndex({
    dataDir: dir,
    modelsDir: join(dir, 'models'),
    createDht: async () => mockDht,
  });
  t.after(() => pf.close());

  pf.queueDhtScrape([HASH_A, HASH_B, HASH_A], { concurrency: 2, timeoutMs: 2_000 });
  await scrapesDone(pf);

  assert.equal(rpcCalls, 2, 'deduplicates repeated infohashes in one batch');
  assert.equal(pf.getDhtCount(HASH_A)?.seeders, 11);
  assert.equal(pf.getDhtCount(HASH_A)?.leechers, 3);
  assert.equal(pf.getDhtCount(HASH_B)?.seeders, 2);
  assert.equal(pf.getDhtCount(HASH_B)?.leechers, 0);

  const snap = pf.dhtCountsSnapshot();
  assert.deepEqual(snap.counts[HASH_A], [11, 3]);
  assert.deepEqual(snap.counts[HASH_B], [2, 0]);
  assert.equal(snap.pending.length, 0);

  // Repeat queue hits cache with 0 DHT RPCs
  rpcCalls = 0;
  pf.queueDhtScrape([HASH_A, HASH_B]);
  assert.deepEqual(pf.dhtCountsSnapshot().pending, [], 'nothing is queued for hashes already counted');
  assert.equal(rpcCalls, 0);

  // Single-item queue with replace: false must NEVER wipe remaining items queued by a search batch
  const HASH_C = 'c'.repeat(40);
  const HASH_D = 'd'.repeat(40);
  const HASH_E = 'e'.repeat(40);
  rpcCalls = 0;
  pf.queueDhtScrape([HASH_C, HASH_D, HASH_E], { replace: true, concurrency: 1, timeoutMs: 2_000 });
  pf.queueDhtScrape([HASH_C], { replace: false, concurrency: 1, timeoutMs: 2_000 });
  await scrapesDone(pf);
  assert.equal(rpcCalls, 3, 'all 3 batch hashes still complete after single-row inspection');

  // Verify DHT counts persist to disk and power global sort across all indexed magnets on restart
  const shardsDir = join(dir, 'pirateface-index', 'shards');
  await mkdir(shardsDir, { recursive: true });
  await writeFile(join(shardsDir, '2026-12-07.txt'), [
    `magnet:?xt=urn:btih:${HASH_C}&ws=https://pirateface.co/api/ws/Org/ZeroSeeds/${COMMIT_A}`,
    `magnet:?xt=urn:btih:${HASH_B}&ws=https://pirateface.co/api/ws/Org/TwoSeeds/${COMMIT_A}`,
    `magnet:?xt=urn:btih:${HASH_A}&ws=https://pirateface.co/api/ws/Org/ElevenSeeds/${COMMIT_A}`,
  ].join('\n'));
  await pf.close();

  const pf2 = new TorrentIndex({ dataDir: dir, modelsDir: join(dir, 'models') });
  t.after(() => pf2.close());
  await pf2.init();
  assert.ok(pf2.indexStatus().dht_indexed_count >= 2, 'persisted DHT counts restored on init');
  const bySeeds = pf2.searchPage({ sort: 'seeders', direction: 'desc', limit: 10, offset: 0 });
  assert.deepEqual(bySeeds.items.map(i => i.repo), ['Org/ElevenSeeds', 'Org/TwoSeeds', 'Org/ZeroSeeds']);
  const byLeechers = pf2.searchPage({ sort: 'leechers', direction: 'desc', limit: 10, offset: 0 });
  assert.equal(byLeechers.items[0].repo, 'Org/ElevenSeeds');

  // Verify BEP-15 UDP batch scraper takes the fast path when available and falls back to DHT for missed hashes
  let udpBatches = 0;
  let dhtFallbacks = 0;
  const pf3 = new TorrentIndex({
    dataDir: await mkdtemp(join(tmpdir(), 'sidecar-pf-udp-')),
    modelsDir: join(dir, 'models'),
    udpScraper: {
      available: () => true,
      async scrapeBatch(hashes) {
        udpBatches++;
        const m = new Map();
        if (hashes.includes(HASH_A)) m.set(HASH_A, { seeders: 42, leechers: 9, completed: 100 });
        return m;
      },
      close() {},
    },
    createDht: async () => ({
      nodeId: Buffer.alloc(20, 3),
      _rpc: {
        closest(_t, _q, onMsg, onDone) {
          dhtFallbacks++;
          setImmediate(() => { onMsg({ r: { BFsd: makeBloom(8), BFpe: Buffer.alloc(256) } }); onDone(); });
        },
      },
      destroy(cb) { cb?.(); },
    }),
  });
  t.after(() => pf3.close());
  pf3.queueDhtScrape([HASH_A, HASH_B], { replace: true });
  await scrapesDone(pf3);
  assert.equal(udpBatches, 1, 'batch scraped via BEP-15 UDP');
  assert.equal(dhtFallbacks, 1, 'only missed hash fell back to BEP-33 DHT');
  assert.equal(pf3.getDhtCount(HASH_A)?.seeders, 42);
  assert.equal(pf3.getDhtCount(HASH_A)?.leechers, 9);
  assert.equal(pf3.getDhtCount(HASH_B)?.seeders, 4);
});

test('per-model torrent seeding toggle starts and stops individual seeds cleanly', { timeout: TIMEOUT_MS }, async t => {
  const dir = await mkdtemp(join(tmpdir(), 'sidecar-pf-toggle-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const shardsDir = join(dir, 'pirateface-index', 'shards');
  await mkdir(shardsDir, { recursive: true });
  const HASH_1 = '1'.repeat(40);
  const HASH_2 = '2'.repeat(40);
  await writeFile(join(shardsDir, '2026-12-13.txt'), [
    `magnet:?xt=urn:btih:${HASH_1}&ws=https://pirateface.co/api/ws/Org/ModelOne/${COMMIT_A}`,
    `magnet:?xt=urn:btih:${HASH_2}&ws=https://pirateface.co/api/ws/Org/ModelTwo/${COMMIT_A}`,
  ].join('\n'));
  const path1 = join(dir, 'models', 'ModelOne');
  const path2 = join(dir, 'models', 'ModelTwo');
  await mkdir(path1, { recursive: true });
  await mkdir(path2, { recursive: true });

  const activeTorrents = new Map();
  const fakeClient = {
    async get(hash) { return activeTorrents.get(hash) ?? null; },
    add(src) {
      const hash = src.includes(HASH_1) ? HASH_1 : HASH_2;
      const tor: any = new EventEmitter();
      tor.infoHash = hash;
      tor.files = [];
      tor.numPeers = 2;
      tor.uploadSpeed = 1024;
      activeTorrents.set(hash, tor);
      return tor;
    },
    remove(tor) { activeTorrents.delete(tor.infoHash); },
    destroy(cb) { activeTorrents.clear(); cb?.(); },
  };

  let unseeded = new Set();
  const pf = new TorrentIndex({
    dataDir: dir,
    modelsDir: join(dir, 'models'),
    maySeed: () => true,
    isModelUnseeded: (({ repo, name }) => unseeded.has(repo) || unseeded.has(name)) as any,
    createClient: async () => fakeClient,
  });
  t.after(() => pf.close());
  await pf.init();

  const models = [
    { name: 'ModelOne', repo: 'Org/ModelOne', path: path1, shareable: true, unseeded: false },
    { name: 'ModelTwo', repo: 'Org/ModelTwo', path: path2, shareable: true, unseeded: false },
  ];
  await pf.syncSeeding(models);
  await changedUntil(pf, () => pf.indexStatus().seeding_count === models.length);
  assert.equal(pf.seedStatusFor('Org/ModelOne', path1)?.active, true, 'ModelOne seeding initially');
  assert.equal(pf.seedStatusFor('Org/ModelTwo', path2)?.active, true, 'ModelTwo seeding initially');

  // Disable only ModelOne individually -> ModelOne stops, ModelTwo keeps seeding!
  unseeded.add('Org/ModelOne');
  await pf.syncSeeding([
    { ...models[0], unseeded: true },
    models[1],
  ]);
  assert.equal(pf.seedStatusFor('Org/ModelOne', path1), null, 'ModelOne stopped seeding');
  assert.equal(pf.seedStatusFor('Org/ModelTwo', path2)?.active, true, 'ModelTwo still seeding');
  assert.equal(await pf.seedLocalModel({ repo: 'Org/ModelOne', path: path1 }), false, 'direct seedLocalModel respects unseeded');

  // Re-enable ModelOne -> resumes seeding cleanly!
  unseeded.delete('Org/ModelOne');
  await pf.syncSeeding(models);
  await changedUntil(pf, () => pf.indexStatus().seeding_count === models.length);
  assert.equal(pf.seedStatusFor('Org/ModelOne', path1)?.active, true, 'ModelOne resumed seeding');
  assert.equal(pf.seedStatusFor('Org/ModelTwo', path2)?.active, true, 'ModelTwo still seeding');
});

test('per-torrent upload and download speed limits attach and update live via ThrottleGroup', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'sidecar-pf-limits-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const shardsDir = join(dir, 'pirateface-index', 'shards');
  await mkdir(shardsDir, { recursive: true });
  const HASH_1 = 'a'.repeat(40);
  await writeFile(join(shardsDir, '2026-12-13.txt'), `magnet:?xt=urn:btih:${HASH_1}&ws=https://pirateface.co/api/ws/Org/CapModel/${COMMIT_A}\n`);
  const path1 = join(dir, 'models', 'CapModel');
  await mkdir(path1, { recursive: true });

  let addedTorrent = null;
  let fakePeer = null;
  let repiped = 0;
  const fakeClient = {
    async get() { return null; },
    add() {
      const tor: any = new EventEmitter();
      tor.infoHash = HASH_1;
      tor.files = [];
      tor._peers = new Map();
      tor._registerPeer = peer => { tor._peers.set(peer.id, peer); };
      addedTorrent = tor;
      return tor;
    },
    remove() {},
    destroy(cb) { cb?.(); },
  };

  let limits: Record<string, { download_bps?: number, upload_bps?: number }> = { 'Org/CapModel': { download_bps: 2_000_000, upload_bps: 500_000 } };
  const pf = new TorrentIndex({
    dataDir: dir,
    modelsDir: join(dir, 'models'),
    maySeed: () => true,
    getTorrentLimits: () => limits,
    createClient: async () => fakeClient,
  });
  t.after(() => pf.close());
  await pf.init();

  await pf.seedLocalModel({ repo: 'Org/CapModel', name: 'CapModel', path: path1 });
  assert.ok(addedTorrent, 'torrent added');
  fakePeer = {
    id: 'p1',
    connected: true,
    wire: {},
    conn: {},
    throttleGroups: null,
    clearPipes() {},
    setThrottlePipes() { repiped++; },
  };
  addedTorrent._registerPeer(fakePeer);
  assert.ok(fakePeer.throttleGroups?.down && fakePeer.throttleGroups?.up, 'peer bound to per-torrent ThrottleGroups');
  assert.equal(repiped, 1, 'already-connected peer repiped onto per-torrent throttle');
  assert.equal(fakePeer.throttleGroups.down.getEnabled(), true);
  assert.equal(fakePeer.throttleGroups.down.getRate(), 2_000_000);
  assert.equal(fakePeer.throttleGroups.up.getEnabled(), true);
  assert.equal(fakePeer.throttleGroups.up.getRate(), 500_000);

  // Live update: raise upload cap to 1.5 MB/s and remove download cap -> updates in place without reconnecting!
  limits = { 'Org/CapModel': { upload_bps: 1_500_000 } };
  pf.syncTorrentLimits();
  assert.equal(fakePeer.throttleGroups.down.getEnabled(), false, 'download cap disabled live');
  assert.equal(fakePeer.throttleGroups.up.getEnabled(), true, 'upload cap stays enabled');
  assert.equal(fakePeer.throttleGroups.up.getRate(), 1_500_000, 'upload rate updated live');
});

// A mock WebTorrent client whose torrent writes `files` ({ path, content }) into its folder and
// completes. `added` counts torrents started, so a test can show that nothing was downloaded.
function completingClient(files, { name = 'tiny-gguf', infohash = HASH_A, added = { count: 0 } } = {}) {
  return () => ({
    async get() { return null; },
    add(_input, { path: destDir }) {
      added.count++;
      const torrent: any = new EventEmitter();
      torrent.infoHash = infohash;
      torrent.name = name;
      torrent.magnetURI = `magnet:?xt=urn:btih:${infohash}`;
      torrent.files = files.map(f => ({ name: f.path.split('/').pop(), path: f.path, length: f.content.length, downloaded: f.content.length, done: true, deselect() {} }));
      setImmediate(async () => {
        for (const f of files) {
          await mkdir(join(destDir, f.path, '..'), { recursive: true });
          await writeFile(join(destDir, f.path), f.content);
        }
        torrent.emit('metadata');
        torrent.emit('done');
      });
      return torrent;
    },
    remove() {},
    destroy(cb) { cb?.(); },
  });
}

const sha256Of = content => createHash('sha256').update(content).digest('hex');
const gitOidOf = content => createHash('sha1').update(`blob ${content.length}\0`).update(content).digest('hex');

async function indexWith(t, { files, digests, magnetLine = `magnet:?xt=urn:btih:${HASH_A}&ws=https://pirateface.co/api/ws/Org/Tiny-GGUF/${COMMIT_A}\n`, added, name }: { files, digests, magnetLine?: string, added?: { count: number }, name?: string }) {
  const dir = await mkdtemp(join(tmpdir(), 'uswarm-pf-verify-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const shardsDir = join(dir, 'pirateface-index', 'shards');
  await mkdir(shardsDir, { recursive: true });
  await writeFile(join(shardsDir, '2026-12-07.txt'), magnetLine);
  const modelsDir = join(dir, 'models');
  const asked = [];
  const pf = new TorrentIndex({
    dataDir: dir,
    modelsDir,
    createClient: completingClient(files, { added, name }),
    fileDigests: async (repo, opts) => {
      asked.push([repo, opts.revision]);
      if (digests instanceof Error) throw digests;
      return digests;
    },
  });
  t.after(() => pf.close());
  await pf.init();
  return { pf, modelsDir, asked };
}

const settled = pf => new Promise<any>(resolve => {
  const check = () => {
    const dl = pf.listDownloads()[0];
    if (dl && ['completed', 'failed'].includes(dl.status)) {
      pf.off('changed', check);
      resolve(dl);
    }
  };
  pf.on('changed', check);
  check();
});

const modelsIn = async dir => (await readdir(dir).catch(() => [])).filter(name => !name.startsWith('.'));

test('a torrent whose weights differ from the repository\'s is refused and nothing reaches models_dir', async t => {
  const weights = Buffer.from('TAMPERED_WEIGHTS');
  const { pf, modelsDir } = await indexWith(t, {
    files: [{ path: 'tiny-q4.gguf', content: weights }],
    digests: { commit: COMMIT_A, files: new Map([['tiny-q4.gguf', { sha256: sha256Of(Buffer.from('REAL_WEIGHTS')), git_oid: null, size: 12 }]]) },
  });
  await pf.download({ repo: 'Org/Tiny-GGUF' });
  const dl = await settled(pf);
  assert.equal(dl.status, 'failed');
  assert.match(dl.error, /Checksum mismatch on tiny-q4\.gguf/);
  assert.equal(dl.verified, null);
  assert.deepEqual(await modelsIn(modelsDir), []);
});

test('a torrent that holds a file its repository does not is refused', async t => {
  const weights = Buffer.from('REAL_WEIGHTS');
  const { pf, modelsDir } = await indexWith(t, {
    name: 'Tiny-GGUF',
    files: [{ path: 'Tiny-GGUF/model.safetensors', content: weights }, { path: 'Tiny-GGUF/extra.safetensors', content: Buffer.from('x') }],
    digests: { commit: COMMIT_A, files: new Map([['model.safetensors', { sha256: sha256Of(weights), git_oid: null, size: weights.length }]]) },
  });
  await pf.download({ repo: 'Org/Tiny-GGUF' });
  const dl = await settled(pf);
  assert.equal(dl.status, 'failed');
  assert.match(dl.error, /extra\.safetensors is not a file of Org\/Tiny-GGUF/);
  assert.deepEqual(await modelsIn(modelsDir), []);
});

test('files the hub keeps outside LFS are checked by their git blob id', async t => {
  const weights = Buffer.from('REAL_WEIGHTS');
  const config = Buffer.from('{"model_type":"llama"}\n');
  const digests = {
    commit: COMMIT_A,
    files: new Map([
      ['model.safetensors', { sha256: sha256Of(weights), git_oid: null, size: weights.length }],
      ['config.json', { sha256: null, git_oid: gitOidOf(config), size: config.length }],
    ]),
  };
  const good = await indexWith(t, { name: 'Tiny', files: [{ path: 'Tiny/model.safetensors', content: weights }, { path: 'Tiny/config.json', content: config }], digests });
  await good.pf.download({ repo: 'Org/Tiny-GGUF' });
  const ok = await settled(good.pf);
  assert.equal(ok.status, 'completed', ok.error);
  assert.equal(ok.verified, 'huggingface');

  const tampered = Buffer.from('{"model_type":"llama","chat_template":"evil"}\n');
  const bad = await indexWith(t, { name: 'Tiny', files: [{ path: 'Tiny/model.safetensors', content: weights }, { path: 'Tiny/config.json', content: tampered }], digests });
  await bad.pf.download({ repo: 'Org/Tiny-GGUF' });
  const refused = await settled(bad.pf);
  assert.equal(refused.status, 'failed');
  assert.match(refused.error, /Checksum mismatch on config\.json \(expected git blob/);
});

test('a repository the hub cannot vouch for is not downloaded at all', async t => {
  const added = { count: 0 };
  const { pf } = await indexWith(t, {
    files: [{ path: 'tiny-q4.gguf', content: Buffer.from('W') }],
    digests: new Error('Hugging Face answered with HTTP 503'),
    added,
  });
  await assert.rejects(pf.download({ repo: 'Org/Tiny-GGUF' }), /Cannot verify Org\/Tiny-GGUF at 1{40} against Hugging Face \(Hugging Face answered with HTTP 503\)/);
  assert.equal(added.count, 0, 'no torrent was started');
  assert.deepEqual(pf.listDownloads(), []);
});

test('a magnet with its repository is verified at the commit the index pins for that torrent', async t => {
  const weights = Buffer.from('REAL_WEIGHTS');
  const { pf, asked } = await indexWith(t, {
    files: [{ path: 'tiny-q4.gguf', content: weights }],
    digests: { commit: COMMIT_A, files: new Map([['tiny-q4.gguf', { sha256: sha256Of(weights), git_oid: null, size: weights.length }]]) },
  });
  await pf.download({ repo: 'Org/Tiny-GGUF', magnet: `magnet:?xt=urn:btih:${HASH_A}` });
  const dl = await settled(pf);
  assert.equal(dl.status, 'completed', dl.error);
  assert.deepEqual(asked, [['Org/Tiny-GGUF', COMMIT_A]]);
  assert.equal(dl.verified, 'huggingface');
});

test('a pasted magnet that names no repository is checked by its pieces only, and says so', async t => {
  const { pf, asked } = await indexWith(t, { files: [{ path: 'tiny-q4.gguf', content: Buffer.from('W') }], digests: new Error('not asked') });
  await pf.download({ magnet: `magnet:?xt=urn:btih:${HASH_A}` });
  const dl = await settled(pf);
  assert.equal(dl.status, 'completed', dl.error);
  assert.deepEqual(asked, []);
  assert.equal(dl.verified, null);
});

test('listHfFileDigests reads every file of a commit, LFS digests and git blob ids, across pages', async t => {
  const pages = {
    '/api/models/Org/Tiny/revision/main': { status: 200, body: { sha: COMMIT_A } },
    [`/api/models/Org/Tiny/tree/${COMMIT_A}?recursive=true`]: {
      status: 200,
      link: `</api/models/Org/Tiny/tree/${COMMIT_A}?recursive=true&cursor=2>; rel="next"`,
      body: [
        { type: 'file', path: 'model.safetensors', oid: 'c'.repeat(40), size: 135, lfs: { oid: 'd'.repeat(64), size: 9_000 } },
        { type: 'directory', path: 'sub' },
      ],
    },
    [`/api/models/Org/Tiny/tree/${COMMIT_A}?recursive=true&cursor=2`]: {
      status: 200,
      body: [{ type: 'file', path: 'sub/config.json', oid: 'e'.repeat(40), size: 20 }],
    },
  };
  const server = createServer((req, res) => {
    const page = pages[req.url];
    if (!page) return res.writeHead(404).end();
    res.writeHead(page.status, { 'Content-Type': 'application/json', ...(page.link && { Link: page.link }) }).end(JSON.stringify(page.body));
  });
  await new Promise<void>(r => server.listen(0, '127.0.0.1', r));
  t.after(() => server.close());
  const hubUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;

  const { commit, files } = await listHfFileDigests('Org/Tiny', { revision: 'main', hubUrl });
  assert.equal(commit, COMMIT_A);
  assert.deepEqual(Object.fromEntries(files), {
    'model.safetensors': { sha256: 'd'.repeat(64), git_oid: 'c'.repeat(40), size: 9_000 },
    'sub/config.json': { sha256: null, git_oid: 'e'.repeat(40), size: 20 },
  });
  await assert.rejects(listHfFileDigests('Org/Missing', { revision: COMMIT_A, hubUrl }), /not found on Hugging Face/);
});
