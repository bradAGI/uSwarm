// GET /api/pipeline/log (src/server/http/routes/clusters-routes.ts): the GPU Pool's whole log as a
// text file, one line per event of a real pool run (src/server/pipeline/pipeline-cluster.ts), and
// the same text that the page's Logger tab saves through its Export link. The stage worker is
// tests/support/pipeline-mock-worker.mts, so a solo start's milestones are known line for line.
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import { chromium } from 'playwright';

import { ALONE, ROOT, request, startNode } from '../../../support/helpers.ts';
import { absent } from '../../../support/requirements.ts';

const MOCK_WORKER = [process.execPath, join(ROOT, 'tests/support/pipeline-mock-worker.mts')];
const REPO = 'TestOrg/Fits-Local';
const LAYERS = 8;

// What a solo start of an 8-layer model on this machine logs, in order, with each event's tone.
const SOLO_START = [
  ['INFO ', `Starting ${REPO} (local GPU)…`],
  ['INFO ', `Layer split (${LAYERS}L): Head [0..${LAYERS})`],
  ['INFO ', `Loading Head layers [0..${LAYERS}) onto local GPU…`],
  ['OK   ', `Head layers [0..${LAYERS}) ready on local GPU`],
  ['OK   ', `Ready · ${REPO} live across 1 stages · AUTO`],
];
// A line of the log: the event's time in UTC ISO 8601, its tone padded to five, and its text.
const LINE = /^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z) (.{5}) (.*)$/;

// A Hugging Face cache snapshot of a small model: its config and a minimal safetensors file.
async function fakeSnapshot(cacheDir: string) {
  const dir = join(cacheDir, `models--${REPO.replace('/', '--')}`, 'snapshots', 'aaaa111122223333');
  await mkdir(dir, { recursive: true });
  await writeFile(join(dir, 'config.json'), JSON.stringify({ model_type: 'qwen3', num_hidden_layers: LAYERS, hidden_size: 32, vocab_size: 100, max_position_embeddings: 4096 }));
  const header = Buffer.from(JSON.stringify({ 'model.embed_tokens.weight': { dtype: 'BF16', shape: [4, 4], data_offsets: [0, 32] } }));
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(header.length));
  await writeFile(join(dir, 'model.safetensors'), Buffer.concat([length, header, Buffer.alloc(32)]));
  return dir;
}

// A node with a pool model of its own, on its own, whose stage workers are the mock.
async function soloNode(t) {
  const cacheDir = await mkdtemp(join(tmpdir(), 'uswarm-pool-log-'));
  t.after(() => rm(cacheDir, { recursive: true, force: true }));
  const snapshotDir = await fakeSnapshot(cacheDir);
  return startNode(t, { ...ALONE, nickname: 'SoloMac', pipeline_model_dir: snapshotDir }, undefined, { pipelineWorkerCommand: MOCK_WORKER, hfCacheDir: cacheDir });
}

const poolLog = async (node: { url: string }) => {
  const response = await fetch(`${node.url}/api/pipeline/log`);
  return { status: response.status, headers: response.headers, text: await response.text() };
};

test('the GPU Pool log holds a solo run\'s start lines, in order, each stamped with its event\'s time, and the stop after them', async t => {
  const node = await soloNode(t);
  const before = await poolLog(node);
  assert.equal(before.status, 200);
  assert.equal(before.text, '', 'nothing is logged before the pool runs');

  const startedAt = Date.now();
  const started = await request(node, 'POST', '/api/pipeline/start', {});
  const answeredAt = Date.now();
  assert.equal(started.status, 200, JSON.stringify(started.body));
  assert.equal(started.body.pipeline.status, 'running');

  const log = await poolLog(node);
  assert.equal(log.status, 200);
  assert.equal(log.headers.get('content-type'), 'text/plain; charset=utf-8');
  assert.equal(log.headers.get('content-disposition'), 'attachment; filename="uswarm-gpu-pool-log.txt"');
  assert.equal(log.headers.get('cache-control'), 'no-store');
  assert.ok(log.text.endsWith('\n'), 'the file ends with a newline');
  const lines = log.text.slice(0, -1).split('\n').map(line => {
    const match = LINE.exec(line);
    assert.ok(match, `a log line as written: ${JSON.stringify(line)}`);
    return { time: Date.parse(match[1]), tone: match[2], text: match[3] };
  });
  assert.deepEqual(lines.map(({ tone, text }) => [tone, text]), SOLO_START);
  // Each line carries the time of the event the state pushes, and they fall within the start.
  const { events } = started.body.pipeline;
  assert.deepEqual(lines.map(line => line.time), events.map(event => event.ts));
  assert.deepEqual(lines.map(line => line.time), lines.map(line => line.time).sort((a, b) => a - b));
  assert.ok(lines[0].time >= startedAt && lines.at(-1).time <= answeredAt, JSON.stringify({ startedAt, answeredAt, lines }));

  // Stopping adds its line after the run's; nothing before it changes.
  assert.equal((await request(node, 'POST', '/api/pipeline/stop', {})).status, 200);
  const stopped = await poolLog(node);
  assert.ok(stopped.text.startsWith(log.text), 'the earlier lines are kept as they were');
  assert.match(stopped.text.slice(log.text.length), /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z INFO {2}GPU Pool stopped\.\n$/);
});

test('the Logger tab\'s Export link saves exactly the text the route serves', { skip: await absent('chromium'), timeout: 120_000 }, async t => {
  const node = await soloNode(t);
  const started = await request(node, 'POST', '/api/pipeline/start', {});
  assert.equal(started.status, 200, JSON.stringify(started.body));

  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.addInitScript(() => localStorage.setItem('uswarm_welcome_v3_2', '1'));
  await page.goto(node.url);
  await page.locator('#nav button[data-view="pool"]').click();
  await page.locator('#pool-tabs [data-pool-tab="logger"]').click();
  // The Logger draws the run's events newest first; the export is offered once they are drawn.
  const rows = page.locator('#pool-logger-tbody tr');
  await rows.first().filter({ hasText: SOLO_START.at(-1)[1] }).waitFor();
  assert.equal(await rows.count(), SOLO_START.length);

  const [download] = await Promise.all([page.waitForEvent('download'), page.locator('#pool-logger-export').click()]);
  assert.equal(download.suggestedFilename(), 'uswarm-gpu-pool-log.txt');
  const saved = await readFile(await download.path(), 'utf8');
  const served = await poolLog(node);
  assert.equal(saved, served.text);
  assert.deepEqual(saved.trimEnd().split('\n').map(line => line.replace(/^\S+ /, '')), SOLO_START.map(([tone, text]) => `${tone} ${text}`));
  assert.deepEqual(errors, []);
});
