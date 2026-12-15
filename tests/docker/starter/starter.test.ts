// The starter against a real Ollama, in disposable containers. Needs Docker and the network:
// it pulls the ollama/ollama image and downloads the smallest starter model twice.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { promisify } from 'node:util';

import { _electron as electron } from 'playwright';

import { sseEvents } from '../../../src/shared/protocol/sse-events.ts';
import { startApp } from '../../../src/server/app.ts';
import { STARTER_MODELS } from '../../../src/server/engines/starter-data.ts';
import { offeredModels } from '../../../src/server/engines/starter.ts';
import { CHAT, ROOT, request, scratchDir } from '../../support/helpers.ts';

const exec = promisify(execFile);
const TIMEOUT_MS = 1_200_000;
const OLLAMA_IMAGE = 'ollama/ollama:latest';
const OLLAMA_PORT = 11434;
const OLLAMA_READY_TEXT = 'Listening on';
const NODE_IMAGE = 'sidecar-starter-test:node';
const NODE_WITH_OLLAMA_IMAGE = 'sidecar-starter-test:ollama';
const MANIFEST_TYPE = 'application/vnd.docker.distribution.manifest.v2+json';
const LICENSE_LAYER = 'application/vnd.ollama.image.license';
// How each permissive license names itself in its own text.
const LICENSE_TITLES = { 'Apache-2.0': 'Apache License', MIT: 'MIT License' };
const ALONE = { nostr_relays: [], iroh_relays: [] };
const [MODEL] = STARTER_MODELS;

const docker = (...args) => exec('docker', args, { maxBuffer: 64 * 1024 * 1024 });

// A real Ollama in a container, published on a free loopback port. Resolves to its address.
async function startOllama(t) {
  const { stdout } = await docker('run', '-d', '-p', `127.0.0.1::${OLLAMA_PORT}`, OLLAMA_IMAGE);
  const container = stdout.trim();
  t.after(() => docker('rm', '-f', container));
  const log = spawn('docker', ['logs', '-f', container], { stdio: ['ignore', 'ignore', 'pipe'] });
  for await (const line of createInterface({ input: log.stderr })) {
    if (line.includes(OLLAMA_READY_TEXT)) break;
  }
  log.kill();
  const published = (await docker('port', container, `${OLLAMA_PORT}/tcp`)).stdout.trim();
  return `http://127.0.0.1:${published.split(':').at(-1)}`;
}

test('each starter model has the size and the license its registry entry has today', { timeout: TIMEOUT_MS }, async () => {
  assert.equal(offeredModels().length, STARTER_MODELS.length);
  for (const model of offeredModels()) {
    const manifest = await (await fetch(model.source_url, { headers: { Accept: MANIFEST_TYPE } })).json();
    const size = [...manifest.layers, manifest.config].reduce((total, layer) => total + layer.size, 0);
    assert.equal(model.size_bytes, size, model.name);
    const license = manifest.layers.find(layer => layer.mediaType === LICENSE_LAYER);
    const text = await (await fetch(model.source_url.replace(/manifests\/.*/, `blobs/${license.digest}`))).text();
    assert.ok(text.includes(LICENSE_TITLES[model.license]), model.name);
  }
});

test('a node with Ollama installed starts it, serves a starter model through it, and stops it when it ends', { timeout: TIMEOUT_MS }, async () => {
  // The node's own image first, so the test runs the code of this tree.
  await docker('build', '-q', '-t', NODE_IMAGE, ROOT);
  await docker('build', '-q', '--build-arg', `NODE_IMAGE=${NODE_IMAGE}`, '-t', NODE_WITH_OLLAMA_IMAGE, join(ROOT, 'tests/docker/starter'));
  try {
    await docker('run', '--rm', '-v', `${join(ROOT, 'tests')}:/app/tests:ro`, NODE_WITH_OLLAMA_IMAGE, 'node', '/app/tests/docker/starter/in-container.ts');
  } catch (e) {
    if (e.stdout === undefined) throw e;
    assert.fail(`${e.message}\n${e.stdout}\n${e.stderr}`);
  }
});

test('a download can be canceled, and the page downloads a starter model with its progress shown and then lists it', { timeout: TIMEOUT_MS }, async t => {
  const ollama = await startOllama(t);
  const engineUrl = `${ollama}/v1`;
  const dataDir = await scratchDir();
  const node = await startApp({ dataDir, port: 0, settings: ALONE, ollamaUrl: engineUrl });
  t.after(() => node.close());
  const settings = async () => JSON.parse(await readFile(join(dataDir, 'settings.json'), 'utf8'));
  const ollamaModels = async () => (await (await fetch(`${ollama}/api/tags`)).json()).models.map(model => model.name);
  const starter = async () => (await request(node, 'GET', '/api/starter')).body;

  // This Ollama runs elsewhere: it is not the node's to start or to stop.
  assert.deepEqual([(await starter()).ollama.running, (await starter()).ollama.started_here], [true, false]);
  assert.equal((await request(node, 'POST', '/api/starter/start', {})).status, 409);

  // Canceled as soon as it has begun: the stream says so and nothing is added.
  const response = await fetch(`${node.url}/api/starter/pull`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: MODEL.name }),
  });
  assert.equal(response.status, 200);
  const events = [];
  for await (const event of sseEvents(response.body)) {
    events.push(event);
    if (events.length === 1) {
      assert.equal((await starter()).pull.model, MODEL.name);
      // While one download runs, a second is refused.
      assert.equal((await request(node, 'POST', '/api/starter/pull', { model: MODEL.name })).status, 409);
      assert.equal((await request(node, 'POST', '/api/starter/cancel', {})).status, 200);
    }
  }
  assert.deepEqual(events.at(-1), { outcome: 'canceled' });
  assert.equal((await starter()).pull, null);
  assert.deepEqual([await ollamaModels(), (await settings()).engines, node.sidecar.state().engines], [[], [], []]);

  // The same download from the page, to its end.
  const app = await electron.launch({ args: [join(ROOT, 'tests/support/page-window.ts'), node.url] });
  t.after(() => app.close());
  const page = await app.firstWindow();
  await page.locator('#disclaimer-accept-btn').click();
  const skip = page.locator('#welcome-skip-btn');
  if (await skip.isVisible().catch(() => false)) await skip.click();
  await page.locator('#nav [data-filter="local"]').click();
  const download = page.locator(`[data-starter-pull="${MODEL.name}"]`);
  await download.waitFor();
  // Every amount the progress bar shows on the way.
  await page.evaluate(() => {
    (window as any).shownProgress = new Set();
    new MutationObserver(() => {
      const bar = document.querySelector('[data-starter-progress]');
      if (bar) (window as any).shownProgress.add(Number((bar as HTMLElement).dataset.starterProgress));
    }).observe(document.querySelector('#models-empty'), { childList: true, subtree: true });
  });
  await download.click();
  await page.locator('#models-tbody tr').waitFor({ timeout: TIMEOUT_MS });

  const shown = await page.evaluate(() => [...(window as any).shownProgress]);
  assert.ok(shown.some(bytes => bytes > 0 && bytes < MODEL.size_bytes), JSON.stringify(shown));
  assert.deepEqual(await ollamaModels(), [MODEL.name]);
  assert.deepEqual((await settings()).engines, [engineUrl]);
  const [engine] = node.sidecar.state().engines;
  assert.deepEqual([engine.url, engine.error, engine.models.map(model => model.name)], [engineUrl, null, [MODEL.name]]);
  // The offer to share it was left unticked, so the model is private like any other. What it is, is read from
  // the model itself: Ollama states the weights it holds and the license they declare.
  const [{ share_requested, shared, verified, fingerprint, shareable, sellable }] = engine.models;
  assert.deepEqual([(await settings()).shared_models, share_requested, shared], [[], false, false]);
  assert.deepEqual([verified, fingerprint.kind, shareable, sellable], [true, 'sha256', true, true]);
  // With a model on the device, the offer is gone.
  assert.equal(await page.locator('[data-starter-pull]').count(), 0);

  // The downloaded model answers a chat.
  const reply = await request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL.name });
  assert.equal(reply.status, 200, JSON.stringify(reply.body));
  assert.ok(reply.body.choices[0].message.content.length > 0);
  assert.equal(reply.body.sidecar.mode, 'local');
});
