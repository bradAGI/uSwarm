// The GPU Pool view's main action, end to end: in the real page, in a headless Chromium, the owner
// adds a model to the pool, starts it across their head machine and a paired helper, chats with it
// in Chat, and stops it again. The stage workers are tests/support/pipeline-mock-worker.mts, whose
// reply is fixed, so the reply the page draws can be checked word for word.
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { chromium } from 'playwright';

import { ALONE, request, startNode, startRelay, stateWhen } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

const ROOT = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const MOCK_WORKER = [process.execPath, join(ROOT, 'tests/support/pipeline-mock-worker.mts')];
// What the mock worker writes for any prompt (its VOCAB, up to <eos>).
const MOCK_REPLY = 'µSwarm runs fast across GPUs!';
const REPO = 'TestOrg/PoolFlow-8B';
const LAYERS = 8;

// A Hugging Face cache snapshot of a small model: its config and a minimal safetensors file.
async function fakeSnapshot(cacheDir: string) {
  const dir = join(cacheDir, `models--${REPO.replace('/', '--')}`, 'snapshots', '0123456789abcdef');
  await mkdir(dir, { recursive: true });
  await writeFile(join(dir, 'config.json'), JSON.stringify({ model_type: 'qwen3', num_hidden_layers: LAYERS, hidden_size: 32, vocab_size: 100, max_position_embeddings: 4096 }));
  const header = Buffer.from(JSON.stringify({ 'model.embed_tokens.weight': { dtype: 'BF16', shape: [4, 4], data_offsets: [0, 32] } }));
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(header.length));
  await writeFile(join(dir, 'model.safetensors'), Buffer.concat([length, header, Buffer.alloc(32)]));
  return dir;
}

const stateOf = async (node: { url: string }): Promise<any> => (await fetch(`${node.url}/api/state`)).json();

test('the owner starts a pooled model from the GPU Pool page, chats with it in Chat, and stops it from the page', { skip: await absent('chromium'), timeout: 120_000 }, async t => {
  const relay = await startRelay(t);
  const cacheDir = await mkdtemp(join(tmpdir(), 'uswarm-pool-flow-'));
  t.after(() => rm(cacheDir, { recursive: true, force: true }));
  const snapshotDir = await fakeSnapshot(cacheDir);
  const timeouts = { pipelineWorkerCommand: MOCK_WORKER, hfCacheDir: cacheDir };

  // The owner's two machines: the head, whose page is driven, and a helper paired with it.
  const helper = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'PoolHelper', pipeline_helper: true }, undefined, timeouts);
  const head = await startNode(t, { ...ALONE, nostr_relays: [relay.url], nickname: 'PoolHead' }, undefined, timeouts);
  const helperId = helper.facade.peerId;
  await stateWhen(head, s => s.peers.some(p => p.peer_id === helperId));
  assert.equal((await request(helper, 'POST', '/api/cluster/pairing', {})).status, 200);
  const code = helper.facade.state().cluster.pairing.code;
  assert.equal((await request(head, 'POST', '/api/cluster/pair', { peer_id: helperId, code })).status, 200);
  assert.equal((await request(head, 'PUT', '/api/settings', { pipeline_helpers: [helperId] })).status, 200);

  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.addInitScript(() => localStorage.setItem('uswarm_welcome_v3_2', '1'));
  // Engines answering on this machine's well-known ports would join the chat's models; none here.
  await page.route('**/api/engines', route => route.fulfill({ json: [] }));
  await page.goto(head.url);

  // Add the split model from Library (+ Split model), as the unified Library view offers.
  await page.locator('#nav button[data-view="models"][data-filter="all"]').click();
  await page.locator('#pool-add-btn').click();
  await page.locator('#pool-inline-repo').fill(snapshotDir);
  await page.locator('#pool-add-confirm').click();
  const row = page.locator(`#models-tbody tr[data-pool-repo="${snapshotDir.replace(/[\\"]/g, ch => `\\${ch}`)}"]`);
  await row.waitFor({ state: 'visible' });
  assert.equal((await stateOf(head)).settings.pipeline_model_dir, snapshotDir, 'adding the split makes it the pool\'s model');

  // Double-clicking a stopped split row in Library must NOT auto-start or download it (double-click is Chat only).
  await row.dblclick();
  assert.equal((await stateOf(head)).pipeline.status, 'stopped', 'double-clicking a stopped split must never auto-start it');
  assert.equal(await page.locator('#chat-selected').isDisabled(), true, 'a stopped split cannot be chatted with yet');

  // Start it explicitly from Library: the node runs it across both machines, and Library shows it running as a single row (no duplicate!).
  await row.click();
  const start = page.locator('#pipeline-start');
  await page.waitForFunction(() => !(document.getElementById('pipeline-start') as HTMLButtonElement).disabled);
  await start.click();
  const running = await stateWhen(head, s => s.pipeline?.status === 'running') as any;
  const state = await stateOf(head);
  assert.equal(state.pipeline.status, 'running');
  // Shielded by default: the head keeps the first and last layers, the helper the middle ones.
  const stages = state.pipeline.stages;
  assert.deepEqual(stages.map(stage => stage.role), ['local', 'remote', 'local-tail'], JSON.stringify(stages));
  assert.equal(stages[1].peer_id, helperId);
  assert.equal(stages[0].start_layer, 0);
  assert.equal(stages.at(-1).end_layer, LAYERS);
  for (let i = 1; i < stages.length; i++) assert.equal(stages[i].start_layer, stages[i - 1].end_layer, 'the stages cover the layers without a gap');
  await stateWhen(helper, s => s.pipeline.helping.length === 1);
  await stateWhen(head, s => s.engines.some(e => e.url === running.pipeline.url && e.models.length > 0));
  const splitRows = page.locator('#models-tbody tr[data-pool-repo]');
  await splitRows.first().waitFor({ state: 'visible' });
  assert.equal(await splitRows.count(), 1, 'a running split appears as exactly one row in Library (zero duplicates)');
  await splitRows.first().click();
  assert.equal(await page.locator('#pipeline-stop').isDisabled(), false);
  assert.equal(await start.isDisabled(), true, 'a running model cannot be started again');

  // GPU Pool shows the hardware monitor (active split banner + available GPUs) without duplicating models.
  await page.locator('#nav button[data-view="pool"]').click();
  await page.locator('#pool-active-card', { hasText: 'Active split' }).waitFor({ state: 'visible' });
  await page.locator('#pool-tbody', { hasText: 'PoolHelper' }).waitFor({ state: 'visible' });

  // Chat with it directly from GPU Pool's active split card (or Library's Chat with model), and verify the worker reply.
  const chatButton = page.locator('#pool-active-card [data-pool-open-chat]');
  await chatButton.waitFor({ state: 'visible' });
  await chatButton.click();
  await page.locator('#chat-prompt').waitFor({ state: 'visible' });
  await page.locator('#chat-prompt').fill('Hello, pool');
  await page.locator('#chat-send').click();
  await page.locator('#chat-messages', { hasText: MOCK_REPLY }).waitFor({ timeout: 30_000 });
  assert.match(await page.locator('#chat-messages').innerText(), /Hello, pool/);

  // Stop it from Models: the node stops it, the helper lets its stage go, and Models updates cleanly.
  await page.locator('#nav button[data-view="models"]').first().click();
  await page.locator('#model-filters button[data-filter="split"]').click();
  await page.locator('#models-tbody tr[data-pool-repo]').first().click();
  await page.locator('#pipeline-stop').click();
  await stateWhen(head, s => s.pipeline?.status === 'stopped');
  const stopped = await stateOf(head);
  assert.equal(stopped.pipeline.status, 'stopped');
  assert.ok(!stopped.engines.some(e => e.url === running.pipeline.url), 'the pool\'s engine is gone from the engines');
  await stateWhen(helper, s => s.pipeline.helping.length === 0);
  await page.locator('#models-tbody tr[data-pool-repo]').first().click();
  await page.waitForFunction(() => !(document.getElementById('pipeline-start') as HTMLButtonElement).disabled);
  assert.equal(await page.locator('#pipeline-stop').isDisabled(), true);
  assert.deepEqual(errors, []);
});
