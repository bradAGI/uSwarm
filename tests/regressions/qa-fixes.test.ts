import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';

import { _electron as electron } from 'playwright-core';

import { parseMessage } from '../../src/shared/protocol/protocol.ts';
import { ThinkingStreamParser, aggregateStartProgress } from '../../src/server/pipeline/pipeline-cluster.ts';
import { ALONE, MODEL, ROOT, acceptNotice, request, startKeyedEngine, startNode } from '../support/helpers.ts';
import { startHubReplay } from '../support/hub-replay.ts';

const PKG_VERSION = JSON.parse(readFileSync(join(ROOT, 'package.json'), 'utf8')).version;

test('pipeline_progress wire normalization and parallel-bottleneck ETA aggregation', () => {
  const ok = parseMessage(JSON.stringify({
    type: 'pipeline_progress',
    attempt_id: 'attempt-123',
    phase: 'downloading',
    start_layer: 16,
    end_layer: 34,
    done_files: 12,
    total_files: 40,
    bytes_done: 20_000_000_000,
    bytes_total: 60_000_000_000,
    bps: 100_000_000,
  }));
  assert.deepEqual(ok, {
    type: 'pipeline_progress',
    attempt_id: 'attempt-123',
    phase: 'downloading',
    start_layer: 16,
    end_layer: 34,
    done_files: 12,
    total_files: 40,
    bytes_done: 20_000_000_000,
    bytes_total: 60_000_000_000,
    bps: 100_000_000,
  });
  assert.equal(parseMessage(JSON.stringify({ type: 'pipeline_progress', attempt_id: 'x', phase: 'bogus' })), null);

  // Two helpers downloading in parallel: GPU A needs 200s, GPU B needs 400s -> bottleneck ETA must be 400s.
  const agg = aggregateStartProgress({
    peerA: { phase: 'downloading', label: 'Layers 0–24', done_files: 10, total_files: 20, bytes_done: 20e9, bytes_total: 40e9, bps: 100e6 },
    peerB: { phase: 'downloading', label: 'Layers 24–48', done_files: 5, total_files: 20, bytes_done: 10e9, bytes_total: 50e9, bps: 100e6 },
  });
  assert.equal(agg.phase, 'downloading');
  assert.equal(agg.progress.bytes_done, 30e9);
  assert.equal(agg.progress.bytes_total, 90e9);
  assert.equal(agg.progress.bps, 200e6);
  assert.equal(agg.progress.eta_s, 400);
  assert.equal(agg.progress.done_files, 15);
  assert.equal(agg.progress.total_files, 40);

  // Once GPU A finishes downloading and starts loading while GPU B is still downloading,
  // aggregate bytes_done preserves GPU A's completed bytes and bps/eta track GPU B.
  const mid = aggregateStartProgress({
    peerA: { phase: 'loading', label: 'Layers 0–24', done_files: 20, total_files: 20, bytes_done: 40e9, bytes_total: 40e9, bps: 0 },
    peerB: { phase: 'downloading', label: 'Layers 24–48', done_files: 15, total_files: 20, bytes_done: 35e9, bytes_total: 50e9, bps: 100e6 },
  });
  assert.equal(mid.phase, 'downloading');
  assert.equal(mid.progress.bytes_done, 75e9);
  assert.equal(mid.progress.bytes_total, 90e9);
  assert.equal(mid.progress.bps, 100e6);
  assert.equal(mid.progress.eta_s, 150);

  // When every GPU finishes downloading and enters GPU weight loading -> phase transitions to loading.
  const done = aggregateStartProgress({
    peerA: { phase: 'loading', label: 'Layers 0–24', done_files: 20, total_files: 20, bytes_done: 40e9, bytes_total: 40e9, bps: 0 },
    peerB: { phase: 'loading', label: 'Layers 24–48', done_files: 20, total_files: 20, bytes_done: 50e9, bytes_total: 50e9, bps: 0 },
  });
  assert.equal(done.phase, 'loading');
  assert.equal(done.progress, null);
});

test('ThinkingStreamParser separates reasoning_content from answer content across split chunks', () => {
  // Case 1: Prompt already opened <think> (Qwen3 / Qwen4 / DeepSeek-R1 default thinking mode)
  const p1 = new ThinkingStreamParser(true);
  let r1 = '';
  let c1 = '';
  for (const piece of ['Let me ', 'count words.', '</thi', 'nk>\n\nGreetings ', 'from the uSwarm team!']) {
    const out = p1.push(piece);
    r1 += out.reasoning;
    c1 += out.content;
  }
  const f1 = p1.flush();
  r1 += f1.reasoning;
  c1 += f1.content;
  assert.equal(r1, 'Let me count words.');
  assert.equal(c1, 'Greetings from the uSwarm team!');
  assert.equal(p1.reasoning, r1);
  assert.equal(p1.content, c1);

  // Case 2: Model emits explicit <think>...</think> inline
  const p2 = new ThinkingStreamParser(false);
  let r2 = '';
  let c2 = '';
  for (const piece of ['<thi', 'nk>step 1</th', 'ink>\n4']) {
    const out = p2.push(piece);
    r2 += out.reasoning;
    c2 += out.content;
  }
  const f2 = p2.flush();
  r2 += f2.reasoning;
  c2 += f2.content;
  assert.equal(r2, 'step 1');
  assert.equal(c2, '4');

  // Case 3: Plain non-thinking model with angle brackets
  const p3 = new ThinkingStreamParser(false);
  const o3 = p3.push('2 < 3 and 5 > 4');
  const f3 = p3.flush();
  assert.equal(o3.reasoning + f3.reasoning, '');
  assert.equal(o3.content + f3.content, '2 < 3 and 5 > 4');
});

test('backend QA regressions: one-word discover, CSV filenames, µSwarm invite errors, version in state', async t => {
  // The hub's search finds nothing for the word, as the real one does.
  const hub = await startHubReplay(t);
  hub.script.push({ status: 200, headers: { 'content-type': 'application/json' }, body: '[]' });
  const node = await startNode(t, ALONE, undefined, { hubUrl: hub.url });

  // Bug 6: state exposes current package version even outside desktop shell.
  const st = await request(node, 'GET', '/api/state');
  assert.equal(st.status, 200);
  assert.equal(st.body.version, PKG_VERSION);

  // Bug 2: one-word nonsense query must not fabricate a fake HF repo row.
  const disc = await request(node, 'GET', '/api/models/discover?q=zzqxjvnonezz&source=all');
  assert.equal(disc.status, 200);
  const fabricated = (disc.body.results ?? []).find(r => r.repo?.toLowerCase() === 'zzqxjvnonezz');
  assert.equal(fabricated, undefined, 'one-word search must not fabricate a fake HF repo row');
  // The word was searched for on the hub, which is where the rows would have come from.
  assert.ok((await hub.seen()).some(r => r.path.startsWith('/api/models?') && r.path.includes('zzqxjvnonezz')), JSON.stringify(hub.requests.map(r => r.path)));

  // Bug 10: invite errors use µSwarm copy.
  const emptyInv = await request(node, 'POST', '/api/groups/join', { invite: '' });
  assert.equal(emptyInv.status, 400);
  const emptyMsg = emptyInv.body.error?.message ?? String(emptyInv.body.error ?? '');
  assert.match(emptyMsg, /µSwarm/i);
  assert.doesNotMatch(emptyMsg, /sidecar/i);

  const badInv = await request(node, 'POST', '/api/groups/join', { invite: 'not-a-valid-invite' });
  assert.equal(badInv.status, 400);
  const badMsg = badInv.body.error?.message ?? String(badInv.body.error ?? '');
  assert.match(badMsg, /µSwarm/i);
  assert.doesNotMatch(badMsg, /sidecar/i);

  // Bug 10: CSV export headers use uswarm-* filenames.
  const actCsv = await fetch(`${node.url}/api/activity/export?days=7`);
  assert.equal(actCsv.status, 200);
  assert.match(actCsv.headers.get('content-disposition') ?? '', /uswarm-activity-7-days\.csv/);
});

test('frontend QA regressions: all P1 and P2 UI fixes hold with zero pageerrors', async t => {
  const engine = await startKeyedEngine(t, '', 'stories260K', MODEL);
  const node = await startNode(t, { ...ALONE, engines: [engine.url] });

  const app = await electron.launch({ args: [join(ROOT, 'tests/support/page-window.ts'), node.url] });
  t.after(() => app.close());
  const page = await app.firstWindow();
  await page.setViewportSize({ width: 1280, height: 840 });

  const pageErrors = [];
  page.on('pageerror', err => pageErrors.push(err.message));

  // Bug 6: Welcome screen version matches package.json even with no shell object.
  await page.waitForFunction(() => (document.getElementById('self-id')?.textContent || '').trim().length > 0);
  await page.waitForFunction(v => document.getElementById('welcome-version')?.textContent === `Version ${v}`, PKG_VERSION);
  await acceptNotice(page);

  // Bug 3: Copy Peer ID in status bar and wait until the copied notice is over and the label drawn again — zero ReferenceError!
  await page.locator('#self-id').click();
  await page.waitForFunction(() => document.getElementById('self-id-label').dataset.copying === '1');
  await page.waitForFunction(() => !document.getElementById('self-id-label').dataset.copying);
  assert.deepEqual(pageErrors, [], `unexpected pageerrors after peer ID copy: ${pageErrors.join('; ')}`);

  // Bug 5 (Pass 1 + Pass 2): Negative Max tokens clamps immediately when closing Options and never blocks Send.
  await page.locator('#chat-options-btn').click();
  await page.locator('#chat-max-tokens').fill('-5');
  await page.locator('#chat-options-btn').click();
  await page.waitForFunction(() => (document.getElementById('chat-max-tokens') as HTMLInputElement)?.value === '2048');
  await page.locator('#chat-prompt').fill('hello');
  await page.locator('#chat-send').click();
  await page.waitForFunction(() => document.querySelectorAll('#chat-messages .chat-message').length >= 2);

  // Bug 8 & 10: Library row context menu ("Edit price…") + styled public-override checkbox.
  await page.locator('#nav button[data-view="models"]').first().click();
  const firstRow = page.locator('#models-tbody tr').first();
  await firstRow.waitFor({ state: 'visible' });
  await firstRow.click();
  const overrideBox = page.locator('#models-detail label.choice').first();
  if (await overrideBox.count()) {
    const styles = await overrideBox.evaluate(el => {
      const cs = getComputedStyle(el);
      return { display: cs.display, paddingLeft: parseFloat(cs.paddingLeft) };
    });
    assert.equal(styles.display, 'flex');
    assert.ok(styles.paddingLeft >= 10, `expected >=10px paddingLeft, got ${styles.paddingLeft}`);
  }
  await firstRow.click({ button: 'right' });
  const menuText = await page.locator('#row-menu').textContent();
  assert.match(menuText ?? '', /Edit price…/);
  assert.doesNotMatch(menuText ?? '', /ratio/i);
  await page.keyboard.press('Escape');

  // Get Models no longer exposes BitTorrent magnet controls.
  await page.locator('#nav button[data-view="discover"]').click();
  assert.equal(await page.locator('#discover-paste-magnet').count(), 0);
  assert.equal(await page.locator('#discover-pf-sync').count(), 0);

  // Bug 1 & Pass 2 Bug 4: Library Split rejects invalid model ref without adding to table/localStorage, and error never leaks to Friends & Devices.
  await page.locator('#nav button[data-view="models"][data-filter="all"]').click();
  await page.locator('#pool-add-btn').click();
  await page.locator('#pool-inline-repo').fill('bad repo??');
  await page.locator('#pool-inline-repo').press('Enter');
  await page.waitForFunction(() => !document.getElementById('models-alert')?.hidden && (document.getElementById('models-alert')?.textContent || '').includes('Hugging Face repo id'));
  const storedPool = await page.evaluate(() => localStorage.getItem('uswarm_pool_models_v2') || '');
  assert.ok(!storedPool.includes('bad repo??'), 'invalid repo must not be persisted to localStorage');
  assert.equal(await page.locator('#pool-add-bar').isVisible(), true, 'add bar should stay open on validation error');
  await page.locator('#pool-add-cancel').click();

  // Bug 4: Friends & Devices "Done" closes pairing bar while a pairing code is live, and pool error did not leak here.
  await page.locator('#nav button[data-view="swarms"]').click();
  assert.equal((await page.locator('#swarms-status').textContent() ?? '').trim(), '', 'pool error must not leak into Friends & Devices');
  await page.locator('#swarms-tb-connect').click();
  await page.locator('#cluster-show-code').click();
  await page.waitForFunction(() => (document.getElementById('cluster-code')?.textContent || '').trim().length > 0);
  await page.locator('#cluster-pair-close').click();
  await page.waitForFunction(() => document.getElementById('swarms-connect-bar')?.hidden === true);
  // Trigger a state refresh and ensure renderGpuPool does NOT reopen the dismissed bar.
  await request(node, 'PUT', '/api/settings', { nickname: 'QA-Node' });
  // The status bar is drawn in the same pass as the view, so the new name there means the view was drawn again.
  await page.waitForFunction(() => document.getElementById('self-id').textContent.includes('QA-Node'));
  assert.equal(await page.locator('#swarms-connect-bar').isVisible(), false, 'pairing bar must stay closed after Done');

  // Bug 9: Leaderboard honors the filter box (#list-search).
  await page.locator('#nav button[data-view="swarms"]').click();
  await page.locator('button[data-net-view="peers"]').click();
  await page.locator('#peers-top-tabs [data-peers-view="leaderboard"]').click();
  await page.locator('#list-search').fill('zzzz-no-such-peer');
  await page.waitForFunction(() => (document.getElementById('leaderboard-tbody')?.textContent || '').includes('No peers match your filter.'));
  await page.locator('#list-search').fill('');

  // Bug 7 & 10: New API key secret field sits in full-width column 2 with label to its left, sk-uswarm- prefix, and usage "points at peers".
  await page.locator('#nav button[data-view="settings"]').click();
  await page.locator('#settings-tabs [data-section="limits"]').click();
  await page.locator('#k-name').fill('QA Key');
  await page.locator('#k-create').click();
  await page.locator('#k-secret').waitFor({ state: 'visible' });
  const keyVal = await page.locator('#k-secret').inputValue();
  assert.match(keyVal, /^sk-uswarm-/);
  const keyLayout = await page.evaluate(() => {
    const label = document.querySelector('label[for="k-secret"]').getBoundingClientRect();
    const input = document.getElementById('k-secret').getBoundingClientRect();
    return { labelX: label.x, inputX: input.x, inputW: input.width };
  });
  assert.ok(keyLayout.labelX < keyLayout.inputX, `expected label left of input (${JSON.stringify(keyLayout)})`);
  assert.ok(keyLayout.inputW >= 300, `expected wide #k-secret input >=300px, got ${keyLayout.inputW}`);
  await page.locator('#k-list .group-card').first().waitFor({ state: 'visible' });
  const keyListText = await page.locator('#k-list').textContent();
  assert.match(keyListText ?? '', /points at peers/);
  assert.doesNotMatch(keyListText ?? '', /ratio units/);

  // GPU Pool is now a hardware monitor showing Available GPUs, while split models live in Library → Split across GPUs.
  await page.locator('#nav button[data-view="pool"]').click();
  await page.locator('#pool-table').waitFor({ state: 'visible' });
  const poolHeaders = await page.locator('#pool-table thead th').allTextContents();
  assert.ok(poolHeaders.includes('Machine & GPU'), `expected Machine & GPU column in GPU Pool hardware table, got ${JSON.stringify(poolHeaders)}`);
  assert.ok(poolHeaders.includes('Current activity'), `expected Current activity column in GPU Pool hardware table, got ${JSON.stringify(poolHeaders)}`);

  // Adding a split model puts it in Library → Split across GPUs; removing a peer-advertised warm split keeps it gone across re-renders.
  await page.locator('#nav button[data-view="models"]').click();
  await page.locator('#model-filters button[data-filter="split"]').click();
  await page.locator('#pool-add-btn').click();
  await page.locator('#pool-inline-repo').fill('Qwen/Qwen3.8-Flash-Next-FP8');
  await page.locator('#pool-add-confirm').click();
  await page.locator('#models-tbody tr[data-pool-repo="Qwen/Qwen3.8-Flash-Next-FP8"]').waitFor({ state: 'visible' });

  await page.evaluate(async () => {
    const storeUrl = '/store/store.ts';
    const renderUrl = '/views/models/models-view.ts';
    const { getState, subscribe } = await import(storeUrl);
    const { renderModels } = await import(renderUrl);
    const warmPeer = {
      peer_id: 'peer-warm-smol',
      nickname: 'Warm Peer',
      gpu_pool: {
        public: true,
        private: false,
        vram_mb: 65536,
        label: 'AMD ROCm (R9700)',
        cached_models: ['HuggingFaceTB/SmolLM2-135M-Instruct'],
      },
    };
    const attachPeer = (node: any) => {
      if (!node) return;
      if (!Array.isArray(node.peers)) node.peers = [];
      if (!node.peers.some((p: any) => p.peer_id === warmPeer.peer_id)) node.peers.push(warmPeer);
    };
    (window as any).__unsubWarmPeerTest = subscribe((st: any, patch: any) => {
      if (patch.node) {
        attachPeer(st.node);
        renderModels();
      }
    });
    attachPeer(getState().node);
    renderModels();
  });
  const smolRow = page.locator('#models-tbody tr[data-pool-repo="HuggingFaceTB/SmolLM2-135M-Instruct"]');
  await smolRow.waitFor({ state: 'visible' });
  await smolRow.click({ button: 'right' });
  await page.locator('#row-menu [data-row-act="pool-remove"]').waitFor({ state: 'visible' });
  await page.locator('#row-menu [data-row-act="pool-remove"]').click();
  await smolRow.waitFor({ state: 'detached' });
  // Re-render while peer still advertises the warm model — row must stay dismissed.
  await page.evaluate(async () => {
    const renderUrl = '/views/models/models-view.ts';
    const { renderModels } = await import(renderUrl);
    renderModels();
  });
  assert.equal(await smolRow.count(), 0, 'dismissed peer-advertised model should not reappear on re-render');
  // Re-adding it explicitly clears the dismissal and shows it again, and the GPUs & layers Remove button works too.
  await page.locator('#pool-add-btn').click();
  await page.locator('#pool-inline-repo').fill('HuggingFaceTB/SmolLM2-135M-Instruct');
  await page.locator('#pool-add-confirm').click();
  await smolRow.waitFor({ state: 'visible' });
  await smolRow.click();
  await page.locator('#model-tabs button[data-tab="layers"]').click();
  await page.locator('#pool-remove-model').waitFor({ state: 'visible' });
  await page.locator('#pool-remove-model').click();
  await smolRow.waitFor({ state: 'detached' });
  await page.evaluate(() => { (window as any).__unsubWarmPeerTest?.(); });

  // Physically cached models on this device must still appear even if previously dismissed.
  await page.evaluate(async () => {
    const storeUrl = '/store/store.ts';
    const renderUrl = '/views/models/models-view.ts';
    const { getState } = await import(storeUrl);
    const { renderModels } = await import(renderUrl);
    const node = getState().node;
    if (node) {
      node.pipeline = { ...(node.pipeline || {}), cached_models: ['HuggingFaceTB/SmolLM2-135M-Instruct'] };
    }
    renderModels();
  });
  await smolRow.waitFor({ state: 'visible' });
  await page.evaluate(async () => {
    const storeUrl = '/store/store.ts';
    const renderUrl = '/views/models/models-view.ts';
    const { getState } = await import(storeUrl);
    const { renderModels } = await import(renderUrl);
    const node = getState().node;
    if (node?.pipeline) node.pipeline.cached_models = [];
    renderModels();
  });

  assert.deepEqual(pageErrors, [], `unexpected pageerrors: ${pageErrors.join('; ')}`);
});
