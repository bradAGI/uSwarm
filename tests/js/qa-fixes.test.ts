import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';

import { _electron as electron } from 'playwright-core';

import { ThinkingStreamParser } from '../../server/pipeline/pipeline-cluster.ts';
import { ALONE, MODEL, ROOT, request, startKeyedEngine, startNode } from './helpers.ts';

const PKG_VERSION = JSON.parse(readFileSync(join(ROOT, 'package.json'), 'utf8')).version;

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
  const node = await startNode(t, ALONE);

  // Bug 6: state exposes current package version even outside desktop shell.
  const st = await request(node, 'GET', '/api/state');
  assert.equal(st.status, 200);
  assert.equal(st.body.version, PKG_VERSION);

  // Bug 2: one-word nonsense query must not fabricate a fake HF repo row.
  const disc = await request(node, 'GET', '/api/models/discover?q=zzqxjvnonezz&source=all');
  assert.equal(disc.status, 200);
  const fabricated = (disc.body.results ?? []).find(r => r.repo?.toLowerCase() === 'zzqxjvnonezz');
  assert.equal(fabricated, undefined, 'one-word search must not fabricate a fake HF repo row');

  // Bug 10: invite errors use µSwarm copy, not Sidecar.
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

  const payCsv = await fetch(`${node.url}/api/payments/export`);
  assert.equal(payCsv.status, 200);
  assert.match(payCsv.headers.get('content-disposition') ?? '', /uswarm-payments\.csv/);
});

test('frontend QA regressions: all P1 and P2 UI fixes hold with zero pageerrors', async t => {
  const engine = await startKeyedEngine(t, '', 'stories260K', MODEL);
  const node = await startNode(t, { ...ALONE, engines: [engine.url] });

  const app = await electron.launch({ args: [join(ROOT, 'tests/js/page-window.ts'), node.url] });
  t.after(() => app.close());
  const page = await app.firstWindow();
  await page.setViewportSize({ width: 1280, height: 840 });

  const pageErrors = [];
  page.on('pageerror', err => pageErrors.push(err.message));

  // Bug 6: Welcome screen version matches package.json even with no shell object.
  await page.waitForFunction(() => (document.getElementById('self-id')?.textContent || '').trim().length > 0);
  await page.waitForFunction(v => document.getElementById('welcome-version')?.textContent === `Version ${v}`, PKG_VERSION);
  if (await page.locator('#disclaimer-accept-btn').isVisible()) {
    await page.locator('#disclaimer-accept-btn').click();
    const skip = page.locator('#welcome-skip-btn');
    if (await skip.isVisible()) await skip.click();
  }

  // Bug 3: Copy Peer ID in status bar and wait past COPIED_NOTICE_MS (1800ms) — zero ReferenceError!
  await page.locator('#self-id').click();
  await page.waitForTimeout(2100);
  assert.deepEqual(pageErrors, [], `unexpected pageerrors after peer ID copy: ${pageErrors.join('; ')}`);

  // Bug 5 (Pass 1 + Pass 2): Negative Max tokens clamps immediately when closing Options and never blocks Send.
  await page.locator('#chat-options-btn').click();
  await page.locator('#chat-max-tokens').fill('-5');
  await page.locator('#chat-options-btn').click();
  await page.waitForFunction(() => (document.getElementById('chat-max-tokens') as HTMLInputElement)?.value === '2048');
  await page.locator('#chat-prompt').fill('hello');
  await page.locator('#chat-send').click();
  await page.waitForFunction(() => document.querySelectorAll('#chat-messages .chat-message').length >= 2);

  // Bug 8 & 10: Library row context menu ("Edit ratio cost…") + styled public-override checkbox.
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
  assert.match(menuText ?? '', /Edit ratio cost…/);
  assert.doesNotMatch(menuText ?? '', /Edit price…/);
  await page.keyboard.press('Escape');

  // Bonus: Paste Magnet modal reachable from Get Models.
  await page.locator('#nav button[data-view="discover"]').click();
  await page.locator('#discover-paste-magnet').click();
  await page.locator('#paste-magnet-form').waitFor({ state: 'visible' });
  await page.keyboard.press('Escape');

  // Bug 1 & Pass 2 Bug 4: GPU Pool rejects invalid model ref without adding to table/localStorage, and error never leaks to Friends & Devices.
  await page.locator('#nav button[data-view="pool"]').click();
  await page.locator('#pool-add-btn').click();
  await page.locator('#pool-inline-repo').fill('bad repo??');
  await page.locator('#pool-inline-repo').press('Enter');
  await page.waitForFunction(() => document.getElementById('pool-status')?.classList.contains('err'));
  const storedPool = await page.evaluate(() => localStorage.getItem('sidecar_pool_models_v2') || '');
  assert.ok(!storedPool.includes('bad repo??'), 'invalid repo must not be persisted to localStorage');
  assert.equal(await page.locator('#pool-add-bar').isVisible(), true, 'add bar should stay open on validation error');
  await page.locator('#pool-add-cancel').click();

  // Bug 4: Friends & Devices "Done" closes pairing bar while a 6-digit code is live, and pool error did not leak here.
  await page.locator('#nav button[data-view="swarms"]').click();
  assert.equal((await page.locator('#swarms-status').textContent() ?? '').trim(), '', 'pool error must not leak into Friends & Devices');
  await page.locator('#swarms-tb-connect').click();
  await page.locator('#cluster-show-code').click();
  await page.waitForFunction(() => (document.getElementById('cluster-code')?.textContent || '').trim().length > 0);
  await page.locator('#cluster-pair-close').click();
  await page.waitForFunction(() => document.getElementById('swarms-connect-bar')?.hidden === true);
  // Trigger a state refresh and ensure renderCluster does NOT reopen the dismissed bar.
  await request(node, 'PUT', '/api/settings', { nickname: 'QA-Node' });
  await page.waitForTimeout(300);
  assert.equal(await page.locator('#swarms-connect-bar').isVisible(), false, 'pairing bar must stay closed after Done');

  // Bug 9: Leaderboard honors the filter box (#list-search).
  await page.locator('#nav button[data-view="peers"]').click();
  await page.locator('#peers-top-tabs [data-peers-view="leaderboard"]').click();
  await page.locator('#list-search').fill('zzzz-no-such-peer');
  await page.waitForFunction(() => (document.getElementById('leaderboard-tbody')?.textContent || '').includes('No peers match your filter.'));
  await page.locator('#list-search').fill('');

  // Bug 7 & 10: New API key secret field sits in full-width column 2 with label to its left, sk-uswarm- prefix, and "ratio units at peers".
  await page.locator('#nav button[data-view="settings"]').click();
  await page.locator('#settings-tabs [data-section="keys"]').click();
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
  assert.match(keyListText ?? '', /ratio units at peers/);
  assert.doesNotMatch(keyListText ?? '', /credits at peers/);

  assert.deepEqual(pageErrors, [], `unexpected pageerrors: ${pageErrors.join('; ')}`);
});
