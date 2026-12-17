// Settings as an owner uses it, on a real node's page in a headless Chromium: the search box
// (src/page/views/settings/settings-search.ts), the settings file's Export, Import and Reset
// (src/page/views/settings/settings-file.ts, src/shared/ui/settings-file.ts), and the server log's
// dialog (src/page/views/settings/node-logs.ts). What the page sends and what the node then holds,
// in its state and in its settings.json, are checked against each other.
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import test from 'node:test';

import { chromium, type Page, type Request } from 'playwright';

import { ALONE, request, scratchDir, startKeyedEngine, startNode } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

const SKIP = { skip: await absent('chromium'), timeout: 120_000 };
const ENGINE_KEY = 'engine-key-not-to-be-shown-4f1c';
const HF_TOKEN = 'hf_TokenNotToBeShown9d2e';
// A peer id as the settings take one: one of the owner's own machines.
const OWN_MACHINE = 'a'.repeat(32);

// The node's page, past the welcome, on Settings. The engines scan is answered with nothing, so
// what this machine happens to run never adds a row. Resolves to the page and the PUT /api/settings
// requests it sends.
async function settingsPage(t, node): Promise<{ page: Page; puts: Request[] }> {
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  t.after(() => assert.deepEqual(errors, []));
  const puts: Request[] = [];
  page.on('request', sent => { if (sent.method() === 'PUT' && new URL(sent.url()).pathname === '/api/settings') puts.push(sent); });
  await page.addInitScript(() => localStorage.setItem('uswarm_welcome_v3_2', '1'));
  await page.route('**/api/engines', route => route.fulfill({ json: [] }));
  await page.goto(node.url);
  await page.locator('#sidebar [data-nav]').filter({ hasText: 'Settings' }).first().click();
  await page.locator('#view-settings').waitFor();
  return { page, puts };
}

// What Settings shows now: the sections, the section list's entries, and the setting rows, each by
// its name (a row by the id of its field).
const shown = (page: Page) => page.evaluate(() => {
  const visible = (element: Element) => (element as HTMLElement).checkVisibility();
  const view = document.getElementById('view-settings');
  return {
    sections: [...view.querySelectorAll<HTMLElement>('.settings__section')].filter(visible).map(section => section.dataset.section),
    tabs: [...document.querySelectorAll<HTMLElement>('#settings-tabs [data-section]')].filter(visible).map(tab => tab.dataset.section),
    rows: [...view.querySelectorAll<HTMLElement>('.setting-row')].filter(visible).map(row => row.querySelector('input, select, textarea, button')?.id ?? row.textContent.trim().slice(0, 40)),
  };
});

// The settings.json the node keeps, as parsed.
const storedSettings = async dir => JSON.parse(await readFile(join(dir, 'settings.json'), 'utf8'));

// Lets every task the page queued so far run, by a round trip through the page.
const pageSettles = (page: Page) => page.evaluate(() => fetch('/healthz').then(answer => answer.status));

test('the search leaves only the matching row and its section, says when nothing matches, and clearing it or Escape goes back to the section the owner was on', SKIP, async t => {
  const node = await startNode(t, { ...ALONE });
  const { page } = await settingsPage(t, node);
  await page.locator('#settings-tab-discovery').click();
  const onDiscovery = await shown(page);
  assert.deepEqual(onDiscovery.sections, ['discovery']);
  assert.ok(onDiscovery.rows.length > 1, JSON.stringify(onDiscovery));
  assert.deepEqual(onDiscovery.tabs, ['general', 'engines', 'sharing', 'privacy', 'limits', 'discovery', 'keys']);

  const search = page.locator('#settings-search');
  await search.fill('images');
  assert.deepEqual(await shown(page), { sections: ['privacy'], tabs: ['privacy'], rows: ['s-peer_images'] });
  assert.equal(await page.locator('#settings-search-empty').isHidden(), true);

  await search.fill('zzqx nothing-like-this');
  assert.deepEqual(await shown(page), { sections: [], tabs: [], rows: [] });
  await page.locator('#settings-search-empty').waitFor();
  assert.equal(await page.locator('#settings-search-empty').textContent(), 'No setting matches "zzqx nothing-like-this".');

  await search.fill('');
  assert.deepEqual(await shown(page), onDiscovery);
  assert.equal(await page.locator('#settings-search-empty').isHidden(), true);

  await search.fill('images');
  assert.deepEqual((await shown(page)).rows, ['s-peer_images']);
  await search.press('Escape');
  assert.equal(await search.inputValue(), '');
  assert.deepEqual(await shown(page), onDiscovery);
});

test('Export writes the settings the node has into a file, without its engine key, Hugging Face token or paired machines', SKIP, async t => {
  const engine = await startKeyedEngine(t, ENGINE_KEY, 'keyed-model');
  const node = await startNode(t, { ...ALONE, nickname: 'Tester', engines: [engine.url], engine_keys: { [engine.url]: ENGINE_KEY }, hf_token: HF_TOKEN, own_machines: [OWN_MACHINE] });
  // The secrets are in force: the engine answered with its key, and the node holds the token.
  const state = node.facade.state();
  assert.deepEqual(state.engines.map(({ url, has_key, models }) => ({ url, has_key, models: models.map(model => model.name) })), [{ url: engine.url, has_key: true, models: ['keyed-model'] }]);
  assert.equal(state.has_hf_token, true);

  const { page } = await settingsPage(t, node);
  const [download] = await Promise.all([page.waitForEvent('download'), page.locator('#settings-export').click()]);
  const text = await readFile(await download.path(), 'utf8');
  assert.equal(text.includes(ENGINE_KEY), false, 'the engine key is in the file');
  assert.equal(text.includes(HF_TOKEN), false, 'the Hugging Face token is in the file');
  assert.equal(text.includes(OWN_MACHINE), false, 'a paired machine is in the file');
  const file = JSON.parse(text);
  assert.match(download.suggestedFilename(), /^uswarm-settings-\d{4}-\d{2}-\d{2}\.json$/);
  assert.equal(download.suggestedFilename(), `uswarm-settings-${file.exported_at.slice(0, 10)}.json`);
  assert.deepEqual(Object.keys(file), ['format', 'version', 'exported_at', 'settings']);
  assert.equal(file.format, 'uswarm-settings');
  assert.equal(file.version, 1);
  const { own_machines: _paired, ...expected } = node.facade.state().settings;
  assert.deepEqual(file.settings, expected);
  for (const secret of ['engine_keys', 'hf_token', 'own_machines']) assert.equal(Object.hasOwn(file.settings, secret), false, secret);
  assert.equal(await page.locator('#settings-status').textContent(), 'Settings exported, without engine keys or paired devices');
});

test('Import names every change and asks; Cancel sends nothing and leaves settings.json as it was, and going ahead sends only the changes, which the node then keeps', SKIP, async t => {
  const dir = await scratchDir();
  const node = await startNode(t, { ...ALONE, nickname: 'Tester' }, dir);
  const before = await readFile(join(dir, 'settings.json'), 'utf8');
  const current = node.facade.state().settings;
  assert.equal(current.peer_images, false);
  const importFile = join(await scratchDir(), 'imported.json');
  await writeFile(importFile, JSON.stringify({
    format: 'uswarm-settings',
    version: 1,
    exported_at: '2026-01-02T03:04:05.000Z',
    // Two changes, one setting as it already is, a secret and a setting this node does not have.
    settings: { nickname: 'Imported', peer_images: true, max_tokens: current.max_tokens, engine_keys: { 'http://127.0.0.1:9/v1': 'k' }, not_a_setting: 1 },
  }));
  const { page, puts } = await settingsPage(t, node);
  const importIt = async () => {
    const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.locator('#settings-import').click()]);
    await chooser.setFiles(importFile);
    await page.locator('#modal-backdrop.open #modal[role="alertdialog"]').waitFor();
  };

  await importIt();
  assert.equal(await page.locator('#modal-title').textContent(), 'Import: change 2 settings?');
  assert.deepEqual(await page.locator('#modal-description p').allTextContents(), [
    'This changes Nickname, Answer peers\' requests that carry images.',
    'Your identity, Swarm Points ledger, groups, paired devices and API keys stay as they are.',
    'Left out: engine_keys, not_a_setting (secrets, paired devices, or settings this node does not have).',
  ]);
  assert.deepEqual(await page.locator('#modal details .form-disclosure__body p').allTextContents(), ['nickname: "Tester" → "Imported"', 'peer_images: false → true']);
  assert.equal(await page.locator('#modal [data-confirm="yes"]').textContent(), 'Change 2 settings');

  await page.locator('#modal [data-confirm="no"]').click();
  await page.locator('#modal-backdrop.open').waitFor({ state: 'detached' });
  await pageSettles(page);
  assert.equal(puts.length, 0);
  assert.equal(await readFile(join(dir, 'settings.json'), 'utf8'), before);
  assert.deepEqual(node.facade.state().settings, current);

  await importIt();
  const [put] = await Promise.all([page.waitForRequest(sent => sent.method() === 'PUT' && new URL(sent.url()).pathname === '/api/settings'), page.locator('#modal [data-confirm="yes"]').click()]);
  assert.deepEqual(put.postDataJSON(), { nickname: 'Imported', peer_images: true });
  assert.equal((await put.response()).status(), 200);
  await page.locator('#settings-status', { hasText: 'Import: 2 settings changed' }).waitFor();
  assert.equal(puts.length, 1);
  assert.deepEqual(node.facade.state().settings, { ...current, nickname: 'Imported', peer_images: true });
  assert.deepEqual(await storedSettings(dir), { ...JSON.parse(before), nickname: 'Imported', peer_images: true });
  assert.equal(await page.locator('#s-nickname').inputValue(), 'Imported');
  assert.equal(await page.locator('#s-peer_images').isChecked(), true);
});

test('Reset puts every setting back to its default but the paired machines and the Hugging Face token, and never sends an engine key', SKIP, async t => {
  const dir = await scratchDir();
  const engine = await startKeyedEngine(t, ENGINE_KEY, 'keyed-model');
  const node = await startNode(t, { ...ALONE, nickname: 'Tester', peer_images: true, engines: [engine.url], engine_keys: { [engine.url]: ENGINE_KEY }, hf_token: HF_TOKEN, own_machines: [OWN_MACHINE] }, dir);
  const defaults = (await request(node, 'GET', '/api/settings/defaults')).body;
  assert.equal(Object.hasOwn(defaults, 'engine_keys'), false);
  // The defaults name public relays and DHT nodes, which a test node must never reach: the page
  // is given the node's own defaults with those three lists as this node has them (empty), so the
  // reset leaves them alone. Every other default is the node's own.
  assert.ok(Object.keys(ALONE).every(key => defaults[key].length > 0));
  const served = { ...defaults, ...ALONE };
  const current = node.facade.state().settings;
  const changed = Object.keys(current).filter(key => key !== 'own_machines' && JSON.stringify(current[key]) !== JSON.stringify(served[key])).sort();
  // What startNode and this test set apart from the defaults; the paired machines are kept.
  assert.deepEqual(changed, ['engines', 'license_lookup', 'max_price', 'nickname', 'peer_images']);

  const { page, puts } = await settingsPage(t, node);
  await page.route('**/api/settings/defaults', route => route.fulfill({ json: served }));
  await page.locator('#settings-reset').click();
  await page.locator('#modal-backdrop.open #modal[role="alertdialog"]').waitFor();
  assert.equal(await page.locator('#modal-title').textContent(), `Reset to defaults: change ${changed.length} settings?`);
  const [put] = await Promise.all([page.waitForRequest(sent => sent.method() === 'PUT' && new URL(sent.url()).pathname === '/api/settings'), page.locator('#modal [data-confirm="yes"]').click()]);
  assert.deepEqual(put.postDataJSON(), Object.fromEntries(changed.map(key => [key, served[key]])));
  assert.equal((await put.response()).status(), 200);
  await page.locator('#settings-status', { hasText: `Reset to defaults: ${changed.length} settings changed` }).waitFor();
  assert.equal(puts.length, 1);

  const after = node.facade.state();
  const expected = Object.fromEntries(Object.keys(current).map(key => [key, key === 'own_machines' ? [OWN_MACHINE] : served[key]]));
  assert.deepEqual(after.settings, expected);
  assert.equal(after.has_hf_token, true);
  // The reset takes the engine off the list (its default is none), and an engine taken off the
  // list takes its key along: nothing of the key was sent, and nothing of it is kept. A node with
  // no secret box (one outside the desktop app) keeps the token as it was given, in its own file.
  const stored = await storedSettings(dir);
  assert.deepEqual(stored.own_machines, [OWN_MACHINE]);
  assert.deepEqual(stored.engines, []);
  assert.deepEqual(stored.engine_keys, {});
  assert.equal(stored.hf_token, HF_TOKEN);
});

test('the server log shows the lines at the level chosen and worse, and its download is the text shown', SKIP, async t => {
  const dir = await scratchDir();
  // A setting this version does not have is a known warning at start.
  await writeFile(join(dir, 'settings.json'), JSON.stringify({ trackers: ['udp://tracker.invalid:1'] }));
  const node = await startNode(t, { ...ALONE }, dir);
  const linesAt = async (level: string) => (await request(node, 'GET', `/api/logs?level=${level}`)).body.lines;
  const asShown = ({ time, level, text }) => `${new Date(time).toISOString()} ${level.padEnd(5)} ${text}`;
  const warnings = await linesAt('warn');
  assert.deepEqual(warnings.map(({ level, text }) => ({ level, text })), [{ level: 'warn', text: '[settings] ignored stored settings this version does not have: trackers' }]);
  const infos = await linesAt('info');
  assert.ok(infos.length > warnings.length, JSON.stringify(infos));

  const { page } = await settingsPage(t, node);
  await page.locator('#settings-open-logs').click();
  const lines = page.locator('#node-logs-lines .node-logs__line');
  const count = page.locator('#node-logs-count');
  // Info and worse at first.
  await count.filter({ hasText: `${infos.length} line` }).waitFor();
  assert.deepEqual(await lines.allTextContents(), infos.map(asShown));
  assert.equal(await count.textContent(), `${infos.length} lines of the last 1000 kept.`);

  await page.locator('#node-logs-level').selectOption('warn');
  await count.filter({ hasText: '1 line of' }).waitFor();
  assert.deepEqual(await lines.allTextContents(), warnings.map(asShown));
  assert.deepEqual(await page.locator('#node-logs-lines .node-logs__line--warn').allTextContents(), warnings.map(asShown));

  const [download] = await Promise.all([page.waitForEvent('download'), page.locator('#modal [data-action="download"]').click()]);
  assert.match(download.suggestedFilename(), /^uswarm-log-\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}\.txt$/);
  assert.equal(await readFile(await download.path(), 'utf8'), `${warnings.map(asShown).join('\n')}\n`);

  await page.locator('#node-logs-level').selectOption('error');
  await page.locator('#node-logs-lines', { hasText: 'No lines at this level yet.' }).waitFor();
  assert.equal(await lines.count(), 0);
  assert.equal(await count.textContent(), '0 lines of the last 1000 kept.');
});
