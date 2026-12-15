// Drives the real desktop app: Electron, the node inside it, the real page, a real engine.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { once } from 'node:events';
import { readFile, realpath, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { isDeepStrictEqual, promisify } from 'node:util';

import electronBinary from 'electron';
import OpenAI from 'openai';
import { _electron as electron } from 'playwright';
import { privateKeyToAccount } from 'viem/accounts';

import { summarize } from '../../src/shared/economy/activity.ts';
import { CREDIT_DECIMALS, formatCredits, formatTokenAmount, fromBaseUnits, typedCredits } from '../../src/shared/economy/money.ts';
import { postedPrice, suggestedPrice } from '../../src/shared/economy/pricing.ts';
import { RECENT_REQUESTS } from '../../src/shared/economy/provider-score.ts';
import { modelIdOf } from '../../src/server/engines/engine-registry.ts';
import { SHARING } from '../../src/server/network/sharing-gate.ts';
import { startChain } from '../support/chain.ts';
import { MOE_RAD, writtenRad } from '../support/rad-file.ts';
import {
  acceptNotice, ALONE, CHAT, untimed, ENGINES, freePort, MODEL, MODEL_FINGERPRINT, MODEL_ID, ROOT, TOKEN_PRICE, idOf, joinAsPeer, pinned, publicly, pushedStateWhen, request, rewrittenGguf, scratchDir,
  sha256OfFile, sharing, startKeyedEngine, startNode, startRelay, stateWhen, TOKEN_MAX_PRICE,
} from '../support/helpers.ts';

declare global {
  interface Window { shownReplies: Set<string>; hostileRan: any; switchShown: boolean[] }
}

const TIMEOUT_MS = 300_000;
// Port 0: a free port, so the test never collides with a desktop app that is already open.
// The app's windows open behind the owner's work without taking the focus while the suite runs.
const APP_ENV = { ...process.env, SIDECAR_PORT: '0', SIDECAR_IN_BACKGROUND: '1' };
// An idle time no machine reaches, so the idle rule holds peers off however long this one has sat untouched.
const NEVER_IDLE_MINUTES = 10_000_000;
// A built app to test as well, e.g. dist/mac-arm64/uSwarm.app/Contents/MacOS/uSwarm after `npm run dist -- --dir`.
const BUILT_APP = process.env.SIDECAR_BUILT_APP;

const readJson = async path => JSON.parse(await readFile(path, 'utf8'));
const GREEDY = ['--temp', '0'];

// Starts the app on a profile that holds `settings`, stored before first launch so the app never
// reaches for the public relays. Resolves to the app, its page and the node inside it.
async function launchApp(t, settings, executablePath?) {
  const profile = await scratchDir();
  await writeFile(join(profile, 'settings.json'), JSON.stringify(settings));
  return { profile, ...(await openApp(t, profile, executablePath)) };
}

// Opens the app on a profile that already exists.
async function openApp(t, profile, executablePath?) {
  const args = [...(executablePath ? [] : [ROOT]), `--user-data-dir=${profile}`];
  const app = await electron.launch({ args, executablePath, env: APP_ENV });
  t.after(() => app.close());
  const page = await app.firstWindow();
  return { app, page, node: { url: new URL(page.url()).origin } };
}

// Opens one section of the Settings view.
const settingsSection = (page, section) => page.locator(`#settings-tabs [data-section="${section}"]`).click();
async function setChatMaxTokens(page, value) {
  await page.locator('#chat-options-btn').click();
  await page.locator('#chat-max-tokens').fill(String(value));
  await page.locator('#chat-options-btn').click();
}

// Chooses a command from the application menu, which carries the same items as the tray menu.
const choose = (app, id) => app.evaluate(({ Menu }, itemId) => Menu.getApplicationMenu().getMenuItemById(itemId).click(), id);
const windowsVisible = app => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().map(window => window.isVisible()));
const closeWindow = app => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].close());
const stateOf = async node => (await request(node, 'GET', '/api/state')).body;

// Resolves once the node has answered the settings change that `action` sends.
async function answered(page, action) {
  await Promise.all([
    page.waitForResponse(response => response.request().method() === 'PUT' && response.url().endsWith('/api/settings')),
    action,
  ]);
}

// Quits as the owner does from the tray, and resolves to how the process ended. Closing the node
// comes first: torn down while still running, the connection library aborts, which the system
// reports to the user as a crash.
async function quitFromMenu(app) {
  const exited = once(app.process(), 'exit');
  await app.evaluate(({ Menu }) => {
    setImmediate(() => Menu.getApplicationMenu().getMenuItemById('quit').click());
  });
  const [code, signal] = await exited;
  return { code, signal };
}

test('the desktop app chats through an engine added in its settings, and keeps the settings', { timeout: TIMEOUT_MS }, async t => {
  // The page leaves sampling to the engine, so the engine is set to sample greedily: the same request gets the same reply.
  const engine = await ENGINES['llama-server'](t, MODEL, { options: GREEDY });
  // The fixture declares no license, so its owner offers it publicly on their own word.
  const { app, page, profile, node } = await launchApp(t, { ...ALONE, public_override: [engine.model] });
  await acceptNotice(page);

  // Engines are configured in Settings -> Engines.
  await page.locator('#nav [data-view="settings"]').click();
  await settingsSection(page, 'engines');
  await page.locator('#engine-address').fill(engine.url);
  await page.locator('#engine-add').click();
  await page.locator(`#engine-choices input[data-engine-url="${engine.url}"]:checked`).waitFor();
  // Fields across General and Network & sharing save immediately on change.
  await settingsSection(page, 'general');
  await answered(page, page.locator('#s-nickname').fill('ada').then(() => page.locator('#s-nickname').blur()));
  await settingsSection(page, 'sharing');
  await page.locator('#settings-network-advanced > summary').click();
  await answered(page, page.locator('#s-max_concurrent').fill('2').then(() => page.locator('#s-max_concurrent').blur()));
  await answered(page, page.locator('#s-price_floor').fill('1.5').then(() => page.locator('#s-price_floor').blur()));
  await answered(page, page.locator('#s-price_ceiling').fill('6').then(() => page.locator('#s-price_ceiling').blur()));
  await answered(page, page.locator('#s-moderation_model').fill(engine.model).then(() => page.locator('#s-moderation_model').blur()));
  await answered(page, page.locator('#s-max_price').fill('2.5').then(() => page.locator('#s-max_price').blur()));
  // Credit is typed in credits, thousands separators or k and M allowed, and stored in base units.
  const storedAllowance = (await stateOf(node)).settings.newcomer_credit;
  assert.equal(typedCredits(await page.locator('#s-newcomer_credit').inputValue()), storedAllowance);
  await answered(page, page.locator('#s-newcomer_credit').fill('0.1').then(() => page.locator('#s-newcomer_credit').blur()));
  await answered(page, page.locator('#s-receipt_credit_cap').fill('1,000').then(() => page.locator('#s-receipt_credit_cap').blur()));
  await answered(page, page.locator('#s-newcomer_credit_budget').fill('1.5k').then(() => page.locator('#s-newcomer_credit_budget').blur()));
  // Entry points nobody answers at: the app joins the DHT in earnest and reaches no public server.
  await answered(page, page.locator('#s-dht_bootstrap').fill('127.0.0.1:9\nlocalhost:10').then(() => page.locator('#s-dht_bootstrap').blur()));
  const stored = JSON.parse(await readFile(join(profile, 'settings.json'), 'utf8'));
  assert.deepEqual([stored.engines, stored.nickname, stored.max_concurrent], [[engine.url], 'ada', 2]);
  assert.deepEqual([stored.newcomer_credit, stored.receipt_credit_cap, stored.newcomer_credit_budget], [1000, 10_000_000, 15_000_000]);
  assert.deepEqual([stored.price_floor, stored.price_ceiling, stored.max_price], [1.5, 6, 2.5]);
  assert.deepEqual([stored.nostr_relays, stored.dht_bootstrap, stored.iroh_relays], [[], ['127.0.0.1:9', 'localhost:10'], []]);
  assert.equal(stored.moderation_model, engine.model);
  // What was stored is what the fields show once drawn again from the node.
  await page.locator('#nav [data-view="chat"]').click();
  await page.locator('#nav [data-view="settings"]').click();
  await settingsSection(page, 'sharing');
  assert.equal(typedCredits(await page.locator('#s-newcomer_credit').inputValue()), 1000);
  // Looking licenses up on Hugging Face is on until its owner turns it off, which holds at once.
  assert.equal(stored.license_lookup, true);
  await settingsSection(page, 'general');
  await answered(page, page.locator('#s-license_lookup').uncheck());
  assert.equal((await readJson(join(profile, 'settings.json'))).license_lookup, false);

  // The model the engine serves is listed in Library, with one 3-way Sharing switch per row.
  await page.locator('#nav [data-filter="local"]').click();
  const sharedModels = async () => (await readJson(join(profile, 'settings.json'))).shared_models;
  const choices = async from => (await stateOf(from)).engines[0].models.map(model => [model.share_requested, model.shared]);
  const offered = state => state.engines[0]?.models[0]?.shared;
  const shareSeg = page.locator('#models-tbody [data-share-model]');
  assert.deepEqual([await shareSeg.locator('[data-share-mode="off"]').getAttribute('aria-pressed'), await sharedModels(), await choices(node)], ['true', [], [[false, false]]]);
  await answered(page, shareSeg.locator('[data-share-mode="public"]').click());
  assert.deepEqual(await sharedModels(), [engine.model]);
  await pushedStateWhen(node, offered);
  await answered(page, shareSeg.locator('[data-share-mode="off"]').click());
  assert.deepEqual([await sharedModels(), await choices(node)], [[], [[false, false]]]);
  await answered(page, shareSeg.locator('[data-share-mode="public"]').click());
  await pushedStateWhen(node, offered);
  assert.equal(await shareSeg.locator('[data-share-mode="public"]').getAttribute('aria-pressed'), 'true');
  await page.locator('#models-tbody tr').dblclick();
  await setChatMaxTokens(page, 12);
  await page.locator('#chat-prompt').fill('Once upon a time');
  // Everything the reply's bubble shows on the way to the finished reply.
  await page.evaluate(() => {
    window.shownReplies = new Set();
    new MutationObserver(() => {
      const bubble = document.querySelector('.chat-bubble.assistant');
      if (bubble) window.shownReplies.add(bubble.textContent);
    }).observe(document.querySelector('#chat-messages'), { childList: true, subtree: true });
  });
  await page.locator('#chat-prompt').press('Enter');
  const storedHistory = () => JSON.parse(localStorage.getItem('sidecar_conversations')).conversations[0].messages;
  await page.waitForFunction(() => JSON.parse(localStorage.getItem('sidecar_conversations')).conversations[0].messages[1]?.answered_by, null, { timeout: TIMEOUT_MS });
  const history = await page.evaluate(storedHistory);
  assert.deepEqual(history.map(m => m.role), ['user', 'assistant']);
  // The stored reply is the whole reply: the same text the node gives when asked for it in one piece.
  const whole = await page.evaluate(async () => (await fetch('/v1/chat/completions', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages: [{ role: 'user', content: 'Once upon a time' }], max_tokens: 12 }),
  })).json());
  assert.ok(whole.choices[0].message.content.length > 0);
  assert.equal(history[1].content, whole.choices[0].message.content);
  // It was shown while it was being generated: the bubble held the start of the reply before it held all of it.
  const shown = await page.evaluate(() => [...window.shownReplies]);
  assert.ok(shown.some(text => text.length > 0 && text.length < history[1].content.length && history[1].content.startsWith(text)), JSON.stringify(shown));
  // Who answered is kept with the reply, so it is still there when the history is drawn again.
  const ans = untimed(history[1].answered_by);
  assert.deepEqual(
    { mode: ans.mode, peer: ans.peer, nickname: ans.nickname, price: ans.price, cost: ans.cost, truncated: ans.truncated },
    { mode: 'local', peer: null, nickname: null, price: null, cost: 0, truncated: false },
  );
  assert.ok(ans.completion_tokens > 0);
  assert.equal(history[1].truncated, false);

  // Unticking an engine stops using it at once, and ticking it again brings it back.
  const engineBox = page.locator(`#engine-choices input[data-engine-url="${engine.url}"]`);
  await page.locator('#nav [data-view="settings"]').click();
  await settingsSection(page, 'engines');
  // The engine is at no default address, so once the node has dropped it nothing lists it:
  // the box is clicked, not "unchecked", because it is gone before its new state could be read.
  await engineBox.click();
  await engineBox.waitFor({ state: 'detached' });
  assert.deepEqual(JSON.parse(await readFile(join(profile, 'settings.json'), 'utf8')).engines, []);
  // The engine was never at a default address, so only its own row can bring it back.
  await page.locator('#engine-address').fill(engine.url);
  await page.locator('#engine-add').click();
  await engineBox.and(page.locator(':checked')).waitFor();
  assert.deepEqual(JSON.parse(await readFile(join(profile, 'settings.json'), 'utf8')).engines, [engine.url]);

  // A chosen theme is still in force after the page loads again.
  const theme = () => page.evaluate(() => document.documentElement.dataset.theme ?? 'system');
  const before = await theme();
  await page.locator('#theme-toggle').click();
  const chosen = await theme();
  assert.notEqual(chosen, before);
  await page.reload();
  await page.locator('#theme-toggle[data-theme]').waitFor();
  assert.equal(await theme(), chosen);

  // Bad settings are refused and leave the stored ones alone.
  const beforeRefusal = await readJson(join(profile, 'settings.json'));
  await page.locator('#nav [data-view="settings"]').click();
  await settingsSection(page, 'sharing');
  const adv = page.locator('#settings-network-advanced');
  if (!(await adv.evaluate((el: HTMLDetailsElement) => el.open))) await adv.locator('> summary').click();
  await page.locator('#s-newcomer_credit').fill('0');
  await page.locator('#s-newcomer_credit').blur();
  await page.locator('#settings-status.err').waitFor();
  assert.deepEqual(await readJson(join(profile, 'settings.json')), beforeRefusal);
  assert.equal(await page.evaluate(() => document.activeElement.id), 's-newcomer_credit');

  // A license that forbids sharing takes the choice away: the model is kept from peers and its owner cannot offer it.
  await app.close();
  await writeFile(join(profile, 'licenses.json'), JSON.stringify({ [engine.model]: { license: 'Research only', sharing: 'forbidden' } }));
  const { app: reopenedApp, page: reopened, node: reopenedNode } = await openApp(t, profile);
  await acceptNotice(reopened);
  await reopened.locator('#nav [data-filter="local"]').click();
  await reopened.locator('#models-tbody tr[data-model-id]').waitFor();
  assert.equal(await reopened.locator('#models-tbody [data-share-model]').count(), 0);
  // What the owner chose still stands in the settings, and peers are offered nothing.
  const [{ share_requested, shareable, shared }] = (await stateOf(reopenedNode)).engines[0].models;
  assert.deepEqual([await sharedModels(), share_requested, shareable, shared], [[engine.model], true, false, false]);

  // Quitting closes the node before the process ends: torn down while still running, the
  // connection library aborts, which the system reports to the user as a crash.
  const exited = new Promise(resolve => reopenedApp.process().once('exit', (code, signal) => resolve({ code, signal })));
  await reopenedApp.evaluate(({ app }) => {
    setImmediate(() => app.quit());
  });
  assert.deepEqual(await exited, { code: 0, signal: null });
});

const CONVERSATIONS_KEY = 'sidecar_conversations';
const ANSWERED_HERE = { mode: 'local', peer: null, nickname: null, price: null, cost: 0, truncated: false };
// What a reply might write to run code in the page or lead out of it, and one honest link.
const HOSTILE_REPLY = [
  '<script>window.hostileRan = 1</script>',
  '<img src=x onerror="window.hostileRan = 1">',
  '<a href="javascript:window.hostileRan=1" onclick="window.hostileRan = 1">x</a>',
  '[click](javascript:window.hostileRan=1)',
  '[click](data:text/html,<script>window.hostileRan=1</script>)',
  '```"><img src=x onerror="window.hostileRan = 1">\n</code></pre><script>window.hostileRan = 1</script>\n```',
  '| <svg onload="window.hostileRan = 1"> |\n|---|\n| <iframe srcdoc="<script>parent.hostileRan = 1</script>"></iframe> |',
  '[honest](https://example.com/)',
].join('\n\n');

test('the folder an engine in a container names is mapped to this device\'s in Settings, and the model\'s file is read there until the mapping goes', { timeout: TIMEOUT_MS }, async t => {
  const folder = await realpath(await scratchDir());
  await writtenRad(join(folder, 'flash.rad'), MOE_RAD);
  const engine = await startKeyedEngine(t, '', 'flashnext', '', { root: '/models/flash.rad' });
  const { page, profile, node } = await launchApp(t, { ...ALONE, engines: [engine.url] });
  await acceptNotice(page);
  const facts = async () => (await stateOf(node)).engines[0].models[0].facts;
  // The container's own path is nothing on this device.
  await pushedStateWhen(node, state => state.engines[0]?.models.length === 1);
  assert.equal((await facts()).source, null);

  await page.locator('#nav [data-view="settings"]').click();
  await settingsSection(page, 'engines');
  // Folded until asked for, since most engines never need it.
  await page.locator('#engine-folders-open').click();
  await page.locator('#engine-folder-from').fill('/models');
  await page.locator('#engine-folder-to').fill(folder);
  await answered(page, page.locator('#engine-folder-add').click());
  assert.deepEqual((await readJson(join(profile, 'settings.json'))).engine_paths, { [engine.url]: { '/models': folder } });
  const read = await facts();
  assert.deepEqual([read.format, read.converted_from, read.context_length], ['rad', 'Qwen/Qwen3.8-Flash-Next', MOE_RAD.metadata.n_ctx_train]);

  // A folder that is no full path is refused, and saved nowhere.
  await page.locator('#engine-folder-from').fill('models');
  await page.locator('#engine-folder-to').fill(folder);
  await answered(page, page.locator('#engine-folder-add').click());
  await page.locator('#settings-status.err').waitFor();
  assert.deepEqual((await readJson(join(profile, 'settings.json'))).engine_paths, { [engine.url]: { '/models': folder } });

  // Removing the mapping stops the reading.
  await answered(page, page.locator('#engine-folders [data-unmap-folder="/models"]').click());
  assert.deepEqual((await readJson(join(profile, 'settings.json'))).engine_paths, {});
  assert.equal((await facts()).source, null);
});

test('a model its engine serves under an id of its own is listed and picked by the model its file says it is, and still answers by that id', { timeout: TIMEOUT_MS }, async t => {
  const folder = await realpath(await scratchDir());
  await writtenRad(join(folder, 'flash.rad'), MOE_RAD);
  const engine = await startKeyedEngine(t, '', 'flashnext', '', { root: '/models/flash.rad' });
  const { page, node } = await launchApp(t, { ...ALONE, engines: [engine.url], engine_paths: { [engine.url]: { '/models': folder } } });
  await acceptNotice(page);
  const read = await pushedStateWhen(node, state => state.engines[0]?.models[0]?.facts.converted_from === 'Qwen/Qwen3.8-Flash-Next');
  const [{ model_id }] = read.engines[0].models;

  // The row and the picker lead with the model its container was converted from, and give the engine's id beside it.
  await page.locator('#nav [data-filter="local"]').click();
  const name = await page.locator(`#models-tbody tr[data-model-id="${model_id}"] td.name`).innerText();
  assert.ok(name.startsWith('Qwen3.8-Flash-Next') && name.includes(engine.model), name);
  await page.locator('#nav [data-view="chat"]').click();
  await page.locator('#chat-model').click();
  const option = await page.locator(`#model-menu [data-model-id="${model_id}"]`).innerText();
  assert.ok(option.startsWith('Qwen3.8-Flash-Next') && option.includes(engine.model), option);
  await page.locator(`#model-menu [data-model-id="${model_id}"]`).click();

  // A chat asks for the exact model and its engine answers under its own id, which the API also takes.
  const { body, reply } = await chatIn(page, 'Once upon a time');
  assert.deepEqual([body.model, reply.answered_by.mode, reply.answered_by.model_id, reply.model_name], [model_id, 'local', model_id, engine.model]);
  const byId = await request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: engine.model });
  assert.deepEqual([byId.status, byId.body.sidecar.model_id], [200, model_id]);
});

test('an engine behind a key is added with its key in the settings, and its model is given a size, a price, a source and a quantization of its own', { timeout: TIMEOUT_MS }, async t => {
  const engine = await startKeyedEngine(t, 'tunnel-key', 'remote-model');
  const { page, profile, node } = await launchApp(t, ALONE);
  await acceptNotice(page);

  await page.locator('#nav [data-view="settings"]').click();
  await settingsSection(page, 'engines');
  await page.locator('#engine-address').fill(engine.url);
  await page.locator('#engine-key').fill('tunnel-key');
  await answered(page, page.locator('#engine-add').click());
  // The engine answered only because it was sent its key, which is stored and never sent back.
  const listed = await pushedStateWhen(node, state => state.engines[0]?.models.length === 1);
  assert.deepEqual([listed.engines[0].has_key, await engine.authorizations()], [true, ['Bearer tunnel-key']]);
  const storedKeys = (await readJson(join(profile, 'settings.json'))).engine_keys;
  assert.ok(storedKeys[engine.url].startsWith('enc:v1:') && !storedKeys[engine.url].includes('tunnel-key'));
  assert.ok(!JSON.stringify(await stateOf(node)).includes('tunnel-key'));

  // Its size is unknown, so it starts at the price suggested for such a model, until its owner states the size of its weights.
  await page.locator('#nav [data-filter="local"]').click();
  await page.locator('#models-tbody tr').click();
  await page.locator('#model-tabs [data-tab="pricing"]').click();
  assert.deepEqual((await stateOf(node)).engines[0].models[0].price, suggestedPrice(null));
  await page.locator('#model-size').fill('66');
  await answered(page, page.locator('#model-pane [data-set-size]').click());
  assert.deepEqual((await readJson(join(profile, 'settings.json'))).model_sizes, { 'remote-model': 66e9 });
  const sized = (await stateOf(node)).engines[0].models[0];
  assert.deepEqual([sized.facts.file_bytes, sized.facts.size_stated, sized.price], [66e9, true, suggestedPrice(66e9)]);

  // Or names prices of its own in credits, for a million tokens read and for a million written.
  const storedPrices = async () => (await readJson(join(profile, 'settings.json'))).model_base_prices;
  const postedPrice = async () => (await stateOf(node)).engines[0].models[0].price;
  await page.locator('#model-price-input').fill('9');
  await page.locator('#model-price-output').fill('0.04k');
  await answered(page, page.locator('#model-pane [data-set-price]').click());
  assert.deepEqual(await storedPrices(), { 'remote-model': { input: 90_000, output: 400_000 } });
  assert.deepEqual(await postedPrice(), { input: 90_000, output: 400_000 });
  assert.equal(typedCredits(await page.locator('#model-price-output').inputValue()), 400_000);
  // One left empty is the one the model's size suggests.
  await page.locator('#model-price-input').fill('');
  await answered(page, page.locator('#model-pane [data-set-price]').click());
  assert.deepEqual(await storedPrices(), { 'remote-model': { output: 400_000 } });
  assert.deepEqual(await postedPrice(), { input: suggestedPrice(66e9).input, output: 400_000 });
  // Both empty goes back to the suggested price.
  await page.locator('#model-price-output').fill('');
  await answered(page, page.locator('#model-pane [data-set-price]').click());
  const [model] = (await stateOf(node)).engines[0].models;
  assert.deepEqual([await storedPrices(), model.price, model.suggested_price], [{}, suggestedPrice(66e9), suggestedPrice(66e9)]);
  // A price the node refuses, finer than a base unit, is saved nowhere.
  await page.locator('#model-price-output').fill('0.00001');
  await answered(page, page.locator('#model-pane [data-set-price]').click());
  assert.deepEqual([await storedPrices(), await postedPrice()], [{}, suggestedPrice(66e9)]);

  // Where its weights came from is the owner's statement too, which puts the model in that repository's listing.
  await page.locator('#model-tabs [data-tab="general"]').click();
  const storedSources = async () => (await readJson(join(profile, 'settings.json'))).model_sources ?? {};
  const source = 'Qwen/Qwen3-0.6B';
  await page.locator('#model-source').fill(`https://huggingface.co/${source}`);
  await answered(page, page.locator('#model-pane [data-set-source]').click());
  assert.deepEqual(await storedSources(), {}, 'only a repository id is taken');
  await page.locator('#model-source').fill(source);
  await answered(page, page.locator('#model-pane [data-set-source]').click());
  assert.deepEqual(await storedSources(), { 'remote-model': source });
  const sourced = await pushedStateWhen(node, state => state.engines[0].models[0].facts.source_stated);
  assert.deepEqual([sourced.engines[0].models[0].facts.converted_from, sourced.local_listings[0].listing_id], [source, `hf:${source.toLowerCase()}`]);
  // Emptied, the statement is taken back.
  await page.locator('#model-source').fill('');
  await answered(page, page.locator('#model-pane [data-set-source]').click());
  assert.deepEqual(await storedSources(), {});
  await pushedStateWhen(node, state => state.engines[0].models[0].facts.converted_from === null);

  // Nothing is read of how its weights are quantized either, so its owner states it, from the list the node takes.
  const storedQuantizations = async () => (await readJson(join(profile, 'settings.json'))).model_quantizations ?? {};
  await page.locator('#model-quantization').selectOption('Q4_K_M');
  await answered(page, page.locator('#model-pane [data-set-quantization]').click());
  assert.deepEqual(await storedQuantizations(), { 'remote-model': 'Q4_K_M' });
  const quantized = await pushedStateWhen(node, state => state.engines[0].models[0].facts.quantization_stated);
  assert.deepEqual(quantized.engines[0].models[0].facts.quantization, { label: 'Q4_K_M', bits: 4, scheme: 'int' });
  // The page offers the statement back as it stands, and taking it back leaves nothing stated.
  assert.equal(await page.locator('#model-quantization').inputValue(), 'Q4_K_M');
  await page.locator('#model-quantization').selectOption('');
  await answered(page, page.locator('#model-pane [data-set-quantization]').click());
  assert.deepEqual(await storedQuantizations(), {});
  await pushedStateWhen(node, state => state.engines[0].models[0].facts.quantization === null);
});

test('the desktop app keeps conversations apart, stops a reply on request and draws replies safely', { timeout: TIMEOUT_MS }, async t => {
  // The page leaves sampling to the engine, so the engine is set to sample greedily: the same request gets the same reply.
  const engine = await ENGINES['llama-server'](t, MODEL, { options: GREEDY });
  const { page } = await launchApp(t, { ...ALONE, engines: [engine.url] });
  await acceptNotice(page);
  // Queue the read behind any saves requested by the preceding UI action.
  const store = () => page.evaluate(key => navigator.locks.request(key, () => JSON.parse(localStorage.getItem(key))), CONVERSATIONS_KEY);
  // Resolves once the stored message at that place has the field, which is when its reply has ended that way.
  const storedMessageHas = (conversation, message, field) => page.waitForFunction(
    ([key, c, m, f]) => JSON.parse(localStorage.getItem(key)).conversations[c]?.messages[m]?.[f],
    [CONVERSATIONS_KEY, conversation, message, field], { timeout: TIMEOUT_MS });
  const nextChatRequest = () => page.waitForRequest(request => request.method() === 'POST' && new URL(request.url()).pathname === '/v1/chat/completions');
  const say = async text => {
    const request = nextChatRequest();
    await page.locator('#chat-prompt').fill(text);
    await page.locator('#chat-prompt').press('Enter');
    return (await request).postDataJSON();
  };
  const turn = (role, content) => ({ role, content });

  // The profile as an older version left it: one history, no conversations. It is put in
  // place before the page's own scripts run, once.
  const legacy = [turn('user', 'Hello'), { ...turn('assistant', HOSTILE_REPLY), answered_by: ANSWERED_HERE, truncated: false }];
  await page.addInitScript(([key, history]: [string, any]) => {
    if (sessionStorage.getItem('legacy_profile')) return;
    sessionStorage.setItem('legacy_profile', '1');
    localStorage.removeItem(key);
    localStorage.setItem('mt_chat_history', JSON.stringify(history));
  }, [CONVERSATIONS_KEY, legacy]);
  await page.reload();
  await page.locator('#chat-messages [data-index="1"]').waitFor();
  const carried = await store();
  assert.deepEqual(carried.conversations.map(c => c.messages), [legacy]);
  assert.equal(await page.evaluate(() => localStorage.getItem('mt_chat_history')), null);

  // The hostile reply is on screen as text: nothing in it became an element that loads or
  // runs anything, a handler, or a link to anywhere but the web.
  const drawn = await page.evaluate(() => {
    const elements = [...document.querySelectorAll('#chat-messages *')];
    return {
      active: elements.filter(el => el.matches('script, img, iframe, object, embed, svg, style, form, input, link, meta, base')).map(el => el.outerHTML),
      handlers: elements.flatMap(el => [...el.attributes]).map(attribute => attribute.name).filter(name => name.startsWith('on') || name === 'style' || name === 'srcdoc'),
      links: elements.filter(el => el.matches('a')).map(el => el.href),
      ran: window.hostileRan ?? null,
      text: document.querySelector('#chat-messages [data-index="1"]').textContent,
    };
  });
  assert.deepEqual(drawn.active, []);
  assert.deepEqual([drawn.handlers, drawn.ran, drawn.links], [[], null, ['https://example.com/']]);
  assert.ok(drawn.text.includes('<script>window.hostileRan = 1</script>') && drawn.text.includes('javascript:window.hostileRan=1'), drawn.text);

  // A system prompt goes first in what the page asks the node, ahead of the conversation so far.
  await page.locator('#chat-system-toggle').click();
  await page.locator('#chat-system').fill('Answer in rhyme.');
  await setChatMaxTokens(page, 12);
  const first = await say('Once upon a time');
  assert.deepEqual(first.messages, [turn('system', 'Answer in rhyme.'), turn('user', 'Hello'), turn('assistant', HOSTILE_REPLY), turn('user', 'Once upon a time')]);
  await storedMessageHas(0, 3, 'answered_by');

  // A second conversation starts empty, with no system prompt, and both are still there after a reload.
  await page.locator('#chat-new').click();
  const second = await say('The dog ran');
  assert.deepEqual(second.messages, [turn('user', 'The dog ran')]);
  await storedMessageHas(0, 1, 'answered_by');
  const two = await store();
  const [newer, older] = two.conversations;
  assert.deepEqual(two.conversations.map(c => c.messages.map(m => m.role)), [['user', 'assistant'], ['user', 'assistant', 'user', 'assistant']]);
  assert.deepEqual([two.current, newer.system, older.system], [newer.id, '', 'Answer in rhyme.']);
  assert.deepEqual([newer.model_id, older.model_id], [first.model, first.model]);
  // The name is kept beside the id, which is what lets a conversation follow a model whose id changes.
  assert.deepEqual([newer.model_name, older.model_name], [engine.model, engine.model]);
  await page.reload();
  await page.locator('#chat-messages [data-index="1"]').waitFor();
  assert.deepEqual(await store(), two);
  assert.equal(await page.locator('#chat-messages [data-index]').count(), 2);
  await page.locator(`#conversations [data-id="${older.id}"] [data-act="open"]`).click();
  await page.locator('#chat-messages [data-index="3"]').waitFor();
  assert.equal((await store()).current, older.id);
  assert.equal(await page.locator('#chat-system').inputValue(), 'Answer in rhyme.');

  // A conversation is renamed in place, and deleted only once the page's own question is answered.
  const row = page.locator(`#conversations [data-id="${newer.id}"]`);
  await row.locator('[data-act="rename"]').click();
  await row.locator('input').fill('Dogs');
  await row.locator('input').press('Enter');
  assert.equal((await store()).conversations[0].title, 'Dogs');
  await row.locator('[data-act="confirm"]').click();
  await row.locator('[data-act="keep"]').click();
  assert.equal((await store()).conversations.length, 2);
  await row.locator('[data-act="confirm"]').click();
  await row.locator('[data-act="delete"]').click();
  await row.waitFor({ state: 'detached' });
  assert.deepEqual((await store()).conversations.map(c => c.id), [older.id]);

  // Stop, pressed as soon as the reply starts to show, ends it: what had arrived is kept and marked.
  const engineOrigin = new URL(engine.url).origin;
  const tokensWritten = async () => {
    // The engine adds a reply's tokens to its count when it lets go of the reply.
    for (;;) {
      const slots = await (await fetch(`${engineOrigin}/slots`)).json();
      if (!slots.some(slot => slot.is_processing)) break;
    }
    return Number(/^llamacpp:tokens_predicted_total (\d+)/m.exec(await (await fetch(`${engineOrigin}/metrics`)).text())[1]);
  };
  const LONG_REPLY_TOKENS = 1500;
  await setChatMaxTokens(page, LONG_REPLY_TOKENS);
  await page.evaluate(() => {
    let placeholder = null;
    const observer = new MutationObserver(() => {
      const stop = document.getElementById('chat-stop');
      if (stop.hidden) return;
      const shown = document.querySelector('#chat-messages [data-index="5"]').textContent;
      placeholder ??= shown;
      if (shown === placeholder) return;
      observer.disconnect();
      stop.click();
    });
    observer.observe(document.getElementById('view-chat'), { subtree: true, childList: true, characterData: true, attributes: true });
  });
  const beforeStop = await tokensWritten();
  const long = await say('Tell me a long story');
  await storedMessageHas(0, 5, 'stopped');
  const stopped = (await store()).conversations[0].messages[5];
  assert.deepEqual([stopped.role, stopped.answered_by, stopped.truncated], ['assistant', undefined, undefined]);
  const stoppedTokens = await tokensWritten() - beforeStop;
  // The same question answered in full: the stopped reply is its beginning, and the engine
  // wrote less for it, so hanging up reached the engine and not only the page.
  const whole = await page.evaluate(async body => (await (await fetch('/v1/chat/completions', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  })).json()).choices[0].message.content, { messages: long.messages, max_tokens: LONG_REPLY_TOKENS });
  const wholeTokens = await tokensWritten() - beforeStop - stoppedTokens;
  assert.ok(stopped.content.length > 0 && stopped.content.length < whole.length && whole.startsWith(stopped.content), JSON.stringify(stopped.content));
  assert.ok(stoppedTokens < wholeTokens, `${stoppedTokens} tokens written for the stopped reply, ${wholeTokens} for the whole one`);

  // The conversation can be answered again at once: the last reply is written anew in place...
  await setChatMaxTokens(page, 12);
  const again = nextChatRequest();
  await page.locator('#chat-messages [data-act="regenerate"]').click();
  assert.deepEqual((await again).postDataJSON().messages, long.messages);
  await storedMessageHas(0, 5, 'answered_by');
  const regenerated = (await store()).conversations[0].messages;
  assert.deepEqual([regenerated.length, regenerated[5].stopped], [6, undefined]);
  assert.equal(regenerated[5].content, whole.slice(0, regenerated[5].content.length));

  // ...and the last message can be reworded, which replaces it and its reply.
  await page.locator('#chat-messages [data-act="edit"]').click();
  assert.equal(await page.locator('#chat-prompt').inputValue(), 'Tell me a long story');
  const reworded = await say('Tell me a short story');
  assert.deepEqual(reworded.messages, [...long.messages.slice(0, -1), turn('user', 'Tell me a short story')]);
  await storedMessageHas(0, 5, 'answered_by');
  assert.deepEqual((await store()).conversations[0].messages.map(m => m.role), ['user', 'assistant', 'user', 'assistant', 'user', 'assistant']);
});

// A thinking model's GGUF file (Qwen3-0.6B), for llama-server.
const THINKING_MODEL = process.env.SIDECAR_THINKING_MODEL;

test('a thinking model shows its reasoning apart from its answer, and a reply that was all thinking says so and is retried without thinking', { timeout: TIMEOUT_MS, skip: !THINKING_MODEL && 'set SIDECAR_THINKING_MODEL to a thinking model\'s GGUF file' }, async t => {
  const engine = await ENGINES['llama-server'](t, THINKING_MODEL, { options: ['--jinja', '--reasoning-format', 'deepseek'] });
  const { page } = await launchApp(t, { ...ALONE, engines: [engine.url] });
  await acceptNotice(page);
  const replyStored = () => page.waitForFunction(key => {
    const reply = JSON.parse(localStorage.getItem(key)).conversations[0].messages[1];
    return reply?.answered_by ? reply : null;
  }, CONVERSATIONS_KEY, { timeout: TIMEOUT_MS }).then(handle => handle.jsonValue());
  const nextChatRequest = () => page.waitForRequest(request => request.method() === 'POST' && new URL(request.url()).pathname === '/v1/chat/completions');

  // Too few tokens for the model to finish thinking: the reply says so instead of showing nothing.
  await setChatMaxTokens(page, 32);
  await page.locator('#chat-prompt').fill('Write a haiku about a motorcycle sidecar.');
  await page.locator('#chat-prompt').press('Enter');
  const spent = await replyStored();
  assert.deepEqual([spent.content, spent.finish_reason, spent.reasoning.length > 0], ['', 'length', true]);
  const reply = page.locator('#chat-messages .chat-message.assistant');
  assert.equal(await reply.locator('.chat-thinking').isVisible(), true);
  assert.equal(await reply.locator('.chat-thinking').getAttribute('open'), null, 'the reasoning starts folded away');
  assert.equal(await reply.locator('.chat-thinking-text').textContent(), spent.reasoning);
  assert.match(await reply.locator('.chat-bubble').textContent(), /used all 32 tokens thinking/);

  // One click asks again with thinking off, and the reply that was all thinking is not sent back.
  const retried = nextChatRequest();
  await reply.locator('[data-act="retry-without-thinking"]').click();
  const asked = (await retried).postDataJSON();
  assert.deepEqual([asked.reasoning_effort, asked.messages.map(message => message.role)], ['none', ['user']]);
  const answered = await replyStored();
  assert.ok(answered.content.trim().length > 0, JSON.stringify(answered));
  assert.equal(answered.reasoning, '');
  assert.doesNotMatch(await reply.locator('.chat-bubble').textContent(), /No text in this reply|tokens thinking/);
  assert.equal(await page.locator('#chat-thinking').isChecked(), false, 'the conversation keeps thinking off');
});

test('a first run walks from no engine to choosing what to share, and the models list sorts, shows what needs attention and keeps the columns its viewer chose', { timeout: TIMEOUT_MS }, async t => {
  // Two models: the fixture, which declares no license, and the same weights in a file that declares one that allows sharing.
  const permissive = await rewrittenGguf(MODEL, join(await scratchDir(), 'permissive.gguf'), { 'general.license': 'apache-2.0' });
  const [silent, open] = await Promise.all([ENGINES['llama-server'](t, MODEL, { alias: 'silent-stories' } as any), ENGINES['llama-server'](t, permissive, { alias: 'open-stories' } as any)]);
  const { page, profile, node } = await launchApp(t, ALONE);
  await acceptNotice(page);
  const stored = () => readJson(join(profile, 'settings.json'));

  // With no engine nothing can answer: the empty chat shows the 1-click Quick-Start and offers no sample prompts yet.
  await page.locator('.quickstart-wrap').waitFor();
  assert.equal(await page.locator('.sample-prompt').count(), 0);
  await page.locator('#nav [data-view="settings"]').click();
  await settingsSection(page, 'engines');
  for (const engine of [silent, open]) {
    await page.locator('#engine-address').fill(engine.url);
    await answered(page, page.locator('#engine-add').click());
  }
  await pushedStateWhen(node, state => state.engines.flatMap(engine => engine.models).length === 2);

  // Sample prompts are offered now that models can answer, and nothing is shared until the owner shares in Library.
  await page.locator('#nav [data-view="chat"]').click();
  await page.locator('.sample-prompt').first().waitFor();
  assert.deepEqual((await stored()).shared_models, []);
  await page.locator('#nav [data-filter="local"]').click();
  await answered(page, page.locator('#models-tbody [data-share-model="open-stories"] [data-share-mode="public"]').click());
  assert.deepEqual((await stored()).shared_models, ['open-stories']);

  // New models can be shared as their licenses allow, which the owner turns on in Settings.
  await page.locator('#nav [data-view="settings"]').click();
  await settingsSection(page, 'sharing');
  await answered(page, page.locator('#s-share_new_models').check());
  assert.equal((await stored()).share_new_models, true);

  assert.equal((await request(node, 'POST', '/api/groups', { name: 'Team' })).status, 200);
  // Shared with no known license, a model needs its owner's attention, and the filter chip shows it alone.
  await page.locator('#nav [data-filter="local"]').click();
  const idOf = async name => (await stateOf(node)).engines.flatMap(engine => engine.models).find(model => model.name === name).model_id;
  await answered(page, page.locator('#models-tbody [data-share-model="silent-stories"] [data-share-mode="swarms"]').click());
  assert.deepEqual((await stored()).shared_models, ['open-stories']);
  await pushedStateWhen(node, state => state.groups.some(group => group.shared_models.includes('silent-stories')));
  await page.locator('#model-filters [data-filter="attention"]').click();
  const rows = () => page.locator('#models-tbody tr[data-model-id]').evaluateAll(found => found.map(row => row.dataset.modelId));
  const unknownTerms = await idOf('silent-stories');
  await page.waitForFunction(id => [...document.querySelectorAll<HTMLElement>('#models-tbody tr[data-model-id]')].map(row => row.dataset.modelId).join() === id, unknownTerms);

  // A header sorts the list by its column, and a second click turns the order round.
  await page.locator('#nav [data-filter="local"]').click();
  const byName = [await idOf('open-stories'), await idOf('silent-stories')];
  await page.locator('#models-head [data-sort="name"]').click();
  assert.deepEqual(await rows(), byName);
  await page.locator('#models-head [data-sort="name"]').click();
  assert.deepEqual(await rows(), [...byName].reverse());
  // Its context menu, from the pointer or the keyboard, chooses the columns shown.
  await page.locator('#models-head [data-sort="size"]').click({ button: 'right' });
  await page.locator('#column-menu [data-column="size"]').uncheck();
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('#models-head [data-sort="size"]').count(), 0);
  await page.locator('#models-head [data-sort="name"]').focus();
  await page.keyboard.press('Shift+F10');
  await page.locator('#column-menu [data-column="format"]').check();
  await page.keyboard.press('Escape');
  // Closed, the menu gives the keyboard back to the header it was opened from.
  assert.equal(await page.evaluate(() => (document.activeElement as HTMLElement).dataset.sort), 'name');
  // Both choices are this viewer's and outlast the page.
  await page.reload();
  await acceptNotice(page);
  await page.locator('#nav [data-filter="local"]').click();
  await page.locator('#models-tbody tr[data-model-id]').first().waitFor();
  assert.deepEqual([await page.locator('#models-head [data-sort="size"]').count(), await page.locator('#models-head [data-sort="format"]').count()], [0, 1]);
  assert.deepEqual(await rows(), [...byName].reverse());
});

test('a chat refused for lack of credit offers a reply that fits, which a peer answers, and the status bar says what this node can spend', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  // A provider that gives newcomers little credit, at a pinned price.
  const allowance = 300;
  const provider = await startNode(t, { ...swarm, ...sharing(engine), price_floor: 1, price_ceiling: 1, spot_check_every: 0, newcomer_credit: allowance, idle_seeding: false, nickname: 'provider' });
  const { page, node } = await launchApp(t, { ...swarm, max_price: TOKEN_MAX_PRICE, spot_check_every: 0 });
  await acceptNotice(page);
  const told = await pushedStateWhen(node, state => state.network_models.length > 0 && state.peers[0]?.credit_to_spend === allowance);
  assert.equal(told.peers[0].peer_id, provider.sidecar.peerId);
  // What the node can spend is the credit its peers say they extend to it.
  await page.locator(`#ratio[data-spendable="${allowance}"]`).waitFor();

  const nextChatRequest = () => page.waitForRequest(request => request.method() === 'POST' && new URL(request.url()).pathname === '/v1/chat/completions');
  await setChatMaxTokens(page, 2 * allowance);
  await page.locator('#chat-prompt').fill('Once upon a time');
  await page.locator('#chat-prompt').press('Enter');
  const retry = page.locator('#chat-messages [data-act="retry-shorter"]');
  await retry.waitFor({ timeout: TIMEOUT_MS });
  await page.locator('#chat-messages [data-act="earn-credit"]').waitFor();

  // Choosing public models to earn credit must leave an existing private grant alone.
  const file = await rewrittenGguf(MODEL, join(await scratchDir(), 'private.gguf'), { 'general.license': 'apache-2.0' });
  const local = await startKeyedEngine(t, '', 'private', file);
  assert.equal((await request(node, 'PUT', '/api/settings', { engines: [local.url] })).status, 200);
  const created = await request(node, 'POST', '/api/groups', { name: 'Team' });
  const { group_id } = created.body.groups[0];
  assert.equal((await request(node, 'PUT', '/api/groups/models', { group_id, shared_models: [local.model] })).status, 200);
  await pushedStateWhen(node, state => state.engines[0].models.some(model => model.shared));
  await page.locator('#chat-messages [data-act="earn-credit"]').click();
  await page.locator('#earn-share').click();
  await answered(page, page.locator('#share-confirm').click());
  const after = await stateOf(node);
  assert.deepEqual(after.settings.shared_models, []);
  assert.deepEqual(after.groups[0].shared_models, [local.model]);


  // The retry asks for a reply the credit holds, and the peer answers it.
  const retried = nextChatRequest();
  await retry.click();
  const asked = (await retried).postDataJSON();
  assert.ok(asked.max_tokens > 0 && asked.max_tokens < 2 * allowance, `retried with ${asked.max_tokens} tokens`);
  const reply = await page.waitForFunction(key => {
    const last = JSON.parse(localStorage.getItem(key)).conversations[0].messages.at(-1);
    return last?.answered_by ? last : null;
  }, CONVERSATIONS_KEY, { timeout: TIMEOUT_MS }).then(handle => handle.jsonValue());
  assert.deepEqual([reply.role, reply.answered_by.peer], ['assistant', provider.sidecar.peerId]);
  // What it cost comes off what the node can spend.
  await page.locator(`#ratio[data-spendable="${allowance - reply.answered_by.cost}"]`).waitFor({ timeout: TIMEOUT_MS });

  // The Peers view shows how the provider is reached and its bottom inspector lists the models it offers.
  const { connection } = (await stateOf(node)).peers[0];
  assert.equal(connection.kind, 'direct');
  await page.locator('#nav [data-view="peers"]').click();
  const peerRow = page.locator(`#peers-tbody [data-peer-id="${provider.sidecar.peerId}"]`);
  await peerRow.locator(`[data-connection="direct"][title="${connection.address}"]`).waitFor();
  await peerRow.click();
  await page.locator('#peer-tabs [data-tab="models"]').click();
  await page.locator('#peer-pane [data-peer-chat]').first().waitFor();
});

test('a price its owner types in credits on a provider\'s page is what a peer\'s chat is billed at, and the reply and status bar say it in credits', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const providerDir = await scratchDir();
  const provider = await startNode(t, { ...pinned(relay), engines: [engine.url], ...publicly(engine) }, providerDir);
  // The provider's owner sets the price on its own page, in credits per million tokens read and written.
  const ownerApp = await electron.launch({ args: [join(ROOT, 'tests/support/page-window.ts'), provider.url] });
  t.after(() => ownerApp.close());
  const owner = await ownerApp.firstWindow();
  await acceptNotice(owner);
  await owner.locator('#nav [data-filter="local"]').click();
  await owner.locator('#models-tbody tr[data-model-id]').click();
  await owner.locator('#model-tabs [data-tab="pricing"]').click();
  await owner.locator('#model-price-input').fill('25.5');
  await owner.locator('#model-price-output').fill('150');
  await answered(owner, owner.locator('#model-pane [data-set-price]').click());
  const price = { input: 255_000, output: 1_500_000 };
  // Typed in credits, kept in base units, 10,000 to a credit.
  assert.deepEqual((await readJson(join(providerDir, 'settings.json'))).model_base_prices, { [engine.model]: price });

  const { page, node } = await launchApp(t, { ...pinned(relay), max_price: TOKEN_MAX_PRICE });
  await acceptNotice(page);
  await pushedStateWhen(node, state => isDeepStrictEqual(state.network_models.find(model => model.model_id === MODEL_ID)?.price, price));
  await setChatMaxTokens(page, 12);
  const { reply } = await chatIn(page, 'Once upon a time');
  assert.deepEqual([reply.answered_by.peer, reply.answered_by.price], [idOf(provider), price]);
  // The provider booked exactly what the reply says it cost, which is credits alone: no figure of it is money.
  const { cost } = reply.answered_by;
  await stateWhen(provider, state => state.totals.served === cost);
  assert.ok(cost > 0 && cost < 100, `${cost} base units of credit for a short chat`);
  assert.ok(!Object.hasOwn(reply.answered_by, 'cost_usd'));
  // The reply line and the status bar give that figure in credits, and no amount on the page is in dollars.
  await page.locator('#chat-messages .chat-note[data-tone="peer"]', { hasText: `${formatCredits(cost)} credit` }).waitFor();
  await page.waitForFunction(spent => document.querySelector<HTMLElement>('#ratio').dataset.spent === spent, formatCredits(cost));
  assert.ok(!(await page.locator('body').innerText()).includes('$'));
});

test('a shared model whose license does not clearly allow public sharing stays off the public network until its owner ticks the override, and goes off again when unticked', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const { page, profile, node } = await launchApp(t, { ...ALONE, engines: [engine.url], shared_models: [engine.model] });
  await acceptNotice(page);
  const overridden = async () => (await readJson(join(profile, 'settings.json'))).public_override ?? [];
  const ownModel = state => state.engines.flatMap(listed => listed.models).find(model => model.name === engine.model);
  // The fixture declares no license: shared, it is offered to nobody on the public network.
  await pushedStateWhen(node, state => ownModel(state)?.share_requested);
  assert.deepEqual([ownModel(await stateOf(node)).shared_publicly, await overridden()], [false, []]);

  await page.locator('#nav [data-filter="local"]').click();
  await page.locator('#models-tbody tr[data-model-id]').click();
  const control = page.locator(`#model-pane [data-public-override="${engine.model}"]`);
  assert.equal(await control.isChecked(), false);
  await answered(page, control.check());
  assert.deepEqual(await overridden(), [engine.model]);
  await pushedStateWhen(node, state => ownModel(state).shared_publicly);

  // Taken back, it leaves the public network, and the model stays shared with whoever else it was.
  await answered(page, page.locator(`#model-pane [data-public-override="${engine.model}"]`).uncheck());
  assert.deepEqual(await overridden(), []);
  const after = await pushedStateWhen(node, state => !ownModel(state).shared_publicly);
  assert.equal(ownModel(after).share_requested, true);
});

// Sends `text` in the open conversation, and resolves to what the page asked the node and the reply it stored.
async function chatIn(page, text) {
  const length = await page.evaluate(key => {
    const store = JSON.parse(localStorage.getItem(key));
    return store.conversations.find(conversation => conversation.id === store.current).messages.length;
  }, CONVERSATIONS_KEY);
  const asked = page.waitForRequest(request => request.method() === 'POST' && new URL(request.url()).pathname === '/v1/chat/completions');
  await page.locator('#chat-prompt').fill(text);
  await page.locator('#chat-prompt').press('Enter');
  const body = (await asked).postDataJSON();
  // Resolves once the reply, or the notice in its place, has ended and is stored.
  const reply = await page.waitForFunction(([key, before]) => {
    const store = JSON.parse(localStorage.getItem(key));
    const { messages } = store.conversations.find(conversation => conversation.id === store.current);
    const last = messages.at(-1);
    return messages.length === before + 2 && (last.answered_by || last.role === 'error') ? last : null;
  }, [CONVERSATIONS_KEY, length], { timeout: TIMEOUT_MS }).then(handle => handle.jsonValue());
  return { body, reply };
}

test('a conversation\'s route sends its chats to the cheaper of two providers where the balanced order picks the other, and the route outlasts a reload', { timeout: TIMEOUT_MS }, async t => {
  const [cheapEngine, dearEngine, relay] = await Promise.all([ENGINES['llama-server'](t), ENGINES['llama-server'](t), startRelay(t)]);
  const serving = (engine, price) => startNode(t, { ...pinned(relay), ...sharing(engine), model_base_prices: { [engine.model]: price } });
  const [cheap, dear] = await Promise.all([serving(cheapEngine, TOKEN_PRICE), serving(dearEngine, postedPrice(TOKEN_PRICE, 2))]);
  const { page, node } = await launchApp(t, { ...pinned(relay), max_price: TOKEN_MAX_PRICE });
  await acceptNotice(page);
  await pushedStateWhen(node, state => state.network_models.some(model => model.model_id === MODEL_ID && model.peers === 2));
  // A full record of answers makes the dearer provider the balanced choice over an untried one.
  for (let i = 0; i < RECENT_REQUESTS; i++) {
    const answer = await request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, provider: { only: [idOf(dear)] } });
    assert.equal(answer.status, 200, JSON.stringify(answer.body));
  }

  await setChatMaxTokens(page, 12);
  const balanced = await chatIn(page, 'Once upon a time');
  assert.deepEqual([balanced.body.provider, balanced.reply.answered_by.peer], [undefined, idOf(dear)]);
  await page.locator('#chat-route').selectOption('price');
  const cheapest = await chatIn(page, 'The dog ran');
  assert.deepEqual([cheapest.body.provider, cheapest.reply.answered_by.peer], [{ sort: 'price' }, idOf(cheap)]);
  // The conversation keeps its route: after a reload it still asks for the cheapest.
  await page.reload();
  await acceptNotice(page);
  await page.locator('#chat-route:not([disabled])').waitFor();
  await setChatMaxTokens(page, 12);
  const again = await chatIn(page, 'The cat sat');
  assert.equal(again.reply.role, 'assistant', again.reply.content);
  assert.deepEqual([again.body.provider, again.reply.answered_by.peer], [{ sort: 'price' }, idOf(cheap)]);
});

// The repository the copies below declare they were converted from, written in a case of its own.
const SOURCE_REPO = 'Karpathy/TinyLlamas';

test('a listing of two copies is one row whose chat is answered and billed as the copy the least precision chosen allows, and copies on this device group under one row, each shared by itself', { timeout: TIMEOUT_MS }, async t => {
  const dir = await scratchDir();
  const source = { 'general.source.repo_url': `https://huggingface.co/${SOURCE_REPO}` };
  await promisify(execFile)('llama-quantize', [MODEL, join(dir, 'q8-bare.gguf'), 'Q8_0']);
  const [fullCopy, q8Copy] = await Promise.all([
    rewrittenGguf(MODEL, join(dir, 'full.gguf'), { ...source, 'general.license': 'apache-2.0' }), rewrittenGguf(join(dir, 'q8-bare.gguf'), join(dir, 'q8.gguf'), source),
  ]);
  const [fullEngine, q8Engine, relay] = await Promise.all([
    ENGINES['llama-server'](t, fullCopy, { alias: 'full' } as any), ENGINES['llama-server'](t, q8Copy, { alias: 'q8' } as any), startRelay(t),
  ]);
  // The less precise copy is the cheaper: a chat held to no least precision would go to it.
  const [full] = await Promise.all([
    startNode(t, { ...pinned(relay), ...sharing(fullEngine), model_base_prices: { full: postedPrice(TOKEN_PRICE, 2) } }),
    startNode(t, { ...pinned(relay), ...sharing(q8Engine) }),
  ]);
  const { page, profile, node } = await launchApp(t, { ...pinned(relay), max_price: TOKEN_MAX_PRICE });
  await acceptNotice(page);
  const [fullId, q8Id] = await Promise.all([fullCopy, q8Copy].map(async path => modelIdOf({ kind: 'sha256', value: await sha256OfFile(path) })));
  const listingId = `hf:${SOURCE_REPO.toLowerCase()}`;
  const listed = await pushedStateWhen(node, state => state.network_listings.some(listing => listing.listing_id === listingId && listing.copies.length === 2));
  assert.equal(listed.network_listings.find(listing => listing.listing_id === listingId).base, SOURCE_REPO);
  const fullBits = listed.network_listings.find(listing => listing.listing_id === listingId).copies.find(copy => copy.model_id === fullId).bits_per_weight;
  const rows = () => page.locator('#models-tbody tr[data-key]').evaluateAll(found => found.map(row => row.dataset.listingId ?? row.dataset.modelId));

  // On the network the two copies are one row, and its providers are offered at a least precision.
  await page.locator('#nav [data-filter="network"]').click();
  await page.locator(`#models-tbody [data-listing-id="${listingId}"]`).click();
  assert.deepEqual(await rows(), [listingId]);
  // Its details link to the repository as its copies write it.
  await page.locator('#model-tabs [data-tab="general"]').click();
  await page.locator(`#model-pane a[href="https://huggingface.co/${SOURCE_REPO}"]`).waitFor();
  await page.locator('#model-tabs [data-tab="providers"]').click();
  await page.locator('#least-bits').selectOption(String(fullBits));
  await page.locator('#chat-selected').click();
  await setChatMaxTokens(page, 12);
  const { body, reply } = await chatIn(page, 'Once upon a time');
  assert.deepEqual([body.model, body.sidecar], [listingId, { min_bits_per_weight: fullBits }]);
  assert.deepEqual([reply.answered_by.model_id, reply.answered_by.peer], [fullId, idOf(full)]);
  // It was billed and receipted as that exact copy.
  await pushedStateWhen(node, state => state.activity.rows.some(row => row.model_id === fullId && row.used === reply.answered_by.cost));

  // Once this device holds both copies they are one row of its own, opened from the keyboard,
  // and each copy is shared by itself or with the other from the listing's row.
  assert.equal((await request(node, 'PUT', '/api/settings', { engines: [fullEngine.url, q8Engine.url] })).status, 200);
  await pushedStateWhen(node, state => state.local_listings.some(listing => listing.listing_id === listingId && listing.copies.length === 2 && listing.copies.every(copy => copy.verified)));
  await page.locator('#nav [data-filter="local"]').click();
  await page.locator(`#models-tbody [data-listing-id="${listingId}"]`).waitFor();
  assert.deepEqual(await rows(), [listingId]);
  await page.locator('#models-tbody [data-expand]').focus();
  await page.keyboard.press('Enter');
  await page.locator('#models-tbody tr[data-parent]').nth(1).waitFor();
  assert.deepEqual((await rows()).sort(), [listingId, fullId, q8Id].sort());
  const sharedModels = async () => (await readJson(join(profile, 'settings.json'))).shared_models;
  await answered(page, page.locator('#models-tbody [data-share-model="q8"] [data-share-mode="public"]').click());
  assert.deepEqual(await sharedModels(), ['q8']);
  assert.equal(await page.locator('#models-tbody [data-share-model="full"] [data-share-mode="off"]').getAttribute('aria-pressed'), 'true');
  await answered(page, page.locator('#models-tbody [data-share-group]').check());
  assert.deepEqual((await sharedModels()).sort(), ['full', 'q8']);

  // A mixed listing's bulk action must leave private grants alone and skip unclear licenses.
  const listing = page.locator('#models-tbody [data-share-group]');
  await answered(page, listing.uncheck());
  const created = await request(node, 'POST', '/api/groups', { name: 'Private' });
  assert.equal(created.status, 200);
  const privateCopy = page.locator('#models-tbody [data-share-model="q8"] [data-share-mode="swarms"]');
  await Promise.all([page.waitForResponse(response => response.url().endsWith('/api/groups/models')), privateCopy.click()]);
  await answered(page, listing.check());
  assert.deepEqual(await sharedModels(), ['full']);
  assert.deepEqual((await stateOf(node)).groups[0].shared_models, ['q8']);
  await answered(page, page.locator('#models-tbody [data-share-model="full"] [data-share-mode="off"]').click());
  await page.locator(`#models-tbody [data-listing-id="${listingId}"]`).click();
  await answered(page, page.locator('#models-tbody').press('Space'));
  assert.deepEqual(await sharedModels(), ['full']);
  assert.deepEqual((await stateOf(node)).groups[0].shared_models, ['q8']);
  await Promise.all([page.waitForResponse(response => response.url().endsWith('/api/groups/models')), listing.uncheck()]);
  await page.locator(`#models-tbody [data-listing-id="${listingId}"]`).click({ button: 'right' });
  await answered(page, page.locator('[data-row-act="toggle-share"]').click());
  assert.deepEqual(await sharedModels(), ['full']);
  assert.deepEqual((await stateOf(node)).settings.public_override, []);
  assert.equal(await listing.isDisabled(), true);
});

// Resolves once the network rows shown in Models are exactly the entries `ids`, in that order.
const networkEntriesAre = (page, ids) => page.waitForFunction(
  expected => JSON.stringify([...document.querySelectorAll<HTMLElement>('#models-tbody tr[data-entry]')].map(row => row.dataset.entry)) === JSON.stringify(expected), ids,
);

test('Models → On the network finds a model by search, filter and sort, inspects its providers and API snippet, and starts a chat with it that its provider answers', { timeout: TIMEOUT_MS }, async t => {
  // Two providers of two models: the fixture, known by its weights, and a model behind an engine
  // that names nothing but itself, at twice the price.
  const tunnelModel = 'tunnel-stories';
  const [fileEngine, nameEngine, relay] = await Promise.all([ENGINES['llama-server'](t), startKeyedEngine(t, '', tunnelModel), startRelay(t)]);
  const [, dear] = await Promise.all([
    startNode(t, { ...pinned(relay), ...sharing(fileEngine), nickname: 'storyteller' }),
    startNode(t, { ...pinned(relay), ...sharing(nameEngine), model_base_prices: { [tunnelModel]: postedPrice(TOKEN_PRICE, 2) }, nickname: 'tunnel keeper' }),
  ]);
  const { page, node } = await launchApp(t, { ...pinned(relay), max_price: TOKEN_MAX_PRICE });
  await acceptNotice(page);
  const met = await pushedStateWhen(node, state => state.network_models.length === 2);
  const tunnelId = met.network_models.find(model => model.name === tunnelModel).model_id;

  await page.locator('#nav [data-filter="network"]').click();
  await page.locator('#explore-sorts [data-sort="cheapest"]').click();
  await networkEntriesAre(page, [MODEL_ID, tunnelId]);
  // Each filter leaves the one model that meets it, and clearing it brings the other back.
  await page.locator('#explore-verified').check();
  await networkEntriesAre(page, [MODEL_ID]);
  await page.locator('#explore-verified').uncheck();
  await page.locator('#network-filters [data-pop="pop-price"]').click();
  await page.locator('#explore-price').fill(String(TOKEN_PRICE.output));
  await networkEntriesAre(page, [MODEL_ID]);
  await page.locator('#explore-price').fill(String(postedPrice(TOKEN_PRICE, 2).output));
  await networkEntriesAre(page, [MODEL_ID, tunnelId]);
  await page.locator('#network-filters [data-pop="pop-license"]').click();
  await page.locator('#explore-unknown').uncheck();
  await networkEntriesAre(page, []);
  await page.locator('#explore-unknown').check();
  // By quantization level, as a request names it: the fixture's header says 32-bit floats, and nothing says what the other is.
  await page.locator('#network-filters [data-pop="pop-quant"]').click();
  await page.locator('#explore-quantizations [data-quantization="fp32"]').check();
  await networkEntriesAre(page, [MODEL_ID]);
  await page.locator('#explore-quantizations [data-quantization="fp32"]').uncheck();
  await page.locator('#explore-quantizations [data-quantization="unknown"]').check();
  await networkEntriesAre(page, [tunnelId]);
  await page.locator('#explore-quantizations [data-quantization="unknown"]').uncheck();
  await page.keyboard.press('Escape');
  // A provider is found by its nickname via the toolbar quick-filter.
  await page.locator('#list-search').fill('tunnel keeper');
  await networkEntriesAre(page, [tunnelId]);

  // Selecting the row inspects its provider and the API snippet in the bottom pane, and right-click offers actions.
  const tunnelRow = page.locator(`#models-tbody tr[data-entry="${tunnelId}"]`);
  await tunnelRow.click();
  await page.locator('#model-tabs [data-tab="providers"]').click();
  await page.locator(`#model-pane tr[data-peer-id="${idOf(dear)}"]`).waitFor();
  await page.locator('#model-tabs [data-tab="api"]').click();
  const snippet = await page.locator('#model-api-snippet').textContent();
  assert.ok(snippet.includes(JSON.stringify(`${node.url}/v1`)) && snippet.includes(JSON.stringify(tunnelId)), snippet);

  // Starting a chat from the row context menu opens a conversation with it, which its provider answers.
  await tunnelRow.click({ button: 'right' });
  await page.locator('#row-menu [data-row-act="chat"]').click();
  await setChatMaxTokens(page, 12);
  const { body, reply } = await chatIn(page, 'Once upon a time');
  assert.equal(body.model, tunnelId);
  assert.equal(reply.answered_by.peer, idOf(dear), JSON.stringify(reply));

  // Back in On the network, clearing the search and sorting by Popular puts the answered model first.
  await pushedStateWhen(node, state => state.network_models.some(model => model.model_id === tunnelId && model.answered > 0));
  await page.locator('#nav [data-filter="network"]').click();
  await page.locator('#list-search').fill('');
  await page.locator('#explore-sorts [data-sort="popular"]').click();
  await networkEntriesAre(page, [tunnelId, MODEL_ID]);
});

test('the app lives on without its window, admits one instance per profile, follows stored sharing rules and quits cleanly from the menu', { timeout: TIMEOUT_MS }, async t => {
  const stored = { ...ALONE, share_when_idle: true, idle_minutes: NEVER_IDLE_MINUTES, auto_update: false };
  const { app, profile, node } = await launchApp(t, stored);

  // Run from source there is nothing to update and no app to register at login, and the page is told so.
  const { version } = await readJson(join(ROOT, 'package.json'));
  const launched = await stateOf(node);
  assert.deepEqual(launched.shell, { version, can_start_at_login: false, updates: { status: 'disabled', version: null } });
  // The rule stored before launch is in force from the start; the owner's switch overrides it and gives way again.
  assert.deepEqual(launched.sharing, { status: SHARING.WAITING_FOR_IDLE, override: null });
  await choose(app, 'toggle-sharing');
  assert.deepEqual((await stateOf(node)).sharing, { status: SHARING.ACTIVE, override: SHARING.ACTIVE });
  await choose(app, 'toggle-sharing');
  assert.deepEqual((await stateOf(node)).sharing, { status: SHARING.WAITING_FOR_IDLE, override: null });

  // Closing the window hides it: the node keeps answering, and the window comes back.
  await closeWindow(app);
  assert.deepEqual(await windowsVisible(app), [false]);
  assert.equal((await stateOf(node)).peer_id, launched.peer_id);
  await choose(app, 'open');
  assert.deepEqual(await windowsVisible(app), [true]);

  // A second launch on the same profile ends at once and brings the first one's window back.
  await closeWindow(app);
  // The listener is in place before the second launch starts, so its knock cannot come first.
  await app.evaluate(({ app, BrowserWindow }) => {
    (globalThis as any).visibleOnceAsked = new Promise(resolve => {
      app.once('second-instance', () => resolve(BrowserWindow.getAllWindows().map(window => window.isVisible())));
    });
  });
  const second = spawn(electronBinary as unknown as string, [ROOT, `--user-data-dir=${profile}`], { env: APP_ENV, stdio: 'ignore' });
  assert.deepEqual(await once(second, 'exit'), [0, null]);
  assert.deepEqual(await app.evaluate(() => (globalThis as any).visibleOnceAsked), [true]);
  assert.equal((await stateOf(node)).peer_id, launched.peer_id);

  assert.deepEqual(await quitFromMenu(app), { code: 0, signal: null });
});

test('peers are turned away as busy while sharing is paused or waiting for the owner to be away, and the owner\'s own chats go on', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const { app, page, profile, node: provider } = await launchApp(t, { ...swarm, ...sharing(engine) });
  const consumer = await startNode(t, swarm);
  await stateWhen(consumer, state => state.network_models.length > 0);

  const askPeer = () => request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID });
  const askOwnEngine = () => request(provider, 'POST', '/v1/chat/completions', { ...CHAT, mode: 'local' });
  const postedPrice = async () => (await stateOf(provider)).engines[0].models[0].price;
  // The consumer knows no other peer, so a busy refusal is all it gets, and its API says 503.
  const assertHeldOff = async () => {
    const price = await postedPrice();
    assert.equal((await askPeer()).status, 503);
    assert.equal((await askOwnEngine()).body.sidecar.mode, 'local');
    // Turning peers away by choice is not demand, and must not raise the price.
    assert.deepEqual(await postedPrice(), price);
  };
  const assertServed = async () => {
    const reply = await askPeer();
    assert.equal(reply.status, 200, JSON.stringify(reply.body));
    assert.equal(reply.body.sidecar.mode, 'p2p');
  };

  await assertServed();
  await choose(app, 'toggle-sharing');
  assert.equal((await stateOf(provider)).sharing.status, SHARING.PAUSED);
  await assertHeldOff();
  await choose(app, 'toggle-sharing');
  await assertServed();

  // The toolbar Pause button toggles sharing from inside the window too.
  await acceptNotice(page);
  await page.locator('#toggle-sharing').click();
  await page.locator(`#sharing-state[data-state="${SHARING.PAUSED}"]`).waitFor();
  await assertHeldOff();
  await page.locator('#toggle-sharing').click();
  await page.locator(`#sharing-state[data-state="${SHARING.ACTIVE}"]`).waitFor();
  await assertServed();

  // The idle rule, set in the page. The app reads the machine's real idle time; only the
  // threshold is chosen here, once out of reach and once already met.
  const statusShown = status => page.locator(`#sharing-state[data-state="${status}"]`).waitFor();
  await page.locator('#nav [data-view="settings"]').click();
  await settingsSection(page, 'sharing');
  await page.locator('#d-idle_minutes').fill(String(NEVER_IDLE_MINUTES));
  await answered(page, page.locator('#d-idle_minutes').blur());
  await answered(page, page.locator('#d-share_when_idle').check());
  await statusShown(SHARING.WAITING_FOR_IDLE);
  await assertHeldOff();
  await page.locator('#d-idle_minutes').fill('0');
  await answered(page, page.locator('#d-idle_minutes').blur());
  await statusShown(SHARING.ACTIVE);
  await assertServed();

  await settingsSection(page, 'general');
  await answered(page, page.locator('#d-auto_update').check());
  const kept = await readJson(join(profile, 'settings.json'));
  assert.deepEqual([kept.share_when_idle, kept.idle_minutes, kept.auto_update, kept.start_at_login], [true, 0, true, false]);
  // A number the node refuses is put back, and nothing is stored.
  await settingsSection(page, 'sharing');
  await page.locator('#d-idle_minutes').fill('-3');
  await answered(page, page.locator('#d-idle_minutes').blur());
  await page.locator('#settings-status.err').waitFor();
  assert.equal(await page.locator('#d-idle_minutes').inputValue(), '0');
  assert.deepEqual(await readJson(join(profile, 'settings.json')), kept);
});

test('payments are switched on in the page only through the disclosure, the page shows the node\'s own wallet and its balance, and the export holds every payment', { timeout: TIMEOUT_MS }, async t => {
  // A chain in this process: the app pays on it, and no public chain or server is involved.
  const chain = await startChain();
  t.after(() => chain.close());
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const asset = { address: await chain.deployToken(), name: 'USD Coin', version: '2', decimals: 6 };
  // No sanctions list is fetched: the public one is not for a test to reach.
  const swarm = { ...ALONE, nostr_relays: [relay.url], price_floor: 1, price_ceiling: 1, payment_network: chain.network, payment_asset: asset, payment_rpc_url: chain.rpcUrl, sanctions_list_url: '' };
  const accept = async node => {
    const { version } = (await stateOf(node)).payments.disclosure;
    assert.equal((await request(node, 'POST', '/api/payments/disclosure', { version })).status, 200);
  };

  // A provider that gives no credit and sells it: a base unit of credit for each base unit of USDC.
  const providerDir = await scratchDir();
  await writeFile(join(providerDir, 'licenses.json'), JSON.stringify({ [engine.model]: { license: 'Terms that allow paid serving', sharing: 'allowed', paid_serving: 'allowed' } }));
  const provider = await startNode(t, { ...swarm, ...sharing(engine), newcomer_credit: 1, payment_facilitator: 'self', payment_min_sale: 1 }, providerDir);
  await accept(provider);
  await chain.fundGas((await request(provider, 'PUT', '/api/settings', { accept_payments: true })).body.payments.wallet);

  const { page, profile, node } = await launchApp(t, { ...swarm, max_price: TOKEN_MAX_PRICE });
  await acceptNotice(page);
  await page.locator('#nav [data-view="settings"]').click();
  await page.locator('#settings-tabs [data-section="sharing"]').click();
  await page.locator('#settings-optional-usdc > summary').click();
  await page.locator('#open-optional-usdc').click();
  await page.locator('#wallet-advanced > summary').click();
  await page.locator('#p-payment_max_per_payment').fill('0.05');
  await page.locator('#wallet-advanced > summary').click();
  // The switch shows only what the node does. Every frame it is drawn in is sampled from here
  // until just before the disclosure is accepted, all of which time the node has it off.
  const payingSwitch = page.locator('#p-pay_automatically');
  await page.evaluate(() => {
    window.switchShown = [];
    const sample = () => {
      if (!window.switchShown) return;
      window.switchShown.push((document.getElementById('p-pay_automatically') as HTMLInputElement).checked);
      requestAnimationFrame(sample);
    };
    sample();
  });
  const stopSampling = () => page.evaluate(() => {
    const shown = window.switchShown;
    window.switchShown = null;
    return shown;
  });

  // Switching on shows the disclosure. Until it is accepted nothing is switched on, no wallet
  // exists, and the switch still shows off; canceling leaves everything as it was.
  await payingSwitch.click();
  await page.locator('#payment-disclosure-accept').waitFor();
  const before = await stateOf(node);
  assert.deepEqual([before.settings.pay_automatically, before.payments.paying, before.payments.wallet, before.payments.disclosure.accepted], [false, false, null, null]);
  await assert.rejects(readFile(join(profile, 'wallet.json')), { code: 'ENOENT' });
  assert.equal(await payingSwitch.isChecked(), false);
  await page.locator('#payment-disclosure-cancel').click();
  await page.locator('#payment-disclosure-accept').waitFor({ state: 'detached' });
  assert.equal(await payingSwitch.isChecked(), false);
  assert.equal((await stateOf(node)).settings.pay_automatically, false);
  await payingSwitch.click();
  await page.locator('#payment-disclosure-accept').waitFor();
  const frames = await stopSampling();
  assert.ok(frames.length > 0 && frames.every(checked => !checked), JSON.stringify(frames));
  await answered(page, page.locator('#payment-disclosure-accept').click());
  const on = await stateOf(node);
  assert.deepEqual([on.settings.pay_automatically, on.settings.payment_max_per_payment, on.payments.paying, on.payments.disclosure.accepted.version], [true, 50_000, true, on.payments.disclosure.version]);
  // Once the node reports it on, the switch shows on.
  await page.locator('#p-pay_automatically:checked').waitFor();

  // The address the page shows is that of the key in the profile, and its balance is the chain's.
  await page.locator('#wallet-address').waitFor();
  const shown = await page.locator('#wallet-address').inputValue();
  assert.equal(shown, privateKeyToAccount((await readJson(join(profile, 'wallet.json'))).privateKey).address);
  const funds = 10_000_000n;
  await chain.mint(asset.address, shown, funds);

  // The app has no credit with the provider: its chat is paid for from that wallet.
  await pushedStateWhen(node, state => state.network_models.length > 0);
  const reply = await request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID });
  assert.equal(reply.status, 200, JSON.stringify(reply.body));
  const journal = (await request(node, 'GET', '/api/payments')).body;
  assert.deepEqual(journal.map(entry => [entry.direction, entry.status]), [['paid', 'confirmed']]);
  const left = await chain.balanceOf(asset.address, shown);
  assert.equal(left, funds - BigInt(journal[0].amount));
  await page.waitForFunction(balance => document.querySelector<HTMLInputElement>('#wallet-balance')?.value.startsWith(`${balance} `), formatTokenAmount(left));

  // Verify the simple Withdraw USDC button moves real USDC on-chain to an external address!
  await chain.fundGas(shown);
  const destAddr = '0x000000000000000000000000000000000000dEaD';
  await page.locator('#wallet-withdraw').click();
  await page.locator('#withdraw-to').fill(destAddr);
  await page.locator('#withdraw-amount').fill('1.25');
  await page.locator('#withdraw-confirm').click();
  await page.locator('#withdraw-ok:not([hidden])').waitFor();
  assert.equal(await chain.balanceOf(asset.address, destAddr), 1_250_000n);
  await page.locator('#withdraw-close').click();

  // What the page's export link gives is the journal, row for row.
  const csv = await page.evaluate(async () => (await fetch(document.querySelector<HTMLAnchorElement>('#payments-export').href)).text());
  const [header, ...rows] = csv.trimEnd().split('\n').map(line => line.split(','));
  assert.deepEqual(
    rows.map(row => Object.fromEntries(row.map((value, i) => [header[i], value]))),
    journal.map(({ nonce, valid_before, ...entry }) => entry));

  // The Activity view shows what the ledger and the journal hold, for the period chosen, and
  // its export is the node's rows for that period.
  const signed = await pushedStateWhen(node, ({ activity: { ledger, receipted } }) => ledger.used > 0 && receipted.used === ledger.used);
  await page.locator('#ratio').click();
  await page.locator('#credits-tabs [data-credits-tab="activity"]').click();
  await page.locator('#activity-periods [data-days="7"]').click();
  // Credit used is shown in credits, and money paid in the token it was paid in, exactly.
  const shownTotal = key => page.locator(`#activity-totals [data-total="${key}"] strong`).textContent();
  assert.deepEqual([await shownTotal('used'), await shownTotal('paid_usd')], [formatCredits(signed.totals.used), formatTokenAmount(journal[0].amount)]);
  const exported = await page.evaluate(async () => {
    const link = document.querySelector<HTMLAnchorElement>('#activity-export');
    return { href: link.getAttribute('href'), csv: await (await fetch(link.href)).text() };
  });
  assert.equal(exported.href, '/api/activity/export?days=7');
  const [columns, ...lines] = exported.csv.trimEnd().split('\n').map(line => line.split(','));
  const inCredits = row => ({ ...row, served_credits: fromBaseUnits(row.served, CREDIT_DECIMALS), used_credits: fromBaseUnits(row.used, CREDIT_DECIMALS) });
  assert.deepEqual(lines.map(line => line.join(',')), signed.activity.rows.map(inCredits).map(row => columns.map(column => row[column]).join(',')));
  assert.deepEqual(summarize(signed.activity.rows, 7, Date.now()).totals, { served: 0, used: signed.totals.used, received_usd: '0', paid_usd: journal[0].usd });

  // The Wanted filter lists what this node asked for and nobody serves, and what a peer says it
  // wants, with the exact identifier to fetch each by where one is known.
  const missing = 'model-nobody-serves';
  assert.equal((await request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: missing })).status, 404);
  const claimant = await joinAsPeer(t, relay.url);
  const appId = signed.peer_id;
  await claimant.until(() => [...claimant.links as Set<any>].some(link => link.remotePeerId === appId));
  const revision = { kind: 'hf-revision', value: `mlx-community/smollm-135m-instruct-4bit@${'3'.repeat(40)}` };
  [...claimant.links as Set<any>].find(link => link.remotePeerId === appId).send({ type: 'wanted', models: [
    { model_id: modelIdOf(null, 'qwen3:8b'), name: 'qwen3:8b', ollama_tag: 'qwen3:8b' },
    { model_id: modelIdOf(revision), name: 'SmolLM', fingerprint: revision },
    // Wanted here too, though a peer serves it: this node does not, and the owner may want to.
    { model_id: MODEL_ID, name: 'served-elsewhere', fingerprint: MODEL_FINGERPRINT },
  ] });
  await pushedStateWhen(node, state => state.wanted.length === 4);
  await page.locator('#nav [data-view="discover"]').click();
  await page.locator('#discover-wanted-toggle').click();
  await page.locator(`#wanted-tbody [data-wanted-id="${modelIdOf(revision)}"]`).waitFor();
  const wantedRows = await page.locator('#wanted-tbody [data-wanted-id]').evaluateAll(rows => rows.map(row => [row.dataset.wantedId, row.querySelector<HTMLElement>('[data-copy]')?.dataset.copy ?? null]));
  assert.deepEqual(new Map(wantedRows as [string, string][]), new Map([
    [modelIdOf(null, missing), null],
    [modelIdOf(null, 'qwen3:8b'), 'ollama pull qwen3:8b'],
    [modelIdOf(revision), `mlx-community/smollm-135m-instruct-4bit@${'3'.repeat(40)}`],
    [MODEL_ID, null],
  ]));
});

test('an owner makes a private group in the page, invites a peer, shares a model with it alone, and removes the peer', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const friend = await startNode(t, { ...swarm, public_network: false });
  const ask = () => request(friend, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'p2p' });
  const { page, node } = await launchApp(t, { ...swarm, engines: [engine.url] });
  await acceptNotice(page);
  await page.locator('#nav [data-view="swarms"]').click();

  await answered(page, page.locator('#g-public_network').uncheck());
  await page.locator('#swarms-tb-create').click();
  await page.locator('#g-new-name').fill('Team');
  await page.locator('#g-create').click();
  const [group] = (await pushedStateWhen(node, state => state.groups.length === 1)).groups;
  await page.locator('#swarms-pane-tabs [data-swarms-pane="models"]').click();
  await page.locator(`[data-group="${group.group_id}"] [data-group-model="${engine.model}"]`).check();
  await pushedStateWhen(node, state => state.groups[0].shared_models.includes(engine.model));
  await page.locator('#swarms-pane-tabs [data-swarms-pane="overview"]').click();
  await page.locator(`[data-group="${group.group_id}"] [data-group-invite-toggle]`).click();
  await page.locator(`[data-group="${group.group_id}"] [data-group-invite-peer]`).fill(friend.sidecar.peerId);
  await page.locator(`[data-group="${group.group_id}"] [data-group-invite-make]`).click();
  const inviteOut = page.locator(`[data-group="${group.group_id}"] [data-group-invite-out]`);
  await inviteOut.waitFor();
  const invite = await inviteOut.inputValue();
  assert.equal((await request(friend, 'POST', '/api/groups/join', { invite })).status, 200);

  // The model reaches the member, though it is shared with nobody else.
  const owner = await stateOf(node);
  assert.deepEqual([owner.settings.public_network, owner.settings.shared_models], [false, []]);
  await stateWhen(friend, state => state.network_models.some(model => model.model_id === MODEL_ID));
  assert.equal((await ask()).status, 200);

  await page.locator(`[data-group="${group.group_id}"] [data-group-remove="${friend.sidecar.peerId}"]`).click();
  await pushedStateWhen(node, state => state.groups[0].members.length === 1);
  assert.notEqual((await ask()).status, 200);
});

test('an owner makes an API key in Settings, its holder uses it from the SDK, what it used is counted, and revoking it in the page shuts it out', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const { page, node } = await launchApp(t, { ...ALONE, engines: [engine.url] });
  await acceptNotice(page);
  await page.locator('#nav [data-view="settings"]').click();
  await settingsSection(page, 'keys');

  const address = `127.0.0.1:${await freePort()}`;
  await page.locator('#k-listen').fill(address);
  await answered(page, page.locator('#k-listen-save').click());
  assert.equal((await stateOf(node)).api_keys.listener.url, `http://${address}`);

  await page.locator('#k-name').fill('friend');
  await page.locator('#k-requests_per_minute').fill('5');
  // A price limit is typed in credits and kept in base units; a token limit counts tokens, as typed.
  await page.locator('#k-max_price_per_million').fill('0.00001');
  await page.locator('#k-create').click();
  await page.locator('#settings-status.err').waitFor();
  assert.deepEqual((await stateOf(node)).api_keys.keys, []);
  await page.locator('#k-max_price_per_million').fill('0.5');
  await page.locator('#k-tokens_per_day').fill('200k');
  await page.locator('#k-models').fill(engine.model);
  await page.locator('#k-create').click();
  await page.waitForFunction(() => (document.getElementById('k-secret') as HTMLInputElement).value !== '');
  const key = await page.locator('#k-secret').inputValue();
  const [made] = (await pushedStateWhen(node, state => state.api_keys.keys.length === 1)).api_keys.keys;
  assert.deepEqual([made.name, made.limits], ['friend', { requests_per_minute: 5, tokens_per_day: 200_000, max_price_per_million: 5000, models: [engine.model] }]);

  const client = new OpenAI({ baseURL: `http://${address}/v1`, apiKey: key, maxRetries: 0 });
  const answer = await client.chat.completions.create({ model: engine.model, ...CHAT } as OpenAI.ChatCompletionCreateParamsNonStreaming);
  assert.ok(answer.choices[0].message.content.length > 0);
  const { today } = (await pushedStateWhen(node, state => state.api_keys.keys[0].today.requests === 1)).api_keys.keys[0];
  assert.ok(today.prompt_tokens > 0 && today.completion_tokens > 0);
  // The key itself is nowhere in what the page is sent.
  assert.ok(!JSON.stringify(await stateOf(node)).includes(key.slice(-20)));

  await page.locator(`[data-key="${made.id}"] [data-key-revoke]`).click();
  await pushedStateWhen(node, state => state.api_keys.keys[0].revoked);
  await assert.rejects(client.chat.completions.create({ model: engine.model, ...CHAT } as OpenAI.ChatCompletionCreateParamsNonStreaming), OpenAI.AuthenticationError);
});

test('copy buttons write to the clipboard inside Electron and keep Peer ID visible', { timeout: TIMEOUT_MS }, async t => {
  const { app, node, page } = await launchApp(t, { ...ALONE, nickname: 'Tester', auto_update: false });
  const { peer_id: peerId } = await stateOf(node);
  const previous = await app.evaluate(({ clipboard }) => clipboard.readText());
  t.after(() => app.evaluate(({ clipboard }, text) => clipboard.writeText(text), previous).catch(() => {}));

  await app.evaluate(({ clipboard }) => clipboard.writeText(''));
  await acceptNotice(page);
  await page.locator('#self-id').click();
  await page.locator('#self-id').filter({ hasText: `Tester (${peerId.slice(0, 8)}) ✓` }).waitFor();
  assert.equal(await app.evaluate(({ clipboard }) => clipboard.readText()), peerId);

  await app.evaluate(({ clipboard }) => clipboard.writeText(''));
  await page.locator('#nav button[data-view="settings"]').click();
  await page.locator('#s-copy-id').click();
  await page.locator('#s-copy-id').filter({ hasText: 'Copied' }).waitFor();
  assert.equal(await app.evaluate(({ clipboard }) => clipboard.readText()), peerId);
});

test('the built app starts, updates enabled but not checking when told not to, and quits cleanly', { timeout: TIMEOUT_MS, skip: !BUILT_APP && 'set SIDECAR_BUILT_APP to the built executable' }, async t => {
  const { app, node } = await launchApp(t, { ...ALONE, auto_update: false }, BUILT_APP);
  const { shell } = await stateOf(node);
  assert.equal(await app.evaluate(({ app }) => app.isPackaged), true);
  // A packaged app can update itself, and start at login where Electron can register that (not
  // Linux); with automatic checks off it has not gone looking.
  assert.deepEqual([shell.can_start_at_login, shell.updates], [process.platform !== 'linux', { status: 'idle', version: null }]);
  assert.deepEqual(await quitFromMenu(app), { code: 0, signal: null });
});

test('turning sharing off reloads the node after a group disappears during the save and still revokes the others', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const { page, node } = await launchApp(t, { ...ALONE, engines: [engine.url] });
  await acceptNotice(page);
  for (const name of ['First', 'Second']) {
    const { body } = await request(node, 'POST', '/api/groups', { name });
    const { group_id } = body.groups.find(group => group.name === name);
    assert.equal((await request(node, 'PUT', '/api/groups/models', { group_id, shared_models: [engine.model] })).status, 200);
  }
  await page.locator('#nav [data-filter="local"]').click();
  await page.route('**/api/groups/models', async route => {
    const { group_id } = route.request().postDataJSON();
    assert.equal((await request(node, 'POST', '/api/groups/leave', { group_id })).status, 200);
    await route.continue();
  }, { times: 1 });
  const reloaded = page.waitForResponse(response => response.url().endsWith('/api/state'));
  await page.locator('#models-tbody [data-share-mode="off"]').click();
  const { groups } = await (await reloaded).json();
  assert.deepEqual(groups.map(group => group.shared_models), [[]]);
  await page.locator('#models-alert').waitFor();
});

test('a pending group write blocks another sharing mode even after the settings response redraws the table', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const { page, node } = await launchApp(t, { ...ALONE, ...publicly(engine), engines: [engine.url] });
  await acceptNotice(page);
  assert.equal((await request(node, 'POST', '/api/groups', { name: 'Team' })).status, 200);
  await page.locator('#nav [data-filter="local"]').click();
  const held = page.waitForRequest(request => request.url().endsWith('/api/groups/models'));
  let release: () => void;
  const resumed = new Promise<void>(resolve => { release = resolve; });
  await page.route('**/api/groups/models', async route => {
    await resumed;
    await route.continue();
  }, { times: 1 });
  await page.locator('#models-tbody [data-share-mode="swarms"]').click();
  await held;
  const publicButton = page.locator('#models-tbody [data-share-mode="public"]');
  const blocked = await publicButton.isDisabled();
  const saved = page.waitForResponse(response => response.url().endsWith('/api/groups/models'));
  release();
  await saved;
  assert.equal(blocked, true);
  assert.deepEqual((await stateOf(node)).settings.shared_models, []);
  await answered(page, publicButton.click());
  assert.deepEqual((await stateOf(node)).settings.shared_models, [engine.model]);
});
