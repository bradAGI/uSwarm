// Drives the real desktop app: Electron, the node inside it, the real page, a real engine.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import electronBinary from 'electron';
import { _electron as electron } from 'playwright';

import { modelIdOf } from '../../server/engines.js';
import { SHARING } from '../../server/sharing.js';
import { CHAT, ENGINES, ROOT, request, scratchDir, startNode, startRelay, stateWhen } from './helpers.js';

const TIMEOUT_MS = 300_000;
// Port 0: a free port, so the test never collides with a desktop app that is already open.
const APP_ENV = { ...process.env, SIDECAR_PORT: '0' };
// An idle time no machine reaches, so the idle rule holds peers off however long this one has sat untouched.
const NEVER_IDLE_MINUTES = 10_000_000;
// A built app to test as well, e.g. dist/mac-arm64/Sidecar.app/Contents/MacOS/Sidecar after `npm run dist -- --dir`.
const BUILT_APP = process.env.SIDECAR_BUILT_APP;

// A node that announces itself nowhere and uses no iroh relay reaches no public server.
const ALONE = { nostr_relays: [], iroh_relays: [] };
const readJson = async path => JSON.parse(await readFile(path, 'utf8'));

// Starts the app on a profile that holds `settings`, stored before first launch so the app never
// reaches for the public relays. Resolves to the app, its page and the node inside it.
async function launchApp(t, settings, executablePath) {
  const profile = await scratchDir();
  await writeFile(join(profile, 'settings.json'), JSON.stringify(settings));
  const args = [...(executablePath ? [] : [ROOT]), `--user-data-dir=${profile}`];
  const app = await electron.launch({ args, executablePath, env: APP_ENV });
  t.after(() => app.close());
  const page = await app.firstWindow();
  return { app, page, profile, node: { url: new URL(page.url()).origin } };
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
  const engine = await ENGINES['llama-server'](t);
  const { app, page, profile } = await launchApp(t, ALONE);
  await page.locator('#disclaimer-accept-btn').click();

  await page.locator('#add-engine').click();
  await page.locator('#engine-address').fill(engine.url);
  await page.locator('#engine-add').click();
  await page.locator(`#engine-choices input[data-engine-url="${engine.url}"]:checked`).waitFor();
  await page.locator('#s-nickname').fill('ada');
  await page.locator('#s-max_concurrent').fill('2');
  await page.locator('#s-price_floor').fill('1.5');
  await page.locator('#s-price_ceiling').fill('6');
  await page.locator('#s-max_price').fill('2.5');
  // The status already reads as saved from adding the engine, so the node's answer is what is waited for.
  await answered(page, page.locator('#settings-form .actions button').click());
  const stored = JSON.parse(await readFile(join(profile, 'settings.json'), 'utf8'));
  assert.deepEqual([stored.engines, stored.nickname, stored.max_concurrent], [[engine.url], 'ada', 2]);
  assert.deepEqual([stored.price_floor, stored.price_ceiling, stored.max_price], [1.5, 6, 2.5]);

  // The model the engine serves is listed, and opening it leads to a chat it answers.
  await page.locator('#nav [data-filter="local"]').click();
  // The owner keeps the selected model private, then shares it again; each choice is stored at once.
  const privateModels = async () => JSON.parse(await readFile(join(profile, 'settings.json'), 'utf8')).private_models;
  await page.locator('#models-tbody tr').click();
  await page.locator('#share-toggle[data-shared="true"]').click();
  await page.locator('#share-toggle[data-shared="false"]').waitFor();
  assert.deepEqual(await privateModels(), [engine.model]);
  await page.locator('#share-toggle').click();
  await page.locator('#share-toggle[data-shared="true"]').waitFor();
  assert.deepEqual(await privateModels(), []);
  await page.locator('#models-tbody tr').dblclick();
  await page.locator('#chat-max-tokens').fill('12');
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
  const storedHistory = () => JSON.parse(localStorage.getItem('mt_chat_history'));
  await page.waitForFunction(() => JSON.parse(localStorage.getItem('mt_chat_history'))?.[1]?.answered_by, null, { timeout: TIMEOUT_MS });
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
  assert.deepEqual(history[1].answered_by, { mode: 'local', peer: null, nickname: null, price: 0, credits: 0, truncated: false });
  assert.equal(history[1].truncated, false);

  // Unticking an engine stops using it at once, and ticking it again brings it back.
  const engineBox = page.locator(`#engine-choices input[data-engine-url="${engine.url}"]`);
  await page.locator('#nav [data-view="settings"]').click();
  await engineBox.uncheck();
  // The engine is at no default address, so once the node has dropped it nothing lists it.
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
  await page.locator('#nav [data-view="settings"]').click();
  await page.locator('#s-refuse_threshold').fill('5');
  await page.locator('#settings-form .actions button').click();
  await page.locator('#settings-status.err').waitFor();
  assert.deepEqual(JSON.parse(await readFile(join(profile, 'settings.json'), 'utf8')), stored);

  // Quitting closes the node before the process ends: torn down while still running, the
  // connection library aborts, which the system reports to the user as a crash.
  const exited = new Promise(resolve => app.process().once('exit', (code, signal) => resolve({ code, signal })));
  await app.evaluate(({ app }) => {
    setImmediate(() => app.quit());
  });
  assert.deepEqual(await exited, { code: 0, signal: null });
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
  const visibleOnceAsked = app.evaluate(({ app, BrowserWindow }) => new Promise(resolve => {
    app.once('second-instance', () => resolve(BrowserWindow.getAllWindows().map(window => window.isVisible())));
  }));
  const second = spawn(electronBinary, [ROOT, `--user-data-dir=${profile}`], { env: APP_ENV, stdio: 'ignore' });
  assert.deepEqual(await once(second, 'exit'), [0, null]);
  assert.deepEqual(await visibleOnceAsked, [true]);
  assert.equal((await stateOf(node)).peer_id, launched.peer_id);

  assert.deepEqual(await quitFromMenu(app), { code: 0, signal: null });
});

test('peers are turned away as busy while sharing is paused or waiting for the owner to be away, and the owner\'s own chats go on', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const swarm = { nostr_relays: [relay], iroh_relays: [] };
  const { app, page, profile, node: provider } = await launchApp(t, { ...swarm, engines: [engine.url] });
  const consumer = await startNode(t, swarm);
  await stateWhen(consumer, state => state.network_models.length > 0);

  const askPeer = () => request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: modelIdOf(engine.model) });
  const askOwnEngine = () => request(provider, 'POST', '/v1/chat/completions', { ...CHAT, mode: 'local' });
  const postedPrice = async () => (await stateOf(provider)).engines[0].models[0].price;
  // The consumer knows no other peer, so a busy refusal is all it gets, and its API says 503.
  const assertHeldOff = async () => {
    const price = await postedPrice();
    assert.equal((await askPeer()).status, 503);
    assert.equal((await askOwnEngine()).body.sidecar.mode, 'local');
    // Turning peers away by choice is not demand, and must not raise the price.
    assert.equal(await postedPrice(), price);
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

  // The idle rule, set in the page. The app reads the machine's real idle time; only the
  // threshold is chosen here, once out of reach and once already met.
  const statusShown = status => page.locator(`#sharing-state[data-state="${status}"]`).waitFor();
  await page.locator('#disclaimer-accept-btn').click();
  await page.locator('#nav [data-view="settings"]').click();
  await page.locator('#d-idle_minutes').fill(String(NEVER_IDLE_MINUTES));
  await answered(page, page.locator('#d-idle_minutes').blur());
  await answered(page, page.locator('#d-share_when_idle').check());
  await statusShown(SHARING.WAITING_FOR_IDLE);
  await assertHeldOff();
  await page.locator('#d-idle_minutes').fill('0');
  await answered(page, page.locator('#d-idle_minutes').blur());
  await statusShown(SHARING.ACTIVE);
  await assertServed();

  await answered(page, page.locator('#d-auto_update').uncheck());
  const kept = await readJson(join(profile, 'settings.json'));
  assert.deepEqual([kept.share_when_idle, kept.idle_minutes, kept.auto_update, kept.start_at_login], [true, 0, false, false]);
  // A number the node refuses is put back, and nothing is stored.
  await page.locator('#d-idle_minutes').fill('-3');
  await answered(page, page.locator('#d-idle_minutes').blur());
  await page.locator('#settings-status.err').waitFor();
  assert.equal(await page.locator('#d-idle_minutes').inputValue(), '0');
  assert.deepEqual(await readJson(join(profile, 'settings.json')), kept);
});

test('the built app starts, updates enabled but not checking when told not to, and quits cleanly', { timeout: TIMEOUT_MS, skip: !BUILT_APP && 'set SIDECAR_BUILT_APP to the built executable' }, async t => {
  const { app, node } = await launchApp(t, { ...ALONE, auto_update: false }, BUILT_APP);
  const { shell } = await stateOf(node);
  assert.equal(await app.evaluate(({ app }) => app.isPackaged), true);
  // A packaged app can update itself and start at login; with automatic checks off it has not gone looking.
  assert.deepEqual([shell.can_start_at_login, shell.updates], [true, { status: 'idle', version: null }]);
  assert.deepEqual(await quitFromMenu(app), { code: 0, signal: null });
});
