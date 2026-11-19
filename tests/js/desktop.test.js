// Drives the real desktop app: Electron, the node inside it, the real page, a real engine.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { _electron as electron } from 'playwright';

import { ENGINES, ROOT, scratchDir } from './helpers.js';

const TIMEOUT_MS = 300_000;

test('the desktop app chats through an engine added in its settings, and keeps the settings', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const profile = await scratchDir();
  // Stored before first launch so the app never reaches for the public relays.
  await writeFile(join(profile, 'settings.json'), JSON.stringify({ nostr_relays: [], dht_bootstrap: [], iroh_relays: [] }));
  // Port 0: a free port, so the test never collides with a desktop app that is already open.
  const launch = async () => {
    const launched = await electron.launch({ args: [ROOT, `--user-data-dir=${profile}`], env: { ...process.env, SIDECAR_PORT: '0' } });
    t.after(() => launched.close());
    const window = await launched.firstWindow();
    await window.locator('#disclaimer-accept-btn').click();
    return { app: launched, page: window };
  };
  const { app, page } = await launch();

  await page.locator('#add-engine').click();
  await page.locator('#engine-address').fill(engine.url);
  await page.locator('#engine-add').click();
  await page.locator(`#engine-choices input[data-engine-url="${engine.url}"]:checked`).waitFor();
  await page.locator('#s-nickname').fill('ada');
  await page.locator('#s-max_concurrent').fill('2');
  await page.locator('#s-price_floor').fill('1.5');
  await page.locator('#s-price_ceiling').fill('6');
  await page.locator('#s-max_price').fill('2.5');
  // Entry points nobody answers at: the app joins the DHT in earnest and reaches no public server.
  await page.locator('#s-dht_bootstrap').fill('127.0.0.1:9\nlocalhost:10');
  await page.locator('#s-moderation_model').fill(engine.model);
  // The node answers the save only after writing the file, so its answer is the moment to read it.
  const saved = page.waitForResponse(response => response.request().method() === 'PUT' && response.url().endsWith('/api/settings'));
  await page.locator('#settings-form .actions button').click();
  assert.equal((await saved).status(), 200);
  const stored = JSON.parse(await readFile(join(profile, 'settings.json'), 'utf8'));
  assert.deepEqual([stored.engines, stored.nickname, stored.max_concurrent], [[engine.url], 'ada', 2]);
  assert.deepEqual([stored.price_floor, stored.price_ceiling, stored.max_price], [1.5, 6, 2.5]);
  assert.deepEqual([stored.nostr_relays, stored.dht_bootstrap, stored.iroh_relays], [[], ['127.0.0.1:9', 'localhost:10'], []]);
  assert.equal(stored.moderation_model, engine.model);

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

  // A license that forbids sharing takes the choice away: the model is kept from peers and its owner cannot offer it.
  await app.close();
  await writeFile(join(profile, 'licenses.json'), JSON.stringify({ [engine.model]: { license: 'Research only', sharing: 'forbidden' } }));
  const { app: reopenedApp, page: reopened } = await launch();
  await reopened.locator('#nav [data-filter="local"]').click();
  await reopened.locator('#models-tbody tr').click();
  const toggle = reopened.locator('#share-toggle');
  assert.deepEqual([await toggle.getAttribute('data-shared'), await toggle.isDisabled()], ['false', true]);
  assert.deepEqual(await privateModels(), []);

  // Quitting closes the node before the process ends: torn down while still running, the
  // connection library aborts, which the system reports to the user as a crash.
  const exited = new Promise(resolve => reopenedApp.process().once('exit', (code, signal) => resolve({ code, signal })));
  await reopenedApp.evaluate(({ app }) => {
    setImmediate(() => app.quit());
  });
  assert.deepEqual(await exited, { code: 0, signal: null });
});
