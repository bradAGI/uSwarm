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
  const app = await electron.launch({ args: [ROOT, `--user-data-dir=${profile}`], env: { ...process.env, SIDECAR_PORT: '0' } });
  t.after(() => app.close());
  const page = await app.firstWindow();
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
  // Entry points nobody answers at: the app joins the DHT in earnest and reaches no public server.
  await page.locator('#s-dht_bootstrap').fill('127.0.0.1:9\nlocalhost:10');
  await page.locator('#settings-form .actions button').click();
  await page.locator('#settings-status.ok').waitFor();
  const stored = JSON.parse(await readFile(join(profile, 'settings.json'), 'utf8'));
  assert.deepEqual([stored.engines, stored.nickname, stored.max_concurrent], [[engine.url], 'ada', 2]);
  assert.deepEqual([stored.price_floor, stored.price_ceiling, stored.max_price], [1.5, 6, 2.5]);
  assert.deepEqual([stored.nostr_relays, stored.dht_bootstrap, stored.iroh_relays], [[], ['127.0.0.1:9', 'localhost:10'], []]);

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
  await page.locator('#chat-prompt').press('Enter');
  await page.locator('.chat-bubble.assistant:not(:text-is("Thinking…"))').waitFor({ timeout: TIMEOUT_MS });
  const history = await page.evaluate(() => JSON.parse(localStorage.getItem('mt_chat_history')));
  assert.deepEqual(history.map(m => m.role), ['user', 'assistant']);
  assert.ok(history[1].content.length > 0);
  // Who answered is kept with the reply, so it is still there when the history is drawn again.
  assert.deepEqual(history[1].answered_by, { mode: 'local', peer: null, nickname: null, price: 0, credits: 0 });

  // Unticking an engine stops using it at once, and ticking it again brings it back.
  const engineBox = page.locator(`#engine-choices input[data-engine-url="${engine.url}"]`);
  await page.locator('#nav [data-view="settings"]').click();
  await engineBox.uncheck();
  await page.locator('#settings-status.ok').waitFor();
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
});
