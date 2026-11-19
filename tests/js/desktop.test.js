// Drives the real desktop app: Electron, the node inside it, the real page, a real engine.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { _electron as electron } from 'playwright';

import { ENGINES, ROOT, scratchDir } from './helpers.js';

const TIMEOUT_MS = 300_000;

// Starts the app on a fresh profile that holds `settings`, and resolves once its first-run notice is accepted.
async function launch(t, settings = {}) {
  const profile = await scratchDir();
  // Stored before first launch so the app never reaches for the public relays.
  await writeFile(join(profile, 'settings.json'), JSON.stringify({ nostr_relays: [], dht_bootstrap: [], iroh_relays: [], ...settings }));
  return { profile, ...(await open(t, profile)) };
}

// Opens the app on an existing profile; the first-run notice is only shown the first time.
async function open(t, profile) {
  // Port 0: a free port, so the test never collides with a desktop app that is already open.
  const app = await electron.launch({ args: [ROOT, `--user-data-dir=${profile}`], env: { ...process.env, SIDECAR_PORT: '0' } });
  t.after(() => app.close());
  const page = await app.firstWindow();
  const notice = page.locator('#disclaimer-accept-btn');
  await page.locator('#nav').waitFor();
  if (await notice.isVisible()) await notice.click();
  return { app, page };
}

test('the desktop app chats through an engine added in its settings, and keeps the settings', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const { app, page, profile } = await launch(t);

  await page.locator('#add-engine').click();
  await page.locator('#engine-address').fill(engine.url);
  await page.locator('#engine-add').click();
  await page.locator(`#engine-choices input[data-engine-url="${engine.url}"]:checked`).waitFor();
  await page.locator('#s-nickname').fill('ada');
  await page.locator('#s-max_concurrent').fill('2');
  await page.locator('#s-unconfirmed_credit_cap').fill('512');
  await page.locator('#s-newcomer_budget').fill('4096');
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
  assert.deepEqual([stored.unconfirmed_credit_cap, stored.newcomer_budget], [512, 4096]);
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
  const { app: reopenedApp, page: reopened } = await open(t, profile);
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

const CONVERSATIONS_KEY = 'sidecar_conversations';
const ANSWERED_HERE = { mode: 'local', peer: null, nickname: null, price: 0, credits: 0, truncated: false };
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

test('the desktop app keeps conversations apart, stops a reply on request and draws replies safely', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const { page } = await launch(t, { engines: [engine.url] });
  const store = () => page.evaluate(key => JSON.parse(localStorage.getItem(key)), CONVERSATIONS_KEY);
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
  await page.addInitScript(([key, history]) => {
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
  await page.locator('#chat-max-tokens').fill('12');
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
  await page.locator('#chat-max-tokens').fill(String(LONG_REPLY_TOKENS));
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
  await page.locator('#chat-max-tokens').fill('12');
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
