import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { chromium, type Page } from 'playwright';
import { CONVERSATIONS_KEY } from '../../src/page/store/storage.ts';
import { MAX_CONVERSATIONS, newConversation } from '../../src/shared/ui/conversations.ts';
import { acceptNotice, ALONE, startNode } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

async function openChat(t) {
  const node = await startNode(t, ALONE);
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const context = await browser.newContext();
  return async () => {
    const page = await context.newPage();
    await page.goto(node.url);
    await acceptNotice(page);
    await page.locator('#nav [data-view="chat"]').click();
    await page.evaluate(key => navigator.locks.request(key, () => {}), CONVERSATIONS_KEY);
    return page;
  };
}

async function exportChats(page: Page) {
  const download = page.waitForEvent('download');
  await page.locator('#chat-export').click();
  return JSON.parse(await readFile(await (await download).path(), 'utf8'));
}

test('leaving a stale tab cannot replace a newer saved system prompt', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const page = await open();
  const stale = await open();
  await page.locator('#chat-system-toggle').click();
  await page.locator('#chat-system').fill('Use short answers.');
  await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).conversations[0].system, CONVERSATIONS_KEY);
  await stale.goto('about:blank');
  assert.equal(await page.evaluate(key => JSON.parse(localStorage.getItem(key)).conversations[0].system, CONVERSATIONS_KEY), 'Use short answers.');
});

test('history beyond the limit stays available for export until the owner trims it', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const page = await open();
  const conversations = Array.from({ length: MAX_CONVERSATIONS }, () => ({ ...newConversation(), messages: [{ role: 'user', content: 'Hello' }] }));
  await page.addInitScript(({ key, conversations }) => {
    localStorage.setItem(key, JSON.stringify({ current: conversations[0].id, conversations }));
  }, { key: CONVERSATIONS_KEY, conversations });
  await page.reload();
  await page.locator('#nav [data-view="chat"]').click();
  await page.locator('#chat-new').click();
  const stored = () => page.evaluate(key => JSON.parse(localStorage.getItem(key)).conversations, CONVERSATIONS_KEY);
  assert.deepEqual(await stored(), conversations);
  const backup = await exportChats(page);
  assert.deepEqual(backup.conversations.slice(1), conversations);
  await page.locator('#chat-trim').click();
  await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).conversations[0].messages.length === 0, CONVERSATIONS_KEY);
  assert.deepEqual(await stored(), backup.conversations.slice(0, MAX_CONVERSATIONS));
});

test('a full browser store leaves the unsaved edit available to export', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const page = await open();
  await page.evaluate(() => {
    for (let size = 1024 * 1024; size; size >>= 1) {
      try {
        while (true) localStorage.setItem('filler-' + localStorage.length, 'x'.repeat(size));
      } catch (error) {
        if (!(error instanceof DOMException && error.name === 'QuotaExceededError')) throw error;
      }
    }
  });
  await page.locator('#chat-system-toggle').click();
  const prompt = 'Unsaved prompt'.repeat(100);
  await page.locator('#chat-system').fill(prompt);
  await page.locator('#chat-save-issue').waitFor();
  assert.equal(await page.evaluate(key => JSON.parse(localStorage.getItem(key)).conversations[0].system, CONVERSATIONS_KEY), '');
  const backup = await exportChats(page);
  assert.equal(backup.conversations[0].system, prompt);
});

test('opening a second tab leaves a pending reply intact for the tab receiving it', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const first = await open();
  const pending = { role: 'assistant', content: 'Partial', pending: true };
  await first.evaluate(({ key, pending }) => {
    const saved = JSON.parse(localStorage.getItem(key));
    saved.conversations[0].messages.push(pending);
    localStorage.setItem(key, JSON.stringify(saved));
  }, { key: CONVERSATIONS_KEY, pending });
  const second = await open();
  await second.locator('#chat-new').click();
  await second.waitForFunction(key => JSON.parse(localStorage.getItem(key)).conversations.length === 2, CONVERSATIONS_KEY);
  assert.deepEqual(await first.evaluate(key => JSON.parse(localStorage.getItem(key)).conversations[1].messages, CONVERSATIONS_KEY), [pending]);
});
