import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { chromium, type Page } from 'playwright';
import { CONVERSATIONS_KEY, LEGACY_HISTORY_KEY } from '../../src/page/store/storage.ts';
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
  await page.locator('#chat-export-menu [data-export-as="json"]').click();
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

async function seedHistory(page: Page, count: number) {
  const conversations = Array.from({ length: count }, () => ({ ...newConversation(), messages: [{ role: 'user', content: 'Hello' }] }));
  await page.evaluate(({ key, conversations }) => {
    localStorage.setItem(key, JSON.stringify({ current: conversations[0].id, conversations }));
  }, { key: CONVERSATIONS_KEY, conversations });
  return conversations;
}

test('history beyond the limit stays available for export until the owner trims it', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const page = await open();
  const conversations = await seedHistory(page, MAX_CONVERSATIONS);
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

async function fillStorage(page: Page) {
  await page.evaluate(() => {
    for (let size = 1024 * 1024; size; size >>= 1) {
      try {
        while (true) localStorage.setItem('filler-' + localStorage.length, 'x'.repeat(size));
      } catch (error) {
        if (!(error instanceof DOMException && error.name === 'QuotaExceededError')) throw error;
      }
    }
  });
}

test('a full browser store leaves the unsaved edit available to export', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const page = await open();
  await fillStorage(page);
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

test('closing a tab behind a busy save lock keeps its last edit without reverting another chat', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const writer = await open();
  const conversations = [newConversation(), newConversation()];
  await writer.evaluate(({ key, conversations }) => {
    localStorage.setItem(key, JSON.stringify({ current: conversations[0].id, conversations }));
  }, { key: CONVERSATIONS_KEY, conversations });
  await writer.reload();
  await acceptNotice(writer);
  await writer.evaluate(key => navigator.locks.request(key, () => {}), CONVERSATIONS_KEY);
  const other = await open();
  await other.locator('#conversations [data-act="open"]').last().click();
  await other.locator('#chat-system-toggle').click();
  await other.locator('#chat-system').fill('Keep this too');
  await other.evaluate(key => new Promise<void>(ready => {
    navigator.locks.request(key, () => new Promise<void>(release => {
      window.addEventListener('release-save', () => release(), { once: true });
      ready();
    }));
  }), CONVERSATIONS_KEY);
  await writer.locator('#chat-system-toggle').click();
  await writer.locator('#chat-system').fill('Last edit');
  await writer.goto('about:blank');
  await other.evaluate(() => window.dispatchEvent(new Event('release-save')));
  const reopened = await open();
  const saved = await reopened.evaluate(key => JSON.parse(localStorage.getItem(key)), CONVERSATIONS_KEY);
  assert.deepEqual(saved.conversations.map(chat => chat.system), ['Last edit', 'Keep this too']);
});

test('a failed trim does not discard the in-memory backup', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const page = await open();
  await seedHistory(page, MAX_CONVERSATIONS);
  const editing = await open();
  await editing.locator('#chat-new').click();
  await editing.locator('#chat-system-toggle').click();
  await editing.locator('#chat-system').fill('Large edit'.repeat(300));
  await fillStorage(editing);
  const backup = await exportChats(editing);
  await editing.locator('#chat-trim').click();
  await editing.evaluate(key => navigator.locks.request(key, () => {}), CONVERSATIONS_KEY);
  assert.deepEqual(await exportChats(editing), backup);
});

test('history overflowing across tabs can be exported and trimmed as one merged history', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const page = await open();
  await seedHistory(page, MAX_CONVERSATIONS - 1);
  const first = await open();
  const second = await open();
  await first.locator('#chat-new').click();
  await first.evaluate(key => navigator.locks.request(key, () => {}), CONVERSATIONS_KEY);
  const firstChat = await first.evaluate(key => JSON.parse(localStorage.getItem(key)).current, CONVERSATIONS_KEY);
  await second.locator('#chat-new').click();
  await second.evaluate(key => navigator.locks.request(key, () => {}), CONVERSATIONS_KEY);
  const backup = await exportChats(second);
  assert.equal(backup.conversations.length, MAX_CONVERSATIONS + 1);
  assert.ok(backup.conversations.some(c => c.id === firstChat));

  // A concurrent change invalidates the old warning, leaving every chat available.
  await first.locator('#chat-system-toggle').click();
  await first.locator('#chat-system').fill('After the backup');
  await first.evaluate(key => navigator.locks.request(key, () => {}), CONVERSATIONS_KEY);
  await second.locator('#chat-trim').click();
  await second.evaluate(key => navigator.locks.request(key, () => {}), CONVERSATIONS_KEY);
  const updated = await exportChats(second);
  assert.equal(updated.conversations.length, MAX_CONVERSATIONS + 1);
  assert.equal(updated.conversations.find(c => c.id === firstChat).system, 'After the backup');
  await second.locator('#chat-trim').click();
  await second.evaluate(key => navigator.locks.request(key, () => {}), CONVERSATIONS_KEY);
  assert.deepEqual(await second.evaluate(key => JSON.parse(localStorage.getItem(key)).conversations, CONVERSATIONS_KEY), updated.conversations.slice(0, MAX_CONVERSATIONS));
});

test('a malformed saved conversation cannot prevent startup or be overwritten on the next edit', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const page = await open();
  const malformed = JSON.stringify({ conversations: [{ ...newConversation(), messages: null }] });
  await page.evaluate(({ key, malformed }) => localStorage.setItem(key, malformed), { key: CONVERSATIONS_KEY, malformed });
  const editing = await open();
  await editing.locator('#chat-system-toggle').click();
  await editing.locator('#chat-system').fill('Recover me');
  await editing.locator('#chat-save-issue').waitFor();
  assert.equal(await editing.evaluate(key => localStorage.getItem(key), CONVERSATIONS_KEY), malformed);
  assert.equal((await exportChats(editing)).conversations[0].system, 'Recover me');
});

test('migration leaves malformed legacy history intact for recovery', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const page = await open();
  await page.evaluate(([key, legacy]) => {
    localStorage.removeItem(key);
    localStorage.setItem(legacy, JSON.stringify([null]));
  }, [CONVERSATIONS_KEY, LEGACY_HISTORY_KEY]);
  const editing = await open();
  assert.equal(await editing.evaluate(key => localStorage.getItem(key), LEGACY_HISTORY_KEY), '[null]');
  assert.equal(await editing.evaluate(key => localStorage.getItem(key), CONVERSATIONS_KEY), null);
});

test('recovery preserves a newer edit and clears prior peer consent on the recovered copy', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const page = await open();
  const chat = { ...newConversation({ model_id: 'model' }), approved_model: 'model', approved_destination: 'a network peer' };
  await page.evaluate(({ key, chat }) => {
    const version = system => ({ current: chat.id, conversations: [{ ...chat, system }] });
    localStorage.setItem(key, JSON.stringify(version('Current')));
    localStorage.setItem(key + ':closing:' + crypto.randomUUID(), JSON.stringify({ before: version('Original'), after: version('Unsent') }));
  }, { key: CONVERSATIONS_KEY, chat });
  const reopened = await open();
  const saved = await reopened.evaluate(key => JSON.parse(localStorage.getItem(key)), CONVERSATIONS_KEY);
  assert.equal(saved.conversations.find(c => c.id === chat.id).system, 'Current');
  const recovered = saved.conversations.find(c => c.system === 'Unsent');
  assert.ok(recovered);
  assert.equal(recovered.approved_destination, null);
  assert.equal(recovered.approved_model, null);
  assert.equal(await reopened.evaluate(key => Object.keys(localStorage).some(k => k.startsWith(key + ':closing:')), CONVERSATIONS_KEY), false);
});

test('a recovered edit stays exportable if quota prevents committing it on startup', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const page = await open();
  const system = 'Recovered system prompt'.repeat(100);
  await page.evaluate(({ key, system }) => {
    const before = JSON.parse(localStorage.getItem(key));
    const after = structuredClone(before);
    after.conversations[0].system = system;
    localStorage.setItem(key + ':closing:' + crypto.randomUUID(), JSON.stringify({ before, after }));
  }, { key: CONVERSATIONS_KEY, system });
  await fillStorage(page);
  const restored = await open();
  assert.equal((await exportChats(restored)).conversations[0].system, system);
  assert.equal(await restored.locator('#chat-save-issue').isVisible(), true);
});

test('an edit that failed to merge is recoverable even after the save finished', { skip: await absent('chromium') }, async t => {
  const open = await openChat(t);
  const first = await open();
  const other = await open();
  for (const [page, text] of [[first, 'First'], [other, 'Second']] as const) {
    await page.locator('#chat-system-toggle').click();
    await page.locator('#chat-system').fill(text);
    await page.evaluate(key => navigator.locks.request(key, () => {}), CONVERSATIONS_KEY);
  }
  await other.locator('#chat-save-issue').waitFor();
  await other.goto('about:blank');
  const reopened = await open();
  assert.deepEqual((await exportChats(reopened)).conversations.map(c => c.system).sort(), ['First', 'Second']);
});
