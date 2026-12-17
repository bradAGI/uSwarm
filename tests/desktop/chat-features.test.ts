// Chat's own features in the real page, against a real node and a real engine: branching on an
// edit, a conversation's sampling options, searching and pinning, system prompt presets, and the
// Markdown export.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { chromium, type Page } from 'playwright';

import { CONVERSATIONS_KEY, SYSTEM_PRESETS_KEY } from '../../src/page/store/storage.ts';
import { conversationMarkdown, newConversation } from '../../src/shared/ui/conversations.ts';
import { acceptNotice, ALONE, ENGINES, llamaServerOrStandIn, MODEL, request, startNode } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

// The page leaves sampling to the engine, so the engine samples greedily: a prompt gets the same reply every time.
const GREEDY = ['--temp', '0'];
// Short replies keep each turn quick; the page sends this as `max_tokens`.
const MAX_TOKENS = 12;

// A node with `engine` and the chat open in Chromium, its model chosen and replies kept short.
async function openChat(t, engine) {
  const node = await startNode(t, { ...ALONE, engines: [engine.url] });
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.goto(node.url);
  await showChat(page);
  await page.locator('#chat-options-btn').click();
  await page.locator('#chat-max-tokens').fill(String(MAX_TOKENS));
  await page.locator('#chat-options-btn').click();
  const { body } = await request(node, 'GET', '/api/state');
  return { page, modelId: body.engines[0].models[0].model_id as string };
}

async function showChat(page: Page) {
  await acceptNotice(page);
  await page.locator('#nav [data-view="chat"]').click();
  await page.locator('#model-menu [data-model-id][aria-selected="true"]').waitFor({ state: 'attached' });
}

const saved = (page: Page) => page.evaluate(key => JSON.parse(localStorage.getItem(key)), CONVERSATIONS_KEY);
const openConversation = async (page: Page) => {
  const store = await saved(page);
  return store.conversations.find(c => c.id === store.current);
};

// Sends `text` from the composer and resolves to the request body once the reply to it is saved
// and the composer is idle again.
async function send(page: Page, text: string) {
  const sent = page.waitForRequest(req => req.url().endsWith('/v1/chat/completions'));
  await page.locator('#chat-prompt').fill(text);
  await page.locator('#chat-prompt').press('Enter');
  const req = await sent;
  await page.waitForFunction(({ key, text }) => {
    const store = JSON.parse(localStorage.getItem(key));
    const { messages } = store.conversations.find(c => c.id === store.current);
    const last = messages.at(-1);
    return messages.at(-2)?.content === text && last.role !== 'user' && !last.pending;
  }, { key: CONVERSATIONS_KEY, text });
  await page.locator('#chat-send').waitFor();
  const { messages } = await openConversation(page);
  assert.equal(messages.at(-1).role, 'assistant', messages.at(-1).content);
  return req.postDataJSON();
}

const words = (text: string) => text.split(/\s+/).filter(Boolean).join(' ');
const shownReply = async (page: Page) => words(await page.locator('.chat-message.assistant .chat-bubble').innerText());
const shownPrompt = (page: Page) => page.locator('.chat-message.user .chat-bubble').innerText();

test('editing a message starts a branch, and the switcher shows each version with its own reply', { skip: await absent('chromium', 'llama-server') }, async t => {
  // A stand-in engine answers every prompt alike; llama-server's replies tell the versions apart.
  const engine = await ENGINES['llama-server'](t, MODEL, { options: GREEDY });
  const { page } = await openChat(t, engine);
  await send(page, 'Once upon a time');
  const [first, firstReply] = (await openConversation(page)).messages;

  await page.locator('.chat-message.user [data-act="edit"]').click();
  await page.locator('#chat-editing').waitFor();
  assert.equal(await page.locator('#chat-prompt').inputValue(), 'Once upon a time');
  const edited = await send(page, 'The little dog ran');
  // Only the version shown goes to the model.
  assert.deepEqual(edited.messages, [{ role: 'user', content: 'The little dog ran' }]);
  assert.equal(await page.locator('#chat-editing').isHidden(), true);

  const conversation = await openConversation(page);
  const secondReply = conversation.messages[1];
  assert.notEqual(secondReply.content, firstReply.content);
  assert.deepEqual(conversation.messages, [
    { role: 'user', content: 'The little dog ran', fork: { at: 1, tails: [[first, firstReply], null] } },
    secondReply,
  ]);
  const count = page.locator('.chat-branch__count');
  assert.equal(await count.innerText(), '2/2');
  assert.equal(await shownReply(page), words(secondReply.content));

  await page.locator('[data-act="branch-prev"]').click();
  await page.locator('.chat-branch__count', { hasText: '1/2' }).waitFor();
  assert.equal(await shownPrompt(page), 'Once upon a time');
  assert.equal(await shownReply(page), words(firstReply.content));
  assert.equal(await page.locator('[data-act="branch-prev"]').isDisabled(), true);
  await page.waitForFunction(key => {
    const store = JSON.parse(localStorage.getItem(key));
    return store.conversations[0].messages[0].fork?.at === 0;
  }, CONVERSATIONS_KEY);
  // Both versions are kept: the one shown in `messages`, the other in the fork.
  assert.deepEqual((await openConversation(page)).messages, [
    { ...first, fork: { at: 0, tails: [null, [{ role: 'user', content: 'The little dog ran' }, secondReply]] } },
    firstReply,
  ]);

  await page.locator('[data-act="branch-next"]').click();
  await page.locator('.chat-branch__count', { hasText: '2/2' }).waitFor();
  assert.equal(await shownPrompt(page), 'The little dog ran');
  assert.equal(await shownReply(page), words(secondReply.content));
});

test('the sampling options set for a conversation are sent with its request, and only those', { skip: await absent('chromium') }, async t => {
  const { page, modelId } = await openChat(t, await llamaServerOrStandIn(t, MODEL, { options: GREEDY }));
  await page.locator('#chat-options-btn').click();
  await page.locator('#chat-temperature').fill('0.7');
  await page.locator('#chat-top-p').fill('0.9');
  await page.locator('#chat-seed').fill('42');
  await page.locator('#chat-stop-sequences').fill('The end\nLily');
  await page.locator('#chat-options-btn').click();
  const body = await send(page, 'Once upon a time');
  assert.deepEqual(body, {
    model: modelId,
    messages: [{ role: 'user', content: 'Once upon a time' }],
    max_tokens: MAX_TOKENS,
    temperature: 0.7,
    top_p: 0.9,
    seed: 42,
    stop: ['The end', 'Lily'],
    mode: 'local',
    stream: true,
    stream_options: { include_usage: true },
  });
  assert.deepEqual((await openConversation(page)).sampling, { temperature: 0.7, top_p: 0.9, seed: 42, stop: ['The end', 'Lily'] });
});

test('searching finds a conversation by its text, and a pinned one stays on top after a reload', { skip: await absent('chromium') }, async t => {
  const { page } = await openChat(t, await llamaServerOrStandIn(t));
  const chat = (question: string, answer: string) => ({ ...newConversation(), messages: [{ role: 'user', content: question }, { role: 'assistant', content: answer }] });
  const conversations = [chat('Tell me about ships', 'They sail.'), chat('What is a lighthouse?', 'A tower with a lamp.'), chat('Name a bird', 'A robin.')];
  await page.evaluate(({ key, conversations }) => localStorage.setItem(key, JSON.stringify({ current: conversations[0].id, conversations })), { key: CONVERSATIONS_KEY, conversations });
  await page.reload();
  await showChat(page);
  const rows = () => page.locator('#conversations li[data-id]').evaluateAll(items => items.map(item => (item as HTMLElement).dataset.id));
  assert.deepEqual(await rows(), conversations.map(c => c.id));

  // A word of a reply finds its conversation, whatever its case.
  await page.locator('#chat-search').fill('TOWER lamp');
  await page.locator(`#conversations li[data-id="${conversations[1].id}"]:only-child`).waitFor();
  await page.locator('#chat-search').fill('nothing like this');
  await page.locator('#conversations .conversation--none').waitFor();
  await page.locator('#chat-search').fill('');
  await page.locator('#conversations li[data-id]').nth(2).waitFor();

  const last = conversations[2];
  await page.locator(`#conversations li[data-id="${last.id}"] [data-act="pin"]`).click();
  await page.locator(`#conversations li[data-id="${last.id}"][data-pinned]:first-child`).waitFor();
  await page.waitForFunction(({ key, id }) => JSON.parse(localStorage.getItem(key)).conversations.find(c => c.id === id).pinned === true, { key: CONVERSATIONS_KEY, id: last.id });
  assert.deepEqual(await rows(), [last.id, conversations[0].id, conversations[1].id]);
  // Pinning changes the flag alone: the stored order and every message stay as they were.
  const pinnedState = ({ id, messages, pinned }: { id: string, messages: unknown[], pinned?: boolean }) => ({ id, messages, pinned: pinned ?? false });
  assert.deepEqual((await saved(page)).conversations.map(pinnedState), [conversations[0], conversations[1], { ...last, pinned: true }].map(pinnedState));

  await page.reload();
  await showChat(page);
  assert.deepEqual(await rows(), [last.id, conversations[0].id, conversations[1].id]);
  assert.equal(await page.locator(`#conversations li[data-id="${last.id}"] [data-act="pin"]`).getAttribute('aria-pressed'), 'true');
});

test('a saved system prompt preset, applied to a new conversation, is sent as its system prompt', { skip: await absent('chromium') }, async t => {
  const { page } = await openChat(t, await llamaServerOrStandIn(t, MODEL, { options: GREEDY }));
  const prompt = 'Tell every story about a cat.';
  await page.locator('#chat-system-toggle').click();
  await page.locator('#chat-system').fill(prompt);
  await page.locator('#chat-preset-save').click();
  await page.locator('#modal #preset-name').fill('Cats');
  await page.locator('#modal button[type="submit"]').click();
  await page.locator('#modal #preset-name').waitFor({ state: 'detached' });
  assert.deepEqual(await page.evaluate(key => JSON.parse(localStorage.getItem(key)), SYSTEM_PRESETS_KEY), [{ name: 'Cats', text: prompt }]);
  await send(page, 'Once upon a time');

  await page.locator('#chat-new').click();
  await page.waitForFunction(key => JSON.parse(localStorage.getItem(key)).conversations.length === 2, CONVERSATIONS_KEY);
  assert.equal(await page.locator('#chat-system').inputValue(), '');
  await page.locator('#chat-preset').selectOption('Cats');
  await page.locator('#chat-preset-apply').click();
  assert.equal(await page.locator('#chat-system').inputValue(), prompt);
  const body = await send(page, 'Hello');
  assert.deepEqual(body.messages, [{ role: 'system', content: prompt }, { role: 'user', content: 'Hello' }]);
  const store = await saved(page);
  assert.deepEqual(store.conversations.map(c => c.system), [prompt, prompt]);
  assert.notEqual(store.conversations[0].id, store.conversations[1].id);
});

test('the Markdown export downloads the conversation with its messages', { skip: await absent('chromium') }, async t => {
  const { page } = await openChat(t, await llamaServerOrStandIn(t, MODEL, { options: GREEDY }));
  await page.locator('#chat-system-toggle').click();
  await page.locator('#chat-system').fill('Be brief.');
  await send(page, 'Once upon a time');
  await send(page, 'Then what happened?');
  const conversation = await openConversation(page);
  const [, firstReply, , secondReply] = conversation.messages;

  const download = page.waitForEvent('download');
  await page.locator('#chat-export').click();
  await page.locator('#chat-export-menu [data-export-as="markdown"]').click();
  const file = await download;
  assert.equal(file.suggestedFilename(), 'once-upon-a-time.md');
  const text = await readFile(await file.path(), 'utf8');
  assert.equal(text, conversationMarkdown(conversation));
  assert.ok(firstReply.content && secondReply.content);
  assert.equal(text, [
    '# Once upon a time',
    `Model: ${conversation.model_name}`,
    '**System prompt**\n\n> Be brief.',
    '## You\n\nOnce upon a time',
    `## Reply (${firstReply.model_name})\n\n${firstReply.content}`,
    '## You\n\nThen what happened?',
    `## Reply (${secondReply.model_name})\n\n${secondReply.content}`,
  ].join('\n\n') + '\n');
});
