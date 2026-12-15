import assert from 'node:assert/strict';
import { test } from 'node:test';
import { chromium } from 'playwright';

import { newConversation } from '../../src/shared/ui/conversations.ts';
import { CONVERSATIONS_KEY } from '../../src/page/store/storage.ts';
import { acceptNotice, pinned, pushedStateWhen, request, sharing, startKeyedEngine, startNode, startRelay, TOKEN_MAX_PRICE } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

test('sending a saved local conversation to a replacement peer requires approval and cancel keeps the draft', { skip: await absent('chromium') }, async t => {
  const relay = await startRelay(t);
  const engine = await startKeyedEngine(t, '', 'replacement');
  await startNode(t, { ...pinned(relay), ...sharing(engine) });
  const node = await startNode(t, { ...pinned(relay), max_price: TOKEN_MAX_PRICE });
  await pushedStateWhen(node, state => state.network_models.some(model => model.name === engine.model));
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  const conversation = newConversation({ model_id: 'gone' });
  conversation.messages.push({ role: 'user', content: 'private history' }, { role: 'assistant', content: 'local reply', answered_by: { mode: 'local' } });
  await page.addInitScript(({ key, chat }) => localStorage.setItem(key, JSON.stringify({ current: chat.id, conversations: [chat] })), { key: CONVERSATIONS_KEY, chat: conversation });
  await page.goto(node.url);
  await acceptNotice(page);
  await page.locator('#chat-route:not([disabled])').waitFor();
  const prompt = page.locator('#chat-prompt');
  const sent = [];
  page.on('request', req => {
    if (req.url().endsWith('/v1/chat/completions')) sent.push(req.postDataJSON());
  });
  await prompt.fill('follow-up');
  page.once('dialog', dialog => dialog.dismiss());
  await prompt.press('Enter');
  assert.equal(await prompt.inputValue(), 'follow-up');
  assert.deepEqual(sent, []);

  page.once('dialog', dialog => dialog.accept());
  const sentRequest = page.waitForRequest(req => req.url().endsWith('/v1/chat/completions'));
  await prompt.press('Enter');
  const accepted = await sentRequest;
  const body = accepted.postDataJSON();
  assert.equal(body.mode, 'p2p');
  const response = await accepted.response();
  assert.equal(response.status(), 200);
  await response.finished();
  // An old tab that still sees a local engine must never be silently routed to this peer.
  const refused = await request(node, 'POST', '/v1/chat/completions', { ...body, stream: false, mode: 'local' });
  assert.equal(refused.status, 404);
  assert.deepEqual(body.messages.map(message => message.content), ['private history', 'local reply', 'follow-up']);
});
