import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  MAX_CONVERSATIONS, MAX_MESSAGES, MAX_STORED_LENGTH,
  chatChanges, conversationModel, conversationTitle, needsChatApproval, mergeConversations, newConversation, requestMessages, requestRouting, restoreConversations, trimConversations,
} from '../../../src/shared/ui/conversations.ts';
import { ROUTE_SORTS } from '../../../src/shared/economy/provider-score.ts';
import { DEFAULT_ROUTE, inferenceRequest, routePreferences } from '../../../src/shared/protocol/inference-request.ts';
import { generator } from '../../support/receipt-fixtures.ts';

type Restore = (saved, legacyHistory?) => ReturnType<typeof restoreConversations>;
type NewConversation = Parameters<typeof newConversation>[0];

const turn = (role, content) => ({ role, content });

test('a first run carries the old single history over as the first conversation', () => {
  const answered = { mode: 'local', peer: null, nickname: null, price: null, cost: 0, truncated: false };
  const legacy = [turn('user', 'Hello there'), { ...turn('assistant', 'Hi'), answered_by: answered, truncated: false }, turn('system', 'No model can answer yet.')];
  const store = restoreConversations(null, legacy);
  assert.equal(store.conversations.length, 1);
  assert.equal(store.current, store.conversations[0].id);
  assert.deepEqual(store.conversations[0].messages, [legacy[0], legacy[1], turn('error', 'No model can answer yet.')]);
  // The old notice is not mistaken for a system prompt.
  assert.deepEqual(requestMessages(store.conversations[0]), [turn('user', 'Hello there'), turn('assistant', 'Hi')]);

  // Once conversations are stored, an old history left behind is not read again.
  const again = restoreConversations(structuredClone(store), [turn('user', 'stale')]);
  assert.deepEqual(again, store);
});

test('a store always opens on a conversation', () => {
  for (const legacy of [null, [], 'not a history']) {
    const store = restoreConversations(null, legacy);
    assert.deepEqual([store.conversations.length, store.conversations[0].messages, store.current], [1, [], store.conversations[0].id]);
  }
  const [kept, other] = [newConversation({ model_id: 'm1' }), newConversation({ model_id: 'm2' })];
  assert.equal((restoreConversations as Restore)({ current: other.id, conversations: [kept, other] }).current, other.id);
  assert.equal((restoreConversations as Restore)({ current: 'gone', conversations: [kept, other] }).current, kept.id);
});

test('a reply that was still arriving when the page closed comes back marked as cut short', () => {
  const conversation = { ...newConversation({ model_id: 'm' }), messages: [turn('user', 'q'), { ...turn('assistant', 'half a rep'), pending: true }] };
  const store = (restoreConversations as Restore)({ current: conversation.id, conversations: [conversation] });
  assert.deepEqual(store.conversations[0].messages[1], { ...turn('assistant', 'half a rep'), truncated: true });
});

// Longer than the cut a title is made at (48 characters and an ellipsis, in conversations.ts), and shorter than the message here.
const TITLE_AT_MOST = 60;

test('a title is the given name, else the start of the first message', () => {
  const conversation = newConversation({ model_id: 'm' });
  assert.equal(conversationTitle(conversation), 'New conversation');
  conversation.messages.push(turn('error', 'No model'), turn('user', `  first line ${'long '.repeat(30)}\nsecond line`));
  const title = conversationTitle(conversation);
  assert.ok(title.startsWith('first line long') && title.length < TITLE_AT_MOST && !title.includes('second'), title);
  assert.equal(conversationTitle({ ...conversation, title: 'Named' }), 'Named');
});

test('a model is sent the system prompt first, then only the turns that have text, never a reply\'s reasoning', () => {
  const conversation = { ...newConversation({ model_id: 'm' }), messages: [turn('user', 'a'), { ...turn('assistant', ''), stopped: true }, turn('error', 'failed'), turn('user', 'b'), { ...turn('assistant', 'c'), answered_by: {}, reasoning: 'Let me think.' }, turn('user', 'd'), { ...turn('assistant', ''), reasoning: 'Thinking until the limit', finish_reason: 'length' }] };
  // A reply's reasoning stays behind, and a reply that was all reasoning is not sent at all.
  const turns = [turn('user', 'a'), turn('user', 'b'), turn('assistant', 'c'), turn('user', 'd')];
  assert.deepEqual(requestMessages(conversation), turns);
  assert.deepEqual(requestMessages({ ...conversation, system: '   ' }), turns);
  assert.deepEqual(requestMessages({ ...conversation, system: ' Be brief. ' }), [turn('system', 'Be brief.'), ...turns]);
});

test('the fullest conversation the store keeps is still one request the node accepts', () => {
  const conversation = { ...newConversation({ model_id: 'm' }), system: 'Be brief.', messages: Array.from({ length: MAX_MESSAGES + 30 }, (_, i) => turn(i % 2 ? 'assistant' : 'user', `turn ${i}`)) };
  const store = { current: conversation.id, conversations: [conversation] };
  trimConversations(store);
  assert.equal(conversation.messages.length, MAX_MESSAGES);
  assert.equal(conversation.messages.at(-1).content, `turn ${MAX_MESSAGES + 29}`);
  assert.doesNotThrow(() => inferenceRequest({ kind: 'chat', messages: requestMessages(conversation), max_tokens: 1 }), 'the node refuses a list of messages this long');
});

test('a trimmed store is within every limit, keeps the open conversation and drops the oldest first', () => {
  const random = generator(11);
  for (let run = 0; run < 12; run++) {
    const conversations = Array.from({ length: 1 + Math.floor(random() * 2 * MAX_CONVERSATIONS) }, (_, i) => ({
      ...newConversation({ model_id: 'm' }),
      title: `c${i}`,
      messages: Array.from({ length: Math.floor(random() * 6) }, (_, j) => turn('user', `${i}.${j} ${'x'.repeat(Math.floor(random() ** 4 * MAX_STORED_LENGTH / 20))}`)),
    }));
    const current = conversations[Math.floor(random() * conversations.length)];
    const store = { current: current.id, conversations: [...conversations] };
    trimConversations(store);

    assert.ok(store.conversations.length <= MAX_CONVERSATIONS, `run ${run}`);
    assert.ok(JSON.stringify(store).length <= MAX_STORED_LENGTH, `run ${run}`);
    assert.ok(store.conversations.includes(current), `run ${run}`);
    // What is left is the newest conversations, in their order, plus the open one.
    const others = store.conversations.filter(c => c !== current);
    assert.deepEqual(others, conversations.filter(c => c !== current).slice(0, others.length));
  }
});

test('one conversation too large to store loses its earliest messages and keeps its latest', () => {
  // Ten messages of an eighth of what the store holds each: at least six of them still fit.
  const [written, fitAtLeast] = [10, 6];
  const conversation = { ...newConversation({ model_id: 'm' }), messages: Array.from({ length: written }, (_, i) => turn('user', `${i} ${'x'.repeat(MAX_STORED_LENGTH / 8)}`)) };
  const store = { current: conversation.id, conversations: [conversation] };
  trimConversations(store);
  assert.ok(JSON.stringify(store).length <= MAX_STORED_LENGTH);
  assert.ok(conversation.messages.length >= fitAtLeast && conversation.messages.length < written, String(conversation.messages.length));
  assert.ok(conversation.messages.at(-1).content.startsWith('9 '));
});

test('a conversation keeps its model by id, follows it by name when the id has changed, and otherwise takes the first that can answer', () => {
  const [first, renamed, second] = [{ model_id: 'a', name: 'alpha' }, { model_id: 'b2', name: 'beta' }, { model_id: 'c', name: 'beta' }];
  const models = [first, renamed, second];
  const talkingTo = (model_id, model_name) => conversationModel({ ...newConversation({ model_id, model_name }) }, models);

  assert.equal(talkingTo('c', 'beta'), second);
  // The model was known by its name when it was chosen and is known by its weights now: same name, new id.
  assert.equal(talkingTo('b1', 'beta'), renamed);
  assert.equal(talkingTo('gone', 'nowhere'), first);
  // A conversation stored before names were kept has only an id to go by.
  assert.equal(conversationModel({ model_id: 'gone' } as Parameters<typeof conversationModel>[0], models), first);
  assert.equal(talkingTo('', ''), first);
  assert.equal(conversationModel(newConversation(), []), undefined);
  // A new conversation takes over the model of the one it was started from.
  const next = newConversation({ ...newConversation({ model_id: 'c', model_name: 'beta' }), messages: ['kept out'] } as NewConversation);
  assert.deepEqual([next.model_id, next.model_name, next.messages], ['c', 'beta', []]);
});

test('off-device approval is specific to the current model and route and cannot survive a reset', () => {
  const fresh = newConversation();
  const peer = 'a network peer';
  const approved = { ...fresh, model_id: 'm', approved_model: 'm', approved_destination: peer, messages: [turn('user', 'history')] };
  assert.equal(needsChatApproval(fresh, 'm', peer), false);
  assert.equal(needsChatApproval({ ...fresh, model_id: 'gone' }, 'm', peer), true);
  assert.equal(needsChatApproval({ ...fresh, system: 'private' }, 'm', peer), true);
  assert.equal(needsChatApproval(approved, 'm', peer), false);
  assert.equal(needsChatApproval(approved, 'other', peer), true);
  assert.equal(needsChatApproval(approved, 'm', 'an engine on a LAN'), true);
  assert.equal(needsChatApproval({ ...approved, model_id: 'other' }, 'm', peer), true);
  assert.equal(needsChatApproval({ ...approved, messages: [] }, 'm', peer), true);
  assert.equal(needsChatApproval({ ...fresh, approved_destination: null }, 'm', peer), true);
});

test('a conversation asks its peers for the route it chose, when the node offers it, and for the least bits per weight chosen for a listing, as the node reads a request', () => {
  const routed = fields => requestRouting({ ...newConversation(), ...fields } as Parameters<typeof requestRouting>[0], ROUTE_SORTS, { local: false });
  const read = fields => routePreferences(routed(fields));
  // Balanced is no route at all: the node's own order.
  assert.deepEqual([routed({}), routed({ route: null })], [{ mode: 'p2p' }, { mode: 'p2p' }]);
  assert.deepEqual(read({}), DEFAULT_ROUTE);
  for (const sort of ROUTE_SORTS) assert.deepEqual(read({ route: sort }), { ...DEFAULT_ROUTE, sort });
  // A route the node does not offer, such as one a newer page stored, is not sent.
  assert.deepEqual(requestRouting({ ...newConversation(), route: 'latency' } as unknown as Parameters<typeof requestRouting>[0], ['price'], { local: false }), { mode: 'p2p' });
  assert.deepEqual(read({ route: 'price', min_bits_per_weight: 8.5 }), { ...DEFAULT_ROUTE, sort: 'price', min_bits_per_weight: 8.5 });
  // A new conversation keeps the route of the one it was started from, and not a listing's least bits per weight.
  const next = newConversation({ ...newConversation({ model_id: 'hf:a/b', model_name: 'a/b' }), route: 'price', min_bits_per_weight: 8 } as NewConversation);
  assert.deepEqual([next.model_id, next.route, (next as { min_bits_per_weight?: number }).min_bits_per_weight], ['hf:a/b', 'price', undefined]);
});

test('an engine selection cannot fall through to a peer if the model disappears between selection and inference', () => {
  for (const local of [true, false]) {
    const request = requestRouting({ route: null, min_bits_per_weight: 8 }, ROUTE_SORTS, { local });
    assert.equal(request.mode, local ? 'local' : 'p2p');
    assert.equal(routePreferences(request).min_bits_per_weight, 8);
  }
});

test('saving a tab preserves unrelated changes and rejects concurrent edits or deletion of the same chat', () => {
  const a = newConversation();
  const b = newConversation();
  const created = newConversation();
  const base = { current: a.id, conversations: [a, b] };
  const remote = { ...a, title: 'Saved elsewhere' };
  const local = { ...b, title: 'Edited here' };
  const latest = { current: created.id, conversations: [created, remote, b] };
  assert.deepEqual(mergeConversations(base, { ...base, conversations: [a, local] }, latest),
    { current: created.id, conversations: [created, remote, local] });
  const edited = { ...base, conversations: [{ ...a, title: 'Conflict' }, b] };
  assert.equal(mergeConversations(base, edited, latest), null);
  assert.equal(mergeConversations(base, edited, { current: b.id, conversations: [b] }), null);
  assert.equal(mergeConversations(base, { current: b.id, conversations: [b] }, latest), null);
});

test('the request stays within the turn limit when longer history is awaiting export', () => {
  const messages = Array.from({ length: MAX_MESSAGES + 1 }, (_, i) => turn('user', String(i)));
  assert.deepEqual(requestMessages({ system: '', messages }), messages.slice(1));
});

test('empty answers and error notices do not evict real turns from the prompt', () => {
  const turns = Array.from({ length: MAX_MESSAGES }, (_, i) => turn('user', String(i)));
  const messages = [...turns, turn('error', 'Unavailable'), turn('assistant', '')];
  assert.deepEqual(requestMessages({ system: '', messages }), turns);
});

test('unreadable chat data never enters the live message list', () => {
  const chat = newConversation();
  for (const broken of [
    [], { conversations: {} }, { conversations: [null] }, { conversations: [chat, chat] },
    { conversations: [{ ...chat, system: 42 }] },
    { conversations: [{ ...chat, messages: [null] }] },
    { conversations: [{ ...chat, messages: [{ role: 'user', content: [] }] }] },
    { conversations: [{ ...chat, messages: [{ role: 'invalid', content: 'message' }] }] },
  ]) {
    const recovered = restoreConversations(broken, null);
    assert.equal(recovered.conversations.length, 1);
    assert.notEqual(recovered.current, chat.id);
    assert.deepEqual(recovered.conversations[0].messages, []);
  }
  assert.deepEqual(restoreConversations(null, [null]).conversations[0].messages, []);
});

test('a closing tab records only changed chats and can replay additions, edits and removals', () => {
  const [kept, changed, removed, added] = Array.from({ length: 4 }, () => newConversation());
  const base = { current: removed.id, conversations: [kept, changed, removed] };
  const local = { current: added.id, conversations: [added, kept, { ...changed, title: 'Saved' }] };
  const { before, after } = chatChanges(base, local);
  assert.ok(!JSON.stringify({ before, after }).includes(kept.id));
  assert.deepEqual(mergeConversations(before, after, base), local);
  assert.deepEqual(mergeConversations(before, after, local), local);
});
