import { test } from 'node:test';
import assert from 'node:assert/strict';

import { acceptedSampling, acceptsImages, acceptsThinking, branchAt, branchOf, chatChanges, conversationMarkdown, conversationModel, conversationTitle, dataUrlBytes, exceedsChatLimits, markdownFileName, matchesSearch, MAX_BRANCHES, MAX_CHAT_IMAGE_BYTES, MAX_CHAT_IMAGES, MAX_CONVERSATIONS, MAX_MESSAGES, MAX_STOP_LENGTH, MAX_STOP_SEQUENCES, MAX_STORED_IMAGE_CHARS, MAX_STORED_LENGTH, mergeConversations, needsChatApproval, newConversation, requestMessages, requestRouting, requestSampling, requestTurns, restoreConversations, revokeChatApproval, SAMPLING_FIELDS, sortedConversations, switchBranch, trimConversations, typedSampling, validConversationStore, validImage, withImageParts } from '../../../src/shared/ui/conversations.ts';
import { ROUTE_SORTS } from '../../../src/shared/economy/provider-score.ts';
import { DEFAULT_ROUTE, InvalidRequestError, MAX_IMAGE_BYTES, MAX_IMAGES, MAX_STOP_SEQUENCES as NODE_MAX_STOP_SEQUENCES, inferenceRequest, routePreferences } from '../../../src/shared/protocol/inference-request.ts';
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
  // Revoking takes back the approval itself: the same conversation asks again for the same peer.
  const revoked = structuredClone(approved);
  revokeChatApproval(revoked);
  assert.deepEqual([revoked.approved_destination, revoked.approved_model], [null, null]);
  assert.equal(needsChatApproval(revoked, 'm', peer), true);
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

// A small PNG as a data URL, and one of `bytes` decoded bytes.
const PNG = 'data:image/png;base64,iVBORw0KGgo=';
const imageOf = bytes => `data:image/png;base64,${'A'.repeat(Math.ceil(bytes / 3) * 4)}`;
const chatRequest = (fields = {}, messages: unknown[] = [turn('user', 'hi')]) => inferenceRequest({ kind: 'chat', messages, max_tokens: 1, ...fields });

test('the chat\'s sampling ranges and image limits are the node\'s own', () => {
  for (const [field, range] of Object.entries(SAMPLING_FIELDS)) {
    if (!range) continue;
    assert.doesNotThrow(() => chatRequest({ [field]: range.min }), field);
    assert.doesNotThrow(() => chatRequest({ [field]: range.max }), field);
    if (field === 'seed') continue;
    assert.throws(() => chatRequest({ [field]: range.min - 0.01 }), InvalidRequestError, field);
    assert.throws(() => chatRequest({ [field]: range.max + 0.01 }), InvalidRequestError, field);
  }
  assert.equal(MAX_STOP_SEQUENCES, NODE_MAX_STOP_SEQUENCES);
  assert.doesNotThrow(() => chatRequest({ stop: Array.from({ length: MAX_STOP_SEQUENCES }, () => 'x'.repeat(MAX_STOP_LENGTH)) }));
  assert.throws(() => chatRequest({ stop: ['x'.repeat(MAX_STOP_LENGTH + 1)] }), InvalidRequestError);
  assert.equal(MAX_CHAT_IMAGES, MAX_IMAGES);
  assert.equal(MAX_CHAT_IMAGE_BYTES, MAX_IMAGE_BYTES);
});

test('sampling is sent only where the owner set it and the target honors it', () => {
  const every = Object.keys(SAMPLING_FIELDS);
  const engine = { model_id: 'a', local: true, cluster: null, sampling: every };
  const pool = { model_id: 'b', local: true, cluster: { mode: 'pipeline' }, sampling: ['temperature', 'top_p', 'seed'] };
  const peer = { model_id: 'c', local: false, sampling: every };
  assert.deepEqual(acceptedSampling(engine), every);
  assert.deepEqual(acceptedSampling(peer), every);
  assert.deepEqual(acceptedSampling(pool), ['temperature', 'top_p', 'seed']);
  // A pool model is never offered more than the pool reads, whatever its engine is said to honor.
  assert.deepEqual(acceptedSampling({ ...pool, sampling: every, cluster: { mode: 'pipeline-coop' } }), ['temperature', 'top_p', 'seed']);
  assert.deepEqual(acceptedSampling({ listing: true, copies: [engine, peer] }), every);
  assert.deepEqual(acceptedSampling({ listing: true, copies: [engine, pool] }), ['temperature', 'top_p', 'seed']);
  assert.deepEqual(acceptedSampling(undefined), []);
  // Where it is not known what the engine honors, nothing is offered: an engine of an unknown kind,
  // a model from a node too old to say, a listing with such a copy or with no copies.
  assert.deepEqual(acceptedSampling({ model_id: 'd', local: true, cluster: null, sampling: [] }), []);
  assert.deepEqual(acceptedSampling({ model_id: 'e', local: false }), []);
  assert.deepEqual(acceptedSampling({ listing: true, copies: [engine, { model_id: 'e', local: false }] }), []);
  assert.deepEqual(acceptedSampling({ listing: true, copies: [] }), []);
  // Only the fields the page knows, in its own order.
  assert.deepEqual(acceptedSampling({ local: false, sampling: ['stop', 'mirostat', 'seed'] }), ['seed', 'stop']);

  const conversation = { sampling: { temperature: 0.7, stop: ['END'], frequency_penalty: 1 } };
  assert.deepEqual(requestSampling(conversation, acceptedSampling(engine)), conversation.sampling);
  assert.deepEqual(requestSampling(conversation, acceptedSampling(pool)), { temperature: 0.7 });
  assert.deepEqual(requestSampling(conversation, acceptedSampling({ local: false })), {});
  assert.deepEqual(requestSampling({}, every), {});
  // What is sent is a request the node takes.
  assert.doesNotThrow(() => chatRequest(requestSampling(conversation, every)));
});

test('the Thinking switch is for a target known to reason, and unknown is no', () => {
  assert.ok(acceptsThinking({ local: true, thinking: true, capabilities: null }));
  assert.ok(!acceptsThinking({ local: true, thinking: false, capabilities: { chat: true } }));
  assert.ok(!acceptsThinking({ local: true, thinking: null, capabilities: null }));
  assert.ok(acceptsThinking({ local: false, capabilities: ['chat', 'thinking'] }));
  assert.ok(!acceptsThinking({ local: false, capabilities: ['chat'] }));
  assert.ok(acceptsThinking({ listing: true, copies: [{ capabilities: ['thinking'] }, { local: true, thinking: true, capabilities: {} }] }));
  assert.ok(!acceptsThinking({ listing: true, copies: [{ capabilities: ['thinking'] }, { capabilities: ['chat'] }] }));
  assert.ok(!acceptsThinking({ listing: true, copies: [] }));
  assert.ok(!acceptsThinking(undefined));
});

test('typed sampling is read within its range, and empty is unset', () => {
  assert.equal(typedSampling('temperature', '0.8'), 0.8);
  assert.equal(typedSampling('temperature', ''), undefined);
  assert.equal(typedSampling('temperature', '3'), undefined);
  assert.equal(typedSampling('top_p', '-0.1'), undefined);
  assert.equal(typedSampling('seed', '42'), 42);
  assert.equal(typedSampling('seed', '4.2'), undefined);
  assert.deepEqual(typedSampling('stop', 'END\n\n###'), ['END', '###']);
  assert.equal(typedSampling('stop', ''), undefined);
  assert.equal(typedSampling('stop', Array.from({ length: MAX_STOP_SEQUENCES + 1 }, () => 'x').join('\n')), undefined);
});

test('a stored conversation with sampling, a pin, images or forks out of shape is refused', () => {
  const store = conversation => ({ current: conversation.id, conversations: [conversation] });
  const base = newConversation({ model_id: 'm' });
  assert.ok(validConversationStore(store({ ...base, pinned: true, sampling: { temperature: 1, stop: ['x'] } })));
  assert.ok(!validConversationStore(store({ ...base, pinned: 'yes' })));
  assert.ok(!validConversationStore(store({ ...base, sampling: { temperature: 5 } })));
  assert.ok(!validConversationStore(store({ ...base, sampling: { top_k: 5 } })));
  assert.ok(validConversationStore(store({ ...base, messages: [{ ...turn('user', 'look'), images: [PNG] }] })));
  assert.ok(!validConversationStore(store({ ...base, messages: [{ ...turn('assistant', 'look'), images: [PNG] }] })));
  assert.ok(!validConversationStore(store({ ...base, messages: [{ ...turn('user', 'look'), images: ['https://example.com/a.png'] }] })));
  assert.ok(!validConversationStore(store({ ...base, messages: [{ ...turn('user', 'look'), images: Array(MAX_CHAT_IMAGES + 1).fill(PNG) }] })));
  const forked = { ...base, messages: [turn('user', 'a')] };
  branchAt(forked, 0, turn('user', 'b'));
  assert.ok(validConversationStore(store(forked)));
  assert.ok(!validConversationStore(store({ ...base, messages: [{ ...turn('user', 'b'), fork: { at: 1, tails: [[turn('assistant', 'x')], null] } }] })));
  assert.ok(!validConversationStore(store({ ...base, messages: [{ ...turn('user', 'b'), fork: { at: 0, tails: [[turn('user', 'x')], null] } }] })));
});

test('an image is a data URL of a type the node takes, within its size', () => {
  assert.ok(validImage(PNG));
  assert.ok(!validImage('data:image/svg+xml;base64,PHN2Zz4='));
  assert.ok(!validImage('data:image/png,raw'));
  assert.ok(!validImage(imageOf(MAX_CHAT_IMAGE_BYTES + 3)));
});

test('images go to a model that takes them, as content parts the node accepts', () => {
  const conversation = { ...newConversation({ model_id: 'm' }), system: 'Be brief.', messages: [{ ...turn('user', 'what is this?'), images: [PNG, PNG] }, turn('assistant', 'A dot.'), { ...turn('user', ''), images: [PNG] }] };
  const sent = requestMessages(conversation);
  assert.deepEqual(sent[1], { role: 'user', content: [{ type: 'text', text: 'what is this?' }, { type: 'image_url', image_url: { url: PNG } }, { type: 'image_url', image_url: { url: PNG } }] });
  assert.deepEqual(sent[3], { role: 'user', content: [{ type: 'image_url', image_url: { url: PNG } }] });
  assert.doesNotThrow(() => chatRequest({}, sent));
  // A model that takes no images is sent the text alone, and a message that was only an image is left out.
  assert.deepEqual(requestMessages(conversation, { images: false }), [turn('system', 'Be brief.'), turn('user', 'what is this?'), turn('assistant', 'A dot.')]);
  // The text is scanned before the images are put back beside it.
  const turns = requestTurns(conversation);
  assert.deepEqual(turns[1], { role: 'user', content: 'what is this?', images: [PNG, PNG] });
  assert.deepEqual(withImageParts([{ ...turns[1], content: '[EMAIL_1]' }])[0].content[0], { type: 'text', text: '[EMAIL_1]' });

  assert.ok(acceptsImages({ local: true, capabilities: { chat: true, images: true } }));
  assert.ok(!acceptsImages({ local: true, capabilities: null }));
  assert.ok(acceptsImages({ local: false, capabilities: ['chat', 'images'] }));
  assert.ok(!acceptsImages({ local: false, capabilities: ['chat'] }));
  assert.ok(acceptsImages({ listing: true, copies: [{ capabilities: ['images'] }, { capabilities: { images: true } }] }));
  assert.ok(!acceptsImages({ listing: true, copies: [{ capabilities: ['images'] }, { capabilities: { images: false } }] }));
  assert.ok(!acceptsImages({ listing: true, copies: [] }));
});

test('editing any message starts a branch, keeps the old one, and only the shown one is sent', () => {
  const conversation = { ...newConversation({ model_id: 'm' }), messages: [turn('user', 'q1'), turn('assistant', 'a1'), turn('user', 'q2'), turn('assistant', 'a2')] };
  branchAt(conversation, 0, turn('user', 'q1 again'));
  assert.deepEqual(branchOf(conversation.messages[0]), { at: 1, count: 2 });
  assert.deepEqual(requestMessages(conversation), [turn('user', 'q1 again')]);
  conversation.messages.push(turn('assistant', 'b1'));

  switchBranch(conversation, 0, 0);
  assert.deepEqual(requestMessages(conversation), [turn('user', 'q1'), turn('assistant', 'a1'), turn('user', 'q2'), turn('assistant', 'a2')]);
  assert.deepEqual(branchOf(conversation.messages[0]), { at: 0, count: 2 });
  // A fork inside a version travels with it.
  branchAt(conversation, 2, turn('user', 'q2 again'));
  switchBranch(conversation, 0, 1);
  assert.deepEqual(requestMessages(conversation), [turn('user', 'q1 again'), turn('assistant', 'b1')]);
  switchBranch(conversation, 0, 0);
  assert.deepEqual(requestMessages(conversation), [turn('user', 'q1'), turn('assistant', 'a1'), turn('user', 'q2 again')]);
  assert.deepEqual(branchOf(conversation.messages[2]), { at: 1, count: 2 });
  assert.equal(branchOf(conversation.messages[1]), null);
  // Switching to the version shown, or one that is not there, changes nothing.
  const before = structuredClone(conversation);
  switchBranch(conversation, 0, 0);
  switchBranch(conversation, 0, 7);
  switchBranch(conversation, 1, 0);
  assert.deepEqual(conversation, before);
  assert.ok(validConversationStore({ current: conversation.id, conversations: [conversation] }));
});

test('a fork keeps at most MAX_BRANCHES versions, dropping the oldest not shown', () => {
  const conversation = { ...newConversation({ model_id: 'm' }), messages: [turn('user', 'v0')] };
  for (let i = 1; i <= MAX_BRANCHES + 3; i++) branchAt(conversation, 0, turn('user', `v${i}`));
  assert.deepEqual(branchOf(conversation.messages[0]), { at: MAX_BRANCHES - 1, count: MAX_BRANCHES });
  assert.equal(branchOf(conversation.messages[0]) && (conversation.messages[0] as { fork?: { tails: { content: string }[][] } }).fork.tails[0][0].content, 'v4');
  assert.ok(validConversationStore({ current: conversation.id, conversations: [conversation] }));
});

test('pinned conversations come first, and search matches a title or the text of a message shown', () => {
  const [a, b, c] = ['a', 'b', 'c'].map(title => ({ ...newConversation(), title }));
  assert.deepEqual(sortedConversations([a, { ...b, pinned: true }, c, { ...a, id: 'd', pinned: true }]).map(x => x.id), [b.id, 'd', a.id, c.id]);
  const chat = { ...newConversation(), messages: [turn('user', 'Tell me about Rust lifetimes'), turn('assistant', 'Borrow checker...'), turn('error', 'zebra')] };
  assert.ok(matchesSearch(chat, ''));
  assert.ok(matchesSearch(chat, 'rust'));
  assert.ok(matchesSearch(chat, 'BORROW lifetimes'));
  assert.ok(!matchesSearch(chat, 'rust python'));
  assert.ok(!matchesSearch(chat, 'zebra'), 'the app\'s notices are not searched');
  assert.ok(matchesSearch({ ...chat, title: 'Systems' }, 'systems'));
});

test('a conversation exports as Markdown with its turns, never its notices or reasoning', () => {
  const chat = {
    ...newConversation({ model_name: 'Qwen3' }), title: 'Rust: lifetimes?', system: 'Be brief.\nUse examples.',
    messages: [{ ...turn('user', 'Explain'), images: [PNG] }, { ...turn('assistant', 'They **scope** borrows.'), reasoning: 'hmm', model_name: 'Qwen3 4B' }, turn('error', 'failed'), { ...turn('assistant', ''), stopped: true }],
  };
  assert.equal(conversationMarkdown(chat), '# Rust: lifetimes?\n\nModel: Qwen3\n\n**System prompt**\n\n> Be brief.\n> Use examples.\n\n## You\n\nExplain\n\n*1 image attached*\n\n## Reply (Qwen3 4B)\n\nThey **scope** borrows.\n');
  assert.equal(markdownFileName(chat), 'rust-lifetimes.md');
  assert.equal(markdownFileName({ ...newConversation(), title: '日本語' }), 'conversation.md');
});

test('the store is over its limits past fifty conversations, two hundred messages in one, or four million characters, and not before', () => {
  const chat = (messages = 1, content = 'hi') => ({ ...newConversation(), messages: Array.from({ length: messages }, () => turn('user', content)) });
  const store = conversations => ({ current: conversations[0].id, conversations });
  assert.equal(exceedsChatLimits(store(Array.from({ length: MAX_CONVERSATIONS }, () => chat()))), false);
  assert.equal(exceedsChatLimits(store(Array.from({ length: MAX_CONVERSATIONS + 1 }, () => chat()))), true);
  assert.equal(exceedsChatLimits(store([chat(MAX_MESSAGES)])), false);
  assert.equal(exceedsChatLimits(store([chat(MAX_MESSAGES + 1)])), true);
  // One message long enough to take the store past what a browser keeps.
  assert.equal(exceedsChatLimits(store([chat(1, 'x'.repeat(MAX_STORED_LENGTH))])), true);
  assert.equal(exceedsChatLimits(store([chat(1, 'x'.repeat(MAX_STORED_LENGTH / 2))])), false);
  // And a store trimmed (in place) is within them again, the open conversation kept.
  const over = store(Array.from({ length: MAX_CONVERSATIONS + 5 }, () => chat(MAX_MESSAGES + 3)));
  trimConversations(over);
  assert.equal(exceedsChatLimits(over), false);
  assert.equal(over.conversations.length, MAX_CONVERSATIONS);
  assert.ok(over.conversations.some(c => c.id === over.current));
});

test('a data URL\'s decoded size counts its padding, and an image past the limits is not one the chat keeps', () => {
  assert.equal(dataUrlBytes('data:image/png;base64,AAAA'), 3);
  assert.equal(dataUrlBytes('data:image/png;base64,AAA='), 2);
  assert.equal(dataUrlBytes('data:image/png;base64,AA=='), 1);
  assert.equal(validImage('data:image/png;base64,iVBORw0KGgo='), true);
  assert.equal(validImage('data:image/svg+xml;base64,PHN2Zz4='), false, 'an SVG can carry script');
  assert.equal(validImage('data:image/png;base64,not base64!'), false);
  assert.equal(validImage(`data:image/png;base64,${'A'.repeat(MAX_STORED_IMAGE_CHARS)}`), false);
  assert.equal(validImage(42), false);
});
