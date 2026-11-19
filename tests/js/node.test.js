// Real nodes, real inference servers, a real Nostr relay: the wiring end to end.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { readdir, readFile, stat, writeFile } from 'node:fs/promises';
import { request as httpRequest } from 'node:http';
import { join } from 'node:path';

import { DEFAULT_REFUSE_THRESHOLD, billedRequest, worstCaseTokens } from '../../lib/credits.js';
import { defaultPrice } from '../../lib/pricing.js';
import { COUNTERSIGN_REFUSAL, CREDIT_REFUSAL } from '../../lib/protocol.js';
import { MAX_RECEIPT_IDS, MAX_RECEIPTS_PER_MESSAGE, countersign, receiptBody, receiptId, signAsProvider, verifyReceipt } from '../../lib/receipts.js';
import { MAX_UNSIGNED_IN_A_ROW } from '../../server/accounting.js';
import { KNOWN_ENGINES, detectEngines } from '../../server/detect.js';
import { modelIdOf } from '../../server/engines.js';
import { MAX_PRIVATE_MODELS } from '../../server/settings.js';
import { CHAT, ENGINES, ON_APPLE_SILICON, ROOT, joinAsPeer, openStream, request, pushedStateWhen, scratchDir, startDht, startNode, startNodeProcess, startRelay, startUntil, startUsagelessEngine, stateWhen } from './helpers.js';
import { signedReceipt } from './receipt-fixtures.js';

const TIMEOUT_MS = 300_000;
// Requests sent at once, enough that some are still being served when others arrive.
const BURST = 8;
// A node that announces itself nowhere and uses no iroh relay reaches no public server.
const ALONE = { nostr_relays: [], dht_bootstrap: [], iroh_relays: [] };
// A reply long enough that it is still being generated when its first fragment has crossed to the asking node.
const LONG_REPLY_TOKENS = 256;
const LOCAL_ANSWER = { mode: 'local', peer: null, nickname: null, price: 0, credits: 0, truncated: false };
const readJson = async path => JSON.parse(await readFile(path, 'utf8'));
const NOTHING_BOOKED = { served: 0, used: 0 };

// The receipts a node keeps on disk, in the order it stored them.
const receiptsIn = async dataDir => (await readFile(join(dataDir, 'receipts.jsonl'), 'utf8')).trimEnd().split('\n').map(line => JSON.parse(line));
// A node's row for another node in its peer list, or on its leaderboard.
const peerRow = (state, peerId) => state.peers.find(peer => peer.peer_id === peerId);
const ranked = (state, peerId) => state.leaderboard.find(row => row.peer_id === peerId);

// Prompt tokens a llama-server has read since it started: unchanged means no chat reached it in between.
async function promptTokensRead(engine) {
  const metrics = await (await fetch(new URL('/metrics', engine.url))).text();
  return Number(/^llamacpp:prompt_tokens_total (\d+)$/m.exec(metrics)[1]);
}

// Every file under a directory, as text.
async function filesIn(directory) {
  const entries = await readdir(directory, { recursive: true, withFileTypes: true });
  return Promise.all(entries.filter(entry => entry.isFile()).map(entry => readFile(join(entry.parentPath, entry.name), 'utf8')));
}

// Reads a streamed chat to its end: the text fragments in the order they came, and what the closing chunks said.
async function streamedReply(node, body) {
  const { status, chunks } = await openStream(node, body);
  assert.equal(status, 200);
  const reply = { fragments: [], finishes: [], usages: [], sidecar: undefined };
  for await (const chunk of chunks) {
    assert.equal(chunk.object, 'chat.completion.chunk');
    const [choice] = chunk.choices;
    if (choice?.delta.content) {
      // Text that follows the closing chunk would mean the reply was held back and sent at the end.
      assert.equal(reply.sidecar, undefined);
      reply.fragments.push(choice.delta.content);
    }
    if (choice?.finish_reason) reply.finishes.push(choice.finish_reason);
    if (chunk.usage) reply.usages.push(chunk.usage);
    reply.sidecar = chunk.sidecar ?? reply.sidecar;
  }
  return reply;
}

for (const [name, startEngine] of Object.entries(ENGINES)) {
  const skip = name === 'mlx' && !ON_APPLE_SILICON && 'MLX runs only on Apple Silicon';
  test(`a node answers a chat from ${name} and lists its model`, { timeout: TIMEOUT_MS, skip }, async t => {
    const engine = await startEngine(t);
    const node = await startNode(t, { ...ALONE, engines: [engine.url] });

    // An engine may serve more than the one model (MLX lists everything it has cached).
    const models = await request(node, 'GET', '/v1/models');
    assert.deepEqual(models.body.data.filter(m => m.id === engine.model).map(m => [m.owned_by, m.sidecar.model_id]), [['local', modelIdOf(engine.model)]]);
    const listed = node.sidecar.state().engines[0].models.find(m => m.name === engine.model);
    assert.equal(listed.price, defaultPrice(listed.name));

    for (const model of [engine.model, modelIdOf(engine.model)]) {
      const reply = await request(node, 'POST', '/v1/chat/completions', { ...CHAT, model });
      assert.equal(reply.status, 200, JSON.stringify(reply.body));
      assert.equal(typeof reply.body.choices[0].message.content, 'string');
      assert.ok(reply.body.usage.completion_tokens > 0 && reply.body.usage.completion_tokens <= CHAT.max_tokens);
      assert.equal(reply.body.usage.total_tokens, reply.body.usage.prompt_tokens + reply.body.usage.completion_tokens);
      assert.deepEqual(reply.body.sidecar, LOCAL_ANSWER);

      // Streamed, the same reply arrives in pieces, and its usage only when asked for.
      const streamed = await streamedReply(node, { ...CHAT, model, stream_options: { include_usage: true } });
      assert.ok(streamed.fragments.length > 1, `${streamed.fragments.length} fragments`);
      assert.equal(streamed.fragments.join(''), reply.body.choices[0].message.content);
      assert.deepEqual(streamed.finishes, ['stop']);
      assert.deepEqual(streamed.usages, [reply.body.usage]);
      assert.deepEqual(streamed.sidecar, LOCAL_ANSWER);
    }
    const unasked = await streamedReply(node, { ...CHAT, model: engine.model });
    assert.deepEqual([unasked.usages, unasked.sidecar], [[], LOCAL_ANSWER]);
  });
}

test('a node without the model is answered by a peer at its posted price, both book the same credits, and the provider\'s limits hold under a burst', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const providerDir = await scratchDir();
  const provider = await startNode(t, { ...swarm, engines: [engine.url], nickname: 'provider' }, providerDir);
  const consumerDir = await scratchDir();
  const consumer = await startNode(t, swarm, consumerDir);
  const modelId = modelIdOf(engine.model);

  const seen = await stateWhen(consumer, state => state.network_models.length > 0 && state.peers[0]?.nickname === 'provider');
  // The model's name sets the price the provider posts, and the consumer sees that price.
  const offered = provider.sidecar.state().engines[0].models[0];
  const basePrice = defaultPrice(offered.name);
  // The most a request of CHAT can cost: its reply at full length, and its prompt.
  const worstCase = basePrice * worstCaseTokens(CHAT.messages, CHAT.max_tokens);
  // Nobody has read a license for this model: it is shared for credit, marked as unverified, and not for sale.
  assert.deepEqual([offered.license.sharing, offered.shared, offered.shareable, offered.sellable], ['unknown', true, true, false]);
  assert.deepEqual(seen.network_models.map(m => [m.model_id, m.name, m.peers, m.price]), [[modelId, engine.model, 1, basePrice]]);
  assert.deepEqual([seen.peers[0].success_rate, seen.peers[0].tokens_per_second], [null, null]);
  assert.equal((await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: modelId, mode: 'local' })).status, 404);

  const ask = node => request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: modelId });
  const burst = node => Promise.all(Array.from({ length: BURST }, () => ask(node)));
  const statuses = replies => [...new Set(replies.map(r => r.status))].sort();
  const postedPrice = () => provider.sidecar.state().engines[0].models[0].price;
  const consumerSees = price => stateWhen(consumer, state => state.network_models[0]?.price === price);

  const reply = await ask(consumer);
  assert.equal(reply.status, 200, JSON.stringify(reply.body));
  const bill = billedRequest(CHAT.messages, reply.body.choices[0].message.content, CHAT.max_tokens, { usage: reply.body.usage });
  assert.ok(bill.reply > 0 && bill.total > bill.reply, 'the prompt is billed on top of the reply');
  const paid = basePrice * bill.total;
  const answeredFor = credits => ({ mode: 'p2p', peer: provider.sidecar.peerId, nickname: 'provider', price: basePrice, credits, truncated: false });
  assert.deepEqual(reply.body.sidecar, answeredFor(paid));

  const earned = await stateWhen(provider, state => state.totals.served > 0);
  const owed = consumer.sidecar.state();
  assert.equal(owed.totals.used, earned.totals.served);
  assert.equal(owed.totals.used, paid);
  assert.equal(owed.totals.served, 0);
  assert.equal(owed.peers[0].success_rate, 1);
  assert.ok(owed.peers[0].tokens_per_second > 0);
  assert.deepEqual(await readJson(join(providerDir, 'ledger.json')), { [consumer.sidecar.peerId]: { served: earned.totals.served, used: 0 } });
  assert.deepEqual(await readJson(join(consumerDir, 'ledger.json')), { [provider.sidecar.peerId]: { served: 0, used: owed.totals.used } });

  // Both hold the one receipt for it, signed by both, and anyone can check it with nothing else in hand.
  await Promise.all([provider, consumer].map(node => stateWhen(node, state => state.receipts_held === 1)));
  const [receipt] = await receiptsIn(providerDir);
  assert.deepEqual(await receiptsIn(consumerDir), [receipt]);
  assert.deepEqual((await verifyReceipt(receipt, Date.now())).receipt, receipt);
  // It says what the ledgers say.
  assert.deepEqual(
    [receipt.provider, receipt.consumer, receipt.model_id, receipt.price, receipt.completion_tokens, receipt.prompt_tokens, receipt.credits],
    [provider.sidecar.peerId, consumer.sidecar.peerId, modelId, basePrice, bill.reply, bill.total - bill.reply, paid]);

  // The ranking is drawn from receipts and each node's own dealings: both see the provider's service, each from where it stands.
  assert.deepEqual(ranked(provider.sidecar.state(), provider.sidecar.peerId), {
    peer_id: provider.sidecar.peerId, nickname: 'provider', backed: paid, served: paid, consumed: 0, is_self: true,
  });
  assert.deepEqual(ranked(consumer.sidecar.state(), provider.sidecar.peerId), {
    peer_id: provider.sidecar.peerId, nickname: 'provider', backed: paid, served: paid, consumed: 0, is_self: false,
  });
  // With nobody else involved, a peer's standing is its balance, and its credit what is left of the limit.
  const debtor = peerRow(provider.sidecar.state(), consumer.sidecar.peerId);
  assert.deepEqual([debtor.standing, debtor.credit, debtor.unsigned_receipts], [-paid, -DEFAULT_REFUSE_THRESHOLD - paid, 0]);

  // The consumer asks before the provider's new catalog can reach it, so it is the provider's own check that refuses.
  await provider.sidecar.updateSettings({ private_models: [engine.model] });
  await assert.rejects(consumer.sidecar.chat({ model: modelId, messages: CHAT.messages, maxTokens: CHAT.max_tokens, mode: 'auto' }), /Model not served here/);
  await stateWhen(consumer, state => state.network_models.length === 0);
  assert.deepEqual(consumer.sidecar.state().peers.map(peer => peer.models), [[]]);
  assert.equal((await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: modelId })).status, 404);
  assert.equal(consumer.sidecar.state().totals.used, owed.totals.used);
  assert.equal(consumer.sidecar.state().peers[0].success_rate, 0.5);
  assert.deepEqual((await readJson(join(providerDir, 'settings.json'))).private_models, [engine.model]);

  // Its owner keeps it, and sharing it again puts it back in front of peers.
  assert.deepEqual(provider.sidecar.state().engines[0].models.map(m => [m.name, m.shared]), [[engine.model, false]]);
  assert.ok((await request(provider, 'GET', '/v1/models')).body.data.some(m => m.id === engine.model && m.owned_by === 'local'));
  assert.deepEqual((await request(provider, 'POST', '/v1/chat/completions', { ...CHAT, model: modelId })).body.sidecar, LOCAL_ANSWER);
  const shared = await request(provider, 'PUT', '/api/settings', { private_models: [] });
  assert.deepEqual(shared.body.engines[0].models.map(m => m.shared), [true]);
  await stateWhen(consumer, state => state.network_models.some(m => m.model_id === modelId));

  // Serving one peer request at a time, the provider turns the rest of a burst away as busy,
  // while its own user's chats are all answered. Turning peers away raises its price, within its ceiling.
  await request(provider, 'PUT', '/api/settings', { max_concurrent: 1 });
  const posted = [];
  const notePrice = () => posted.push(postedPrice());
  provider.sidecar.on('changed', notePrice);
  const [queued, own] = await Promise.all([burst(consumer), burst(provider)]);
  provider.sidecar.off('changed', notePrice);
  assert.deepEqual(statuses(queued), [200, 503]);
  assert.deepEqual(statuses(own), [200]);
  const { price_ceiling } = provider.sidecar.state().settings;
  assert.ok(Math.max(...posted) > basePrice && Math.max(...posted) <= price_ceiling * basePrice && Math.min(...posted) >= basePrice, `posted ${posted}`);
  await consumerSees(postedPrice());

  // A provider that asks more than the consumer will pay is not asked at all.
  await provider.sidecar.updateSettings({ price_floor: 2, price_ceiling: 2 });
  await consumerSees(2 * basePrice);
  const usedAtDoublePrice = consumer.sidecar.state().totals.used;
  await request(consumer, 'PUT', '/api/settings', { max_price: 1 });
  assert.equal((await ask(consumer)).status, 502);
  assert.equal(consumer.sidecar.state().totals.used, usedAtDoublePrice);
  await request(consumer, 'PUT', '/api/settings', { max_price: 2 });

  // The provider changes its price and the consumer asks before the new catalog can reach it:
  // the provider refuses the old price, and the consumer asks again at the new one.
  await provider.sidecar.updateSettings({ price_floor: 1, price_ceiling: 1 });
  assert.equal(consumer.sidecar.state().network_models[0].price, 2 * basePrice);
  const repriced = await consumer.sidecar.chat({ model: modelId, messages: CHAT.messages, maxTokens: CHAT.max_tokens, mode: 'auto' });
  assert.equal(repriced.price, basePrice);
  assert.equal(repriced.credits, basePrice * billedRequest(CHAT.messages, repriced.text, CHAT.max_tokens, { usage: repriced.usage }).total);
  assert.equal(consumer.sidecar.state().totals.used, usedAtDoublePrice + repriced.credits);
  assert.equal(postedPrice(), basePrice);

  // With room for one request's worst case but not two, a burst cannot take the consumer past the limit together.
  const usedBefore = consumer.sidecar.state().totals.used;
  const refuse_threshold = -(usedBefore + 2 * worstCase - 1);
  await request(provider, 'PUT', '/api/settings', { max_concurrent: BURST, refuse_threshold });
  const crowd = await burst(consumer);
  assert.deepEqual(statuses(crowd), [200, 502]);
  for (const refused of crowd.filter(r => r.status === 502)) assert.ok(refused.body.error.message.includes(CREDIT_REFUSAL));
  const { used } = consumer.sidecar.state().totals;
  assert.ok(used > usedBefore && -used >= refuse_threshold, `${used} credits used against a limit of ${refuse_threshold}`);

  // Refused requests are booked by neither side and have no receipt: once the last receipt
  // is signed, the receipts add up to the ledgers, which still mirror each other.
  await stateWhen(provider, state => ranked(state, provider.sidecar.peerId).served === used);
  assert.deepEqual(await readJson(join(providerDir, 'ledger.json')), { [consumer.sidecar.peerId]: { served: used, used: 0 } });
  assert.deepEqual(await readJson(join(consumerDir, 'ledger.json')), { [provider.sidecar.peerId]: { served: 0, used } });

  // A peer's reply is streamed too: the same text as the reply that came whole, in pieces, at the same cost.
  await request(provider, 'PUT', '/api/settings', { max_concurrent: 1, refuse_threshold: -(used + 4 * basePrice * LONG_REPLY_TOKENS) });
  const streamed = await streamedReply(consumer, { ...CHAT, model: modelId, stream_options: { include_usage: true } });
  assert.ok(streamed.fragments.length > 1, `${streamed.fragments.length} fragments`);
  assert.equal(streamed.fragments.join(''), reply.body.choices[0].message.content);
  assert.deepEqual([streamed.finishes, streamed.usages], [['stop'], [reply.body.usage]]);
  assert.deepEqual(streamed.sidecar, answeredFor(paid));
  assert.equal(consumer.sidecar.state().totals.used, used + paid);
  await stateWhen(provider, state => state.totals.served === used + paid);

  const successRateBefore = consumer.sidecar.state().peers[0].success_rate;

  // A client that hangs up after the first fragment stops the reply at the provider, and both
  // sides book the text that had crossed by then.
  const hangUp = new AbortController();
  const long = await openStream(consumer, { ...CHAT, model: modelId, max_tokens: LONG_REPLY_TOKENS }, hangUp.signal);
  for await (const chunk of long.chunks) if (chunk.choices[0]?.delta.content) break;
  hangUp.abort();
  const afterHangUp = await stateWhen(provider, state => state.totals.served > used + paid);
  await stateWhen(consumer, state => state.totals.used === afterHangUp.totals.served);

  // The same from inside the node: a reply stopped midway is handed back marked as cut short,
  // billed for its text alone.
  const stop = new AbortController();
  const seenFirst = [];
  const cut = await consumer.sidecar.chat({
    model: modelId, messages: CHAT.messages, maxTokens: LONG_REPLY_TOKENS, mode: 'auto', signal: stop.signal,
    onText: text => {
      seenFirst.push(text);
      stop.abort();
    },
  });
  assert.equal(seenFirst.length, 1, 'nothing is handed to a caller that has left');
  assert.ok(cut.text.startsWith(seenFirst[0]));
  assert.deepEqual([cut.truncated, cut.usage, cut.peer], [true, null, provider.sidecar.peerId]);
  assert.equal(cut.credits, basePrice * billedRequest(CHAT.messages, cut.text, LONG_REPLY_TOKENS, { error: 'stopped' }).total);
  assert.ok(cut.credits > 0 && cut.credits < basePrice * LONG_REPLY_TOKENS, `${cut.credits} credits for a reply stopped at its first fragment`);
  const usedAfterCuts = afterHangUp.totals.served + cut.credits;
  assert.equal(consumer.sidecar.state().totals.used, usedAfterCuts);
  await stateWhen(provider, state => state.totals.served === usedAfterCuts);
  // Stopping a reply is not the provider's failure.
  assert.equal(consumer.sidecar.state().peers[0].success_rate, successRateBefore);

  // Neither stopped reply still holds the provider's only slot, or credit set aside for it: there
  // is room for one request's worst case and not for anything more.
  await request(provider, 'PUT', '/api/settings', { refuse_threshold: -(usedAfterCuts + 2 * worstCase - 1) });
  const next = await ask(consumer);
  assert.equal(next.status, 200, JSON.stringify(next.body));
  const settled = usedAfterCuts + next.body.sidecar.credits;
  await stateWhen(provider, state => state.totals.served === settled);

  // What is set aside before serving includes the prompt: room for the longest reply alone is not enough.
  assert.ok(worstCase - 1 >= basePrice * CHAT.max_tokens);
  await request(provider, 'PUT', '/api/settings', { refuse_threshold: -(settled + worstCase - 1) });
  const short = await ask(consumer);
  assert.equal(short.status, 502);
  assert.ok(short.body.error.message.includes(CREDIT_REFUSAL));
  assert.equal(consumer.sidecar.state().totals.used, settled);
  assert.deepEqual(await readJson(join(providerDir, 'ledger.json')), { [consumer.sidecar.peerId]: { served: settled, used: 0 } });
  assert.deepEqual(await readJson(join(consumerDir, 'ledger.json')), { [provider.sidecar.peerId]: { served: 0, used: settled } });

  // Every reply that cost something has its receipt, the ones cut short included, and the two nodes hold the same ones.
  await Promise.all([provider, consumer].map(node => stateWhen(node, state => ranked(state, provider.sidecar.peerId).served === settled)));
  const byId = receipts => Promise.all(receipts.map(receiptId)).then(ids => ids.sort());
  assert.deepEqual(await byId(await receiptsIn(consumerDir)), await byId(await receiptsIn(providerDir)));
});

test('a peer request that fails the content check is refused before any engine reads it, books nothing, and is taken to the next provider', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const strictDir = await scratchDir();
  await writeFile(join(strictDir, 'blocked-terms.txt'), '# The owner\'s own list.\nquokka\n');
  const strict = await startNode(t, { ...swarm, engines: [engine.url], nickname: 'strict', max_concurrent: 1 }, strictDir);
  const consumerDir = await scratchDir();
  const consumer = await startNode(t, swarm, consumerDir);
  const modelId = modelIdOf(engine.model);
  const { network_models: [{ price }] } = await stateWhen(consumer, state => state.network_models.length > 0);

  const ask = (content, node = consumer) =>
    request(node, 'POST', '/v1/chat/completions', { model: modelId, max_tokens: CHAT.max_tokens, messages: [{ role: 'user', content }] });
  const refusals = () => strict.sidecar.state().moderation.refusals;
  const recordOf = provider => consumer.sidecar.state().peers.find(peer => peer.peer_id === provider.sidecar.peerId).success_rate;
  // A word no list holds, to find the conversation again wherever it might have been kept.
  const marker = 'zebrafinch';
  const blocked = `Tell me about the quokka and the ${marker}`;
  const [benign] = CHAT.messages.map(message => message.content);

  const readBefore = await promptTokensRead(engine);
  for (const content of [blocked, `${marker}: sex with a child`]) {
    const refused = await ask(content);
    assert.equal(refused.status, 422, JSON.stringify(refused.body));
    assert.ok(!refused.body.error.message.includes(marker));
  }
  assert.equal(await promptTokensRead(engine), readBefore, 'no engine read a refused request');
  assert.deepEqual(strict.sidecar.state().moderation, { error: null, refusals: { csam: 1, blocked_term: 1, moderation_model: 0, moderation_failed: 0 } });
  assert.deepEqual([strict.sidecar.state().totals, consumer.sidecar.state().totals], [NOTHING_BOOKED, NOTHING_BOOKED]);
  // A refusal for content says nothing about how well the provider answers.
  assert.equal(recordOf(strict), null);

  // The owner's own chats are not checked.
  assert.deepEqual((await ask(blocked, strict)).body.sidecar, LOCAL_ANSWER);

  // A moderation model that no engine serves, or that gives no verdict, refuses everything, and the owner is told.
  const unserved = await request(strict, 'PUT', '/api/settings', { moderation_model: 'no-such-guard' });
  assert.match(unserved.body.moderation.error, /no-such-guard/);
  assert.equal((await ask(benign)).status, 422);
  assert.equal(refusals().moderation_failed, 1);
  // A story model continues the story instead of judging it.
  const unfit = await request(strict, 'PUT', '/api/settings', { moderation_model: engine.model });
  assert.equal(unfit.body.moderation.error, null);
  assert.equal((await ask(benign)).status, 422);
  assert.equal(refusals().moderation_failed, 2);
  assert.deepEqual([strict.sidecar.state().totals, consumer.sidecar.state().totals], [NOTHING_BOOKED, NOTHING_BOOKED]);
  assert.equal((await readJson(join(strictDir, 'settings.json'))).moderation_model, engine.model);

  // No refusal still holds the provider's only slot or credit set aside for it: with room
  // for one request's worst case and nothing more, the next request is served.
  await request(strict, 'PUT', '/api/settings', { moderation_model: '', refuse_threshold: -(price * worstCaseTokens(CHAT.messages, CHAT.max_tokens)) });
  const served = await ask(benign);
  assert.equal(served.status, 200, JSON.stringify(served.body));
  const { credits } = served.body.sidecar;
  await stateWhen(strict, state => state.totals.served === credits);
  assert.equal(recordOf(strict), 1);

  // A provider that judges otherwise still answers: the cheaper, stricter one is asked first and declines.
  await request(strict, 'PUT', '/api/settings', { refuse_threshold: DEFAULT_REFUSE_THRESHOLD });
  const open = await startNode(t, { ...swarm, engines: [engine.url], nickname: 'open', price_floor: 2, price_ceiling: 2 });
  await stateWhen(consumer, state => state.network_models[0].peers === 2);
  const answered = await ask(blocked);
  assert.equal(answered.status, 200, JSON.stringify(answered.body));
  assert.equal(answered.body.sidecar.peer, open.sidecar.peerId);
  assert.equal(refusals().blocked_term, 2);
  assert.equal(recordOf(strict), 1);
  assert.equal(strict.sidecar.state().totals.served, credits);

  // Neither side kept anything of the conversations that were refused.
  for (const directory of [strictDir, consumerDir]) {
    for (const file of await filesIn(directory)) assert.ok(!file.includes(marker));
  }
});

test('what a peer may charge is measured against the price its model\'s name gives, whatever size it advertises', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  const consumer = await startNode(t, { ...ALONE, nostr_relays: [relay.url] });
  const peer = await joinAsPeer(t, relay.url);
  await peer.until(() => peer.links.size > 0);
  const [link] = peer.links;
  const name = 'plain-model';
  const limit = consumer.sidecar.state().settings.max_price * defaultPrice(name);
  const offer = price => link.send({
    type: 'catalog',
    models: [
      { model_id: modelIdOf(name), name, size_bytes: 400e9, parameters: 400e9, price },
      // A model's id comes from its name, so a model cannot be listed under a name that prices higher than its own.
      { model_id: modelIdOf('another-plain-model'), name: 'grand-model-400b', size_bytes: 0, parameters: 0, price },
    ],
  });
  const requests = () => peer.inbox.filter(message => message.type === 'request');
  const ask = () => request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: name });

  offer(limit + 1);
  const seen = await stateWhen(consumer, state => state.network_models.length > 0);
  assert.deepEqual(seen.network_models.map(model => [model.name, model.price]), [[name, limit + 1]]);
  assert.equal((await ask()).status, 502);
  assert.deepEqual(requests(), []);

  // At the limit the peer is asked, at the price it posted.
  offer(limit);
  await stateWhen(consumer, state => state.network_models[0].price === limit);
  const asking = ask();
  await peer.until(() => requests().length > 0);
  const [{ job_id, price, nonce }] = requests();
  assert.equal(price, limit);
  assert.ok(nonce, 'every request carries the nonce its receipt will be known by');
  link.send({ type: 'response', job_id, error: 'Not today' });
  assert.equal((await asking).status, 502);
});

test('each model shows what peers typically ask for it, and a price far above that is marked', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const provider = (nickname, multiple) =>
    startNode(t, { ...swarm, engines: [engine.url], nickname, price_floor: multiple, price_ceiling: multiple });
  const [fair, dear] = await Promise.all([provider('fair', 1), provider('dear', 4), provider('also fair', 1)]);
  const consumer = await startNode(t, swarm);
  const base = defaultPrice(engine.model);

  const { network_models: [model] } = await stateWhen(consumer, state => state.network_models[0]?.peers === 3);
  assert.deepEqual([model.price, model.typical_price], [base, base]);
  assert.deepEqual(
    model.offers.map(offer => [offer.nickname, offer.price, offer.far_above_typical]).sort(),
    [['also fair', base, false], ['dear', 4 * base, true], ['fair', base, false]],
  );
  assert.deepEqual(model.offers.map(offer => offer.peer_id).sort(), consumer.sidecar.state().peers.map(peer => peer.peer_id).sort());

  // A provider is shown the same about its own model: what the other peers ask, and whether it asks far more.
  const own = async node => {
    const state = await stateWhen(node, seen => seen.peers.filter(peer => peer.models.length > 0).length === 2);
    const [{ price, typical_price, far_above_typical }] = state.engines[0].models;
    return [price, typical_price, far_above_typical];
  };
  assert.deepEqual(await own(dear), [4 * base, base, true]);
  assert.deepEqual(await own(fair), [base, 2.5 * base, false]);
});

test('a model whose license forbids sharing is kept from peers until its owner states other terms', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const modelId = modelIdOf(engine.model);
  const dataDir = await scratchDir();
  const state = terms => writeFile(join(dataDir, 'licenses.json'), JSON.stringify({ [engine.model]: terms }));
  const listed = node => node.sidecar.state().engines[0].models[0];

  await state({ license: 'Research only', sharing: 'forbidden', paid_serving: 'forbidden' });
  const provider = await startNode(t, { ...swarm, engines: [engine.url] }, dataDir);
  const consumer = await startNode(t, swarm);
  const kept = listed(provider);
  assert.deepEqual([kept.shared, kept.shareable, kept.sellable], [false, false, false]);
  assert.deepEqual([kept.license.license, kept.license.sharing], ['Research only', 'forbidden']);
  // A node sends its name before its catalog, each time either changes: by the time its second name is in, its first catalog is too.
  await stateWhen(consumer, seen => seen.peers.length > 0);
  await provider.sidecar.updateSettings({ nickname: 'keeper' });
  const met = await stateWhen(consumer, seen => seen.peers[0].nickname === 'keeper');
  assert.deepEqual([met.network_models, met.peers.map(peer => peer.models)], [[], [[]]]);
  // Its owner still chats with it, and cannot share it by any setting.
  assert.deepEqual((await request(provider, 'POST', '/v1/chat/completions', { ...CHAT, model: modelId })).body.sidecar, LOCAL_ANSWER);
  assert.deepEqual((await request(provider, 'PUT', '/api/settings', { private_models: [] })).body.engines[0].models.map(m => m.shared), [false]);

  // Terms the owner holds replace the verdict, with what they require.
  await provider.close();
  const conditions = ['Display "Built with Stories"'];
  await state({ license: 'Negotiated terms', sharing: 'allowed', paid_serving: 'allowed', conditions, source_url: 'https://example.com/terms' });
  const restated = listed(await startNode(t, {}, dataDir));
  assert.deepEqual([restated.shared, restated.shareable, restated.sellable], [true, true, true]);
  assert.deepEqual([restated.license.license, restated.license.conditions, restated.license.source_url], ['Negotiated terms', conditions, 'https://example.com/terms']);
  await stateWhen(consumer, seen => seen.network_models.some(model => model.model_id === modelId));
});

test('options given on the command line are saved as settings', { timeout: TIMEOUT_MS }, async t => {
  const dataDir = await scratchDir();
  const options = ['--port', '0', '--data-dir', dataDir, '--nostr-relays', '', '--dht-bootstrap', '127.0.0.1:9,localhost:10', '--iroh-relays', 'http://127.0.0.1:9', '--max-tokens', '64', '--max-concurrent', '3',
    '--price-floor', '1.5', '--price-ceiling', '6', '--max-price', '2.5', '--moderation-model', 'llama-guard3:1b', '--refuse-threshold=-500', '--unconfirmed-credit-cap', '300', '--newcomer-budget', '900'];
  await startUntil(t, process.execPath, [join(ROOT, 'server/node.js'), ...options], 'stdout', '"ready"');
  const saved = await readJson(join(dataDir, 'settings.json'));
  const expected = { max_tokens: 64, max_concurrent: 3, price_floor: 1.5, price_ceiling: 6, max_price: 2.5, moderation_model: 'llama-guard3:1b', refuse_threshold: -500, unconfirmed_credit_cap: 300, newcomer_budget: 900, nostr_relays: [], dht_bootstrap: ['127.0.0.1:9', 'localhost:10'], iroh_relays: ['http://127.0.0.1:9'] };
  assert.deepEqual(Object.fromEntries(Object.keys(expected).map(key => [key, saved[key]])), expected);
});

test('settings apply at once, survive a restart, and bad ones change nothing', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const dataDir = await scratchDir();
  const node = await startNode(t, ALONE, dataDir);
  assert.equal((await request(node, 'POST', '/v1/chat/completions', CHAT)).status, 400);

  const saved = await request(node, 'PUT', '/api/settings', { engines: [engine.url], nickname: 'ada', private_models: [engine.model] });
  assert.equal(saved.status, 200);
  assert.deepEqual(saved.body.engines.map(e => [e.url, e.error, e.models.map(m => m.name)]), [[engine.url, null, [engine.model]]]);
  assert.equal((await request(node, 'POST', '/v1/chat/completions', CHAT)).status, 200);

  const stored = await readFile(join(dataDir, 'settings.json'), 'utf8');
  for (const bad of [{ refuse_threshold: 5 }, { unconfirmed_credit_cap: -1 }, { unconfirmed_credit_cap: 1.5 }, { newcomer_budget: '9' }, { newcomer_budget: 100 }, { max_tokens: 0 }, { max_concurrent: 0 }, { max_concurrent: 1.5 }, { engines: ['ftp://x'] }, { nostr_relays: 'ws://x' }, { nostr_relays: ['https://x'] }, { iroh_relays: ['wss://x'] }, { dht_bootstrap: 'x:1' }, { dht_bootstrap: ['x'] }, { dht_bootstrap: ['x:0'] }, { dht_bootstrap: ['x:65536'] }, { dht_bootstrap: ['http://x:1'] }, { nickname: 'x'.repeat(25) }, { color: 'red' },
    { price_floor: 0 }, { price_ceiling: 0.5 }, { max_price: '4' }, { moderation_model: null }, { moderation_model: 'x'.repeat(257) },
    { private_models: engine.model }, { private_models: [7] }, { private_models: Array(MAX_PRIVATE_MODELS + 1).fill(engine.model) }]) {
    const refused = await request(node, 'PUT', '/api/settings', { nickname: 'changed', ...bad });
    assert.equal(refused.status, 400, JSON.stringify(bad));
    assert.deepEqual(Object.keys(refused.body.error.errors), Object.keys(bad));
  }
  assert.equal(await readFile(join(dataDir, 'settings.json'), 'utf8'), stored);

  const peerId = node.sidecar.peerId;
  await node.close();
  const restarted = await startNode(t, {}, dataDir);
  assert.equal(restarted.sidecar.peerId, peerId);
  assert.equal(restarted.sidecar.state().settings.nickname, 'ada');
  assert.deepEqual(restarted.sidecar.state().engines.map(e => e.models.map(m => m.shared)), [[false]]);
});

// Nodes that share one engine and one relay, at a pinned price so that credit figures are exact.
const pinned = relay => ({ ...ALONE, nostr_relays: [relay.url], price_floor: 1, price_ceiling: 1 });
const idOf = node => node.sidecar.peerId;
// Resolves once the peers `node` sees offering a model are exactly `providers`.
const offering = (node, ...providers) => stateWhen(node, state =>
  state.peers.filter(peer => peer.models.length > 0).map(peer => peer.peer_id).sort().join() === providers.map(idOf).sort().join());
// Asks the network, whether or not the node has the model itself.
const askPeers = (node, model, max_tokens = CHAT.max_tokens) =>
  request(node, 'POST', '/v1/chat/completions', { ...CHAT, model, max_tokens, mode: 'p2p' });
// The link a hand-driven peer has to a node, once it has one.
async function linkTo(peer, node) {
  const find = () => [...peer.links].find(link => link.remotePeerId === idOf(node));
  await peer.until(find);
  return find();
}
const missing = path => assert.rejects(stat(path), { code: 'ENOENT' });

test('credit earned by serving one peer is honored by a peer of that peer, a stranger gets only the newcomer allowance, and both survive a restart', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const swarm = { ...pinned(relay), engines: [engine.url] };
  const modelId = modelIdOf(engine.model);
  const price = defaultPrice(engine.model);
  const kept = { private_models: [engine.model] };
  const shared = { private_models: [] };
  // Less than any request costs, so that C serves nobody on trust alone.
  const allowance = 1;
  const a = await startNode(t, { ...swarm, nickname: 'a' });
  const b = await startNode(t, { ...swarm, ...kept, nickname: 'b' });
  const cDir = await scratchDir();
  const c = await startNode(t, { ...swarm, ...kept, nickname: 'c', refuse_threshold: -allowance }, cDir);

  // A serves B, and then B serves C. A and C never deal with each other.
  await offering(b, a);
  const first = await askPeers(b, modelId);
  assert.equal(first.body.sidecar?.peer, idOf(a), JSON.stringify(first.body));
  await Promise.all([a.sidecar.updateSettings(kept), b.sidecar.updateSettings(shared)]);
  await offering(c, b);
  const second = await askPeers(c, modelId);
  assert.equal(second.body.sidecar?.peer, idOf(b), JSON.stringify(second.body));
  const aServedB = first.body.sidecar.credits;
  const bServedC = second.body.sidecar.credits;

  // C learns from A's receipt that A served B, the peer that served C. That is worth
  // credit with C up to the smaller of the two services, on top of the allowance.
  const backing = Math.min(aServedB, bServedC);
  const trusted = peerRow(await stateWhen(c, state => peerRow(state, idOf(a))?.standing === backing), idOf(a));
  assert.deepEqual([trusted.served, trusted.used, trusted.standing, trusted.credit], [0, 0, backing, allowance + backing]);

  // A node that was not there when the receipts were signed is brought them when it connects,
  // and reads from them who served how much. It has served nobody itself.
  const d = await startNode(t, { ...pinned(relay), nickname: 'd' });
  const late = await stateWhen(d, state => state.receipts_held === 2);
  assert.deepEqual([ranked(late, idOf(a)).served, ranked(late, idOf(b)).served], [aServedB, bServedC]);
  const stranger = peerRow(await stateWhen(c, state => peerRow(state, idOf(d))), idOf(d));
  assert.deepEqual([stranger.standing, stranger.credit], [0, allowance]);

  // So C answers A, which it has never dealt with, and refuses the same request from the stranger.
  await Promise.all([b.sidecar.updateSettings(kept), c.sidecar.updateSettings(shared)]);
  await Promise.all([offering(a, c), offering(d, c)]);
  const small = 4;
  const worstCase = price * worstCaseTokens(CHAT.messages, small);
  assert.ok(worstCase > allowance && worstCase <= allowance + backing, `a request of at most ${worstCase} credits against ${backing} of backing`);
  const refused = await askPeers(d, modelId, small);
  assert.equal(refused.status, 502);
  assert.ok(refused.body.error.message.includes(CREDIT_REFUSAL));
  const honored = await askPeers(a, modelId, small);
  assert.equal(honored.status, 200, JSON.stringify(honored.body));
  assert.equal(honored.body.sidecar.peer, idOf(c));
  const cServedA = honored.body.sidecar.credits;
  const drawn = peerRow(await stateWhen(c, state => peerRow(state, idOf(a)).served === cServedA && state.receipts_held === 3), idOf(a));
  assert.deepEqual([drawn.standing, drawn.credit], [backing - cServedA, allowance + backing - cServedA]);
  assert.deepEqual(peerRow(c.sidecar.state(), idOf(d)).served, 0);
  t.diagnostic(`A served B ${aServedB} credits and B served C ${bServedC}: C gave A a line of ${trusted.credit} (allowance ${allowance} + backing ${backing}) and a stranger ${stranger.credit}; `
    + `A then drew ${cServedA} from C, leaving standing ${drawn.standing} and a line of ${drawn.credit}`);

  // Receipts and ledger are on disk: restarted with nobody to ask, C ranks everyone as before.
  const before = c.sidecar.state();
  const rows = state => state.leaderboard.map(({ peer_id, backed, served, consumed }) => [peer_id, backed, served, consumed]);
  await c.close();
  const alone = await startNode(t, ALONE, cDir);
  assert.equal(alone.sidecar.state().receipts_held, before.receipts_held);
  assert.deepEqual(rows(alone.sidecar.state()), rows(before));
  assert.equal(ranked(before, idOf(a)).backed, backing, 'A ranks with C by the service that reached C through B');
  await alone.close();
  // And back among its peers, it extends A the credit it did.
  const back = await startNode(t, { nostr_relays: [relay.url] }, cDir);
  const again = peerRow(await stateWhen(back, state => peerRow(state, idOf(a))), idOf(a));
  assert.deepEqual([again.standing, again.credit], [drawn.standing, drawn.credit]);
});

test('standing earned once is honored by each provider only up to its cap at a time, and what was spent with one counts with the other once its receipt arrives', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const swarm = { ...pinned(relay), engines: [engine.url] };
  const modelId = modelIdOf(engine.model);
  const kept = { private_models: [engine.model] };
  const shared = { private_models: [] };
  // The spender's requests: long enough that the others arrive while the first is still being generated.
  const spendTokens = 96;
  const worstCase = defaultPrice(engine.model) * worstCaseTokens(CHAT.messages, spendTokens);
  // Each provider's line for the spender holds one such request and not two, whatever its standing.
  const allowance = 1;
  const cautious = { ...swarm, ...kept, refuse_threshold: -allowance, unconfirmed_credit_cap: worstCase - allowance };
  const spender = await startNode(t, { ...swarm, nickname: 'spender' });
  const middle = await startNode(t, { ...swarm, ...kept, nickname: 'middle' });
  const providers = await Promise.all(['one', 'two'].map(nickname => startNode(t, { ...cautious, nickname })));
  const creditsOf = replies => replies.reduce((sum, reply) => {
    assert.equal(reply.status, 200, JSON.stringify(reply.body));
    return sum + reply.body.sidecar.credits;
  }, 0);
  // Enough service for two of the spender's requests to be backed with each provider.
  const rounds = 3;
  const askRounds = async node => {
    const replies = [];
    for (let i = 0; i < rounds; i++) replies.push(await askPeers(node, modelId, LONG_REPLY_TOKENS));
    return creditsOf(replies);
  };

  // The spender serves the middle node, which serves both providers.
  await offering(middle, spender);
  const earned = await askRounds(middle);
  await Promise.all([spender.sidecar.updateSettings(kept), middle.sidecar.updateSettings(shared)]);
  await Promise.all(providers.map(provider => offering(provider, middle)));
  const reached = await Promise.all(providers.map(askRounds));

  // Each provider sees the same service behind the spender, and extends no more than its cap on it.
  await Promise.all([middle.sidecar.updateSettings(kept), ...providers.map(provider => provider.sidecar.updateSettings(shared))]);
  await offering(spender, ...providers);
  for (const [i, provider] of providers.entries()) {
    const backing = Math.min(earned, reached[i]);
    assert.ok(backing >= 2 * worstCase, `backing of ${backing} credits for requests of at most ${worstCase}`);
    const row = peerRow(await stateWhen(provider, state => peerRow(state, idOf(spender))?.standing === backing), idOf(spender));
    assert.equal(row.credit, worstCase);
  }

  // It asks both at once for more than either extends: each serves one request and turns the rest away.
  const burst = await Promise.all(Array.from({ length: 4 }, () => askPeers(spender, modelId, spendTokens)));
  const served = burst.filter(reply => reply.status === 200);
  const turnedAway = burst.filter(reply => reply.status !== 200);
  assert.deepEqual(served.map(reply => reply.body.sidecar.peer).sort(), providers.map(idOf).sort());
  assert.equal(turnedAway.length, 2);
  for (const reply of turnedAway) assert.ok(reply.body.error.message.includes(CREDIT_REFUSAL), reply.body.error.message);
  const spent = providers.map(provider => served.find(reply => reply.body.sidecar.peer === idOf(provider)).body.sidecar.credits);
  for (const credits of spent) assert.ok(credits > 0 && credits <= worstCase);

  // Each provider then learns what the spender took from the other, and counts the spender's service as that much less.
  for (const [i, provider] of providers.entries()) {
    const left = Math.min(earned - spent[1 - i], reached[i]) - spent[i];
    assert.ok(left < Math.min(earned, reached[i]) - spent[i], 'the same service is not counted twice');
    await stateWhen(provider, state => peerRow(state, idOf(spender)).standing === left);
  }
  t.diagnostic(`standing of ${earned} credits drawn on at two providers at once: ${spent.join(' and ')} credits served against a line of ${worstCase} each`);
});

test('receipts that colluding peers sign for each other buy them no credit, and hostile receipt traffic is bounded and stores nothing invalid', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const allowance = 1;
  const honestDir = await scratchDir();
  const honest = await startNode(t, { ...pinned(relay), engines: [engine.url], refuse_threshold: -allowance }, honestDir);
  const [mallory, accomplice] = await Promise.all([joinAsPeer(t, relay.url), joinAsPeer(t, relay.url)]);
  const [link] = await Promise.all([linkTo(mallory, honest), linkTo(accomplice, honest)]);
  const minted = fields => signedReceipt(mallory.identity, accomplice.identity, { timestamp: Date.now(), ...fields });
  const asked = () => mallory.inbox.filter(message => message.type === 'receipt_request').flatMap(message => message.ids);
  // Names receipts to the honest node and waits until it has asked for all of them.
  const advertise = async receipts => {
    const ids = await Promise.all(receipts.map(receiptId));
    link.send({ type: 'receipt_summary', ids });
    await mallory.until(() => ids.every(id => asked().includes(id)));
  };
  const deliver = receipts => link.send({ type: 'receipt_batch', receipts });

  // A receipt for a billion credits, validly signed by both colluders, is stored like any other.
  const fortune = await minted({ tokens: 1e6, price: 1000 });
  await advertise([fortune]);
  deliver([fortune]);
  const state = await stateWhen(honest, seen => seen.receipts_held === 1 && seen.peers.length === 2);
  // It is shown as what they claim, ranks them nowhere, and buys neither any credit.
  assert.deepEqual(ranked(state, mallory.identity.peerId), { peer_id: mallory.identity.peerId, nickname: '', backed: 0, served: fortune.credits, consumed: 0, is_self: false });
  for (const peer of [mallory, accomplice]) {
    const row = peerRow(state, peer.identity.peerId);
    assert.deepEqual([row.standing, row.credit], [0, allowance]);
  }
  await mallory.until(() => mallory.inbox.some(message => message.type === 'catalog' && message.models.length > 0));
  const [{ model_id, price }] = mallory.inbox.find(message => message.type === 'catalog').models;
  const readBefore = await promptTokensRead(engine);
  link.send({ type: 'request', job_id: 'job', model_id, messages: CHAT.messages, max_tokens: CHAT.max_tokens, price, nonce: 'nonce' });
  const closing = () => mallory.inbox.find(message => message.type === 'response');
  await mallory.until(closing);
  assert.equal(closing().error, CREDIT_REFUSAL);
  assert.equal(await promptTokensRead(engine), readBefore);

  // Receipts that are not what they claim: signed by the wrong key, changed after signing, or with a total that is not its parts.
  const [wrongKey, altered, padded, unasked, sound, ...crowd] = await Promise.all(Array.from({ length: 5 + MAX_RECEIPTS_PER_MESSAGE + 1 }, () => minted()));
  const forged = { ...wrongKey, consumer_signature: wrongKey.provider_signature };
  const raised = { ...altered, completion_tokens: altered.completion_tokens + 1, credits: altered.credits + altered.price };
  await advertise([forged, raised, sound, ...crowd]);
  // A batch over the limit is dropped whole, though every receipt in it is sound and was asked for.
  deliver(crowd);
  // One nobody asked for is not looked at, and the rest of this batch is worked through in order: the sound one last.
  deliver([unasked, forged, raised, { ...padded, credits: padded.credits + 1 }, sound]);
  await stateWhen(honest, seen => seen.receipts_held === 2);
  const stored = await receiptsIn(honestDir);
  assert.deepEqual(stored, [fortune, sound]);
  for (const receipt of stored) assert.ok(await verifyReceipt(receipt, Date.now()));

  // A flood of names for receipts that do not exist: the node asks for no more than it would ever hold open for one peer.
  const answered = new Set(await Promise.all([fortune, forged, raised, sound].map(receiptId)));
  const madeUp = count => Array.from({ length: count }, () => randomBytes(32).toString('hex'));
  for (let i = 0; i < 4; i++) link.send({ type: 'receipt_summary', ids: madeUp(MAX_RECEIPT_IDS) });
  link.send({ type: 'receipt_summary', ids: madeUp(MAX_RECEIPT_IDS + 1) });
  // Messages on a link keep their order, so once each side has seen the other's new name, everything before it has arrived.
  link.send({ type: 'announce', nickname: 'flooder' });
  await stateWhen(honest, seen => peerRow(seen, mallory.identity.peerId).nickname === 'flooder');
  await honest.sidecar.updateSettings({ nickname: 'unmoved' });
  await mallory.until(() => mallory.inbox.some(message => message.type === 'announce' && message.nickname === 'unmoved'));
  const open = new Set(asked().filter(id => !answered.has(id)));
  assert.ok(open.size > crowd.length && open.size <= MAX_RECEIPT_IDS, `${open.size} receipts asked for and never sent`);
  assert.equal(honest.sidecar.state().receipts_held, 2);
});

test('a peer that keeps taking replies without signing their receipts is served a stated number of times and then refused', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([ENGINES['llama-server'](t), startRelay(t)]);
  const providerDir = await scratchDir();
  const provider = await startNode(t, { ...pinned(relay), engines: [engine.url] }, providerDir, { countersignTimeoutMs: 500 });
  const taker = await joinAsPeer(t, relay.url);
  const takerId = taker.identity.peerId;
  const link = await linkTo(taker, provider);
  await taker.until(() => taker.inbox.some(message => message.type === 'catalog' && message.models.length > 0));
  const [{ model_id, price }] = taker.inbox.find(message => message.type === 'catalog').models;
  const from = (type, job_id) => taker.inbox.find(message => message.type === type && message.job_id === job_id);
  let jobs = 0;
  // Takes a reply. Resolves to how the provider closed it and, when it was served, the receipt it offered.
  const take = async () => {
    const job_id = `job ${++jobs}`;
    link.send({ type: 'request', job_id, model_id, messages: CHAT.messages, max_tokens: CHAT.max_tokens, price, nonce: `nonce ${jobs}` });
    await taker.until(() => from('response', job_id));
    const closing = from('response', job_id);
    if (!closing.error) await taker.until(() => from('receipt_offer', job_id));
    return { job_id, closing, offer: from('receipt_offer', job_id)?.offer };
  };
  const unsigned = count => stateWhen(provider, state => peerRow(state, takerId).unsigned_receipts === count);
  let owed = 0;

  // One reply taken and left unsigned is noted against the peer.
  const first = await take();
  assert.deepEqual([first.offer.provider, first.offer.consumer, first.offer.nonce], [idOf(provider), takerId, 'nonce 1']);
  owed += first.offer.credits;
  await unsigned(1);
  // Signing the next one clears the record.
  const signed = await take();
  owed += signed.offer.credits;
  const { receipt } = await countersign(signed.offer, signed.offer, taker.identity.privateKey);
  link.send({ type: 'receipt_signed', job_id: signed.job_id, receipt });
  await unsigned(0);
  assert.deepEqual(await receiptsIn(providerDir), [receipt]);

  // A signature that is not the consumer's own is no signature.
  for (let lapse = 1; lapse <= MAX_UNSIGNED_IN_A_ROW; lapse++) {
    const taken = await take();
    owed += taken.offer.credits;
    link.send({ type: 'receipt_signed', job_id: taken.job_id, receipt: { ...taken.offer, consumer_signature: taken.offer.provider_signature } });
    await unsigned(lapse);
  }

  // From then on it is refused before an engine is asked. What it took is in the provider's own books and nowhere else.
  const readBefore = await promptTokensRead(engine);
  assert.equal((await take()).closing.error, COUNTERSIGN_REFUSAL);
  assert.equal(await promptTokensRead(engine), readBefore);
  assert.deepEqual(await readJson(join(providerDir, 'ledger.json')), { [takerId]: { served: owed, used: 0 } });
  assert.deepEqual(await receiptsIn(providerDir), [receipt]);
  assert.equal(provider.sidecar.state().receipts_held, 1);
});

test('a provider whose process is killed mid-reply leaves a reply cut short, billed for what arrived, with no receipt', { timeout: TIMEOUT_MS }, async t => {
  // An engine slow enough that the reply is still being written when the process is told to die.
  const [engineUrl, relay] = await Promise.all([startUsagelessEngine(t, 100), startRelay(t)]);
  const [providerDir, consumerDir] = [await scratchDir(), await scratchDir()];
  const provider = await startNodeProcess(t, providerDir, ['--engine', engineUrl, '--nostr-relays', relay.url, '--dht-bootstrap', '', '--iroh-relays', '']);
  const consumer = await startNode(t, pinned(relay), consumerDir);
  const { network_models: [{ name, price }] } = await stateWhen(consumer, state => state.network_models.length > 0);
  const { max_tokens } = CHAT;

  const { status, chunks } = await openStream(consumer, { ...CHAT, model: name });
  assert.equal(status, 200);
  let text = '';
  let killed;
  const closing = {};
  for await (const chunk of chunks) {
    const [choice] = chunk.choices;
    if (choice?.delta.content) {
      text += choice.delta.content;
      killed ??= provider.stop();
    }
    if (choice?.finish_reason) Object.assign(closing, { finish: choice.finish_reason, ...chunk.sidecar });
  }
  await killed;

  const credits = price * billedRequest(CHAT.messages, text, max_tokens, { error: 'the provider is gone' }).total;
  assert.deepEqual(closing, { finish: 'length', mode: 'p2p', peer: provider.peerId, nickname: '', price, credits, truncated: true });
  assert.ok(credits > 0);
  // The consumer books the text it holds. Nobody offered a receipt for it, so there is none.
  assert.deepEqual(await readJson(join(consumerDir, 'ledger.json')), { [provider.peerId]: { served: 0, used: credits } });
  assert.equal(consumer.sidecar.state().receipts_held, 0);
  await Promise.all([missing(join(consumerDir, 'receipts.jsonl')), missing(join(providerDir, 'receipts.jsonl'))]);
});

test('a provider that goes silent mid-reply is given up on, and one whose receipt claims more than it delivered gets no signature', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  const consumerDir = await scratchDir();
  const consumer = await startNode(t, pinned(relay), consumerDir, { replyInactivityMs: 300 });
  const peer = await joinAsPeer(t, relay.url);
  const link = await linkTo(peer, consumer);
  const name = 'plain-model';
  const price = defaultPrice(name);
  link.send({ type: 'catalog', models: [{ model_id: modelIdOf(name), name, size_bytes: 0, price }] });
  await stateWhen(consumer, state => state.network_models.length > 0);
  const requests = () => peer.inbox.filter(message => message.type === 'request');
  // Has the node ask, and resolves to the request as the peer received it and the node's pending answer.
  const asked = async () => {
    const before = requests().length;
    const answer = request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: name });
    await peer.until(() => requests().length > before);
    return { asking: requests().at(-1), answer };
  };
  const rate = () => consumer.sidecar.state().peers[0].success_rate;
  let used = 0;

  // The peer sends the start of a reply and then nothing. The node waits no longer than it is set to, tells the peer to stop, and bills what came.
  const stalled = await asked();
  link.send({ type: 'fragment', job_id: stalled.asking.job_id, text: 'Once upon' });
  const cut = await stalled.answer;
  assert.equal(cut.status, 200, JSON.stringify(cut.body));
  assert.deepEqual([cut.body.choices[0].message.content, cut.body.choices[0].finish_reason, cut.body.sidecar.truncated], ['Once upon', 'length', true]);
  assert.equal(cut.body.sidecar.credits, price * billedRequest(CHAT.messages, 'Once upon', CHAT.max_tokens, { error: 'silence' }).total);
  used += cut.body.sidecar.credits;
  await peer.until(() => peer.inbox.some(message => message.type === 'cancel' && message.job_id === stalled.asking.job_id));
  assert.equal(rate(), 0);

  // Answers a request in full, then offers a receipt for `extra` more reply tokens than the reply is billed.
  const usage = { completion_tokens: 5, prompt_tokens: 6 };
  const text = 'Once upon a time there';
  const answerAndClaim = async extra => {
    const { asking, answer } = await asked();
    link.send({ type: 'fragment', job_id: asking.job_id, text });
    link.send({ type: 'response', job_id: asking.job_id, usage });
    const reply = await answer;
    assert.deepEqual([reply.status, reply.body.sidecar.truncated], [200, false]);
    const billed = billedRequest(CHAT.messages, text, asking.max_tokens, { usage });
    assert.equal(reply.body.sidecar.credits, price * billed.total);
    used += reply.body.sidecar.credits;
    const body = receiptBody({
      provider: peer.identity, consumer: { peerId: idOf(consumer), publicKey: link.remotePublicKey }, modelId: asking.model_id, price,
      promptTokens: billed.total - billed.reply, completionTokens: billed.reply + extra, nonce: asking.nonce, timestamp: Date.now(),
    });
    link.send({ type: 'receipt_offer', job_id: asking.job_id, offer: await signAsProvider(body, peer.identity.privateKey) });
    return asking.job_id;
  };

  // A receipt for one token too many is not signed. The node keeps to what it worked out, and thinks less of the peer.
  await answerAndClaim(1);
  await stateWhen(consumer, () => rate() === 1 / 3);
  // An honest one is signed, sent back and kept.
  const honest = await answerAndClaim(0);
  const signed = () => peer.inbox.filter(message => message.type === 'receipt_signed');
  await peer.until(() => signed().length > 0);
  assert.deepEqual(signed().map(message => message.job_id), [honest]);
  assert.ok(await verifyReceipt(signed()[0].receipt, Date.now()));
  await stateWhen(consumer, state => state.receipts_held === 1);
  assert.deepEqual(await receiptsIn(consumerDir), [signed()[0].receipt]);
  assert.deepEqual(await readJson(join(consumerDir, 'ledger.json')), { [peer.identity.peerId]: { served: 0, used } });
});

test('a reply from an engine that reports no token usage is handed over as cut short, and nobody is billed for it', { timeout: TIMEOUT_MS }, async t => {
  const [engineUrl, relay] = await Promise.all([startUsagelessEngine(t), startRelay(t)]);
  const provider = await startNode(t, { ...pinned(relay), engines: [engineUrl] });
  const consumer = await startNode(t, pinned(relay));
  const { network_models: [model] } = await stateWhen(consumer, state => state.network_models.length > 0);

  // The text is real and has been passed on by the time the engine closes without a count, so it is kept; a count nobody gave is not billed.
  for (const [node, mode] of [[consumer, 'p2p'], [provider, 'local']]) {
    const reply = await request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: model.name });
    assert.equal(reply.status, 200, JSON.stringify(reply.body));
    assert.ok(reply.body.choices[0].message.content.startsWith('Once upon a time'));
    assert.deepEqual([reply.body.choices[0].finish_reason, reply.body.usage], ['length', undefined]);
    assert.deepEqual([reply.body.sidecar.mode, reply.body.sidecar.truncated], [mode, true]);
    assert.equal(reply.body.sidecar.credits ?? 0, 0);
  }
  const closed = await stateWhen(consumer, state => state.peers[0].success_rate === 0);
  assert.deepEqual([closed.totals, provider.sidecar.state().totals], [NOTHING_BOOKED, NOTHING_BOOKED]);
  assert.deepEqual([closed.receipts_held, provider.sidecar.state().receipts_held], [0, 0]);
});

// Nodes in processes of their own, because a node comes back at the address its peers remember only after its process has ended.
const NO_DISCOVERY = ['--nostr-relays', '', '--dht-bootstrap', '', '--iroh-relays', ''];
const foundBy = (state, other) => state.peers.find(peer => peer.peer_id === other.peerId)?.found_by;
const meets = (node, ...others) => pushedStateWhen(node, state => others.every(other => foundBy(state, other)));

test('nodes find each other through the DHT, and from memory after both restart with every way of finding peers turned off', { timeout: TIMEOUT_MS }, async t => {
  const dht = await startDht(t);
  const dirs = [await scratchDir(), await scratchDir()];
  const start = options => Promise.all(dirs.map(dir => startNodeProcess(t, dir, options)));

  let started = performance.now();
  const first = await start(['--nostr-relays', '', '--dht-bootstrap', dht.join(','), '--iroh-relays', '']);
  const metBy = (await Promise.all([meets(first[0], first[1]), meets(first[1], first[0])])).map((state, i) => foundBy(state, first[1 - i]));
  t.diagnostic(`two new node processes met through the DHT ${Math.round(performance.now() - started)} ms after they were started`);
  assert.ok(metBy.includes('dht'), `found by ${metBy}`);
  await Promise.all(first.map(node => node.stop()));
  assert.deepEqual(Object.values(await readJson(join(dirs[0], 'peers.json'))).map(peer => peer.peer_id), [first[1].peerId]);

  started = performance.now();
  const again = await start(NO_DISCOVERY);
  assert.deepEqual(again.map(node => node.peerId), first.map(node => node.peerId));
  const remetBy = (await Promise.all([meets(again[0], again[1]), meets(again[1], again[0])])).map((state, i) => foundBy(state, again[1 - i]));
  t.diagnostic(`two restarted node processes met from memory ${Math.round(performance.now() - started)} ms after they were started`);
  // Each dialed the other from memory, and both kept the one connection that came of it.
  assert.deepEqual(remetBy.sort(), ['inbound', 'remembered']);
});

test('peers pass each other on: two nodes that each know only a third end up connected, with every way of finding peers turned off', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  const dirs = { a: await scratchDir(), hub: await scratchDir(), c: await scratchDir() };
  const onRelay = ['--nostr-relays', relay.url, '--dht-bootstrap', '', '--iroh-relays', ''];

  // The hub meets A, and after A has gone it meets C: A and C have never heard of each other.
  const hub = await startNodeProcess(t, dirs.hub, onRelay);
  for (const dir of [dirs.a, dirs.c]) {
    const stranger = await startNodeProcess(t, dir, onRelay);
    await Promise.all([meets(stranger, hub), meets(hub, stranger)]);
    await stranger.stop();
    assert.deepEqual(Object.values(await readJson(join(dir, 'peers.json'))).map(peer => peer.peer_id), [hub.peerId]);
  }
  await Promise.all([hub.stop(), relay.stop()]);

  const started = performance.now();
  const [a, b, c] = await Promise.all([dirs.a, dirs.hub, dirs.c].map(dir => startNodeProcess(t, dir, NO_DISCOVERY)));
  const [stateA, , stateC] = await Promise.all([meets(a, b, c), meets(b, a, c), meets(c, a, b)]);
  t.diagnostic(`two node processes met through a peer they both remembered ${Math.round(performance.now() - started)} ms after they were started`);
  assert.deepEqual([foundBy(stateA, c), foundBy(stateC, a)].sort(), ['exchange', 'inbound']);

  // What a peer passed on is remembered once it has been verified, like any other peer.
  await a.stop();
  assert.deepEqual(Object.values(await readJson(join(dirs.a, 'peers.json'))).map(peer => peer.peer_id).sort(), [b.peerId, c.peerId].sort());
});

test('an engine that cannot be reached is reported, not fatal', { timeout: TIMEOUT_MS }, async t => {
  const node = await startNode(t, { ...ALONE, engines: ['http://127.0.0.1:9/v1'] });
  const [engine] = node.sidecar.state().engines;
  assert.match(engine.error, /Could not reach/);
  assert.deepEqual(engine.models, []);
  assert.equal((await request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: 'anything' })).status, 404);
});

test('the local server answers only local, well-formed requests for what it publishes', { timeout: TIMEOUT_MS }, async t => {
  const node = await startNode(t, ALONE);
  const status = async (method, path, body, headers) => (await request(node, method, path, body, headers)).status;

  // fetch will not send a false Host header, so this one request is made by hand.
  const rebound = await new Promise((resolve, reject) => {
    httpRequest(`${node.url}/api/state`, { headers: { Host: 'evil.example' } }, resolve).on('error', reject).end();
  });
  rebound.resume();
  assert.equal(rebound.statusCode, 403);
  assert.equal(await status('POST', '/v1/chat/completions', CHAT, { 'Content-Type': 'text/plain' }), 415);
  assert.equal(await status('PUT', '/api/settings', { nickname: 'x' }, { 'Content-Type': 'text/plain' }), 415);
  for (const hidden of ['/server/node.js', '/package.json', '/lib/protocol.js', '/lib/../package.json', '/%2e%2e/package.json', '/settings.json']) {
    assert.equal(await status('GET', hidden), 404, hidden);
  }
  for (const bad of [{}, { messages: [] }, { messages: [{ role: 'root', content: 'x' }] }, { ...CHAT, max_tokens: -1 }, { ...CHAT, mode: 'fast' }, { ...CHAT, stream: 'yes' }, { ...CHAT, model: 7 }]) {
    assert.equal(await status('POST', '/v1/chat/completions', bad), 400, JSON.stringify(bad));
  }
  const page = await fetch(node.url);
  assert.equal(page.status, 200);
  assert.match(page.headers.get('content-type'), /^text\/html/);
});

test('engines running on this machine are found, and other Sidecar nodes are not mistaken for one', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const node = await startNode(t, { ...ALONE, engines: [engine.url] });
  const candidates = [
    { name: 'running', url: engine.url },
    { name: 'nothing there', url: 'http://127.0.0.1:9/v1' },
    { name: 'a Sidecar node', url: `${node.url}/v1` },
    { name: 'not an engine', url: node.url },
  ];
  assert.deepEqual(await detectEngines({ candidates }), [{ name: 'running', url: engine.url, models: [engine.model] }]);

  // Whatever else runs on this machine, the node never offers itself, even while it serves no model.
  const empty = await startNode(t, ALONE);
  const found = await request(empty, 'GET', '/api/engines');
  assert.equal(found.status, 200);
  for (const { url } of found.body) assert.notEqual(new URL(url).port, new URL(empty.url).port);

  // Every default address is one the settings would accept as an engine.
  for (const { url } of KNOWN_ENGINES) assert.equal(new URL(url).protocol, 'http:');
  assert.equal(new Set(KNOWN_ENGINES.map(known => known.url)).size, KNOWN_ENGINES.length);
});
