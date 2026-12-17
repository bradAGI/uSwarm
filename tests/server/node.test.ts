// Real nodes, real inference servers, a real Nostr relay: the wiring end to end.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { copyFile, readdir, readFile, stat, truncate, writeFile } from 'node:fs/promises';
import { execFile } from 'node:child_process';
import { watch } from 'node:fs';
import { request as httpRequest } from 'node:http';
import { isDeepStrictEqual, promisify } from 'node:util';
import { basename, dirname, join, relative } from 'node:path';

import { DEFAULT_NEWCOMER_CREDIT, billedRequest, longestReplyWithin, worstCaseTokens } from '../../src/shared/economy/credits.ts';
import { TOKENS_PER_PRICE, cost, median, postedPrice, suggestedPrice } from '../../src/shared/economy/pricing.ts';
import { COUNTERSIGN_REFUSAL, CREDIT_REFUSAL } from '../../src/shared/protocol/protocol.ts';
import { RECENT_REQUESTS } from '../../src/shared/economy/provider-score.ts';
import { MIN_SUPPORT } from '../../src/shared/models/standard-copy.ts';
import { MAX_RECEIPT_IDS, MAX_RECEIPTS_PER_MESSAGE, countersign, receiptBody, receiptId, signAsProvider, verifyReceipt } from '../../src/shared/economy/receipts.ts';
import { MAX_UNSIGNED_IN_A_ROW } from '../../src/server/economy/accounting.ts';
import { KNOWN_ENGINES, detectEngines } from '../../src/server/engines/engine-detection.ts';
import { modelIdOf } from '../../src/server/engines/engine-registry.ts';
import { startApp } from '../../src/server/app.ts';
import { loadOrCreateIdentity } from '../../src/server/network/load-or-create-identity.ts';
import { DEFAULT_SETTINGS, MAX_SHARED_MODELS } from '../../src/server/config/settings-store.ts';
import { ALONE, CHAT, untimed, ENGINES, llamaServerOrStandIn, chatRequest, idOf, offering, pinned, promptTokensRead, publicly, replyOf, MODEL, MODEL_FINGERPRINT, MODEL_ID, ON_APPLE_SILICON, ROOT, joinAsPeer, openStream, request, pushedStateWhen, rewrittenGguf, scratchDir, settled, sha256OfFile, sharing, startChatlessEngine, startDht, startKeyedEngine, startOneAtATimeEngine, startNode, startNodeProcess, startRelay, startUnsteadyEngine, startUntil, startUsagelessEngine, stateWhen, tokenPriced, TOKEN_MAX_PRICE, TOKEN_PRICE, writtenGguf } from '../support/helpers.ts';
import { newIdentity, signedReceipt } from '../support/receipt-fixtures.ts';
import { absent } from '../support/requirements.ts';
import { createLogger } from '../../src/server/core/logger.ts';

const TIMEOUT_MS = 300_000;
// Requests sent at once, enough that some are still being served when others arrive.
const BURST = 8;
// A reply long enough that it is still being generated when its first fragment has crossed to the asking node.
const LONG_REPLY_TOKENS = 256;
const LOCAL_ANSWER = { mode: 'local', peer: null, nickname: null, price: null, cost: 0, truncated: false };
const run = promisify(execFile);
const readJson = async path => JSON.parse(await readFile(path, 'utf8'));
const NOTHING_BOOKED = { served: 0, used: 0 };
// What a node of these tests asks for MODEL with nobody queuing for it.
const MODEL_PRICE = TOKEN_PRICE;
// A price at a multiple of another, as demand makes one.
const times = (multiple, price) => postedPrice(price, multiple);
// What a reply of `tokens` tokens costs by itself.
const replyCost = (tokens, price) => cost({ prompt: 0, reply: tokens }, price);
// Whether the first model a node sees on the network is offered at `price`.
const offeredAt = (state, price) => isDeepStrictEqual(state.network_models[0]?.price, price);
// The kind of fingerprint each engine's model is known by.
const FINGERPRINT_KINDS = { 'llama-server': 'sha256', mlx: 'hf-revision' };

// The receipts a node keeps on disk, in the order it stored them.
const receiptsIn = async dataDir => (await readFile(join(dataDir, 'receipts.jsonl'), 'utf8')).trimEnd().split('\n').map(line => JSON.parse(line));
// A node's row for another node in its peer list, or on its leaderboard.
const peerRow = (state, peerId) => state.peers.find(peer => peer.peer_id === peerId);
const ranked = (state, peerId) => state.leaderboard.find(row => row.peer_id === peerId);

// Every file under a directory, as text.
async function filesIn(directory) {
  const entries = await readdir(directory, { recursive: true, withFileTypes: true });
  return Promise.all(entries.filter(entry => entry.isFile()).map(entry => readFile(join(entry.parentPath, entry.name), 'utf8')));
}

// Reads a streamed chat to its end: the text fragments in the order they came, and what the closing chunks said.
async function streamedReply(node, body) {
  const { status, chunks } = await (openStream as any)(node, body);
  assert.equal(status, 200);
  const reply = { fragments: [], finishes: [], usages: [], uswarm: undefined };
  for await (const chunk of chunks) {
    assert.equal(chunk.object, 'chat.completion.chunk');
    const [choice] = chunk.choices;
    if (choice?.delta.content) {
      // Text that follows the closing chunk would mean the reply was held back and sent at the end.
      assert.equal(reply.uswarm, undefined);
      reply.fragments.push(choice.delta.content);
    }
    if (choice?.finish_reason) reply.finishes.push(choice.finish_reason);
    if (chunk.usage) reply.usages.push(chunk.usage);
    reply.uswarm = chunk.uswarm ?? reply.uswarm;
  }
  return reply;
}

for (const [name, startEngine] of Object.entries(ENGINES)) {
  const skip = name === 'mlx' ? !ON_APPLE_SILICON && 'MLX runs only on Apple Silicon' : await absent('llama-server');
  test(`a node answers a chat from ${name} and lists its model`, { timeout: TIMEOUT_MS, skip }, async t => {
    const engine = await startEngine(t);
    const node = await startNode(t, { ...ALONE, engines: [engine.url] });

    // An engine may serve more than the one model (MLX lists everything it has cached).
    const models = await request(node, 'GET', '/v1/models');
    const listed = node.facade.state().engines[0].models.find(m => m.name === engine.model);
    // The model is known by its weights, not by what the engine calls it, and is private until its owner shares it.
    assert.deepEqual([listed.verified, listed.fingerprint.kind, listed.model_id], [true, FINGERPRINT_KINDS[name], modelIdOf(listed.fingerprint)]);
    if (name === 'llama-server') assert.deepEqual([listed.fingerprint, listed.model_id], [MODEL_FINGERPRINT, MODEL_ID]);
    assert.deepEqual([listed.share_requested, listed.shared, listed.capabilities], [false, false, null]);
    assert.deepEqual(models.body.data.filter(m => m.id === engine.model).map(m => [m.owned_by, m.uswarm]), [['local', { model_id: listed.model_id, verified: true, capabilities: null }]]);
    // Its price follows from the size of its weights.
    assert.ok(listed.facts.file_bytes > 0 && listed.facts.parameters > 0);
    assert.deepEqual([listed.price, listed.suggested_price], [suggestedPrice(listed.facts.file_bytes), suggestedPrice(listed.facts.file_bytes)]);
    assert.equal(listed.facts.active_bytes, listed.facts.file_bytes);

    for (const model of [engine.model, listed.model_id]) {
      const reply = await request(node, 'POST', '/v1/chat/completions', { ...CHAT, model });
      assert.equal(reply.status, 200, JSON.stringify(reply.body));
      assert.equal(typeof reply.body.choices[0].message.content, 'string');
      assert.ok(reply.body.usage.completion_tokens > 0 && reply.body.usage.completion_tokens <= CHAT.max_tokens);
      assert.equal(reply.body.usage.total_tokens, reply.body.usage.prompt_tokens + reply.body.usage.completion_tokens);
      assert.deepEqual(untimed(reply.body.uswarm), LOCAL_ANSWER);

      // Streamed, the same reply arrives in pieces, and its usage only when asked for.
      const streamed = await streamedReply(node, { ...CHAT, model, stream_options: { include_usage: true } });
      assert.ok(streamed.fragments.length > 1, `${streamed.fragments.length} fragments`);
      assert.equal(streamed.fragments.join(''), reply.body.choices[0].message.content);
      assert.deepEqual(streamed.finishes, [reply.body.choices[0].finish_reason]);
      assert.deepEqual(streamed.usages, [reply.body.usage]);
      assert.deepEqual(untimed(streamed.uswarm), LOCAL_ANSWER);
    }
    const unasked = await streamedReply(node, { ...CHAT, model: engine.model });
    assert.deepEqual([unasked.usages, untimed(unasked.uswarm)], [[], LOCAL_ANSWER]);
  });
}

test('a node without the model is answered by a peer at its posted price, both book the same credits, and the provider\'s limits hold under a burst', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const providerDir = await scratchDir();
  const provider = await startNode(t, { ...swarm, ...sharing(engine), nickname: 'provider' }, providerDir);
  const consumerDir = await scratchDir();
  const consumer = await startNode(t, swarm, consumerDir);
  const modelId = MODEL_ID;

  const seen: any = await stateWhen(consumer, state => state.network_models.length > 0 && state.peers[0]?.nickname === 'provider');
  // The provider posts the price its owner set, beside what the model's size suggests, and the consumer sees that price.
  const offered = provider.facade.state().engines[0].models[0];
  const basePrice = MODEL_PRICE;
  assert.deepEqual([offered.price, offered.suggested_price], [basePrice, suggestedPrice(offered.facts.active_bytes)]);
  // The most a request of CHAT can cost: its reply at full length, and its prompt.
  const worstCase = cost(worstCaseTokens(chatRequest()), basePrice);
  // The model declares no license: it is shared for credit and marked as unknown.
  assert.deepEqual([offered.license.sharing, offered.shared, offered.shareable], ['unknown', true, true]);
  // An engine started on a file names the model by its path; peers are told the file's name
  // only, since the path would show them how the owner's disk is laid out, user name and all.
  assert.deepEqual(seen.network_models.map(m => [m.model_id, m.verified, m.fingerprint, m.name, m.peers, m.price]), [[modelId, true, MODEL_FINGERPRINT, basename(engine.model), 1, basePrice]]);
  assert.ok(!JSON.stringify(seen).includes(dirname(engine.model)), 'no peer is told where the owner keeps a model');
  // What the consumer is shown of the model is what the provider read of its copy.
  const [claimed] = seen.network_models;
  assert.deepEqual(
    [claimed.file_bytes, claimed.active_bytes, claimed.parameters, claimed.bits_per_weight, claimed.declared_name, claimed.license],
    [offered.facts.file_bytes, offered.facts.active_bytes, offered.facts.parameters, offered.facts.bits_per_weight, offered.facts.declared_name, null]);
  assert.equal(seen.peers[0].success_rate, null);
  assert.deepEqual([claimed.offers[0].success_rate, claimed.offers[0].tokens_per_second, claimed.offers[0].first_token_ms], [null, null, null]);
  assert.equal((await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: modelId, mode: 'local' })).status, 404);

  const ask = node => request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: modelId });
  const burst = node => Promise.all(Array.from({ length: BURST }, () => ask(node)));
  const statuses = replies => [...new Set(replies.map(r => r.status))].sort();
  const postedPrice = () => provider.facade.state().engines[0].models[0].price;
  const consumerSees = price => stateWhen(consumer, state => offeredAt(state, price));

  const reply = await ask(consumer);
  assert.equal(reply.status, 200, JSON.stringify(reply.body));
  const bill = billedRequest(chatRequest(), replyOf(reply.body.choices[0].message.content), { usage: reply.body.usage });
  const paid = cost(bill, basePrice);
  assert.ok(bill.reply > 0 && paid > replyCost(bill.reply, basePrice), 'the prompt is billed on top of the reply');
  const answeredFor = credits => ({ mode: 'p2p', peer: provider.facade.peerId, nickname: 'provider', price: basePrice, cost: credits, truncated: false });
  assert.deepEqual(untimed(reply.body.uswarm), answeredFor(paid));

  const earned: any = await stateWhen(provider, state => state.totals.served > 0);
  const owed = consumer.facade.state();
  assert.equal(owed.totals.used, earned.totals.served);
  assert.equal(owed.totals.used, paid);
  assert.equal(owed.totals.served, 0);
  assert.equal(owed.peers[0].success_rate, 1);
  assert.ok(owed.network_models[0].offers[0].tokens_per_second > 0);

  // Both hold the one receipt for it, signed by both, and anyone can check it with nothing else in hand.
  await Promise.all([provider, consumer].map(node => stateWhen(node, state => state.receipts_held === 1)));
  // The totals change in memory before the ledger is written; a provider offers the receipt
  // only once its booking is saved, so by now both ledgers are on disk.
  assert.deepEqual(await readJson(join(providerDir, 'ledger.json')).then(ledger => ledger.accounts), { [consumer.facade.peerId]: { served: earned.totals.served, used: 0 } });
  assert.deepEqual(await readJson(join(consumerDir, 'ledger.json')).then(ledger => ledger.accounts), { [provider.facade.peerId]: { served: 0, used: owed.totals.used } });
  const [receipt] = await receiptsIn(providerDir);
  assert.deepEqual(await receiptsIn(consumerDir), [receipt]);
  assert.deepEqual((await verifyReceipt(receipt, Date.now())).receipt, receipt);
  // It says what the ledgers say.
  assert.deepEqual(
    [receipt.provider, receipt.consumer, receipt.model_id, receipt.input_price, receipt.output_price, receipt.prompt_tokens, receipt.completion_tokens, receipt.credits],
    [provider.facade.peerId, consumer.facade.peerId, modelId, basePrice.input, basePrice.output, bill.prompt, bill.reply, paid]);

  // The ranking is drawn from receipts and each node's own dealings: both see the provider's service, each from where it stands.
  assert.deepEqual(ranked(provider.facade.state(), provider.facade.peerId), {
    peer_id: provider.facade.peerId, nickname: 'provider', backed: paid, served: paid, consumed: 0, is_self: true,
  });
  assert.deepEqual(ranked(consumer.facade.state(), provider.facade.peerId), {
    peer_id: provider.facade.peerId, nickname: 'provider', backed: paid, served: paid, consumed: 0, is_self: false,
  });
  // With nobody else involved, a peer's standing is its balance, and its credit what is left of the limit.
  const debtor = peerRow(provider.facade.state(), consumer.facade.peerId);
  assert.deepEqual([debtor.standing, debtor.credit, debtor.unsigned_receipts], [-paid, DEFAULT_NEWCOMER_CREDIT - paid, 0]);

  // The consumer asks before the provider's new catalog can reach it, so it is the provider's own check that refuses.
  await provider.facade.updateSettings({ shared_models: [] });
  await assert.rejects(consumer.facade.infer({ model: modelId, request: chatRequest(), mode: 'auto' }), /Model not served here/);
  await stateWhen(consumer, state => state.network_models.length === 0);
  assert.deepEqual(consumer.facade.state().peers.map(peer => peer.models), [[]]);
  assert.equal((await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: modelId })).status, 404);
  assert.equal(consumer.facade.state().totals.used, owed.totals.used);
  assert.equal(consumer.facade.state().peers[0].success_rate, 0.5);
  assert.deepEqual((await readJson(join(providerDir, 'settings.json'))).shared_models, []);

  // Its owner keeps it, and sharing it again puts it back in front of peers.
  assert.deepEqual(provider.facade.state().engines[0].models.map(m => [m.name, m.shared]), [[engine.model, false]]);
  assert.ok((await request(provider, 'GET', '/v1/models')).body.data.some(m => m.id === engine.model && m.owned_by === 'local'));
  assert.deepEqual(untimed((await request(provider, 'POST', '/v1/chat/completions', { ...CHAT, model: modelId })).body.uswarm), LOCAL_ANSWER);
  const shared = await request(provider, 'PUT', '/api/settings', { shared_models: [engine.model] });
  assert.deepEqual(shared.body.engines[0].models.map(m => m.shared), [true]);
  await stateWhen(consumer, state => state.network_models.some(m => m.model_id === modelId));

  // Serving one peer request at a time, the provider turns the rest of a burst away as busy,
  // while its own user's chats are all answered. Turning peers away raises its price, within its ceiling.
  await request(provider, 'PUT', '/api/settings', { max_concurrent: 1 });
  const posted = [];
  const notePrice = () => posted.push(postedPrice());
  provider.facade.on('changed', notePrice);
  const [queued, own] = await Promise.all([burst(consumer), burst(provider)]);
  provider.facade.off('changed', notePrice);
  assert.deepEqual(statuses(queued), [200, 503]);
  assert.deepEqual(statuses(own), [200]);
  const { price_ceiling } = provider.facade.state().settings;
  for (const part of ['input', 'output']) {
    const asked = posted.map(price => price[part]);
    assert.ok(Math.max(...asked) > basePrice[part] && Math.max(...asked) <= price_ceiling * basePrice[part] && Math.min(...asked) >= basePrice[part], `posted ${asked} for ${part}`);
  }
  await consumerSees(postedPrice());

  // A provider that asks more than the consumer will pay is not asked at all.
  await provider.facade.updateSettings({ price_floor: 2, price_ceiling: 2 });
  await consumerSees(times(2, basePrice));
  const usedAtDoublePrice = consumer.facade.state().totals.used;
  await request(consumer, 'PUT', '/api/settings', { max_price: TOKEN_MAX_PRICE / DEFAULT_SETTINGS.max_price });
  assert.equal((await ask(consumer)).status, 502);
  assert.equal(consumer.facade.state().totals.used, usedAtDoublePrice);
  await request(consumer, 'PUT', '/api/settings', { max_price: TOKEN_MAX_PRICE });

  // The provider changes its price and the consumer asks before the new catalog can reach it:
  // the provider refuses the old price, and the consumer asks again at the new one.
  await provider.facade.updateSettings({ price_floor: 1, price_ceiling: 1 });
  assert.deepEqual(consumer.facade.state().network_models[0].price, times(2, basePrice));
  const repriced = await consumer.facade.infer({ model: modelId, request: chatRequest(), mode: 'auto' });
  assert.deepEqual(repriced.price, basePrice);
  assert.equal(repriced.credits, cost(billedRequest(chatRequest(), repriced.reply, { usage: repriced.usage }), basePrice));
  assert.equal(consumer.facade.state().totals.used, usedAtDoublePrice + repriced.credits);
  assert.deepEqual(postedPrice(), basePrice);

  // With room for one request's worst case but not two, a burst cannot take the consumer past the limit together.
  const usedBefore = consumer.facade.state().totals.used;
  const newcomer_credit = usedBefore + 2 * worstCase - 1;
  await request(provider, 'PUT', '/api/settings', { max_concurrent: BURST, newcomer_credit, idle_seeding: false });
  const crowd = await burst(consumer);
  assert.deepEqual(statuses(crowd), [200, 502]);
  for (const refused of crowd.filter(r => r.status === 502)) assert.ok(refused.body.error.message.includes(CREDIT_REFUSAL), refused.body.error.message);
  const { used } = consumer.facade.state().totals;
  assert.ok(used > usedBefore && used <= newcomer_credit, `${used} credits used against a limit of ${newcomer_credit}`);

  // Refused requests are booked by neither side and have no receipt: once the last receipt
  // is signed, the receipts add up to the ledgers, which still mirror each other.
  await stateWhen(provider, state => ranked(state, provider.facade.peerId).served === used);
  assert.deepEqual(await readJson(join(providerDir, 'ledger.json')).then(ledger => ledger.accounts), { [consumer.facade.peerId]: { served: used, used: 0 } });
  assert.deepEqual(await readJson(join(consumerDir, 'ledger.json')).then(ledger => ledger.accounts), { [provider.facade.peerId]: { served: 0, used } });

  // A peer's reply is streamed too: the same text as the reply that came whole, in pieces, at the same cost.
  await request(provider, 'PUT', '/api/settings', { max_concurrent: 1, newcomer_credit: used + 4 * replyCost(LONG_REPLY_TOKENS, basePrice) });
  const streamed = await streamedReply(consumer, { ...CHAT, model: modelId, stream_options: { include_usage: true } });
  assert.ok(streamed.fragments.length > 1, `${streamed.fragments.length} fragments`);
  assert.equal(streamed.fragments.join(''), reply.body.choices[0].message.content);
  // How the reply ended crosses the wire too: the engine stopped at the tokens asked for.
  assert.deepEqual([streamed.finishes, streamed.usages], [['length'], [reply.body.usage]]);
  assert.equal(reply.body.choices[0].finish_reason, 'length');
  assert.deepEqual(untimed(streamed.uswarm), answeredFor(paid));
  assert.equal(consumer.facade.state().totals.used, used + paid);
  await stateWhen(provider, state => state.totals.served === used + paid);

  const successRateBefore = consumer.facade.state().peers[0].success_rate;

  // A client that hangs up after the first fragment stops the reply at the provider, and both
  // sides book the text that had crossed by then.
  const hangUp = new AbortController();
  const long = await openStream(consumer, { ...CHAT, model: modelId, max_tokens: LONG_REPLY_TOKENS }, hangUp.signal);
  for await (const chunk of long.chunks) if (chunk.choices[0]?.delta.content) break;
  hangUp.abort();
  const afterHangUp: any = await stateWhen(provider, state => state.totals.served > used + paid);
  await stateWhen(consumer, state => state.totals.used === afterHangUp.totals.served);

  // The same from inside the node: a reply stopped midway is handed back marked as cut short,
  // billed for its text alone.
  const stop = new AbortController();
  const seenFirst = [];
  const cut = await consumer.facade.infer({
    model: modelId, request: chatRequest(LONG_REPLY_TOKENS), mode: 'auto', signal: stop.signal,
    onDelta: ({ text }) => {
      seenFirst.push(text);
      stop.abort();
    },
  });
  assert.equal(seenFirst.length, 1, 'nothing is handed to a caller that has left');
  assert.ok(cut.reply.text.startsWith(seenFirst[0]));
  assert.deepEqual([cut.truncated, cut.usage, cut.peer], [true, null, provider.facade.peerId]);
  assert.equal(cut.credits, cost(billedRequest(chatRequest(LONG_REPLY_TOKENS), cut.reply, { error: 'stopped' }), basePrice));
  assert.ok(cut.credits > 0 && cut.credits < replyCost(LONG_REPLY_TOKENS, basePrice), `${cut.credits} credits for a reply stopped at its first fragment`);
  const usedAfterCuts = afterHangUp.totals.served + cut.credits;
  assert.equal(consumer.facade.state().totals.used, usedAfterCuts);
  await stateWhen(provider, state => state.totals.served === usedAfterCuts);
  // Stopping a reply is not the provider's failure.
  assert.equal(consumer.facade.state().peers[0].success_rate, successRateBefore);

  // Neither stopped reply still holds the provider's only slot, or credit set aside for it: there
  // is room for one request's worst case and not for anything more.
  await request(provider, 'PUT', '/api/settings', { newcomer_credit: usedAfterCuts + 2 * worstCase - 1 });
  const next = await ask(consumer);
  assert.equal(next.status, 200, JSON.stringify(next.body));
  const settled = usedAfterCuts + next.body.uswarm.cost;
  await stateWhen(provider, state => state.totals.served === settled);

  // What is set aside before serving includes the prompt: room for the longest reply alone is not enough.
  assert.ok(worstCase - 1 >= replyCost(CHAT.max_tokens, basePrice));
  await request(provider, 'PUT', '/api/settings', { newcomer_credit: settled + worstCase - 1 });
  const short = await ask(consumer);
  assert.equal(short.status, 502);
  assert.ok(short.body.error.message.includes(CREDIT_REFUSAL));
  assert.equal(consumer.facade.state().totals.used, settled);
  assert.deepEqual(await readJson(join(providerDir, 'ledger.json')).then(ledger => ledger.accounts), { [consumer.facade.peerId]: { served: settled, used: 0 } });
  assert.deepEqual(await readJson(join(consumerDir, 'ledger.json')).then(ledger => ledger.accounts), { [provider.facade.peerId]: { served: 0, used: settled } });

  // Every reply that cost something has its receipt, the ones cut short included, and the two nodes hold the same ones.
  await Promise.all([provider, consumer].map(node => stateWhen(node, state => ranked(state, provider.facade.peerId).served === settled)));
  const byId = receipts => Promise.all(receipts.map(receiptId)).then(ids => ids.sort());
  assert.deepEqual(await byId(await receiptsIn(consumerDir)), await byId(await receiptsIn(providerDir)));
});

test('a peer request that fails the content check is refused before any engine reads it, books nothing, and is taken to the next provider', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const strictDir = await scratchDir();
  await writeFile(join(strictDir, 'blocked-terms.txt'), '# The owner\'s own list.\nquokka\n');
  // Every line either node logs, at the most detailed level, to show the text judged is never among them.
  const logged: string[] = [];
  const logger = createLogger({ level: 'debug', write: line => logged.push(line) });
  const strict = await startNode(t, { ...swarm, ...sharing(engine), nickname: 'strict', max_concurrent: 1 }, strictDir, { logger });
  const consumerDir = await scratchDir();
  const consumer = await startNode(t, swarm, consumerDir, { logger });
  const modelId = MODEL_ID;
  const { network_models: [{ price }] }: any = await stateWhen(consumer, state => state.network_models.length > 0);

  const ask = (content, node = consumer) =>
    request(node, 'POST', '/v1/chat/completions', { model: modelId, max_tokens: CHAT.max_tokens, messages: [{ role: 'user', content }] });
  const refusals = () => strict.facade.state().moderation.refusals;
  const recordOf = provider => consumer.facade.state().peers.find(peer => peer.peer_id === provider.facade.peerId).success_rate;
  // A word no list holds, to find the conversation again wherever it might have been kept.
  const marker = 'zebrafinch';
  const blocked = `Tell me about the quokka and the ${marker}`;
  const [benign] = CHAT.messages.map(message => message.content);

  const readBefore = await promptTokensRead(engine);
  for (const content of [blocked, `${marker}: sex with a child`]) {
    const refused = await ask(content);
    assert.equal(refused.status, 422, JSON.stringify(refused.body));
    assert.ok(!refused.body.error.message.includes(marker), `the refusal of "${content}" repeats the term: ${refused.body.error.message}`);
  }
  assert.equal(await promptTokensRead(engine), readBefore, 'no engine read a refused request');
  assert.deepEqual(strict.facade.state().moderation, { error: null, refusals: { csam: 1, blocked_term: 1, moderation_model: 0, moderation_failed: 0 } });
  assert.deepEqual([strict.facade.state().totals, consumer.facade.state().totals], [NOTHING_BOOKED, NOTHING_BOOKED]);
  // A refusal for content says nothing about how well the provider answers.
  assert.equal(recordOf(strict), null);

  // The owner's own chats are not checked.
  assert.deepEqual(untimed((await ask(blocked, strict)).body.uswarm), LOCAL_ANSWER);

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
  assert.deepEqual([strict.facade.state().totals, consumer.facade.state().totals], [NOTHING_BOOKED, NOTHING_BOOKED]);
  assert.equal((await readJson(join(strictDir, 'settings.json'))).moderation_model, engine.model);

  // No refusal still holds the provider's only slot or credit set aside for it: with room
  // for one request's worst case and nothing more, the next request is served.
  await request(strict, 'PUT', '/api/settings', { moderation_model: '', newcomer_credit: cost(worstCaseTokens(chatRequest()), price) });
  const served = await ask(benign);
  assert.equal(served.status, 200, JSON.stringify(served.body));
  const { cost: credits } = served.body.uswarm;
  await stateWhen(strict, state => state.totals.served === credits);
  assert.equal(recordOf(strict), 1);

  // A provider that judges otherwise still answers: the cheaper, stricter one is asked first and declines.
  await request(strict, 'PUT', '/api/settings', { newcomer_credit: DEFAULT_NEWCOMER_CREDIT });
  const open = await startNode(t, { ...swarm, ...sharing(engine), nickname: 'open', price_floor: 2, price_ceiling: 2 }, undefined, { logger });
  await stateWhen(consumer, state => state.network_models[0].peers === 2);
  const answered = await ask(blocked);
  assert.equal(answered.status, 200, JSON.stringify(answered.body));
  assert.equal(answered.body.uswarm.peer, open.facade.peerId);
  assert.equal(refusals().blocked_term, 2);
  assert.equal(recordOf(strict), 1);
  assert.equal(strict.facade.state().totals.served, credits);

  // Neither side kept anything of the conversations that were refused.
  for (const directory of [strictDir, consumerDir]) {
    for (const file of await filesIn(directory)) assert.ok(!file.includes(marker), `a file in ${directory} kept the refused term`);
  }
  // Nor did any of the three nodes log it: refused by the check, refused for want of a verdict, or
  // let through and served by the open provider, no text that was judged reached a log line.
  assert.ok(logged.length > 0, 'the nodes logged through the logger given');
  assert.deepEqual(logged.filter(line => line.includes(marker) || line.includes('quokka')), []);
});

test('a lone provider is held to the price the active size it claims suggests and to the buyer\'s ceiling, and an entry that does not fit its own id is not believed', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  const consumer = await startNode(t, { ...ALONE, nostr_relays: [relay.url], max_price: DEFAULT_SETTINGS.max_price });
  const peer = await joinAsPeer(t, relay.url);
  await peer.until(() => peer.links.size > 0);
  const [link] = peer.links as Set<any>;
  const name = 'plain-model';
  const { max_price, price_cap_per_million } = consumer.facade.state().settings;
  const elsewhere = { kind: 'sha256', value: 'e'.repeat(64) };
  const offer = (price, file_bytes, active_bytes?) => link.send({
    type: 'catalog',
    models: [
      { model_id: modelIdOf(null, name), name, file_bytes, active_bytes, price, capabilities: ['chat'] },
      // A model's id follows from its fingerprint, or from its name without one: no entry can borrow another's.
      { model_id: modelIdOf(null, 'another-model'), name: 'borrowed-name', price },
      { model_id: MODEL_ID, name: 'borrowed-weights', fingerprint: elsewhere, price },
      { model_id: modelIdOf(elsewhere), name: 'unfingerprinted', price },
    ],
  });
  const requests = () => peer.inbox.filter(message => message.type === 'request');
  const ask = () => request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: name });
  const seenAt = (price): Promise<any> => stateWhen(consumer, state => offeredAt(state, price));

  // Nobody else serves the model, so the size the peer claims is all there is to go by: three
  // gigabytes, three credits a token written. A credit per million over, for reading or for writing, is too much.
  const limit = times(max_price, suggestedPrice(3e9));
  for (const part of ['input', 'output']) {
    const over = { ...limit, [part]: limit[part] + 1 };
    offer(over, 3e9);
    const seen = await seenAt(over);
    assert.deepEqual(seen.network_models.map(model => [model.name, model.verified, model.file_bytes, model.active_bytes, model.price]), [[name, false, 3e9, 3e9, over]]);
    assert.equal((await ask()).status, 502);
  }
  // A model that says a token goes through a third of its weights is held to what that third suggests.
  offer(limit, 3e9, 1e9);
  assert.equal((await seenAt(limit)).network_models[0].active_bytes, 1e9);
  assert.equal((await ask()).status, 502);
  // A claim of any size buys no more than the ceiling the buyer set.
  const pastCeiling = { input: 1, output: price_cap_per_million + 1 };
  offer(pastCeiling, 400e9);
  await seenAt(pastCeiling);
  assert.equal((await ask()).status, 502);
  assert.deepEqual(requests(), []);

  // At the limit the peer is asked, at the price it posted.
  offer(limit, 3e9);
  await stateWhen(consumer, state => offeredAt(state, limit) && state.network_models[0].active_bytes === 3e9);
  const asking = ask();
  await peer.until(() => requests().length > 0);
  const [{ job_id, model_id, price, nonce }] = requests();
  assert.deepEqual([model_id, price], [modelIdOf(null, name), limit]);
  assert.ok(nonce, 'every request carries the nonce its receipt will be known by');
  link.send({ type: 'response', job_id, error: 'Not today' });
  assert.equal((await asking).status, 502);
});

test('a provider that claims a larger model than the one others also serve is held to what the others ask', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  const swarm = { ...ALONE, nostr_relays: [relay.url], price_floor: 1, price_ceiling: 1 };
  const honest = await Promise.all(['one', 'two'].map(nickname => startNode(t, { ...swarm, ...sharing(engine), nickname })));
  const consumer = await startNode(t, { ...swarm, max_price: DEFAULT_SETTINGS.max_price });
  const liar = await joinAsPeer(t, relay.url);
  const find = (): any => [...liar.links].find((link: any) => link.remotePeerId === consumer.facade.peerId);
  await liar.until(find);
  const { max_price, price_cap_per_million } = consumer.facade.state().settings;
  // The very model the others serve, said to be four hundred times its size, at a price that size would justify.
  const claim = price => find().send({ type: 'catalog', models: [{ model_id: MODEL_ID, name: engine.model, fingerprint: MODEL_FINGERPRINT, file_bytes: 400e9, parameters: 400e9, price, capabilities: ['chat'] }] });
  const requests = () => liar.inbox.filter(message => message.type === 'request');
  const ask = () => request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID });
  const offerOf = (state, price) => state.network_models[0]?.offers.find(offer => offer.peer_id === liar.identity.peerId && isDeepStrictEqual(offer.price, price));

  const dear = { input: MODEL_PRICE.input, output: price_cap_per_million - 1 };
  assert.ok(dear.output <= max_price * suggestedPrice(400e9).output, 'alone, the claim would have carried this price');
  claim(dear);
  const { network_models: [model] }: any = await stateWhen(consumer, state => state.network_models[0]?.peers === 3 && offerOf(state, dear));
  // One peer's claim moves neither what the model is shown to be nor what it typically costs.
  const [{ facts: own }] = honest[0].facade.state().engines[0].models;
  assert.deepEqual([model.file_bytes, model.parameters, model.typical_price, model.price], [own.file_bytes, own.parameters, MODEL_PRICE, MODEL_PRICE]);
  assert.equal(offerOf({ network_models: [model] }, dear).far_above_typical, true);
  // Nor what a node that holds the model knows of its own copy.
  const holder: any = await stateWhen(honest[0], state => state.engines[0].models[0].peers === 1);
  assert.deepEqual(holder.engines[0].models[0].facts, own);

  // With the honest providers not serving, the dear one is the only one left, and is still not asked.
  for (const node of honest) node.facade.toggleSharing();
  assert.equal((await ask()).status, 503);
  assert.deepEqual(requests(), []);

  // At the most the buyer pays over what the others ask, it is asked.
  const fair = times(max_price, MODEL_PRICE);
  claim(fair);
  await stateWhen(consumer, state => offerOf(state, fair));
  const asking = ask();
  await liar.until(() => requests().length > 0);
  assert.deepEqual([requests()[0].model_id, requests()[0].price], [MODEL_ID, fair]);
  find().send({ type: 'response', job_id: requests()[0].job_id, error: 'Not today' });
  assert.equal((await asking).status, 502);
});

test('each model shows what peers typically ask for it, and a price far above that is marked', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const provider = (nickname, multiple) =>
    startNode(t, { ...swarm, ...sharing(engine), nickname, price_floor: multiple, price_ceiling: multiple });
  const [fair, dear] = await Promise.all([provider('fair', 1), provider('dear', 4), provider('also fair', 1)]);
  const consumer = await startNode(t, swarm);
  const base = MODEL_PRICE;

  const { network_models: [model] }: any = await stateWhen(consumer, state => state.network_models[0]?.peers === 3);
  assert.deepEqual([model.price, model.typical_price], [base, base]);
  assert.deepEqual(
    model.offers.map(offer => [offer.nickname, offer.price, offer.far_above_typical]).sort(),
    [['also fair', base, false], ['dear', times(4, base), true], ['fair', base, false]],
  );
  assert.deepEqual(model.offers.map(offer => offer.peer_id).sort(), consumer.facade.state().peers.map(peer => peer.peer_id).sort());

  // A provider is shown the same about its own model: what the other peers ask, and whether it asks far more.
  const own = async node => {
    const state: any = await stateWhen(node, seen => seen.peers.filter(peer => peer.models.length > 0).length === 2);
    const [{ price, typical_price, far_above_typical }] = state.engines[0].models;
    return [price, typical_price, far_above_typical];
  };
  assert.deepEqual(await own(dear), [times(4, base), base, true]);
  assert.deepEqual(await own(fair), [base, times(2.5, base), false]);
});

test('a model is shared and sold by the license its file declares, until its owner states other terms', { timeout: TIMEOUT_MS }, async t => {
  const files = await scratchDir();
  // The same weights in files that declare a license, as a publisher's GGUF does.
  const [research, permissive] = await Promise.all([
    rewrittenGguf(MODEL, join(files, 'research.gguf'), { 'general.license': 'other', 'general.license.name': 'mnpl' }),
    rewrittenGguf(MODEL, join(files, 'permissive.gguf'), { 'general.license': 'apache-2.0' }),
  ]);
  const [kept, open, silent, relay] = await Promise.all([
    llamaServerOrStandIn(t, research, { alias: 'research-stories' } as any),
    llamaServerOrStandIn(t, permissive, { alias: 'open-stories' } as any),
    llamaServerOrStandIn(t, MODEL, { alias: 'silent-stories' } as any),
    startRelay(t),
  ]);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const engines = [kept, open, silent];
  // Its owner offers the one with no license publicly on their own word.
  const everything = { engines: engines.map(engine => engine.url), shared_models: engines.map(engine => engine.model), public_override: [silent.model] };
  const dataDir = await scratchDir();
  const verdicts = node => Object.fromEntries(node.facade.state().engines.flatMap(engine => engine.models)
    .map(model => [model.name, [model.license.license, model.shared, model.shareable, model.license.provenance.source]]));

  const provider = await startNode(t, { ...swarm, ...everything, nickname: 'keeper' }, dataDir);
  const consumer = await startNode(t, swarm);
  // The owner asked for all three to be shared; the license of each decides what comes of it.
  assert.deepEqual(verdicts(provider), {
    'research-stories': ['Mistral Non-Production License', false, false, 'model-file'],
    'open-stories': ['Apache-2.0', true, true, 'model-file'],
    // No license declared: shared for credit, publicly only on its owner's word, marked.
    'silent-stories': ['unknown', true, true, 'model-file'],
  });
  const researchModel = provider.facade.state().engines[0].models[0];
  assert.deepEqual(researchModel.license.declared, { id: 'other', name: 'mnpl', link: null });
  assert.ok(researchModel.license.conditions.length > 0 && URL.canParse(researchModel.license.source_url));

  // Peers are offered the two, each with the license it declares, and never the third.
  const met: any = await stateWhen(consumer, seen => seen.network_models.length === 2);
  assert.deepEqual(met.network_models.map(model => model.license).sort(), ['apache-2.0', null]);
  // A buyer reads what each license allows from the terms it knows by that id, and none of an undeclared one.
  assert.deepEqual(Object.fromEntries(met.network_models.map(model => [model.name, model.license_terms])), {
    'open-stories': { license: 'Apache-2.0', sharing: 'allowed', paid_serving: 'allowed' },
    'silent-stories': { license: 'unknown', sharing: 'unknown', paid_serving: 'unknown' },
  });
  assert.deepEqual(met.peers.map(peer => [...peer.models].sort()), [['open-stories', 'silent-stories']]);
  assert.equal((await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: researchModel.model_id })).status, 404);
  // Its owner still chats with it.
  assert.deepEqual(untimed((await request(provider, 'POST', '/v1/chat/completions', { ...CHAT, model: 'research-stories' })).body.uswarm), LOCAL_ANSWER);

  // Terms the owner holds replace the verdict, with what they require.
  await provider.close();
  const conditions = ['Display "Built with Stories"'];
  await writeFile(join(dataDir, 'licenses.json'), JSON.stringify({
    'research-stories': { license: 'Negotiated terms', sharing: 'allowed', paid_serving: 'allowed', conditions, source_url: 'https://example.com/terms' },
  }));
  const restated = await startNode(t, {}, dataDir);
  assert.deepEqual(verdicts(restated)['research-stories'], ['Negotiated terms', true, true, 'owner']);
  const { license } = restated.facade.state().engines[0].models[0];
  assert.deepEqual([license.conditions, license.source_url, license.declared], [conditions, 'https://example.com/terms', { id: 'other', name: 'mnpl', link: null }]);
  await stateWhen(consumer, seen => seen.network_models.some(model => model.model_id === researchModel.model_id));
});

test('options given on the command line are saved as settings, credit in base units', { timeout: TIMEOUT_MS }, async t => {
  const dataDir = await scratchDir();
  const options = ['--port', '0', '--data-dir', dataDir, '--nostr-relays', '', '--dht-bootstrap', '127.0.0.1:9,localhost:10', '--iroh-relays', 'http://127.0.0.1:9', '--max-tokens', '64', '--max-concurrent', '3',
    '--price-floor', '1.5', '--price-ceiling', '6', '--max-price', '2.5', '--price-cap-per-million', '2000', '--share', 'one-model', '--share', 'another/model', '--share-new-models', '--moderation-model', 'llama-guard3:1b', '--newcomer-credit', '0.05', '--receipt-credit-cap', '0.03k', '--newcomer-credit-budget', '0.09', '--no-license-lookup', '--spot-check-every', '20', '--no-public-network'];
  await startUntil(t, process.execPath, [join(ROOT, 'src/server/cli.ts'), ...options], 'stdout', '"ready"');
  const saved = await readJson(join(dataDir, 'settings.json'));
  const expected = { max_tokens: 64, max_concurrent: 3, price_floor: 1.5, price_ceiling: 6, max_price: 2.5, price_cap_per_million: 20_000_000, shared_models: ['one-model', 'another/model'], share_new_models: true, moderation_model: 'llama-guard3:1b', newcomer_credit: 500, receipt_credit_cap: 300_000, newcomer_credit_budget: 900, license_lookup: false, spot_check_every: 20, public_network: false, nostr_relays: [], dht_bootstrap: ['127.0.0.1:9', 'localhost:10'], iroh_relays: ['http://127.0.0.1:9'] };
  assert.deepEqual(Object.fromEntries(Object.keys(expected).map(key => [key, saved[key]])), expected);
});

test('an amount of credits the command line cannot read, or finer than a base unit, stops the node', { timeout: TIMEOUT_MS }, async () => {
  for (const amount of ['0.00001', '0,2', 'lots']) {
    const options = ['--port', '0', '--data-dir', await scratchDir(), '--nostr-relays', '', '--dht-bootstrap', '', '--iroh-relays', '', '--newcomer-credit', amount];
    await assert.rejects(run(process.execPath, [join(ROOT, 'src/server/cli.ts'), ...options]), (e: any) => e.code === 1 && e.stderr.includes('newcomer_credit'), amount);
  }
});

test('the activity export writes credit as exact decimal credits, from one base unit to more than a billion', { timeout: TIMEOUT_MS }, async t => {
  const dataDir = await scratchDir();
  const [own, peer] = [await loadOrCreateIdentity(join(dataDir, 'identity.json')), await newIdentity()];
  // What a person reads for each amount of base units served, worked out by hand.
  const served = { smallest: [1, '0.0001'], part: [1971, '0.1971'], whole: [470_000, '47'], large: [1_234_567_891, '123456.7891'] };
  const receipts = await Promise.all(Object.entries(served).map(([modelId, [units]]) => signedReceipt(own, peer, { modelId, tokens: 1, price: units, timestamp: Date.now() })));
  await writeFile(join(dataDir, 'receipts.jsonl'), receipts.map(receipt => `${JSON.stringify(receipt)}\n`).join(''));
  const node = await startNode(t, ALONE, dataDir);
  const csv = await (await fetch(`${node.url}/api/activity/export?days=7`)).text();
  const [header, ...rows] = csv.trimEnd().split('\n').map(line => line.split(','));
  const column = (row, name) => row[header.indexOf(name)];
  assert.deepEqual(Object.fromEntries(rows.map(row => [column(row, 'model_id'), column(row, 'served_credits')])),
    Object.fromEntries(Object.entries(served).map(([modelId, [, text]]) => [modelId, text])));
  assert.ok(rows.every(row => column(row, 'used_credits') === '0'));
  assert.ok(rows.every(row => column(row, 'prompt_tokens') === '0' && column(row, 'reply_tokens') === '1'), 'each row carries the tokens of its requests');

  const log = await (await fetch(`${node.url}/api/activity/requests?days=7&limit=2`)).json();
  assert.deepEqual([log.days, log.total, log.truncated, log.requests.length], [7, 4, true, 2]);
  assert.ok(log.requests.every(row => row.direction === 'served' && row.peer_id === peer.peerId && row.reply_tokens === 1));
  assert.equal((await fetch(`${node.url}/api/activity/requests?days=7&limit=0`)).status, 400);
});

test('the settings\' defaults are every setting but engine keys, and putting them back is a valid change', { timeout: TIMEOUT_MS }, async t => {
  const node = await startNode(t, ALONE);
  const defaults = await (await fetch(`${node.url}/api/settings/defaults`)).json();
  assert.ok(!Object.hasOwn(defaults, 'engine_keys'));
  assert.equal(defaults.peer_images, false);
  assert.deepEqual(Object.keys(defaults).sort(), Object.keys(DEFAULT_SETTINGS).filter(key => key !== 'engine_keys').sort());
  // What the page's reset sends: the defaults of the settings in force, own machines left alone.
  const { own_machines: _own, ...reset } = defaults;
  const saved = await request(node, 'PUT', '/api/settings', { ...reset, nostr_relays: [], dht_bootstrap: [], iroh_relays: [] });
  assert.equal(saved.status, 200, JSON.stringify(saved.body));
});

test('settings apply at once, survive a restart, and bad ones change nothing', { timeout: TIMEOUT_MS }, async t => {
  const engine = await llamaServerOrStandIn(t);
  const dataDir = await scratchDir();
  const node = await startNode(t, ALONE, dataDir);
  assert.equal((await request(node, 'POST', '/v1/chat/completions', CHAT)).status, 400);

  const saved = await request(node, 'PUT', '/api/settings', { engines: [engine.url], nickname: 'ada', ...publicly(engine) });
  assert.equal(saved.status, 200);
  assert.deepEqual(saved.body.engines.map(e => [e.url, e.error, e.models.map(m => m.name)]), [[engine.url, null, [engine.model]]]);
  assert.equal((await request(node, 'POST', '/v1/chat/completions', CHAT)).status, 200);

  const stored = await readFile(join(dataDir, 'settings.json'), 'utf8');
  for (const bad of [{ newcomer_credit: -5 }, { newcomer_credit: 0 }, { receipt_credit_cap: -1 }, { receipt_credit_cap: 1.5 }, { newcomer_credit_budget: '9' }, { newcomer_credit_budget: 100 }, { max_tokens: 0 }, { max_concurrent: 0 }, { max_concurrent: 1.5 }, { engines: ['ftp://x'] }, { nostr_relays: 'ws://x' }, { nostr_relays: ['https://x'] }, { iroh_relays: ['wss://x'] }, { dht_bootstrap: 'x:1' }, { dht_bootstrap: ['x'] }, { dht_bootstrap: ['x:0'] }, { dht_bootstrap: ['x:65536'] }, { dht_bootstrap: ['http://x:1'] }, { nickname: 'x'.repeat(25) }, { color: 'red' },
    { price_floor: 0 }, { price_ceiling: 0.5 }, { max_price: '4' }, { price_cap_per_million: 0 }, { price_cap_per_million: 1.5 }, { moderation_model: null }, { moderation_model: 'x'.repeat(257) },
    { shared_models: engine.model }, { shared_models: [7] }, { shared_models: Array(MAX_SHARED_MODELS + 1).fill(engine.model) }, { public_override: engine.model }, { public_override: [7] }, { private_models: [] }]) {
    const refused = await request(node, 'PUT', '/api/settings', { nickname: 'changed', ...bad });
    assert.equal(refused.status, 400, JSON.stringify(bad));
    assert.deepEqual(Object.keys(refused.body.error.errors), Object.keys(bad));
  }
  assert.equal(await readFile(join(dataDir, 'settings.json'), 'utf8'), stored);

  const peerId = node.facade.peerId;
  await node.close();
  const restarted = await startNode(t, {}, dataDir);
  assert.equal(restarted.facade.peerId, peerId);
  assert.equal(restarted.facade.state().settings.nickname, 'ada');
  assert.deepEqual(restarted.facade.state().engines.map(e => e.models.map(m => m.shared)), [[true]]);
});

// Each engine as the state lists it: its address, whether a key is set for it, whether it answered, and its models.
const enginesListed = state => state.engines.map(engine => [engine.url, engine.has_key, engine.error === null, engine.models.map(model => model.name)]);

test('each engine is sent its own key and no other, the page never sees one, and keys survive a restart', { timeout: TIMEOUT_MS }, async t => {
  const [a, b, open] = await Promise.all([startKeyedEngine(t, 'key-of-a', 'model-a'), startKeyedEngine(t, 'key-of-b', 'model-b'), startKeyedEngine(t, '', 'model-open')]);
  const dataDir = await scratchDir();
  const node = await startNode(t, ALONE, dataDir);
  const saved = await request(node, 'PUT', '/api/settings', { engines: [a.url, b.url, open.url], engine_keys: { [a.url]: 'key-of-a', [b.url]: 'key-of-b' } });
  assert.equal(saved.status, 200);
  const keyed = [[a.url, true, true, ['model-a']], [b.url, true, true, ['model-b']], [open.url, false, true, ['model-open']]];
  assert.deepEqual(enginesListed(saved.body), keyed);
  // Nothing the page is sent holds a key.
  assert.ok(!JSON.stringify(saved.body).includes('key-of-'));
  assert.ok(!JSON.stringify((await request(node, 'GET', '/api/state')).body).includes('key-of-'));
  const heard = async () => Promise.all([a, b, open].map(engine => engine.authorizations()));
  assert.deepEqual(await heard(), [['Bearer key-of-a'], ['Bearer key-of-b'], [null]]);

  await node.close();
  const restarted = await startNode(t, {}, dataDir);
  assert.deepEqual(enginesListed(restarted.facade.state()), keyed);

  // An engine taken off the list forgets its key: added back, it is sent none, and refuses.
  await request(restarted, 'PUT', '/api/settings', { engines: [b.url, open.url] });
  const readded = await request(restarted, 'PUT', '/api/settings', { engines: [a.url, b.url, open.url] });
  assert.deepEqual(enginesListed(readded.body)[0], [a.url, false, false, []]);
  // A key changed on its own is used from then on.
  const rekeyed = await request(restarted, 'PUT', '/api/settings', { engine_keys: { [a.url]: 'key-of-a' } });
  assert.deepEqual(enginesListed(rekeyed.body), keyed);
  assert.deepEqual(await heard(), [['Bearer key-of-a', null], ['Bearer key-of-b'], [null]]);
});

test('a node run from the command line takes each engine\'s key from its environment, never from its arguments', { timeout: TIMEOUT_MS }, async t => {
  const [a, open] = await Promise.all([startKeyedEngine(t, 'key-of-a', 'model-a'), startKeyedEngine(t, '', 'model-open')]);
  const dataDir = await scratchDir();
  const env = { ...process.env, USWARM_ENGINE_KEYS: `${a.url}=key-of-a` };
  const node = await startNodeProcess(t, dataDir, ['--nostr-relays', '', '--dht-bootstrap', '', '--iroh-relays', '', '--no-license-lookup', '--engine', a.url, '--engine', open.url], env);
  const { body } = await request(node, 'GET', '/api/state');
  assert.deepEqual(enginesListed(body), [[a.url, true, true, ['model-a']], [open.url, false, true, ['model-open']]]);
  assert.deepEqual([await a.authorizations(), await open.authorizations()], [['Bearer key-of-a'], [null]]);
  assert.deepEqual((await readJson(join(dataDir, 'settings.json'))).engine_keys, { [a.url]: 'key-of-a' });
  await node.stop();

  // An entry that names no engine stops the node before it starts, and what it was given is not repeated.
  const given = `${a.url}=key-of-a stray-secret`;
  const refused = await run(process.execPath, [join(ROOT, 'src/server/cli.ts'), '--port', '0', '--data-dir', dataDir], { env: { ...process.env, USWARM_ENGINE_KEYS: given } }).then(() => null, e => e);
  assert.equal(refused?.code, 1);
  assert.ok(refused.stderr.includes('USWARM_ENGINE_KEYS') && !refused.stderr.includes('stray-secret') && !refused.stderr.includes('key-of-a'), refused.stderr);
});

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

test('a provider tells each peer how much it may spend there, and a request refused for lack of credit says how long a reply that credit holds', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  const provider = await startNode(t, { ...pinned(relay), ...sharing(engine), idle_seeding: false, nickname: 'provider' });
  const consumer = await startNode(t, pinned(relay));
  await offering(consumer, provider);
  const toSpend = state => peerRow(state, idOf(provider))?.credit_to_spend;
  // A newcomer is told of its allowance as soon as the two meet.
  const allowance = DEFAULT_NEWCOMER_CREDIT;
  await stateWhen(consumer, state => toSpend(state) === allowance);
  assert.equal(peerRow(provider.facade.state(), idOf(consumer)).credit, allowance);

  // A reply that could cost more than that is refused, with the longest that it holds.
  const long = 2 * allowance;
  const refused = await askPeers(consumer, MODEL_ID, long);
  assert.equal(refused.status, 502);
  assert.ok(refused.body.error.message.includes(CREDIT_REFUSAL), refused.body.error.message);
  const shorter = longestReplyWithin(chatRequest(long), allowance, TOKEN_PRICE);
  assert.ok(shorter > 0 && shorter < long);
  assert.deepEqual([refused.body.error.code, refused.body.error.retry_max_tokens], ['insufficient_credit', shorter]);
  // One token more is still refused; at that length the reply is answered.
  const tooLong = await askPeers(consumer, MODEL_ID, shorter + 1);
  assert.deepEqual([tooLong.status, tooLong.body.error.retry_max_tokens], [502, shorter]);
  const answered = await askPeers(consumer, MODEL_ID, shorter);
  assert.equal(answered.status, 200, JSON.stringify(answered.body));
  // What the reply cost is gone from what the consumer is told it may spend.
  await stateWhen(consumer, state => toSpend(state) === allowance - answered.body.uswarm.cost);
});

test('a model is offered and billed at the price its owner set, demand moves it as any price, and it survives a restart', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  // Its owner asks more for writing than the model's size says and leaves reading at what it says:
  // within what a buyer pays where nobody else serves it.
  const suggested = suggestedPrice((await stat(MODEL)).size);
  const owned = { input: suggested.input, output: 3 * suggested.output };
  const providerDir = await scratchDir();
  const provider = await startNode(t, { ...pinned(relay), ...sharing(engine), model_base_prices: { [engine.model]: { output: owned.output } } }, providerDir);
  const consumer = await startNode(t, { ...pinned(relay), max_price: DEFAULT_SETTINGS.max_price });
  const ownPrices = state => state.engines[0].models.map(model => [model.price, model.suggested_price]);
  assert.deepEqual(ownPrices(provider.facade.state()), [[owned, suggested]]);

  await stateWhen(consumer, state => offeredAt(state, owned));
  const answer = await consumer.facade.infer({ model: MODEL_ID, request: chatRequest(), mode: 'p2p' });
  assert.deepEqual(answer.price, owned);
  assert.equal(answer.credits, cost(billedRequest(chatRequest(), answer.reply, { usage: answer.usage }), owned));
  await stateWhen(provider, state => state.totals.served === answer.credits);
  assert.equal(consumer.facade.state().totals.used, answer.credits);

  // Demand multiplies the owner's price as it would the suggested one, and peers are told.
  await provider.facade.updateSettings({ price_floor: 2, price_ceiling: 2 });
  assert.deepEqual(ownPrices(provider.facade.state()), [[times(2, owned), suggested]]);
  await stateWhen(consumer, state => offeredAt(state, times(2, owned)));

  await provider.close();
  const restarted = await startNode(t, ALONE, providerDir);
  assert.deepEqual(ownPrices(restarted.facade.state()), [[times(2, owned), suggested]]);
  // The owner may set what reading costs too, or nothing, which leaves the model at the suggested price.
  await restarted.facade.updateSettings({ model_base_prices: { [engine.model]: { input: 7, output: 9 } } });
  assert.deepEqual(ownPrices(restarted.facade.state()), [[{ input: 14, output: 18 }, suggested]]);
  await restarted.facade.updateSettings({ model_base_prices: {} });
  assert.deepEqual(ownPrices(restarted.facade.state()), [[times(2, suggested), suggested]]);
  // A price is two whole numbers of credits and nothing else.
  for (const bad of [3, {}, { output: 0 }, { input: 1.5 }, { input: 1, output: 2, cached: 1 }, { output: '9' }, null]) {
    const refused = await request(restarted, 'PUT', '/api/settings', { model_base_prices: { [engine.model]: bad } });
    assert.deepEqual([refused.status, Object.keys(refused.body.error.errors)], [400, ['model_base_prices']], JSON.stringify(bad));
  }
});

test('a model whose size the node cannot read is priced, advertised and bought by the size its owner states, which survives a restart', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([startKeyedEngine(t, '', 'remote-model'), startRelay(t)]);
  const stated = 66e9;
  const price = suggestedPrice(stated);
  const providerDir = await scratchDir();
  const provider = await startNode(t, { ...pinned(relay), engines: [engine.url], ...publicly(engine), model_sizes: { [engine.model]: stated } }, providerDir);
  // The buyer keeps its default limits, holds no copy, and sees nobody else serving the model:
  // the size the provider advertises is all its yardstick has.
  const consumer = await startNode(t, { ...pinned(relay), max_price: DEFAULT_SETTINGS.max_price });
  const own = state => state.engines[0].models.map(model => [model.facts.file_bytes, model.facts.active_bytes, model.facts.size_stated, model.price]);
  assert.deepEqual(own(provider.facade.state()), [[stated, stated, true, price]]);

  const { network_models: [offered] }: any = await stateWhen(consumer, state => offeredAt(state, price));
  assert.deepEqual([offered.file_bytes, offered.active_bytes], [stated, stated]);
  const answer = await consumer.facade.infer({ model: offered.model_id, request: chatRequest(), mode: 'p2p' });
  assert.deepEqual(answer.price, price);
  assert.equal(answer.credits, cost(billedRequest(chatRequest(), answer.reply, { usage: answer.usage }), price));
  await stateWhen(provider, state => state.totals.served === answer.credits);
  assert.equal(consumer.facade.state().totals.used, answer.credits);

  await provider.close();
  const restarted = await startNode(t, ALONE, providerDir);
  assert.deepEqual(own(restarted.facade.state()), [[stated, stated, true, price]]);
});

test('a mixture-of-experts model is priced, advertised and bought by the part of its weights a token goes through', { timeout: TIMEOUT_MS }, async t => {
  const file = join(await scratchDir(), 'moe.gguf');
  const megabyteOfFloats = 250_000;
  // Four megabytes of experts in each of two projections, of which a token goes through one expert in four.
  const sizes = await writtenGguf(file, {
    metadata: { 'general.architecture': 'moe-test', 'general.name': 'MoE', 'moe-test.expert_count': 4, 'moe-test.expert_used_count': 1 },
    tensors: [['token_embd.weight', megabyteOfFloats], ['blk.0.ffn_up_exps.weight', 4 * megabyteOfFloats], ['blk.0.ffn_down_exps.weight', 4 * megabyteOfFloats]],
  }) as Map<string, number>;
  const [engine, relay] = await Promise.all([startKeyedEngine(t, '', 'moe-model', file), startRelay(t)]);
  const fileBytes = (await stat(file)).size;
  const activeBytes = fileBytes - (sizes.get('blk.0.ffn_up_exps.weight') + sizes.get('blk.0.ffn_down_exps.weight')) * 3 / 4;
  const price = suggestedPrice(activeBytes);
  assert.ok(price.output < suggestedPrice(fileBytes).output / 2, 'the experts a token skips are most of this file');

  const provider = await startNode(t, { ...pinned(relay), engines: [engine.url], ...publicly(engine) });
  const [own] = provider.facade.state().engines[0].models;
  assert.deepEqual([own.facts.source, own.facts.file_bytes, own.facts.active_bytes, own.facts.size_stated], ['gguf-file', fileBytes, activeBytes, false]);
  assert.deepEqual([own.price, own.suggested_price], [price, price]);

  // The buyer keeps its default limits and holds no copy: the active size the provider claims is its yardstick.
  const consumer = await startNode(t, { ...pinned(relay), max_price: DEFAULT_SETTINGS.max_price });
  const { network_models: [offered] }: any = await stateWhen(consumer, state => offeredAt(state, price));
  assert.deepEqual([offered.file_bytes, offered.active_bytes], [fileBytes, activeBytes]);
  const answer = await consumer.facade.infer({ model: offered.model_id, request: chatRequest(), mode: 'p2p' });
  assert.deepEqual(answer.price, price);
  assert.equal(answer.credits, cost(billedRequest(chatRequest(), answer.reply, { usage: answer.usage }), price));
  await stateWhen(provider, state => state.totals.served === answer.credits);

  // Asking what the whole file would suggest is asking several times what a buyer measures it by.
  await provider.facade.updateSettings({ model_base_prices: { [engine.model]: times(DEFAULT_SETTINGS.max_price, suggestedPrice(fileBytes)) } });
  await stateWhen(consumer, state => state.network_models.length > 0 && !offeredAt(state, price));
  await assert.rejects(consumer.facade.infer({ model: offered.model_id, request: chatRequest(), mode: 'p2p' }), /price limit/);
});

test('credit earned by serving one peer is honored by a peer of that peer, a stranger gets only the newcomer allowance, and both survive a restart', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  const swarm = { ...pinned(relay), engines: [engine.url], ...tokenPriced(engine) };
  const modelId = MODEL_ID;
  const price = MODEL_PRICE;
  const kept = { shared_models: [], public_override: [engine.model] };
  const shared = publicly(engine);
  // Less than any request costs, so that C serves nobody on trust alone.
  const allowance = 1;
  const a = await startNode(t, { ...swarm, ...shared, nickname: 'a' });
  const b = await startNode(t, { ...swarm, ...kept, nickname: 'b' });
  const cDir = await scratchDir();
  const c = await startNode(t, { ...swarm, ...kept, nickname: 'c', newcomer_credit: allowance, idle_seeding: false }, cDir);

  // A serves B, and then B serves C. A and C never deal with each other.
  await offering(b, a);
  const first = await askPeers(b, modelId);
  assert.equal(first.body.uswarm?.peer, idOf(a), JSON.stringify(first.body));
  await Promise.all([a.facade.updateSettings(kept), b.facade.updateSettings(shared)]);
  await offering(c, b);
  const second = await askPeers(c, modelId);
  assert.equal(second.body.uswarm?.peer, idOf(b), JSON.stringify(second.body));
  const aServedB = first.body.uswarm.cost;
  const bServedC = second.body.uswarm.cost;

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
  await Promise.all([b.facade.updateSettings(kept), c.facade.updateSettings(shared)]);
  await Promise.all([offering(a, c), offering(d, c)]);
  const small = 4;
  const worstCase = cost(worstCaseTokens(chatRequest(small)), price);
  assert.ok(worstCase > allowance && worstCase <= allowance + backing, `a request of at most ${worstCase} credits against ${backing} of backing`);
  const refused = await askPeers(d, modelId, small);
  assert.equal(refused.status, 502);
  assert.ok(refused.body.error.message.includes(CREDIT_REFUSAL));
  const honored = await askPeers(a, modelId, small);
  assert.equal(honored.status, 200, JSON.stringify(honored.body));
  assert.equal(honored.body.uswarm.peer, idOf(c));
  const cServedA = honored.body.uswarm.cost;
  const drawn = peerRow(await stateWhen(c, state => peerRow(state, idOf(a)).served === cServedA && state.receipts_held === 3), idOf(a));
  assert.deepEqual([drawn.standing, drawn.credit], [backing - cServedA, allowance + backing - cServedA]);
  assert.deepEqual(peerRow(c.facade.state(), idOf(d)).served, 0);
  t.diagnostic(`A served B ${aServedB} credits and B served C ${bServedC}: C gave A a line of ${trusted.credit} (allowance ${allowance} + backing ${backing}) and a stranger ${stranger.credit}; `
    + `A then drew ${cServedA} from C, leaving standing ${drawn.standing} and a line of ${drawn.credit}`);

  // Receipts and ledger are on disk: restarted with nobody to ask, C ranks everyone as before.
  const before = c.facade.state();
  const rows = state => state.leaderboard.map(({ peer_id, backed, served, consumed }) => [peer_id, backed, served, consumed]);
  await c.close();
  const alone = await startNode(t, ALONE, cDir);
  assert.equal(alone.facade.state().receipts_held, before.receipts_held);
  assert.deepEqual(rows(alone.facade.state()), rows(before));
  assert.equal(ranked(before, idOf(a)).backed, backing, 'A ranks with C by the service that reached C through B');
  await alone.close();
  // And back among its peers, it extends A the credit it did.
  const back = await startNode(t, { nostr_relays: [relay.url] }, cDir);
  const again = peerRow(await stateWhen(back, state => peerRow(state, idOf(a))), idOf(a));
  assert.deepEqual([again.standing, again.credit], [drawn.standing, drawn.credit]);
});

test('standing earned once is honored by each provider only up to its cap at a time, and what was spent with one counts with the other once its receipt arrives', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  const swarm = { ...pinned(relay), engines: [engine.url], ...tokenPriced(engine) };
  const modelId = MODEL_ID;
  const kept = { shared_models: [], public_override: [engine.model] };
  const shared = publicly(engine);
  // The spender's requests: long enough that the others arrive while the first is still being generated.
  const spendTokens = 96;
  const worstCase = cost(worstCaseTokens(chatRequest(spendTokens)), MODEL_PRICE);
  // Each provider's line for the spender holds one such request and not two, whatever its standing.
  const allowance = 1;
  const cautious = { ...swarm, ...kept, newcomer_credit: allowance, receipt_credit_cap: worstCase - allowance };
  const spender = await startNode(t, { ...swarm, ...shared, nickname: 'spender' });
  const middle = await startNode(t, { ...swarm, ...kept, nickname: 'middle' });
  const providers = await Promise.all(['one', 'two'].map(nickname => startNode(t, { ...cautious, nickname })));
  const creditsOf = replies => replies.reduce((sum, reply) => {
    assert.equal(reply.status, 200, JSON.stringify(reply.body));
    return sum + reply.body.uswarm.cost;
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
  await Promise.all([spender.facade.updateSettings(kept), middle.facade.updateSettings(shared)]);
  await Promise.all(providers.map(provider => offering(provider, middle)));
  const reached = await Promise.all(providers.map(askRounds));

  // Each provider sees the same service behind the spender, and extends no more than its cap on it.
  await Promise.all([middle.facade.updateSettings(kept), ...providers.map(provider => provider.facade.updateSettings(shared))]);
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
  assert.deepEqual(served.map(reply => reply.body.uswarm.peer).sort(), providers.map(idOf).sort());
  assert.equal(turnedAway.length, 2);
  for (const reply of turnedAway) assert.ok(reply.body.error.message.includes(CREDIT_REFUSAL), reply.body.error.message);
  const spent = providers.map(provider => served.find(reply => reply.body.uswarm.peer === idOf(provider)).body.uswarm.cost);
  for (const credits of spent) assert.ok(credits > 0 && credits <= worstCase, `${credits} spent, against a worst case of ${worstCase}`);

  // Each provider then learns what the spender took from the other, and counts the spender's service as that much less.
  for (const [i, provider] of providers.entries()) {
    const left = Math.min(earned - spent[1 - i], reached[i]) - spent[i];
    assert.ok(left < Math.min(earned, reached[i]) - spent[i], 'the same service is not counted twice');
    await stateWhen(provider, state => peerRow(state, idOf(spender)).standing === left);
  }
  t.diagnostic(`standing of ${earned} credits drawn on at two providers at once: ${spent.join(' and ')} credits served against a line of ${worstCase} each`);
});

test('receipts that colluding peers sign for each other buy them no credit, and hostile receipt traffic is bounded and stores nothing invalid', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  const allowance = 1;
  const honestDir = await scratchDir();
  const honest = await startNode(t, { ...pinned(relay), ...sharing(engine), newcomer_credit: allowance, idle_seeding: false }, honestDir);
  const [mallory, accomplice] = await Promise.all([joinAsPeer(t, relay.url), joinAsPeer(t, relay.url)]);
  const [link] = await Promise.all([linkTo(mallory, honest), linkTo(accomplice, honest)]);
  const minted = (fields?) => signedReceipt(mallory.identity, accomplice.identity, { timestamp: Date.now(), ...fields });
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
  const state: any = await stateWhen(honest, seen => seen.receipts_held === 1 && seen.peers.length === 2);
  // It is shown as what they claim, ranks them nowhere, and buys neither any credit.
  assert.deepEqual(ranked(state, mallory.identity.peerId), { peer_id: mallory.identity.peerId, nickname: '', backed: 0, served: fortune.credits, consumed: 0, is_self: false });
  for (const peer of [mallory, accomplice]) {
    const row = peerRow(state, peer.identity.peerId);
    assert.deepEqual([row.standing, row.credit], [0, allowance]);
  }
  await mallory.until(() => mallory.inbox.some(message => message.type === 'catalog' && message.models.length > 0));
  const [{ model_id, price }] = mallory.inbox.find(message => message.type === 'catalog').models;
  const readBefore = await promptTokensRead(engine);
  link.send({ type: 'request', job_id: 'job', model_id, price, nonce: 'nonce', request: chatRequest() });
  const closing = () => mallory.inbox.find(message => message.type === 'response');
  await mallory.until(closing);
  assert.equal(closing().error, CREDIT_REFUSAL);
  assert.equal(await promptTokensRead(engine), readBefore);

  // Receipts that are not what they claim: signed by the wrong key, changed after signing, or with a total that is not its parts.
  const [wrongKey, altered, padded, unasked, sound, ...crowd] = await Promise.all(Array.from({ length: 5 + MAX_RECEIPTS_PER_MESSAGE + 1 }, () => minted()));
  const forged = { ...wrongKey, consumer_signature: wrongKey.provider_signature };
  const raised = { ...altered, completion_tokens: altered.completion_tokens + 1, credits: altered.credits + altered.output_price / TOKENS_PER_PRICE };
  await advertise([forged, raised, sound, ...crowd]);
  // A batch over the limit is dropped whole, though every receipt in it is sound and was asked for.
  deliver(crowd);
  // One nobody asked for is not looked at, and the rest of this batch is worked through in order: the sound one last.
  deliver([unasked, forged, raised, { ...padded, credits: padded.credits + 1 }, sound]);
  await stateWhen(honest, seen => seen.receipts_held === 2);

  // A flood of names for receipts that do not exist: the node asks for no more than it would ever hold open for one peer.
  const answered = new Set(await Promise.all([fortune, forged, raised, sound].map(receiptId)));
  const madeUp = count => Array.from({ length: count }, () => randomBytes(32).toString('hex'));
  for (let i = 0; i < 4; i++) link.send({ type: 'receipt_summary', ids: madeUp(MAX_RECEIPT_IDS) });
  link.send({ type: 'receipt_summary', ids: madeUp(MAX_RECEIPT_IDS + 1) });
  // Messages on a link keep their order, so once each side has seen the other's new name, everything before it has arrived.
  link.send({ type: 'announce', nickname: 'flooder' });
  await stateWhen(honest, seen => peerRow(seen, mallory.identity.peerId).nickname === 'flooder');
  await honest.facade.updateSettings({ nickname: 'unmoved' });
  await mallory.until(() => mallory.inbox.some(message => message.type === 'announce' && message.nickname === 'unmoved'));
  const open = new Set(asked().filter(id => !answered.has(id)));
  assert.ok(open.size > crowd.length && open.size <= MAX_RECEIPT_IDS, `${open.size} receipts asked for and never sent`);
  assert.equal(honest.facade.state().receipts_held, 2);

  // The state counts a receipt before it is on disk; once the node has closed, the file holds the two sound ones.
  await honest.close();
  const stored = await receiptsIn(honestDir);
  assert.deepEqual(stored, [fortune, sound]);
  for (const receipt of stored) assert.ok(await verifyReceipt(receipt, Date.now()), JSON.stringify(receipt));
});

test('a peer that keeps taking replies without signing their receipts is served a stated number of times and then refused', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  const providerDir = await scratchDir();
  const provider = await startNode(t, { ...pinned(relay), ...sharing(engine) }, providerDir, { countersignTimeoutMs: 500 });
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
    link.send({ type: 'request', job_id, model_id, price, nonce: `nonce ${jobs}`, request: chatRequest() });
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
  assert.deepEqual(await readJson(join(providerDir, 'ledger.json')).then(ledger => ledger.accounts), { [takerId]: { served: owed, used: 0 } });
  assert.deepEqual(await receiptsIn(providerDir), [receipt]);
  assert.equal(provider.facade.state().receipts_held, 1);
});

test('a provider whose process is killed mid-reply leaves a reply cut short, billed for what arrived, with no receipt', { timeout: TIMEOUT_MS }, async t => {
  // An engine slow enough that the reply is still being written when the process is told to die.
  const [engineUrl, relay] = await Promise.all([startUsagelessEngine(t, 100), startRelay(t)]);
  const [providerDir, consumerDir] = [await scratchDir(), await scratchDir()];
  // The engine's model declares no license: its owner offers it publicly on their own word, which no option sets.
  await writeFile(join(providerDir, 'settings.json'), JSON.stringify({ public_override: ['unmetered-stories'] }));
  const provider = await startNodeProcess(t, providerDir, ['--engine', engineUrl, '--share', 'unmetered-stories', '--nostr-relays', relay.url, '--dht-bootstrap', '', '--iroh-relays', '']);
  const consumer = await startNode(t, pinned(relay), consumerDir);
  const { network_models: [{ name, price }] }: any = await stateWhen(consumer, state => state.network_models.length > 0);
  const { max_tokens } = CHAT;

  const { status, chunks } = await (openStream as any)(consumer, { ...CHAT, model: name });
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
    if (choice?.finish_reason) Object.assign(closing, { finish: choice.finish_reason, ...untimed(chunk.uswarm) });
  }
  await killed;

  const credits = cost(billedRequest(chatRequest(max_tokens), replyOf(text), { error: 'the provider is gone' }), price);
  assert.deepEqual(closing, { finish: 'length', mode: 'p2p', peer: provider.peerId, nickname: '', price, cost: credits, truncated: true });
  assert.ok(credits > 0);
  // The consumer books the text it holds. Nobody offered a receipt for it, so there is none.
  assert.deepEqual(await readJson(join(consumerDir, 'ledger.json')).then(ledger => ledger.accounts), { [provider.peerId]: { served: 0, used: credits } });
  assert.equal(consumer.facade.state().receipts_held, 0);
  await Promise.all([missing(join(consumerDir, 'receipts.jsonl')), missing(join(providerDir, 'receipts.jsonl'))]);
});

test('a provider that goes silent mid-reply is given up on, and one whose receipt claims more than it delivered gets no signature', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  const consumerDir = await scratchDir();
  const consumer = await startNode(t, pinned(relay), consumerDir, { replyInactivityMs: 300 });
  const peer = await joinAsPeer(t, relay.url);
  const link = await linkTo(peer, consumer);
  const name = 'plain-model';
  const price = suggestedPrice(null);
  link.send({ type: 'catalog', models: [{ model_id: modelIdOf(null, name), name, price, capabilities: ['chat'] }] });
  await stateWhen(consumer, state => state.network_models.length > 0);
  const requests = () => peer.inbox.filter(message => message.type === 'request');
  // Has the node ask, and resolves to the request as the peer received it and the node's pending answer.
  const asked = async () => {
    const before = requests().length;
    const answer = request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: name });
    await peer.until(() => requests().length > before);
    return { asking: requests().at(-1), answer };
  };
  const rate = () => consumer.facade.state().peers[0].success_rate;
  let used = 0;

  // The peer sends the start of a reply and then nothing. The node waits no longer than it is set to, tells the peer to stop, and bills what came.
  const stalled = await asked();
  link.send({ type: 'fragment', job_id: stalled.asking.job_id, text: 'Once upon' });
  const cut = await stalled.answer;
  assert.equal(cut.status, 200, JSON.stringify(cut.body));
  assert.deepEqual([cut.body.choices[0].message.content, cut.body.choices[0].finish_reason, cut.body.uswarm.truncated], ['Once upon', 'length', true]);
  assert.equal(cut.body.uswarm.cost, cost(billedRequest(chatRequest(), replyOf('Once upon'), { error: 'silence' }), price));
  used += cut.body.uswarm.cost;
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
    assert.deepEqual([reply.status, reply.body.uswarm.truncated], [200, false]);
    const billed = billedRequest(asking.request, replyOf(text), { usage });
    assert.equal(reply.body.uswarm.cost, cost(billed, price));
    used += reply.body.uswarm.cost;
    const body = receiptBody({
      provider: peer.identity, consumer: { peerId: idOf(consumer), publicKey: link.remotePublicKey }, modelId: asking.model_id, price,
      tokens: { ...billed, reply: billed.reply + extra }, nonce: asking.nonce, timestamp: Date.now(),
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
  assert.deepEqual(await readJson(join(consumerDir, 'ledger.json')).then(ledger => ledger.accounts), { [peer.identity.peerId]: { served: 0, used } });
});

test('a reply from an engine that reports no token usage is handed over as cut short, and nobody is billed for it', { timeout: TIMEOUT_MS }, async t => {
  const [engineUrl, relay] = await Promise.all([startUsagelessEngine(t), startRelay(t)]);
  const provider = await startNode(t, { ...pinned(relay), engines: [engineUrl], shared_models: ['unmetered-stories'], public_override: ['unmetered-stories'] });
  const consumer = await startNode(t, pinned(relay));
  const { network_models: [model] }: any = await stateWhen(consumer, state => state.network_models.length > 0);

  // The text is real and has been passed on by the time the engine closes without a count, so it is kept; a count nobody gave is not billed.
  for (const [node, mode] of [[consumer, 'p2p'], [provider, 'local']]) {
    const reply = await request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: model.name });
    assert.equal(reply.status, 200, JSON.stringify(reply.body));
    assert.ok(reply.body.choices[0].message.content.startsWith('Once upon a time'));
    assert.deepEqual([reply.body.choices[0].finish_reason, reply.body.usage], ['length', undefined]);
    assert.deepEqual([reply.body.uswarm.mode, reply.body.uswarm.truncated], [mode, true]);
    assert.equal(reply.body.uswarm.cost ?? 0, 0);
  }
  const closed: any = await stateWhen(consumer, state => state.peers[0].success_rate === 0);
  assert.deepEqual([closed.totals, provider.facade.state().totals], [NOTHING_BOOKED, NOTHING_BOOKED]);
  assert.deepEqual([closed.receipts_held, provider.facade.state().receipts_held], [0, 0]);
});

test('the state says how each peer is reached: nodes that can reach each other talk directly, at the address their traffic goes to', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const [a, b] = await Promise.all([startNode(t, swarm), startNode(t, swarm)]);
  const reached = (node, other) => pushedStateWhen(node, state => state.peers.find(peer => peer.peer_id === other.facade.peerId)?.connection);
  for (const state of await Promise.all([reached(a, b), reached(b, a)])) {
    const { connection } = state.peers[0];
    assert.deepEqual([connection.kind, connection.relay], ['direct', null]);
    assert.ok(new URL(`udp://${connection.address}`).port, `reached at ${connection.address}`);
  }
});

// Nodes in processes of their own, because a node comes back at the address its peers remember only after its process has ended.
const NO_DISCOVERY = ['--nostr-relays', '', '--dht-bootstrap', '', '--iroh-relays', ''];
const foundBy = (state, other) => state.peers.find(peer => peer.peer_id === other.peerId)?.found_by;
const meets = (node, ...others) => pushedStateWhen(node, state => others.every(other => foundBy(state, other)));
// Resolves once the node on `dir` has written every one of `others` into its peers.json. A node writes a peer down
// as soon as it has met it, and finishes that writing when it is asked to stop; but on Windows `stop()` can only
// end the process outright, so a test that reads the file after a stop waits for it first.
async function remembers(dir, ...others) {
  let wake = () => {};
  const watcher = watch(dir, () => wake());
  const written = async () => {
    const peers: any[] = Object.values(await readJson(join(dir, 'peers.json')).catch(() => ({})));
    return others.every(other => peers.some(peer => peer.peer_id === other.peerId));
  };
  try {
    for (;;) {
      const changed = new Promise<void>(resolve => { wake = resolve; });
      if (await written()) return;
      await changed;
    }
  } finally {
    watcher.close();
  }
}

test('nodes find each other through the DHT, and from memory after both restart with every way of finding peers turned off', { timeout: TIMEOUT_MS }, async t => {
  const dht = await startDht(t);
  const dirs = [await scratchDir(), await scratchDir()];
  const start = options => Promise.all(dirs.map(dir => startNodeProcess(t, dir, options)));

  let started = performance.now();
  const first = await start(['--nostr-relays', '', '--dht-bootstrap', dht.join(','), '--iroh-relays', '']);
  const metBy = (await Promise.all([meets(first[0], first[1]), meets(first[1], first[0])])).map((state, i) => foundBy(state, first[1 - i]));
  t.diagnostic(`two new node processes met through the DHT ${Math.round(performance.now() - started)} ms after they were started`);
  assert.ok(metBy.includes('dht'), `found by ${metBy}`);
  await Promise.all([remembers(dirs[0], first[1]), remembers(dirs[1], first[0])]);
  await Promise.all(first.map(node => node.stop()));
  assert.deepEqual(Object.values(await readJson(join(dirs[0], 'peers.json'))).map((peer: any) => peer.peer_id), [first[1].peerId]);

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
    await remembers(dir, hub);
    await stranger.stop();
    assert.deepEqual(Object.values(await readJson(join(dir, 'peers.json'))).map((peer: any) => peer.peer_id), [hub.peerId]);
  }
  await Promise.all([hub.stop(), relay.stop()]);

  const started = performance.now();
  const [a, b, c] = await Promise.all([dirs.a, dirs.hub, dirs.c].map(dir => startNodeProcess(t, dir, NO_DISCOVERY)));
  const [stateA, , stateC] = await Promise.all([meets(a, b, c), meets(b, a, c), meets(c, a, b)]);
  t.diagnostic(`two node processes met through a peer they both remembered ${Math.round(performance.now() - started)} ms after they were started`);
  assert.deepEqual([foundBy(stateA, c), foundBy(stateC, a)].sort(), ['exchange', 'inbound']);

  // What a peer passed on is remembered once it has been verified, like any other peer.
  await remembers(dirs.a, b, c);
  await a.stop();
  assert.deepEqual(Object.values(await readJson(join(dirs.a, 'peers.json'))).map((peer: any) => peer.peer_id).sort(), [b.peerId, c.peerId].sort());
});

// Read after a graceful stop, which a process on Windows cannot be given.
test('how a provider answered survives the asking node\'s restart, and still decides whom it asks first', { timeout: TIMEOUT_MS, skip: await absent('posix') }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  // Dearer than the provider that comes later, so only what the consumer learned of it can put it
  // first. A tenth dearer and not more: a clean record against none counts 21/22 to 1/2 in the
  // balanced score, and that must outweigh the price at any measured speed (the fixture's, timed
  // across the wire, swings by tens of tokens a second) and the standing the consumer gives up by
  // being served. At twice the price the two came within 1% of each other.
  const proven = await startNode(t, { ...pinned(relay), ...sharing(engine), nickname: 'proven', price_floor: 1.1, price_ceiling: 1.1 });
  const consumerDir = await scratchDir();
  const consumerOptions = ['--nostr-relays', relay.url, '--dht-bootstrap', '', '--iroh-relays', '', '--no-license-lookup', '--spot-check-every', '0', '--max-price', String(TOKEN_MAX_PRICE)];
  const ask = node => request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID });
  const recordOf = state => state.network_models[0]?.offers.find(offer => offer.peer_id === proven.facade.peerId);

  let consumer = await startNodeProcess(t, consumerDir, consumerOptions);
  await pushedStateWhen(consumer, state => state.network_models.length > 0);
  // A full record of answers, enough to outweigh the price.
  const answers = [];
  for (let i = 0; i < RECENT_REQUESTS; i++) answers.push((await ask(consumer)).body.uswarm);
  assert.ok(answers.every(answer => answer.peer === proven.facade.peerId));
  // Each answer says how fast it came: how long before its first token, and how fast it was written.
  assert.ok(answers.every(answer => Number.isInteger(answer.first_token_ms) && answer.first_token_ms >= 0 && answer.tokens_per_second > 0), JSON.stringify(answers[0]));
  const learned = recordOf((await request(consumer, 'GET', '/api/state')).body);
  assert.equal(learned.success_rate, 1);
  assert.ok(learned.tokens_per_second > 0);
  assert.equal(learned.first_token_ms, median(answers.map(answer => answer.first_token_ms)));
  await consumer.stop();
  // Figures only: nothing of what was asked or answered is kept.
  assert.ok(!(await readFile(join(consumerDir, 'network-memory.json'), 'utf8')).includes(CHAT.messages[0].content));

  const cheaper = await startNode(t, { ...pinned(relay), ...sharing(engine), nickname: 'cheaper' });
  consumer = await startNodeProcess(t, consumerDir, consumerOptions);
  const restarted = await pushedStateWhen(consumer, state => state.network_models[0]?.offers.length === 2 && recordOf(state));
  assert.deepEqual(
    [recordOf(restarted).success_rate, recordOf(restarted).tokens_per_second, recordOf(restarted).first_token_ms],
    [learned.success_rate, learned.tokens_per_second, learned.first_token_ms],
  );
  // The record kept from before outweighs the cheaper price of an untried peer...
  assert.equal((await ask(consumer)).body.uswarm.peer, proven.facade.peerId);
  // ...which a node that knows neither peer asks first.
  const newcomer = await startNode(t, pinned(relay));
  await offering(newcomer, proven, cheaper);
  assert.equal((await ask(newcomer)).body.uswarm.peer, cheaper.facade.peerId);
});

test('a price that demand raised is still posted after its node restarts', { timeout: TIMEOUT_MS }, async t => {
  // A slow engine that reports no usage: its reply holds the only slot while the others are turned
  // away, and, billed at nothing, it does not bring the price back down when it ends.
  const [engineUrl, relay] = await Promise.all([startUsagelessEngine(t, 500), startRelay(t)]);
  const swarm = { ...ALONE, nostr_relays: [relay.url], spot_check_every: 0 };
  const providerDir = await scratchDir();
  let provider = await startNode(t, { ...swarm, engines: [engineUrl], shared_models: ['unmetered-stories'], public_override: ['unmetered-stories'], max_concurrent: 1 }, providerDir);
  const consumer = await startNode(t, swarm);
  const postedPrice = () => provider.facade.state().engines[0].models[0].price;
  const basePrice = postedPrice();
  const { network_models: [{ name }] }: any = await stateWhen(consumer, state => state.network_models.length > 0);

  const { chunks } = await (openStream as any)(consumer, { ...CHAT, model: name });
  const holding = chunks[Symbol.asyncIterator]();
  // Once a piece of the reply has arrived, the provider's engine is at work on it.
  while (!(await holding.next()).value.choices[0]?.delta.content);
  for (let i = 0; i < 3; i++) assert.equal((await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: name })).status, 503);
  while (!(await holding.next()).done);
  const raised = postedPrice();
  assert.ok(raised.input > basePrice.input && raised.output > basePrice.output, `posted ${JSON.stringify(raised)}`);

  await provider.close();
  await stateWhen(consumer, state => state.network_models.length === 0);
  provider = await startNode(t, swarm, providerDir);
  assert.deepEqual(postedPrice(), raised);
  await stateWhen(consumer, state => offeredAt(state, raised));
});

test('an engine that cannot be reached is reported, not fatal', { timeout: TIMEOUT_MS }, async t => {
  const node = await startNode(t, { ...ALONE, engines: ['http://127.0.0.1:9/v1'] });
  const [engine] = node.facade.state().engines;
  assert.match(engine.error, /Could not reach/);
  assert.deepEqual(engine.models, []);
  assert.equal((await request(node, 'POST', '/v1/chat/completions', { ...CHAT, model: 'anything' })).status, 404);
});

test('the local server answers only local, well-formed requests for what it publishes', { timeout: TIMEOUT_MS }, async t => {
  const node = await startNode(t, ALONE);
  const status = async (method, path, body?, headers?) => (await request(node, method, path, body, headers)).status;

  // fetch will not send a false Host header, so this one request is made by hand.
  const rebound = await new Promise<any>((resolve, reject) => {
    httpRequest(`${node.url}/api/state`, { headers: { Host: 'evil.example' } }, resolve).on('error', reject).end();
  });
  rebound.resume();
  assert.equal(rebound.statusCode, 403);
  assert.equal(await status('POST', '/v1/chat/completions', CHAT, { 'Content-Type': 'text/plain' }), 415);
  assert.equal(await status('PUT', '/api/settings', { nickname: 'x' }, { 'Content-Type': 'text/plain' }), 415);
  for (const hidden of ['/src/server/cli.ts', '/package.json', '/shared/protocol/protocol.ts', '/shared/../package.json', '/%2e%2e/package.json', '/settings.json']) {
    assert.equal(await status('GET', hidden), 404, hidden);
  }
  for (const bad of [{}, { messages: [] }, { messages: [{ role: 'root', content: 'x' }] }, { ...CHAT, max_tokens: -1 }, { ...CHAT, mode: 'fast' }, { ...CHAT, stream: 'yes' }, { ...CHAT, model: 7 }]) {
    assert.equal(await status('POST', '/v1/chat/completions', bad), 400, JSON.stringify(bad));
  }
  const page = await fetch(node.url);
  assert.equal(page.status, 200);
  assert.match(page.headers.get('content-type'), /^text\/html/);
});

test('engines running on this machine are found, and other µSwarm nodes are not mistaken for one', { timeout: TIMEOUT_MS }, async t => {
  const engine = await llamaServerOrStandIn(t);
  const node = await startNode(t, { ...ALONE, engines: [engine.url] });
  const candidates = [
    { name: 'running', url: engine.url },
    { name: 'nothing there', url: 'http://127.0.0.1:9/v1' },
    { name: 'a µSwarm node', url: `${node.url}/v1` },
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

// Large enough that reading it through takes far longer than asking an engine for one token.
const PADDED_BYTES = 2 ** 30;

// A copy of MODEL with zeros after its tensors, which an engine loads as it loads MODEL.
// The zeros are a hole in the file and take no room on disk.
async function paddedModel() {
  const path = join(await scratchDir(), 'padded.gguf');
  await copyFile(MODEL, path);
  await truncate(path, PADDED_BYTES);
  return path;
}

test('a model is offered under its name while its file is being read and under its fingerprint from then on, and a request on its way across the change is still served', { timeout: TIMEOUT_MS }, async t => {
  const path = await paddedModel();
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t, path, { alias: 'stories' } as any), startRelay(t)]);
  const asker = await joinAsPeer(t, relay.url);
  const dataDir = await scratchDir();
  const settings = { ...pinned(relay), ...sharing(engine) };
  const provider = await startNode(t, settings, dataDir);
  const fingerprint = { kind: 'sha256', value: await sha256OfFile(path) };
  const [named, fingerprinted] = [modelIdOf(null, 'stories'), modelIdOf(fingerprint)];

  // What the peer was told, in order: the model by its name, marked as unverified, then by its weights.
  const link = await linkTo(asker, provider);
  await asker.until(() => asker.inbox.some(message => message.type === 'catalog' && message.models.some(model => model.verified)));
  const offers = asker.inbox.filter(message => message.type === 'catalog').flatMap(message => message.models)
    .map(model => JSON.stringify([model.model_id, model.verified, model.fingerprint, model.name]));
  assert.deepEqual([...new Set(offers)].map(offer => JSON.parse(offer)), [[named, false, null, 'stories'], [fingerprinted, true, fingerprint, 'stories']]);
  const [listed] = provider.facade.state().engines[0].models;
  assert.deepEqual([listed.model_id, listed.verified, listed.hashing, listed.shared], [fingerprinted, true, false, true]);
  const { price } = asker.inbox.findLast(message => message.type === 'catalog').models[0];

  // A request that names the model as it was known before is one that left before the change arrived: it is
  // served, and its receipt names the model as the request did. One by the fingerprint is served the same way.
  const from = (type, job_id) => asker.inbox.find(message => message.type === type && message.job_id === job_id);
  for (const [job_id, model_id] of [['by name id', named], ['by fingerprint id', fingerprinted]]) {
    link.send({ type: 'request', job_id, model_id, price, nonce: `nonce ${job_id}`, request: chatRequest() });
    await asker.until(() => from('receipt_offer', job_id));
    assert.ok(from('response', job_id).usage.completion_tokens > 0);
    assert.equal(from('receipt_offer', job_id).offer.model_id, model_id);
  }
  // A model nobody was offered is not served under any id, the name included.
  link.send({ type: 'request', job_id: 'by name', model_id: 'stories', price, nonce: 'nonce by name', request: chatRequest() });
  await asker.until(() => from('response', 'by name'));
  assert.equal(from('response', 'by name').error, 'Model not served here');

  // The fingerprint is kept: a node that starts again knows the model by it at once, and that it can chat.
  await provider.close();
  const again = await startApp({ dataDir, port: 0, settings });
  t.after(() => again.close());
  const [known] = again.facade.state().engines[0].models;
  assert.deepEqual([known.model_id, known.verified, known.hashing, known.capabilities?.chat, known.shared], [fingerprinted, true, false, true, true]);
});

test('nodes that hold the same file under different names serve one model, another file under the same name is another model, and a model nobody fingerprinted never passes for either', { timeout: TIMEOUT_MS }, async t => {
  const otherFile = await rewrittenGguf(MODEL, join(await scratchDir(), 'other.gguf'), { 'general.description': 'The same tensors under another header' });
  const [byPath, byAlias, unread, other, relay] = await Promise.all([
    llamaServerOrStandIn(t),
    llamaServerOrStandIn(t, MODEL, { alias: 'stories' } as any),
    // An engine started on a relative path gives this node no file to read, as LM Studio and remote engines give none.
    llamaServerOrStandIn(t, relative(process.cwd(), MODEL), { alias: 'stories' } as any),
    llamaServerOrStandIn(t, otherFile, { alias: 'stories' } as any),
    startRelay(t),
  ]);
  const serving = (engine, nickname) => startNode(t, { ...pinned(relay), ...sharing(engine), nickname });
  const [pathNode, aliasNode, unreadOne, unreadTwo, otherNode] = await Promise.all([
    serving(byPath, 'path'), serving(byAlias, 'alias'), serving(unread, 'unread one'), serving(unread, 'unread two'), serving(other, 'other'),
  ]);
  const consumerDir = await scratchDir();
  const consumer = await startNode(t, pinned(relay), consumerDir);
  const [unverifiedId, otherId] = [modelIdOf(null, 'stories'), modelIdOf({ kind: 'sha256', value: await sha256OfFile(otherFile) })];
  const servedBy = { [MODEL_ID]: [pathNode, aliasNode], [unverifiedId]: [unreadOne, unreadTwo], [otherId]: [otherNode] };

  const seen: any = await stateWhen(consumer, state => state.network_models.length === 3
    && state.network_models.every(model => model.peers === servedBy[model.model_id]?.length));
  // One row per exact model, the most widely served first.
  assert.deepEqual(seen.network_models.map(model => [model.model_id, model.verified, model.peers]).sort(), [
    [MODEL_ID, true, 2], [unverifiedId, false, 2], [otherId, true, 1],
  ].sort());
  assert.equal(seen.network_models.at(-1).model_id, otherId);
  for (const model of seen.network_models) {
    assert.deepEqual(model.offers.map(offer => offer.peer_id).sort(), servedBy[model.model_id].map(idOf).sort());
  }
  // Each node shows how many others serve its own exact model.
  const others: any[] = await Promise.all([pathNode, unreadOne, otherNode].map(node => stateWhen(node, state => state.peers.filter(peer => peer.models.length > 0).length === 4)));
  assert.deepEqual(others.map(state => [state.engines[0].models[0].verified, state.engines[0].models[0].peers]), [[true, 1], [false, 1], [true, 0]]);

  // Requests for the one model are routed between the two nodes that hold the file, whatever each calls it.
  const ask = model => request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model });
  const first = await ask(MODEL_ID);
  assert.equal(first.status, 200, JSON.stringify(first.body));
  const [answered, standby] = first.body.uswarm.peer === idOf(pathNode) ? [pathNode, aliasNode] : [aliasNode, pathNode];
  assert.equal(first.body.uswarm.peer, idOf(answered));
  answered.facade.toggleSharing();
  const second = await ask(MODEL_ID);
  assert.equal(second.status, 200, JSON.stringify(second.body));
  assert.equal(second.body.uswarm.peer, idOf(standby));

  // The other file is asked for by its own id and answered by the one node that holds it.
  assert.equal((await ask(otherId)).body.uswarm.peer, idOf(otherNode));
  // A name that several exact models go by means the one the most peers serve under it: here the unverified one.
  const byName = await ask('stories');
  assert.ok([unreadOne, unreadTwo].map(idOf).includes(byName.body.uswarm.peer), JSON.stringify(byName.body));

  // Every reply is booked under the id of the exact model that gave it. The state counts a receipt
  // a moment before its line is written, and receipts countersigned at once can land in any order,
  // so the file is read once the node has closed, which waits for every receipt under way.
  await stateWhen(consumer, state => state.receipts_held === 4);
  await consumer.close();
  assert.deepEqual((await receiptsIn(consumerDir)).map(receipt => receipt.model_id).sort(), [MODEL_ID, MODEL_ID, otherId, unverifiedId].sort());
});

test('a model that cannot chat is found out when its owner shares it, never before, and is not offered to peers', { timeout: TIMEOUT_MS }, async t => {
  const [engine, speech, relay] = await Promise.all([llamaServerOrStandIn(t), startChatlessEngine(t), startRelay(t)]);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const dataDir = await scratchDir();
  const provider = await startNode(t, { ...swarm, engines: [engine.url, speech.url] }, dataDir);
  const models = node => Object.fromEntries(node.facade.state().engines.flatMap(listed => listed.models)
    .map(model => [model.name, [model.capabilities && model.capabilities.chat, model.share_requested, model.shared]]));

  // Nothing is asked of a model that stays private: an engine would have to load it to answer.
  assert.deepEqual(models(provider), { [engine.model]: [null, false, false], [speech.model]: [null, false, false] });
  await provider.facade.updateSettings({ shared_models: [engine.model, speech.model], public_override: [engine.model, speech.model] });
  await stateWhen(provider, settled);
  assert.deepEqual(models(provider), { [engine.model]: [true, true, true], [speech.model]: [false, true, false] });

  const consumer = await startNode(t, swarm);
  const seen: any = await stateWhen(consumer, state => state.network_models.length > 0);
  // Peers know the model by its file's name, never by where the owner keeps it.
  assert.deepEqual([seen.network_models.map(model => model.model_id), seen.peers.map(peer => peer.models)], [[MODEL_ID], [[basename(engine.model)]]]);
  assert.equal((await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: speech.model })).status, 404);

  // What was learned of a fingerprinted model is kept: after a restart it is offered at once.
  await provider.close();
  const again = await startApp({ dataDir, port: 0 });
  t.after(() => again.close());
  assert.deepEqual(models(again)[engine.model], [true, true, true]);
  // A model known only by its name is asked again, because the name may stand for other weights by now.
  await stateWhen(again, settled);
  assert.deepEqual(models(again)[speech.model], [false, true, false]);
});

test('an engine that serves one request at a time learns what every shared model can do', { timeout: 60_000 }, async t => {
  const url = await startOneAtATimeEngine(t);
  const node = await startNode(t, { ...ALONE, engines: [url] });
  const names = node.facade.state().engines[0].models.map(model => model.name);
  assert.ok(names.length > 1);

  await node.facade.updateSettings({ shared_models: names, public_override: names });
  const state: any = await stateWhen(node, settled);
  assert.deepEqual(state.engines[0].models.map(model => [model.name, model.shared]), names.map(name => [name, true]));
  // Every model was asked, one question at a time, and each said it chats: none was skipped for a
  // question the busy engine dropped.
  assert.deepEqual(state.engines[0].models.map(model => [model.name, model.capabilities?.chat]), names.map(name => [name, true]));
});

test('a shared model whose engine could not answer yet is asked again until it does', { timeout: TIMEOUT_MS }, async t => {
  // The engine drops the first question and answers 503 to the second, as one does while it starts.
  const engine = await startUnsteadyEngine(t);
  const node = await startNode(t, { ...ALONE, ...sharing(engine) });
  const [model] = node.facade.state().engines[0].models;
  assert.deepEqual([model.capabilities.chat, model.shared], [true, true]);
});

test('models start private, and a node that shared every model before sharing was a choice keeps sharing exactly those', { timeout: TIMEOUT_MS }, async t => {
  const [first, second, later, relay] = await Promise.all([
    llamaServerOrStandIn(t), llamaServerOrStandIn(t, MODEL, { alias: 'kept-stories' } as any), llamaServerOrStandIn(t, MODEL, { alias: 'later-stories' } as any), startRelay(t),
  ]);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const chosen = node => Object.fromEntries(node.facade.state().engines.flatMap(engine => engine.models).map(model => [model.name, [model.share_requested, model.shared]]));

  // A new node offers nothing until its owner says so.
  const fresh = await startNode(t, { ...swarm, engines: [first.url, second.url], nickname: 'fresh' });
  assert.deepEqual(chosen(fresh), { [first.model]: [false, false], 'kept-stories': [false, false] });

  // The settings of a node from before: every model was shared but the ones listed. The fixture
  // declares no license, so its owner also offers it publicly on their own word.
  const dataDir = await scratchDir();
  const settingsFile = join(dataDir, 'settings.json');
  await writeFile(settingsFile, JSON.stringify({ ...swarm, nickname: 'upgraded', engines: [first.url, second.url], private_models: ['kept-stories'], public_override: [first.model] }));
  const upgraded = await startNode(t, {}, dataDir);
  assert.deepEqual(chosen(upgraded), { [first.model]: [true, true], 'kept-stories': [false, false] });
  const rewritten = await readJson(settingsFile);
  assert.deepEqual([rewritten.shared_models, Object.hasOwn(rewritten, 'private_models'), rewritten.nickname], [[first.model], false, 'upgraded']);
  const consumer = await startNode(t, swarm);
  const seen: any = await stateWhen(consumer, state => state.network_models.length > 0);
  assert.deepEqual(seen.network_models[0].offers.map(offer => offer.nickname), ['upgraded']);

  // That happened once. A model that turns up afterwards is private like any other, now and after a restart.
  await upgraded.facade.updateSettings({ engines: [first.url, second.url, later.url] });
  await stateWhen(upgraded, settled);
  assert.deepEqual(chosen(upgraded)['later-stories'], [false, false]);
  await upgraded.close();
  const restarted = await startNode(t, {}, dataDir);
  assert.deepEqual(chosen(restarted), { [first.model]: [true, true], 'kept-stories': [false, false], 'later-stories': [false, false] });
});

test('an owner who has new models shared gets each one shared the first time an engine lists it, when its license allows', { timeout: TIMEOUT_MS }, async t => {
  const [first, allowed, unstated] = await Promise.all([
    llamaServerOrStandIn(t), llamaServerOrStandIn(t, MODEL, { alias: 'allowed-stories' } as any), llamaServerOrStandIn(t, MODEL, { alias: 'unstated-stories' } as any),
  ]);
  const dataDir = await scratchDir();
  // The fixture declares no license: the owner states terms that allow sharing for two of its names.
  const terms = { license: 'Apache-2.0', sharing: 'allowed', paid_serving: 'allowed' };
  await writeFile(join(dataDir, 'licenses.json'), JSON.stringify({ [first.model]: terms, 'allowed-stories': terms }));
  const chosen = node => Object.fromEntries(node.facade.state().engines.flatMap(engine => engine.models).map(model => [model.name, model.share_requested]));
  const node = await startNode(t, { ...ALONE, engines: [first.url] }, dataDir);
  // Listed while the owner had not asked for it, the first model stays private when it is turned on.
  await node.facade.updateSettings({ share_new_models: true });
  assert.deepEqual(chosen(node), { [first.model]: false });

  // Of the models that turn up afterwards, the one whose license allows it is shared, and peers are offered it.
  await node.facade.updateSettings({ engines: [first.url, allowed.url, unstated.url] });
  assert.deepEqual(chosen(node), { [first.model]: false, 'allowed-stories': true, 'unstated-stories': false });
  await stateWhen(node, state => state.engines.flatMap(engine => engine.models).find(model => model.name === 'allowed-stories').shared);
  assert.deepEqual((await readJson(join(dataDir, 'settings.json'))).shared_models, ['allowed-stories']);

  // It was new once: taken back by its owner, it stays private when listed again and after a restart.
  await node.facade.updateSettings({ shared_models: [] });
  await node.facade.refreshEngines();
  await node.close();
  const restarted = await startNode(t, {}, dataDir);
  assert.deepEqual(chosen(restarted), { [first.model]: false, 'allowed-stories': false, 'unstated-stories': false });
});

test('an owner whose copy no peer serves is told when enough peers serve another copy that goes by the same name', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  const node = await startNode(t, { ...pinned(relay), ...sharing(engine) });
  const own = () => node.facade.state().engines[0].models[0];
  const { facts: { declared_name } } = own();
  assert.deepEqual([typeof declared_name, own().peers, own().better_supported], ['string', 0, null]);

  const revision = 'c'.repeat(40);
  const copy = { kind: 'hf-revision', value: `storytellers/stories-260k@${revision}` };
  const entry = { model_id: modelIdOf(copy), name: 'storytellers/stories-260k', price: MODEL_PRICE, fingerprint: copy, declared_name };
  const peers = await Promise.all(Array.from({ length: MIN_SUPPORT }, () => joinAsPeer(t, relay.url)));
  const offer = async (peer, models) => (await linkTo(peer, node)).send({ type: 'catalog', models });

  // Too few peers to speak of, and a crowd behind a model that calls itself something else, say nothing.
  const unrelated = { kind: 'sha256', value: 'd'.repeat(64) };
  const stranger = { model_id: modelIdOf(unrelated), name: 'elsewhere/unrelated', price: MODEL_PRICE, fingerprint: unrelated, declared_name: 'Another model' };
  const servedBy = (state, { model_id }) => state.network_models.find(model => model.model_id === model_id)?.peers;
  await Promise.all(peers.map((peer, i) => offer(peer, i ? [entry, stranger] : [stranger])));
  await stateWhen(node, state => servedBy(state, stranger) === MIN_SUPPORT && servedBy(state, entry) === MIN_SUPPORT - 1);
  assert.equal(own().better_supported, null);

  await offer(peers[0], [entry, stranger]);
  const told: any = await stateWhen(node, state => state.engines[0].models[0].better_supported);
  // The copy is named exactly: the repository and the revision to fetch. Nothing is fetched or replaced.
  assert.deepEqual(told.engines[0].models[0].better_supported, {
    model_id: entry.model_id, name: entry.name, fingerprint: copy, peers: MIN_SUPPORT, basis: 'count', fetch: { repo: 'storytellers/stories-260k', revision },
  });
  assert.deepEqual([own().model_id, own().shared], [MODEL_ID, true]);
});

test('BitTorrent idle seeding serves public peers past their credit limit while idle and enforces ratio limits under load', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  // Provider has default idle_seeding: true and a tiny newcomer_credit (1 base unit, far below any request cost).
  const provider = await startNode(t, { ...pinned(relay), ...sharing(engine), newcomer_credit: 1, max_concurrent: 2, nickname: 'seeder' });
  const consumer = await startNode(t, { ...pinned(relay), nickname: 'leecher' });
  await offering(consumer, provider);
  assert.equal(provider.facade.state().settings.idle_seeding, true);

  // 1) While idle, multiple sequential requests succeed past the credit cap and still record receipts honestly.
  const first = await askPeers(consumer, MODEL_ID);
  assert.equal(first.status, 200, JSON.stringify(first.body));
  const second = await askPeers(consumer, MODEL_ID);
  assert.equal(second.status, 200, JSON.stringify(second.body));
  await stateWhen(provider, state => state.totals.served >= first.body.uswarm.cost + second.body.uswarm.cost);
  assert.ok(consumer.facade.state().totals.used >= first.body.uswarm.cost + second.body.uswarm.cost);

  // 2) Under concurrent load (2 long requests at once), only the idle slot gets optimistic unchoke;
  //    the concurrent 2nd request from the 0.00x leecher is turned away for lack of credit/ratio.
  const burst = await Promise.all([askPeers(consumer, MODEL_ID, LONG_REPLY_TOKENS), askPeers(consumer, MODEL_ID, LONG_REPLY_TOKENS)]);
  assert.deepEqual(burst.map(r => r.status).sort(), [200, 502]);
  assert.ok(burst.find(r => r.status === 502).body.error.message.includes(CREDIT_REFUSAL));

  // 3) Turning idle_seeding off restores strict credit-limit enforcement even when idle.
  await request(provider, 'PUT', '/api/settings', { idle_seeding: false });
  const strict = await askPeers(consumer, MODEL_ID);
  assert.equal(strict.status, 502);
  assert.ok(strict.body.error.message.includes(CREDIT_REFUSAL));
});
