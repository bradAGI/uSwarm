// Real nodes, real inference servers, a real Nostr relay: the wiring end to end.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readdir, readFile, writeFile } from 'node:fs/promises';
import { request as httpRequest } from 'node:http';
import { join } from 'node:path';

import { DEFAULT_REFUSE_THRESHOLD, billedRequest, worstCaseTokens } from '../../lib/credits.js';
import { defaultPrice } from '../../lib/pricing.js';
import { CREDIT_REFUSAL } from '../../lib/protocol.js';
import { KNOWN_ENGINES, detectEngines } from '../../server/detect.js';
import { modelIdOf } from '../../server/engines.js';
import { MAX_PRIVATE_MODELS } from '../../server/settings.js';
import { CHAT, ENGINES, ON_APPLE_SILICON, ROOT, joinAsPeer, openStream, request, pushedStateWhen, scratchDir, startDht, startNode, startNodeProcess, startRelay, startUntil, stateWhen } from './helpers.js';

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

  // The consumer's vouch reaches the provider's leaderboard; the provider's own claim does not count as one.
  const board = await stateWhen(provider, state => state.leaderboard.some(row => row.is_self && row.vouched > 0));
  assert.deepEqual(board.leaderboard.find(row => row.is_self), {
    peer_id: provider.sidecar.peerId, nickname: 'provider', vouched: earned.totals.served, vouchers: 1, self_reported: earned.totals.served, is_self: true,
  });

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

  // Refused requests are booked by neither side: once the consumer's last vouch arrives, the ledgers still mirror each other.
  await stateWhen(provider, state => state.leaderboard.find(row => row.is_self).vouched === used);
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
  const [{ job_id, price }] = requests();
  assert.equal(price, limit);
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
  // A node sends its report after its catalog, so by the time the report is in, the catalog is too.
  const met = await stateWhen(consumer, seen => seen.leaderboard.some(row => row.peer_id === provider.sidecar.peerId));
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
    '--price-floor', '1.5', '--price-ceiling', '6', '--max-price', '2.5', '--moderation-model', 'llama-guard3:1b'];
  await startUntil(t, process.execPath, [join(ROOT, 'server/node.js'), ...options], 'stdout', '"ready"');
  const saved = await readJson(join(dataDir, 'settings.json'));
  const expected = { max_tokens: 64, max_concurrent: 3, price_floor: 1.5, price_ceiling: 6, max_price: 2.5, moderation_model: 'llama-guard3:1b', nostr_relays: [], dht_bootstrap: ['127.0.0.1:9', 'localhost:10'], iroh_relays: ['http://127.0.0.1:9'] };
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
  for (const bad of [{ refuse_threshold: 5 }, { max_tokens: 0 }, { max_concurrent: 0 }, { max_concurrent: 1.5 }, { engines: ['ftp://x'] }, { nostr_relays: 'ws://x' }, { nostr_relays: ['https://x'] }, { iroh_relays: ['wss://x'] }, { dht_bootstrap: 'x:1' }, { dht_bootstrap: ['x'] }, { dht_bootstrap: ['x:0'] }, { dht_bootstrap: ['x:65536'] }, { dht_bootstrap: ['http://x:1'] }, { nickname: 'x'.repeat(25) }, { color: 'red' },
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
