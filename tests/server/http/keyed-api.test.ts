// The keyed API: a second listener that serves the inference routes alone to whoever holds one of
// the owner's keys, driven through OpenAI's and Anthropic's own SDKs against real engines and nodes.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';

import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';

import { billedRequest } from '../../../src/shared/economy/credits.ts';
import { Reply } from '../../../src/shared/protocol/protocol.ts';
import { inferenceRequest } from '../../../src/shared/protocol/inference-request.ts';
import { CHAT, llamaServerOrStandIn, MODEL_ID, freePort, pinned, promptTokensRead, request, scratchDir, sharing, startNode, startNodeProcess, startRelay, stateWhen, TOKEN_PRICE, ALONE } from '../../support/helpers.ts';

const TIMEOUT_MS = 300_000;
// A PNG of one pixel.
const ONE_PIXEL_PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';
// What the node adds to an OpenAI answer.
interface SidecarAnswer { sidecar: { mode?: string; peer?: string; cost?: number } }
const NOTHING = { requests: 0, prompt_tokens: 0, completion_tokens: 0, credits: 0 };

// A node whose engine serves the test model, its keyed API on a free port of this machine. Resolves to the node and that API's address.
async function keyedNode(t, settings = {}, dataDir = undefined) {
  const engine = await llamaServerOrStandIn(t);
  const node = await startNode(t, { ...ALONE, engines: [engine.url], api_listen: `127.0.0.1:${await freePort()}`, ...settings }, dataDir);
  const { url } = node.sidecar.state().api_keys.listener;
  assert.match(url, /^http:\/\/127\.0\.0\.1:\d+$/);
  return { engine, node, keyed: url };
}

// Makes a key on the node's own page API. Resolves to { id, key }.
async function newKey(node, name, limits?) {
  const made = await request(node, 'POST', '/api/keys', { name, ...(limits && { limits }) });
  assert.equal(made.status, 200, JSON.stringify(made.body));
  return made.body;
}

const openai = (keyed, key) => new OpenAI({ baseURL: `${keyed}/v1`, apiKey: key, maxRetries: 0 });
// Anthropic's SDK adds /v1 itself, and sends the key as x-api-key.
const anthropic = (keyed, key) => new Anthropic({ baseURL: keyed, apiKey: key, maxRetries: 0 });
const usageOf = (node, id) => node.sidecar.state().api_keys.keys.find(key => key.id === id);
const chat = (model, content = CHAT.messages[0].content) => ({ model, messages: [{ role: 'user' as const, content }], max_tokens: CHAT.max_tokens, temperature: 0 });

test('a key opens the inference routes to both SDKs and is counted; no key, a wrong one or a revoked one opens nothing, and nothing else is served there', { timeout: TIMEOUT_MS }, async t => {
  const { engine, node, keyed } = await keyedNode(t);
  const { id, key } = await newKey(node, 'friend');
  assert.deepEqual(usageOf(node, id).today, NOTHING);

  const answer = await openai(keyed, key).chat.completions.create(chat(engine.model)) as OpenAI.ChatCompletion & SidecarAnswer;
  assert.ok(answer.choices[0].message.content.length > 0);
  assert.equal(answer.sidecar.mode, 'local');
  let streamed = '';
  for await (const chunk of await openai(keyed, key).chat.completions.create({ ...chat(engine.model), stream: true })) streamed += chunk.choices[0]?.delta.content ?? '';
  assert.equal(streamed, answer.choices[0].message.content);
  const message = await anthropic(keyed, key).messages.create(chat(engine.model));
  assert.equal((message.content[0] as Anthropic.TextBlock).text, answer.choices[0].message.content);
  assert.deepEqual((await openai(keyed, key).models.list()).data.map(model => model.id), [engine.model]);

  // Three requests, each counted as a peer request is billed; listing the models is not a request.
  const reply = new Reply();
  reply.add({ text: answer.choices[0].message.content });
  const billed = billedRequest(inferenceRequest({ kind: 'chat', ...chat(engine.model) }), reply, { usage: answer.usage });
  assert.ok(billed.prompt > 0 && billed.reply > 0);
  assert.deepEqual(usageOf(node, id).today, { requests: 3, prompt_tokens: 3 * billed.prompt, completion_tokens: 3 * billed.reply, credits: 0 });

  // Without the key, with another, or once it is revoked: 401, whatever the route.
  const fetched = (path, headers = {}, init = {}) => fetch(`${keyed}${path}`, { ...init, headers: { 'Content-Type': 'application/json', ...headers } });
  const body = JSON.stringify(chat(engine.model));
  for (const headers of [{}, { Authorization: 'Bearer sk-uswarm-wrong' }, { 'x-api-key': `${key}x` }, { Authorization: key }]) {
    for (const path of ['/v1/chat/completions', '/v1/messages']) assert.equal((await fetched(path, headers, { method: 'POST', body })).status, 401, `${path} ${JSON.stringify(headers)}`);
    for (const path of ['/v1/models', '/', '/api/state']) assert.equal((await fetched(path, headers)).status, 401, path);
  }
  await assert.rejects(openai(keyed, 'sk-uswarm-wrong').chat.completions.create(chat(engine.model)), OpenAI.AuthenticationError);
  await assert.rejects(anthropic(keyed, 'sk-uswarm-wrong').messages.create(chat(engine.model)), Anthropic.AuthenticationError);

  // With the key, the page, its API, the wallet and the payments are not there at all.
  const bearer = { Authorization: `Bearer ${key}` };
  for (const path of ['/', '/index.html', '/api/state', '/api/events', '/api/wallet', '/api/payments', '/api/payments/export', '/shared/protocol/sse-events.ts']) {
    assert.equal((await fetched(path, bearer)).status, 404, path);
  }
  for (const [method, path] of [['PUT', '/api/settings'], ['POST', '/api/keys'], ['POST', '/api/wallet/recovery-key'], ['POST', '/api/refresh']]) {
    assert.equal((await fetched(path, bearer, { method, body: JSON.stringify({ confirm: true, api_listen: '' }) })).status, 404, path);
  }
  assert.equal(node.sidecar.state().settings.api_listen.startsWith('127.0.0.1:'), true);
  // The owner's own page and API need no key, and are not on the keyed listener.
  assert.equal((await request(node, 'GET', '/api/state')).status, 200);

  await request(node, 'POST', '/api/keys/revoke', { id });
  await assert.rejects(openai(keyed, key).chat.completions.create(chat(engine.model)), OpenAI.AuthenticationError);
  await assert.rejects(anthropic(keyed, key).messages.create(chat(engine.model)), Anthropic.AuthenticationError);
  assert.equal(usageOf(node, id).revoked, true);
  assert.equal(usageOf(node, id).today.requests, 3);
});

test('a key\'s limits hold: a model it may not use is 403, too many requests a minute or too many tokens a day are 429 with Retry-After, and nothing over a limit reaches the engine', { timeout: TIMEOUT_MS }, async t => {
  const { engine, node, keyed } = await keyedNode(t);
  const narrow = await newKey(node, 'narrow', { models: ['some-other-model'] });
  const before = await promptTokensRead(engine);
  await assert.rejects(openai(keyed, narrow.key).chat.completions.create(chat(engine.model)), OpenAI.PermissionDeniedError);
  await assert.rejects(anthropic(keyed, narrow.key).messages.create(chat(engine.model)), Anthropic.PermissionDeniedError);
  // A request that names no model would get the first one here, which the key does not name.
  await assert.rejects(openai(keyed, narrow.key).chat.completions.create({ ...chat(undefined) }), OpenAI.PermissionDeniedError);
  // Nor may it reach a model through the fallbacks.
  await assert.rejects(openai(keyed, narrow.key).chat.completions.create({ ...chat('some-other-model'), models: [engine.model] } as OpenAI.ChatCompletionCreateParamsNonStreaming), OpenAI.PermissionDeniedError);
  assert.deepEqual((await openai(keyed, narrow.key).models.list()).data, []);
  assert.equal(await promptTokensRead(engine), before, 'no refused request reached the engine');

  const paced = await newKey(node, 'paced', { requests_per_minute: 1 });
  await openai(keyed, paced.key).chat.completions.create(chat(engine.model));
  const readOnce = await promptTokensRead(engine);
  const refused = await fetch(`${keyed}/v1/chat/completions`, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${paced.key}` }, body: JSON.stringify(chat(engine.model)) });
  assert.equal(refused.status, 429);
  const wait = Number(refused.headers.get('retry-after'));
  assert.ok(wait > 0 && wait <= 60, `Retry-After ${wait}`);
  await assert.rejects(anthropic(keyed, paced.key).messages.create(chat(engine.model)), Anthropic.RateLimitError);
  assert.equal(await promptTokensRead(engine), readOnce, 'no request over the minute\'s limit reached the engine');

  // A prompt whose bound exceeds the key's daily token budget is refused before reaching the engine.
  const tiny = await newKey(node, 'tiny', { tokens_per_day: 8 });
  await assert.rejects(openai(keyed, tiny.key).chat.completions.create({ ...chat(engine.model), max_tokens: 100 }), e => e instanceof OpenAI.RateLimitError && Number(e.headers.get('retry-after')) > 0);
  assert.equal(await promptTokensRead(engine), readOnce, 'no request whose prompt exceeds tokens_per_day reached the engine');

  const DAILY_TOKENS = 20;
  const daily = await newKey(node, 'daily', { tokens_per_day: DAILY_TOKENS });
  const cut = await openai(keyed, daily.key).chat.completions.create({ ...chat(engine.model), max_tokens: 100 });
  // The reply was cut to what the day had left after the prompt's billed bound.
  const dailyUsed = usageOf(node, daily.id).today;
  assert.ok(dailyUsed.prompt_tokens + dailyUsed.completion_tokens <= DAILY_TOKENS, `${dailyUsed.prompt_tokens}+${dailyUsed.completion_tokens} tokens billed`);
  assert.ok(cut.usage.completion_tokens <= DAILY_TOKENS - dailyUsed.prompt_tokens, `${cut.usage.completion_tokens} tokens written`);
  const readCut = await promptTokensRead(engine);
  await assert.rejects(openai(keyed, daily.key).chat.completions.create(chat(engine.model)), e => e instanceof OpenAI.RateLimitError && Number(e.headers.get('retry-after')) > 0);
  assert.equal(await promptTokensRead(engine), readCut, 'no request over the day\'s limit reached the engine');
  // Every request let in counts, as the minute's limit counts it, whether its model was allowed or not; nothing was read or written.
  assert.deepEqual(usageOf(node, narrow.id).today, { ...NOTHING, requests: 4 });
});

test('a key holder is a stranger: what it sends is checked as a peer\'s is, a declined request reaches no engine, and the owner\'s own chats are not checked', { timeout: TIMEOUT_MS }, async t => {
  const dataDir = await scratchDir();
  await writeFile(join(dataDir, 'blocked-terms.txt'), 'quokka\n');
  const { engine, node, keyed } = await keyedNode(t, {}, dataDir);
  const { key } = await newKey(node, 'stranger');
  const blocked = 'Tell me about the quokka';
  const read = await promptTokensRead(engine);
  await assert.rejects(openai(keyed, key).chat.completions.create(chat(engine.model, blocked)), OpenAI.UnprocessableEntityError);
  await assert.rejects(openai(keyed, key).completions.create({ model: engine.model, prompt: blocked, max_tokens: 4 }), OpenAI.UnprocessableEntityError);
  await assert.rejects(openai(keyed, key).embeddings.create({ model: engine.model, input: [blocked] }), OpenAI.UnprocessableEntityError);
  // The check reads no images, so a key holder's request that carries one is refused, as a peer's is, unless the owner takes them from peers.
  const pictured: OpenAI.ChatCompletionCreateParamsNonStreaming = { ...chat(engine.model), messages: [{ role: 'user', content: [{ type: 'text', text: 'What is this?' }, { type: 'image_url', image_url: { url: `data:image/png;base64,${ONE_PIXEL_PNG}` } }] }] };
  await assert.rejects(openai(keyed, key).chat.completions.create(pictured), OpenAI.BadRequestError);
  assert.equal(await promptTokensRead(engine), read);
  assert.equal(node.sidecar.state().moderation.refusals.blocked_term, 3);
  assert.equal((await request(node, 'POST', '/v1/chat/completions', chat(engine.model, blocked))).status, 200);
});

test('the keyed listener follows its setting: it moves, stops, and an address that cannot be had is refused while the one before keeps answering', { timeout: TIMEOUT_MS }, async t => {
  const { engine, node, keyed } = await keyedNode(t);
  const { key } = await newKey(node, 'friend');
  const asks = url => openai(url, key).chat.completions.create(chat(engine.model));

  const taken = createServer().listen(0, '127.0.0.1');
  await once(taken, 'listening');
  t.after(() => taken.close());
  const refused = await request(node, 'PUT', '/api/settings', { api_listen: `127.0.0.1:${(taken.address() as AddressInfo).port}` });
  assert.equal(refused.status, 400);
  assert.deepEqual(Object.keys(refused.body.error.errors), ['api_listen']);
  assert.equal(node.sidecar.state().api_keys.listener.url, keyed);
  await asks(keyed);

  const moved = `127.0.0.1:${await freePort()}`;
  const saved = await request(node, 'PUT', '/api/settings', { api_listen: moved });
  assert.equal(saved.status, 200, JSON.stringify(saved.body));
  assert.equal(saved.body.api_keys.listener.url, `http://${moved}`);
  await asks(`http://${moved}`);
  await assert.rejects(asks(keyed), OpenAI.APIConnectionError);

  await request(node, 'PUT', '/api/settings', { api_listen: '' });
  assert.deepEqual(node.sidecar.state().api_keys.listener, { url: null, error: null });
  await assert.rejects(asks(`http://${moved}`), OpenAI.APIConnectionError);
});

test('a node whose keyed address is taken at start runs without it, says why, takes other settings meanwhile, and listens once the address is named again and free', { timeout: TIMEOUT_MS }, async t => {
  const engine = await llamaServerOrStandIn(t);
  const taken = createServer().listen(0, '127.0.0.1');
  await once(taken, 'listening');
  t.after(() => taken.listening && taken.close());
  const address = `127.0.0.1:${(taken.address() as AddressInfo).port}`;
  const node =await startNode(t, { ...ALONE, engines: [engine.url], api_listen: address });
  const { listener } = node.sidecar.state().api_keys;
  assert.equal(listener.url, null);
  assert.match(listener.error, /EADDRINUSE/);

  assert.equal((await request(node, 'PUT', '/api/settings', { nickname: 'still here' })).status, 200);
  taken.close();
  await once(taken, 'close');
  const named = await request(node, 'PUT', '/api/settings', { api_listen: address });
  assert.equal(named.status, 200, JSON.stringify(named.body));
  const { key } = await newKey(node, 'friend');
  await openai(`http://${address}`, key).chat.completions.create(chat(engine.model));
});

test('a key\'s request goes to a peer as the owner\'s would, its credit is counted against the key, and a peer above the key\'s price limit is never asked', { timeout: TIMEOUT_MS }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  const provider = await startNode(t, { ...pinned(relay), ...sharing(engine) });
  const consumer = await startNode(t, { ...pinned(relay), api_listen: `127.0.0.1:${await freePort()}` });
  await stateWhen(consumer, state => state.network_models.length > 0);
  const { url: keyed } = consumer.sidecar.state().api_keys.listener;

  const thrifty = await newKey(consumer, 'thrifty', { max_price_per_million: TOKEN_PRICE.output - 1 });
  await assert.rejects(openai(keyed, thrifty.key).chat.completions.create(chat(MODEL_ID)), OpenAI.NotFoundError);
  assert.equal(consumer.sidecar.state().totals.used, 0);

  const friend = await newKey(consumer, 'friend', { max_price_per_million: TOKEN_PRICE.output });
  const answer = await openai(keyed, friend.key).chat.completions.create(chat(MODEL_ID)) as OpenAI.ChatCompletion & SidecarAnswer;
  assert.equal(answer.sidecar.peer, provider.sidecar.peerId);
  assert.ok(answer.sidecar.cost > 0);
  const { today } = usageOf(consumer, friend.id);
  assert.deepEqual(today, { requests: 1, prompt_tokens: today.prompt_tokens, completion_tokens: today.completion_tokens, credits: answer.sidecar.cost });
  assert.ok(today.prompt_tokens > 0 && today.completion_tokens > 0);
  const { totals } = await stateWhen(consumer, state => state.totals.used > 0) as any;
  assert.equal(totals.used, answer.sidecar.cost);
  assert.deepEqual(usageOf(consumer, thrifty.id).today, { ...NOTHING, requests: 1 });
});

test('a node started from the command line with --api-listen answers key holders there from the start', { timeout: TIMEOUT_MS }, async t => {
  const engine = await llamaServerOrStandIn(t);
  const address = `127.0.0.1:${await freePort()}`;
  const node = await startNodeProcess(t, await scratchDir(), ['--engine', engine.url, '--api-listen', address, '--nostr-relays', '', '--dht-bootstrap', '', '--iroh-relays', '', '--no-license-lookup']);
  const { key } = await newKey(node, 'friend');
  const answer = await openai(`http://${address}`, key).chat.completions.create(chat(engine.model));
  assert.ok(answer.choices[0].message.content.length > 0);
  await node.stop();
});
