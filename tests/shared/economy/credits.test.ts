import { test } from 'node:test';
import assert from 'node:assert/strict';

import { IMAGE_PROMPT_TOKENS, billedPromptTokens, billedRequest, billedTokens, interruptedTokens, longestReplyWithin, promptTokenBound, textTokenBound, worstCaseTokens } from '../../../src/shared/economy/credits.ts';
import { TOKENS_PER_PRICE, cost } from '../../../src/shared/economy/pricing.ts';
import { Reply, UNMETERED_REFUSAL } from '../../../src/shared/protocol/protocol.ts';
import { contentText, imageCount, inferenceRequest } from '../../../src/shared/protocol/inference-request.ts';
import type { ChatRequest, EmbeddingRequest } from '../../../src/shared/protocol/inference-request.ts';
import { PIXEL, REQUEST, TOOLS, parseMessage, replyOf, replyOverTheWire, sampleDeltas, samplePrice, sampleText } from '../../support/protocol-fixtures.ts';
import { generator } from '../../support/receipt-fixtures.ts';

const whitespaceIn = text => text.length - text.replace(/\s/g, '').length;

test('the tokens a text can hold grow with its visible characters and barely with whitespace', () => {
  const random = generator(1);
  for (let i = 0; i < 2000; i++) {
    const text = sampleText(random);
    const whitespace = whitespaceIn(text);
    const beyondEmpty = textTokenBound(text) - textTokenBound('');
    assert.ok(Number.isInteger(beyondEmpty));
    assert.ok(beyondEmpty >= (text.length - whitespace) / 4, 'every four visible characters count as a token');
    assert.ok(beyondEmpty <= (text.length - whitespace) / 4 + whitespace / 16 + 2, 'nothing else counts for much');
    const padding = Math.floor(random() * 500);
    assert.ok(textTokenBound(text + ' '.repeat(padding)) - textTokenBound(text) <= Math.ceil(padding / 16));
    assert.ok(textTokenBound(text + sampleText(random)) >= textTokenBound(text), 'more text never counts for less');
  }
});

// A reply as it crosses the wire: fragments of any size, each parsed by the asking side.
function overTheWire(text, random) {
  let received = '';
  for (let at = 0; at < text.length;) {
    const piece = text.slice(at, at += 1 + Math.floor(random() * 40));
    received += parseMessage(JSON.stringify({ type: 'fragment', job_id: 'j', text: piece })).text;
  }
  return received;
}

// The rule itself, in figures: a token is at most 4 visible characters or 16 of whitespace, with 4
// tokens of slack; the bill is the least of what the engine reported, what was asked for and that.
test('the text bound and the billed count, in figures', () => {
  assert.equal(textTokenBound(''), 4);
  assert.equal(textTokenBound('abcd'), 5);
  assert.equal(textTokenBound('abcde'), 6);
  assert.equal(textTokenBound('a b'), 6);
  assert.equal(textTokenBound(' '.repeat(32)), 6);
  assert.equal(textTokenBound('x'.repeat(400)), 104);
  assert.equal(billedTokens('abcd', 100, 50), 5, 'no more than the text could hold');
  assert.equal(billedTokens('x'.repeat(400), 50, 200), 50, 'no more than the engine reported');
  assert.equal(billedTokens('x'.repeat(400), 500, 80), 80, 'no more than was asked for');
  assert.equal(billedTokens('', 10, 10), 0, 'nothing for no text');
});

test('the billed count respects all three bounds, is the same on both ends of the wire, and cannot be padded', () => {
  const random = generator(2);
  for (let i = 0; i < 2000; i++) {
    const text = sampleText(random);
    const reported = Math.floor(random() * 300);
    const maxTokens = 1 + Math.floor(random() * 300);
    const billed = billedTokens(text, reported, maxTokens);
    assert.ok(Number.isInteger(billed) && billed >= 0);
    assert.equal(billed, text ? Math.min(reported, maxTokens, textTokenBound(text)) : 0);

    const { usage } = parseMessage(JSON.stringify({ type: 'response', job_id: 'j', usage: { completion_tokens: reported, prompt_tokens: 0 } }));
    assert.equal(billedTokens(overTheWire(text, random), usage.completion_tokens, maxTokens), billed);

    for (const padded of [text + ' '.repeat(5000), '\n'.repeat(5000) + text, text.repeat(50), sampleText(random).repeat(200)]) {
      assert.ok(billedTokens(padded, 1e12, maxTokens) <= maxTokens);
    }
  }
  for (const bogus of [-5, 1.5, NaN, Infinity, '50', null, undefined]) assert.equal(billedTokens('x'.repeat(4000), bogus, 256), 0);
});

test('a reply that stopped early is billed for its text alone, the same on both ends, and never more than was asked for', () => {
  const random = generator(3);
  for (let i = 0; i < 2000; i++) {
    const text = sampleText(random);
    const maxTokens = 1 + Math.floor(random() * 300);
    const billed = interruptedTokens(text, 'Peer disconnected', maxTokens);
    assert.ok(Number.isInteger(billed) && billed >= 0 && billed <= maxTokens);
    assert.equal(billed > 0, text.length > 0, 'text is billed, and nothing else is');
    assert.equal(interruptedTokens(overTheWire(text, random), 'Peer disconnected', maxTokens), billed);
    assert.ok(interruptedTokens(text + sampleText(random), 'Peer disconnected', maxTokens) >= billed, 'more text never costs less');
    // Stopping a reply early never costs more than letting the engine finish and report the same text.
    assert.ok(billed >= billedTokens(text, Math.floor(random() * 300), maxTokens) || text === '');
    assert.equal(interruptedTokens(text, UNMETERED_REFUSAL, maxTokens), 0, 'a reply nobody could meter is free');
  }
});

const pick = (random, list) => list[Math.floor(random() * list.length)];
const toolCall = (random, i) => ({ id: `call_${i}`, type: 'function', function: { name: 'get_weather', arguments: JSON.stringify({ city: sampleText(random) }) } });


// A message of any kind a conversation can hold: plain text, text and images, tool calls and their results.
function sampleMessage(random, i) {
  const role = pick(random, ['system', 'user', 'assistant', 'tool']);
  if (role === 'tool') return { role, content: sampleText(random), tool_call_id: `call_${i}` };
  if (role === 'assistant' && random() < 0.4) return { role, content: random() < 0.5 ? null : sampleText(random), tool_calls: [toolCall(random, i)] };
  if (role === 'user' && random() < 0.4) return { role, content: [{ type: 'text', text: sampleText(random) }, { type: 'image_url', image_url: { url: PIXEL } }] };
  return { role, content: random() < 0.5 ? sampleText(random) : [{ type: 'text', text: sampleText(random) }] };
}

const sampleChat = (random): ChatRequest => inferenceRequest({
  kind: 'chat',
  messages: Array.from({ length: 1 + Math.floor(random() * 6) }, (_, i) => sampleMessage(random, i)),
  max_tokens: 1 + Math.floor(random() * 300),
  ...(random() < 0.5 && { tools: TOOLS }),
}) as ChatRequest;

test('a request is billed for its prompt too: from the text both ends hold, capped by the engine\'s count, images at their flat figure, and only when a reply came', () => {
  const random = generator(7);
  const stopped = 'Peer disconnected';
  for (let i = 0; i < 2000; i++) {
    const request = sampleChat(random);
    const bound = promptTokenBound(request);
    const images = imageCount(request) * IMAGE_PROMPT_TOKENS;
    assert.ok(Number.isInteger(bound) && bound > 0);
    assert.ok(promptTokenBound({ ...request, messages: [...request.messages, { role: 'user', content: '' }] }) > bound, 'every message counts for something');
    const longer = { ...request, messages: request.messages.map((message, at) => (at ? message : { ...message, content: `${contentText(message.content)}${sampleText(random)}` })) };
    assert.ok(promptTokenBound(longer) >= bound, 'more text never counts for less');

    const reported = Math.floor(random() * 2 * bound);
    assert.equal(billedPromptTokens(request, reported), Math.min(reported, bound) + images);
    for (const bogus of [undefined, null, -1, 1.5, NaN, Infinity, '9']) assert.equal(billedPromptTokens(request, bogus), bound + images);

    const deltas = sampleDeltas(random);
    const reply = replyOf(deltas);
    const maxTokens = request.max_tokens;
    const usage = { completion_tokens: Math.floor(random() * 300), prompt_tokens: reported };
    const price = samplePrice(random);
    const whole = billedRequest(request, reply, { usage });
    // Tool calls are written by the model like any text, and billed as such.
    assert.equal(whole.reply, billedTokens(reply.written, usage.completion_tokens, maxTokens));
    assert.equal(whole.prompt, whole.reply ? Math.min(reported, bound) + images : 0);
    // No engine counted the prompt of a reply that stopped early, so it is billed at its bound.
    const cut = billedRequest(request, reply, { error: stopped });
    assert.equal(cut.reply, interruptedTokens(reply.written, stopped, maxTokens));
    assert.equal(cut.prompt, cut.reply ? bound + images : 0);
    assert.deepEqual(billedRequest(request, reply, { error: UNMETERED_REFUSAL }), { prompt: 0, reply: 0 });
    assert.deepEqual(billedRequest(request, new Reply(), { usage }), { prompt: 0, reply: 0 }, 'a prompt nobody answered is free');

    const worstCase = worstCaseTokens(request);
    assert.deepEqual(worstCase, { prompt: bound + images, reply: maxTokens });
    for (const bill of [whole, cut]) {
      assert.ok(Number.isInteger(bill.prompt) && bill.prompt <= worstCase.prompt && bill.reply <= worstCase.reply);
      assert.equal(cost(bill, price) > 0, bill.reply > 0, 'a reply costs something, and a request without one nothing');
      assert.ok(cost(bill, price) <= cost(worstCase, price), 'never more than was set aside before serving');
    }

    // The asking side bills from what crossed the wire and reaches the same figures.
    const sent = parseMessage(JSON.stringify({ ...REQUEST, request })).request;
    const response = parseMessage(JSON.stringify({ type: 'response', job_id: 'j', usage }));
    assert.deepEqual(sent, request, 'the request crosses the wire unchanged');
    const { price: agreed } = parseMessage(JSON.stringify({ ...REQUEST, price, request }));
    for (const [outcome, bill] of [[{ usage: response.usage }, whole], [{ error: stopped }, cut]] as [{ usage?: any; error?: string }, typeof whole][]) {
      const theirs = billedRequest(sent, replyOverTheWire(deltas), outcome);
      assert.deepEqual(theirs, bill);
      assert.equal(cost(theirs, agreed), cost(bill, price), 'both ends book the same credits');
    }
  }
});

test('the reply suggested within a credit is the longest shorter one whose worst case fits it, or none when not even one token does', () => {
  const random = generator(11);
  for (let i = 0; i < 2000; i++) {
    const request = sampleChat(random);
    const price = samplePrice(random);
    const credit = Math.floor(random() * 2 * cost(worstCaseTokens(request), price));
    const fits = maxTokens => cost(worstCaseTokens({ ...request, max_tokens: maxTokens }), price) <= credit;
    const longest = longestReplyWithin(request, credit, price);
    if (longest === null) {
      assert.ok(request.max_tokens === 1 || !fits(1), `${credit} credits hold a reply of one token`);
      continue;
    }
    assert.ok(Number.isInteger(longest) && longest >= 1 && longest < request.max_tokens);
    assert.ok(fits(longest), `${longest} tokens could cost more than ${credit} credits`);
    assert.ok(longest === request.max_tokens - 1 || !fits(longest + 1), `${longest + 1} tokens would fit ${credit} credits too`);
  }
  assert.equal(longestReplyWithin(inferenceRequest({ kind: 'embedding', input: ['one'] }), 1e9, { input: 1, output: 1 }), null, 'an embedding writes no reply to shorten');
});

test('embeddings are billed as prompt tokens, input by input as each embedding is delivered, the same on both ends', () => {
  const random = generator(8);
  for (let i = 0; i < 500; i++) {
    const request = inferenceRequest({ kind: 'embedding', input: Array.from({ length: 1 + Math.floor(random() * 8) }, () => `${sampleText(random)}x`) }) as EmbeddingRequest;
    const delivered = request.input.map((_, index) => index).filter(() => random() < 0.7);
    const deltas = delivered.map(index => ({ embedding: { index, vector: [random(), -random(), 0] } }));
    const reported = Math.floor(random() * 2 * promptTokenBound(request));
    const bound = delivered.reduce((sum, index) => sum + textTokenBound(request.input[index]), 0);
    const whole = billedRequest(request, replyOf(deltas), { usage: { prompt_tokens: reported, completion_tokens: 0 } });
    assert.deepEqual(whole, { prompt: delivered.length ? Math.min(reported, bound) : 0, reply: 0 });
    const price = samplePrice(random);
    assert.ok(cost(whole, price) <= cost(worstCaseTokens(request), price));
    assert.equal(cost(whole, price), Math.ceil(whole.prompt * price.input / TOKENS_PER_PRICE), 'only the price for reading counts');
    assert.deepEqual(billedRequest(request, replyOverTheWire(deltas), { usage: { prompt_tokens: reported, completion_tokens: 0 } }), whole);
    assert.deepEqual(billedRequest(request, replyOverTheWire(deltas), { error: 'gone' }), { prompt: delivered.length ? bound : 0, reply: 0 });
  }
});
