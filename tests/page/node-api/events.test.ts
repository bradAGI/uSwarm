// node-api/events.ts: streamChat, the one way the page reads a chat reply. The node is stood in for
// by a fetch that answers exactly what the node sends: server-sent events in OpenAI's chunk shape,
// with the node's own `uswarm` object saying who answered (tests/desktop drive the real node).
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

const { streamChat } = await pageModule('node-api/events.ts');

// A fetch that records what it was asked and answers `status` with `body`, a list of events
// (each written as `data: <json>`) or an object sent as JSON.
function node(status: number, body) {
  const asked = [];
  const fetch = async (url, init) => {
    asked.push({ url, body: JSON.parse(init.body) });
    if (!Array.isArray(body)) return Response.json(body, { status });
    const text = body.map(event => `data: ${typeof event === 'string' ? event : JSON.stringify(event)}\n\n`).join('');
    return new Response(text, { status, headers: { 'content-type': 'text/event-stream' } });
  };
  return { asked, fetch };
}
const chunk = (delta, extra = {}) => ({ choices: [{ index: 0, delta, finish_reason: null }], ...extra });
const ANSWER = { mode: 'p2p', peer: 'p1', nickname: 'ada', model_id: 'm1', cost: 25, tokens_per_second: 31.5, first_token_ms: 120 };

async function asking(t, status, body, request = { model: 'm1', messages: [] }) {
  const stand = node(status, body);
  t.mock.method(globalThis, 'fetch', stand.fetch);
  const pieces = [];
  const result = streamChat(request, undefined, piece => pieces.push(piece));
  return { stand, pieces, result };
}

test('each piece of the answer and the reasoning is passed on in order, and the reply ends with who answered and how', async t => {
  const { stand, pieces, result } = await asking(t, 200, [
    chunk({ role: 'assistant', reasoning_content: 'Thinking' }, { model: 'Qwen3-4B' }),
    chunk({ content: 'Hello' }),
    chunk({ content: ' there' }),
    { choices: [{ index: 0, delta: {}, finish_reason: 'length' }], usage: { prompt_tokens: 5, completion_tokens: 7 } },
    { choices: [], uswarm: ANSWER },
    '[DONE]',
  ]);
  const answer = await result;
  assert.deepEqual(pieces.map(piece => [piece.content ?? null, piece.reasoning_content ?? null]), [[null, 'Thinking'], ['Hello', null], [' there', null]]);
  // The live count only grows.
  assert.ok(pieces.every((piece, i) => i === 0 || piece.live_tokens > pieces[i - 1].live_tokens));
  assert.deepEqual(
    { ...answer },
    { ...ANSWER, completion_tokens: 7, usage: { prompt_tokens: 5, completion_tokens: 7 }, finish_reason: 'length', model_name: 'Qwen3-4B' },
    'the node\'s own speed and wait are kept as it measured them',
  );
  // The request is streamed, with the usage asked for.
  assert.deepEqual(stand.asked, [{ url: '/v1/chat/completions', body: { model: 'm1', messages: [], stream: true, stream_options: { include_usage: true } } }]);
});

test('where the node gave no speed or wait, the page works them out from the reply', async t => {
  const { result } = await asking(t, 200, [chunk({ content: 'abcdefgh' }), { choices: [], uswarm: { mode: 'local', model_id: 'm1' } }]);
  const answer = await result;
  // No usage reported: the tokens are estimated from the text, a token for four characters.
  assert.equal(answer.completion_tokens, 2);
  assert.ok(answer.tokens_per_second > 0 && answer.first_token_ms >= 0, JSON.stringify(answer));
  assert.equal(answer.usage, undefined);
});

test('a refusal for lack of credit says how long a reply the credit holds; any other refusal does not', async t => {
  const short = await asking(t, 502, { error: { message: 'Not enough credit', code: 'insufficient_credit', retry_max_tokens: 120 } });
  await assert.rejects(short.result, (error: any) => error.message === 'Not enough credit' && error.retryMaxTokens === 120);
  t.mock.restoreAll();
  const none = await asking(t, 502, { error: { message: 'Not enough credit for any reply', code: 'insufficient_credit', retry_max_tokens: null } });
  await assert.rejects(none.result, (error: any) => Object.hasOwn(error, 'retryMaxTokens') && error.retryMaxTokens === null);
  t.mock.restoreAll();
  const other = await asking(t, 404, { error: { message: 'No engine or peer serves "x"' } });
  await assert.rejects(other.result, (error: any) => error.message === 'No engine or peer serves "x"' && !Object.hasOwn(error, 'retryMaxTokens'));
});

test('a reply that ends without saying who answered is an error, not an anonymous answer', async t => {
  const { pieces, result } = await asking(t, 200, [chunk({ content: 'Hello' }), '[DONE]']);
  await assert.rejects(result, /closed the reply without saying who answered/);
  assert.equal(pieces.length, 1, 'what arrived was still passed on');
});
