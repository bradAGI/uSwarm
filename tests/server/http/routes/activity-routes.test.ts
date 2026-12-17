// The Activity tag's log of this node's own requests (GET /api/activity/requests), between two real
// nodes on a local relay and a real engine: each side lists the one request, from where it stands.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { billedRequest } from '../../../../src/shared/economy/credits.ts';
import { cost } from '../../../../src/shared/economy/pricing.ts';
import { CHAT, MODEL_ID, TOKEN_PRICE, chatRequest, idOf, llamaServerOrStandIn, offering, pinned, replyOf, request, sharing, startNode, startRelay, stateWhen } from '../../../support/helpers.ts';

test('after one peer request, each node\'s request log for the week holds that one request, served on one side and used on the other, with its tokens and cost', { timeout: 120_000 }, async t => {
  const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
  const provider = await startNode(t, { ...pinned(relay), ...sharing(engine) });
  const consumer = await startNode(t, pinned(relay));
  await offering(consumer, provider);
  for (const node of [provider, consumer]) assert.deepEqual((await request(node, 'GET', '/api/activity/requests?days=7')).body, { days: 7, requests: [], total: 0, truncated: false });

  const before = Date.now();
  const reply = await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID });
  assert.equal(reply.status, 200, JSON.stringify(reply.body));
  assert.equal(reply.body.uswarm.mode, 'p2p');
  // What both sides bill for it, worked out from the request and the reply as delivered.
  const tokens = billedRequest(chatRequest(), replyOf(reply.body.choices[0].message.content), { usage: reply.body.usage });
  const credits = cost(tokens, TOKEN_PRICE);
  assert.ok(tokens.prompt > 0 && tokens.reply > 0);
  assert.equal(reply.body.uswarm.cost, credits);
  // The log is drawn from receipts: it is complete once both hold the signed one.
  await Promise.all([provider, consumer].map(node => stateWhen(node, state => state.receipts_held === 1)));
  const after = Date.now();

  const logOf = async node => {
    const answer = await request(node, 'GET', '/api/activity/requests?days=7');
    assert.equal(answer.status, 200, JSON.stringify(answer.body));
    const { requests: [row], ...rest } = answer.body;
    assert.deepEqual(rest, { days: 7, total: 1, truncated: false });
    assert.equal(answer.body.requests.length, 1);
    assert.ok(Number.isInteger(row.time) && row.time >= before && row.time <= after, `time ${row.time}`);
    return { ...row, time: undefined };
  };
  const row = { time: undefined, model_id: MODEL_ID, prompt_tokens: tokens.prompt, reply_tokens: tokens.reply, credits, input_price: TOKEN_PRICE.input, output_price: TOKEN_PRICE.output };
  assert.deepEqual(await logOf(provider), { ...row, peer_id: idOf(consumer), direction: 'served' });
  assert.deepEqual(await logOf(consumer), { ...row, peer_id: idOf(provider), direction: 'used' });
});
