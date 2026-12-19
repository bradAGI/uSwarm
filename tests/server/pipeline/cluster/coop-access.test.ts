// Co-op access: a peer that lends layers to a pooled model may chat with it through the head. The
// head answers that stream only for a peer contributing to the cluster running now (a helper of
// the run, or one of the owner's own machines), only while the run allows it, and holds what the
// peer asks for within the bounds a pooled reply has. A refused peer never reaches the model.
// The stream is an in-memory pair carrying exactly a peer's frames; the run's bridge is a recorder
// standing in for the pooled model (tests/server/pipeline/pipeline.test.ts runs real pools).
import assert from 'node:assert/strict';
import test from 'node:test';

import { MAX_COOP_STREAMS_PER_PEER, answerCoopStream } from '../../../../src/server/pipeline/cluster/coop-access.ts';
import { OP_ERROR, OP_FORWARD, OP_OK, OP_OPEN, encodeFrame, readIrohFrame } from '../../../../src/server/pipeline/pipeline-wire.ts';
import { memoryStream } from '../../../support/memory-stream.ts';

const HELPER = 'helper-peer';
const OWN = 'own-machine';
const STRANGER = 'stranger-peer';

// A running pool whose bridge records every generation asked of it.
function runningPool({ symmetricAccess = true } = {}) {
  const asked = [];
  return {
    asked,
    run: {
      symmetricAccess,
      helpers: [HELPER],
      bridge: {
        async generateWithFailover(request) {
          asked.push(request);
          request.onToken?.('Hi');
          request.onReasoning?.('thinking');
          return { text: 'Hi there', reasoning: 'thinking', finishReason: 'stop', usage: { prompt_tokens: 3, completion_tokens: 2 } };
        },
      },
    },
  };
}

// What the head wrote back, frame by frame.
async function framesOf(stream) {
  const reader = memoryStream(stream.written()).recv;
  const frames = [];
  for (;;) {
    try { frames.push(await readIrohFrame(reader)); } catch { return frames; }
  }
}

async function answer({ peerId, run, request = encodeFrame(OP_FORWARD, { messages: [{ role: 'user', content: 'hello' }] }) }) {
  const stream = memoryStream(request);
  await answerCoopStream({ peerId, stream, run, ownMachines: () => [OWN] });
  assert.ok(stream.finished, 'the head always finishes its side of the stream');
  return framesOf(stream);
}

test('a peer that contributes nothing is refused, and the pooled model is never asked', async () => {
  const pool = runningPool();
  const [only, ...rest] = await answer({ peerId: STRANGER, run: pool.run });
  assert.deepEqual([only.op, only.meta.error, rest.length], [OP_ERROR, 'Only peers contributing layers to this cluster may use co-op access', 0]);
  assert.equal(pool.asked.length, 0);
});

test('with no pool running, or co-op access turned off, even a helper is refused', async () => {
  const [none] = await answer({ peerId: HELPER, run: null });
  assert.deepEqual([none.op, none.meta.error], [OP_ERROR, 'No active pipeline cluster on this machine']);
  const pool = runningPool({ symmetricAccess: false });
  const [off] = await answer({ peerId: HELPER, run: pool.run });
  assert.deepEqual([off.op, off.meta.error], [OP_ERROR, 'Symmetric co-op access is disabled on this cluster']);
  assert.equal(pool.asked.length, 0);
});

test('a helper of the run and one of the owner\'s machines are answered with the pooled reply', async () => {
  for (const peerId of [HELPER, OWN]) {
    const pool = runningPool();
    const frames = await answer({ peerId, run: pool.run });
    assert.deepEqual(frames.map(frame => frame.op), [OP_OK]);
    assert.deepEqual(frames[0].meta, { text: 'Hi there', reasoning: 'thinking', finish_reason: 'stop', usage: { prompt_tokens: 3, completion_tokens: 2 } });
    assert.deepEqual(pool.asked[0].messages, [{ role: 'user', content: 'hello' }]);
    assert.equal(pool.asked[0].onToken, null, 'a reply not asked to stream is sent whole');
  }
});

test('a streamed reply sends each piece, then the whole', async () => {
  const pool = runningPool();
  const frames = await answer({ peerId: HELPER, run: pool.run, request: encodeFrame(OP_FORWARD, { messages: [], stream: true }) });
  assert.deepEqual(frames.map(frame => [frame.op, frame.meta.delta ?? frame.meta.reasoning_delta ?? frame.meta.text]), [[OP_FORWARD, 'Hi'], [OP_FORWARD, 'thinking'], [OP_OK, 'Hi there']]);
});

test('what a helper asks for is held to a pooled reply\'s bounds, whatever it sends', async () => {
  const pool = runningPool();
  await answer({
    peerId: HELPER,
    run: pool.run,
    request: encodeFrame(OP_FORWARD, { messages: 'not a list', max_tokens: 10_000_000, temperature: '2', top_p: null, seed: 1.5, thinking: 'no' }),
  });
  const [asked] = pool.asked;
  assert.deepEqual({ messages: asked.messages, maxTokens: asked.maxTokens, temperature: asked.temperature, topP: asked.topP, seed: asked.seed, thinking: asked.thinking },
    { messages: [], maxTokens: 8192, temperature: 0, topP: 1, seed: null, thinking: null });
  await answer({ peerId: HELPER, run: pool.run, request: encodeFrame(OP_FORWARD, { max_tokens: -5, thinking: false }) });
  // A count below one is held to one token; an explicit no to thinking is passed on.
  assert.deepEqual([pool.asked[1].maxTokens, pool.asked[1].thinking], [1, false]);
  await answer({ peerId: HELPER, run: pool.run, request: encodeFrame(OP_FORWARD, {}) });
  assert.equal(pool.asked[2].maxTokens, 256, 'no count asks for the default');
});

test('a frame of any other op, or one that is not a frame, is refused without asking the model', async () => {
  const pool = runningPool();
  const [wrongOp] = await answer({ peerId: HELPER, run: pool.run, request: encodeFrame(OP_OPEN, { session: 'x' }) });
  assert.deepEqual([wrongOp.op, wrongOp.meta.error], [OP_ERROR, `Unexpected co-op op ${OP_OPEN}`]);
  const garbage = Buffer.concat([Buffer.from([OP_FORWARD, 0, 0, 0, 0, 4, 0, 0, 0, 0]), Buffer.from('{{{{')]);
  const [malformed] = await answer({ peerId: HELPER, run: pool.run, request: garbage });
  assert.deepEqual([malformed.op, malformed.meta.error], [OP_ERROR, 'Malformed pipeline frame metadata JSON']);
  assert.equal(pool.asked.length, 0);
});

test('a contributor holds at most MAX_COOP_STREAMS_PER_PEER co-op chats open at once', async () => {
  const pool = runningPool();
  const request = encodeFrame(OP_FORWARD, { messages: [{ role: 'user', content: 'hello' }] });
  // Streams opened and kept waiting, as a peer that opens them and says nothing.
  const waiting = Array.from({ length: MAX_COOP_STREAMS_PER_PEER }, () => memoryStream(request, { hold: true }));
  const answering = waiting.map(stream => answerCoopStream({ peerId: HELPER, stream, run: pool.run, ownMachines: () => [OWN] }));

  const [refused] = await answer({ peerId: HELPER, run: pool.run });
  assert.deepEqual([refused.op, refused.meta.error], [OP_ERROR, `At most ${MAX_COOP_STREAMS_PER_PEER} co-op chats at once per contributor`]);
  // Another contributor is not held to this one's count.
  assert.deepEqual((await answer({ peerId: OWN, run: pool.run })).map(frame => frame.op), [OP_OK]);

  for (const stream of waiting) stream.release();
  await Promise.all(answering);
  assert.deepEqual((await answer({ peerId: HELPER, run: pool.run })).map(frame => frame.op), [OP_OK]);
});
