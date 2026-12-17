import { test } from 'node:test';
import assert from 'node:assert/strict';

import { sseEvents } from '../../../src/shared/protocol/sse-events.ts';
import { generator } from '../../support/receipt-fixtures.ts';

// A byte stream that hands out `text` in pieces of random size, as a network would.
function inPieces(text, random) {
  const bytes = new TextEncoder().encode(text);
  let at = 0;
  return new ReadableStream({
    pull(controller) {
      if (at >= bytes.length) return controller.close();
      controller.enqueue(bytes.slice(at, at += 1 + Math.floor(random() * 12)));
    },
  });
}

test('server-sent events are read the same however the bytes are split', async () => {
  const random = generator(4);
  const events = [{ text: 'Once' }, { text: ' upon — a\ntime 🙂' }, { choices: [], usage: { completion_tokens: 3 } }];
  const stream = [': keep-alive', '', ...events.flatMap(event => [`data: ${JSON.stringify(event)}`, '']), 'data: [DONE]', '', ''];
  for (const newline of ['\n', '\r\n']) {
    for (let i = 0; i < 50; i++) {
      const read = [];
      for await (const event of sseEvents(inPieces(stream.join(newline), random))) read.push(event);
      assert.deepEqual(read, events);
    }
  }
  await assert.rejects(async () => {
    for await (const event of sseEvents(inPieces('data: {"cut', random))) assert.fail(`read ${event}`);
  }, SyntaxError);
});

test('lines that are not data (event names, ids, retries) are passed over, and a last line without a newline counts', async () => {
  const random = generator(5);
  const text = ['event: message', 'id: 7', 'retry: 1000', 'data: {"n":1}', '', 'data:{"n":2}', '', 'data: {"n":3}'].join('\n');
  const read = [];
  for await (const event of sseEvents(inPieces(text, random))) read.push(event);
  assert.deepEqual(read, [{ n: 1 }, { n: 2 }, { n: 3 }]);
});

// A reader that stops early (a chat the owner stopped) cancels the body, which is how hanging up
// reaches the node and, through it, the engine writing the reply.
test('stopping before the end cancels the stream; reading to the end does not', async () => {
  const stream = (canceled: { value: boolean }) => new ReadableStream({
    start(controller) { controller.enqueue(new TextEncoder().encode('data: {"n":1}\n\ndata: {"n":2}\n\n')); },
    cancel() { canceled.value = true; },
  });
  const early = { value: false };
  for await (const event of sseEvents(stream(early))) if (event.n === 1) break;
  assert.equal(early.value, true);

  const whole = { value: false };
  const ended = new ReadableStream({
    start(controller) { controller.enqueue(new TextEncoder().encode('data: {"n":1}\n\n')); controller.close(); },
    cancel() { whole.value = true; },
  });
  const read = [];
  for await (const event of sseEvents(ended)) read.push(event);
  assert.deepEqual([read, whole.value], [[{ n: 1 }], false]);
});
