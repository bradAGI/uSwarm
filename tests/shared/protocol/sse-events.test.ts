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
