// What an engine's model shows it can do when asked (Engine.capabilities), reasoning included.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';

import { Engine } from '../../../src/server/engines/engine.ts';
import { ENGINES } from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';

// A real HTTP engine whose model chats and writes `first` as the first piece of every reply
// (`{ reasoning_content: '...' }`, `{ reasoning: '...' }` or `{ content: '...' }`), after an empty
// opening piece as engines send. It has no completions or embeddings.
async function startChatter(t, first) {
  const server = createServer(async (req, res) => {
    for await (const _ of req);
    if (req.url !== '/v1/chat/completions') {
      res.writeHead(404, { 'Content-Type': 'application/json' }).end('{"error":"not found"}');
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    for (const delta of [{ role: 'assistant', content: '' }, first, { content: 'Hi' }]) res.write(`data: ${JSON.stringify({ choices: [{ index: 0, delta }] })}\n\n`);
    res.end('data: [DONE]\n\n');
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => {
    server.close();
    server.closeAllConnections();
  });
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
}

test('a model whose first words are reasoning reasons, and one that answers at once does not', async t => {
  for (const [first, thinks] of [[{ reasoning_content: 'Hmm' }, true], [{ reasoning: 'Hmm' }, true], [{ thinking: 'Hmm' }, true], [{ content: 'Hello' }, false]] as const) {
    const found = await new Engine(await startChatter(t, first)).capabilities('m');
    assert.deepEqual(found, { chat: true, completions: false, embeddings: false, tools: true, images: true, thinking: thinks }, JSON.stringify(first));
  }
});

test('the fixture served by a real llama-server chats and does not reason', { skip: await absent('llama-server') }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const [model] = await new Engine(engine.url).models();
  const found = await new Engine(engine.url).capabilities(model);
  assert.equal(found.chat, true);
  assert.equal(found.thinking, false);
});
