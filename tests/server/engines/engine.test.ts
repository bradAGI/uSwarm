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

test('thinking: false steps down when an engine rejects chat_template_kwargs or reasoning_effort', async t => {
  const seen: any[] = [];
  const server = createServer(async (req, res) => {
    const chunks: Buffer[] = [];
    for await (const c of req) chunks.push(c as Buffer);
    const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
    seen.push(body);
    if ('chat_template_kwargs' in body) {
      res.writeHead(400, { 'Content-Type': 'application/json' }).end(JSON.stringify({ error: { message: 'chat_template is not supported for Mistral tokenizers.' } }));
      return;
    }
    if (body.reasoning_effort === 'none') {
      res.writeHead(400, { 'Content-Type': 'application/json' }).end(JSON.stringify({ error: { message: "reasoning_effort should be one of ['low', 'high', 'max']." } }));
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    res.write(`data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 5, completion_tokens: 1 } })}\n\n`);
    res.end('data: [DONE]\n\n');
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => {
    server.close();
    server.closeAllConnections();
  });

  const engine = new Engine(`http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`);
  const deltas: any[] = [];
  const first = await engine.infer('mistral', { kind: 'chat', thinking: false, messages: [{ role: 'user', content: 'hi' }] }, { onDelta: d => deltas.push(d) });
  assert.deepEqual(first.usage, { prompt_tokens: 5, completion_tokens: 1 });
  assert.deepEqual(deltas, [{ text: 'ok' }]);
  assert.equal(seen.length, 3);
  assert.equal('chat_template_kwargs' in seen[0], true);
  assert.equal('chat_template_kwargs' in seen[1], false);
  assert.equal(seen[1].reasoning_effort, 'none');
  assert.equal('reasoning_effort' in seen[2], false);

  // Second request remembers the fallback and succeeds on the first try.
  await engine.infer('mistral', { kind: 'chat', thinking: false, messages: [{ role: 'user', content: 'hi again' }] }, { onDelta: () => {} });
  assert.equal(seen.length, 4);
  assert.equal('chat_template_kwargs' in seen[3], false);
  assert.equal('reasoning_effort' in seen[3], false);
});
