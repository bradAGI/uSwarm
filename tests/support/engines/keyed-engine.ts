// An OpenAI-compatible inference server that answers only requests carrying its bearer key, as
// an engine behind an authenticating tunnel does, tells what Authorization headers reached it,
// and says nothing of its model but its name, as an engine on another machine may not: no
// file, no size. It chats, streaming a fixed reply and its token usage. It is not a mock of an
// engine: it is a real HTTP server in a process of its own, and a node talks to it over the
// network exactly as it talks to any other engine.
// Takes its key and its model's name as arguments; with an empty key it answers everyone.
// Given a third, the path of a model file, it names that file as the one it loaded, at
// GET /props as llama-server does, and a node on the same machine reads the file for itself.
// GET /authorizations lists every distinct Authorization header it was sent, a missing one as null.
// A fourth and a fifth argument pace its replies, for tests that compare how fast engines are: the
// milliseconds it waits before the first piece of a reply, and between pieces (0 when not given).
// A sixth is a path it lists each model with as its `root`, as radiance and vLLM name the file
// they serve a model from, the way an engine in a container names it. Its model's name may be
// several, separated by commas, as an engine of several models in one process lists them; it
// answers a chat for any of them alike.
// Listens on a free port, prints the port, then runs until killed.
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { setTimeout as pause } from 'node:timers/promises';

const [key, model, file, firstPauseMs = '0', piecePauseMs = '0', root = ''] = process.argv.slice(2);
const listed = model.split(',').map(id => ({ id, object: 'model', ...(root && { owned_by: 'radiance', root }) }));
const PIECES = ['Once', ' upon', ' a', ' time', ' there', ' was', ' a', ' tunnel', '.'];
// What the engine says it read of any prompt.
const PROMPT_TOKENS = 8;
const seen = new Set();

const chunk = fields => `data: ${JSON.stringify({ object: 'chat.completion.chunk', model, ...fields })}\n\n`;

async function streamReply(response, maxTokens) {
  const pieces = PIECES.slice(0, maxTokens ?? PIECES.length);
  response.writeHead(200, { 'Content-Type': 'text/event-stream' });
  await pause(Number(firstPauseMs));
  for (const [i, piece] of pieces.entries()) {
    // Whoever asked has hung up: an engine stops generating then.
    if (response.destroyed) return;
    if (i > 0) await pause(Number(piecePauseMs));
    response.write(chunk({ choices: [{ index: 0, delta: { content: piece }, finish_reason: null }] }));
  }
  const finish_reason = pieces.length < PIECES.length ? 'length' : 'stop';
  response.write(chunk({ choices: [{ index: 0, delta: {}, finish_reason }] }));
  response.end(`${chunk({ choices: [], usage: { prompt_tokens: PROMPT_TOKENS, completion_tokens: pieces.length } })}data: [DONE]\n\n`);
}

const server = createServer((request, response) => {
  const answer = (status, body) => response.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(body));
  if (request.url === '/authorizations') return answer(200, [...seen]);
  const authorization = request.headers.authorization ?? null;
  seen.add(authorization);
  if (key && authorization !== `Bearer ${key}`) return answer(401, { error: { message: 'Invalid API key', type: 'authentication_error' } });
  if (file && request.method === 'GET' && request.url === '/props') return answer(200, { model_path: file });
  if (request.method === 'GET' && request.url === '/v1/models') return answer(200, { object: 'list', data: listed });
  if (request.method === 'POST' && request.url === '/v1/chat/completions') {
    let body = '';
    request.setEncoding('utf8');
    request.on('data', part => (body += part));
    request.on('end', () => streamReply(response, JSON.parse(body).max_tokens));
    return;
  }
  return answer(404, { error: { message: 'Not found', type: 'invalid_request_error' } });
});

server.listen(0, '127.0.0.1', () => console.log((server.address() as AddressInfo).port));
