// An OpenAI-compatible inference server that answers one request at a time and drops any
// connection that arrives while it is busy, as an engine with a short listen backlog does
// (mlx_lm.server is Python's http.server, which queues five and refuses the rest). It lists
// several models, each of which chats, and takes `ANSWER_MS` over each answer, as a real
// engine does to load a model and write a token. It is not a mock of an engine: it is a real HTTP
// server in a process of its own, and a node talks to it over the network exactly as it
// talks to any other engine.
// Listens on a free port, prints the port, then runs until killed.
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';

const MODELS = ['first-in-line', 'second-in-line', 'third-in-line', 'fourth-in-line'];
const STREAMED = ['/v1/chat/completions', '/v1/completions'];
const ANSWER_MS = 50;

let busy = false;

const server = createServer((request, response) => {
  if (request.method === 'GET' && request.url === '/v1/models') {
    response.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ object: 'list', data: MODELS.map(id => ({ id, object: 'model' })) }));
    return;
  }
  if (busy) {
    request.socket.destroy();
    return;
  }
  busy = true;
  response.on('close', () => { busy = false; });
  request.resume();
  request.on('end', () => {
    if (request.method !== 'POST' || !STREAMED.includes(request.url)) return response.writeHead(404).end();
    const choice = request.url === '/v1/completions' ? { index: 0, text: 'Once', finish_reason: 'length' } : { index: 0, delta: { content: 'Once' }, finish_reason: 'length' };
    response.writeHead(200, { 'Content-Type': 'text/event-stream' });
    return setTimeout(() => response.end(`data: ${JSON.stringify({ choices: [choice] })}\n\ndata: [DONE]\n\n`), ANSWER_MS);
  });
});

server.listen(0, '127.0.0.1', () => console.log((server.address() as AddressInfo).port));
