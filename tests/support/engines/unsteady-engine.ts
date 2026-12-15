// An OpenAI-compatible inference server that cannot answer at first, as an engine that is
// starting or still loading its model cannot: the first request it is asked loses its
// connection, the second is answered 503 as llama-server answers while it loads a model, and
// every request after that is answered. Its one model chats and does nothing else. It is not a
// mock of an engine: it is a real HTTP server in a process of its own, and a node talks to it
// over the network exactly as it talks to any other engine.
// Only questions put to the model count: a node also asks other paths whether the model is loaded.
// Listens on a free port, prints the port, then runs until killed.
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';

const MODEL = 'warming-up';
const LOADING = { error: { code: 503, message: 'Loading model', type: 'unavailable_error' } };
const CHOICE = { index: 0, delta: { content: 'Once' }, finish_reason: 'length' };

// What becomes of each request the engine is asked before it can answer, in order.
const UNANSWERED = [
  request => request.socket.destroy(),
  (request, response) => response.writeHead(503, { 'Content-Type': 'application/json' }).end(JSON.stringify(LOADING)),
];
let asked = 0;

const server = createServer((request, response) => {
  if (request.method === 'GET' && request.url === '/v1/models') {
    response.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ object: 'list', data: [{ id: MODEL, object: 'model' }] }));
    return;
  }
  request.resume();
  request.on('end', () => {
    if (request.method !== 'POST') return response.writeHead(404).end();
    const unanswered = UNANSWERED[asked++];
    if (unanswered) return unanswered(request, response);
    if (request.url !== '/v1/chat/completions') return response.writeHead(404).end();
    return response.writeHead(200, { 'Content-Type': 'text/event-stream' }).end(`data: ${JSON.stringify({ choices: [CHOICE] })}\n\ndata: [DONE]\n\n`);
  });
});

server.listen(0, '127.0.0.1', () => console.log((server.address() as AddressInfo).port));
