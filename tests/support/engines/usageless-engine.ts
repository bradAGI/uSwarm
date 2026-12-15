// An OpenAI-compatible inference server that streams a reply and never says how many tokens
// it took, as some engines do when `stream_options` is unknown to them. It is not a mock of
// an engine: it is a real HTTP server in a process of its own, and a node talks to it over
// the network exactly as it talks to any other engine.
// Waits the number of milliseconds given as the first argument between the pieces of a reply
// (0 when none is given), so a test can catch a reply while it is still being written.
// Listens on a free port, prints the port, then runs until killed.
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { setTimeout as pause } from 'node:timers/promises';

const MODEL = 'unmetered-stories';
const PIECES = ['Once', ' upon', ' a', ' time', ' there', ' was', ' an', ' engine', ' that', ' kept', ' no', ' count', '.'];
const pauseMs = Number(process.argv[2] ?? 0);

const chunk = (delta, finish_reason = null) =>
  `data: ${JSON.stringify({ object: 'chat.completion.chunk', model: MODEL, choices: [{ index: 0, delta, finish_reason }] })}\n\n`;

async function streamReply(response) {
  response.writeHead(200, { 'Content-Type': 'text/event-stream' });
  for (const piece of PIECES) {
    // Whoever asked has hung up: an engine stops generating then.
    if (response.destroyed) return;
    response.write(chunk({ content: piece }));
    if (pauseMs) await pause(pauseMs);
  }
  response.end(`${chunk({}, 'stop')}data: [DONE]\n\n`);
}

const server = createServer((request, response) => {
  if (request.method === 'GET' && request.url === '/v1/models') {
    response.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ object: 'list', data: [{ id: MODEL, object: 'model' }] }));
    return;
  }
  if (request.method === 'POST' && request.url === '/v1/chat/completions') {
    request.resume();
    request.on('end', () => streamReply(response));
    return;
  }
  response.writeHead(404).end();
});

server.listen(0, '127.0.0.1', () => console.log((server.address() as AddressInfo).port));
