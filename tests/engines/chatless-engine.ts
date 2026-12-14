// An OpenAI-compatible inference server whose one model cannot chat, as the speech and
// embedding models that engines list beside their chat models cannot. It is not a mock of
// an engine: it is a real HTTP server in a process of its own, and a node talks to it over
// the network exactly as it talks to any other engine.
// Listens on a free port, prints the port, then runs until killed.
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';

const MODEL = 'reads-aloud';
const REFUSAL = { error: { message: `${MODEL} is a text-to-speech model and does not support chat completions`, type: 'invalid_request_error' } };

const server = createServer((request, response) => {
  const answer = (status, body) => response.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(body));
  if (request.method === 'GET' && request.url === '/v1/models') return answer(200, { object: 'list', data: [{ id: MODEL, object: 'model' }] });
  if (request.method === 'POST' && request.url === '/v1/chat/completions') {
    request.resume();
    return request.on('end', () => answer(400, REFUSAL));
  }
  return response.writeHead(404).end();
});

server.listen(0, '127.0.0.1', () => console.log((server.address() as AddressInfo).port));
