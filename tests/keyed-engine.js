// An OpenAI-compatible inference server that answers only requests carrying its bearer key, as
// an engine behind an authenticating tunnel does, and tells what Authorization headers reached
// it. It is not a mock of an engine: it is a real HTTP server in a process of its own, and a
// node talks to it over the network exactly as it talks to any other engine.
// Takes its key and its model's name as arguments; with no key it answers everyone.
// GET /authorizations lists every distinct Authorization header it was sent, a missing one as null.
// Listens on a free port, prints the port, then runs until killed.
import { createServer } from 'node:http';

const [key, model] = process.argv.slice(2);
const seen = new Set();

const server = createServer((request, response) => {
  const answer = (status, body) => response.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(body));
  if (request.url === '/authorizations') return answer(200, [...seen]);
  const authorization = request.headers.authorization ?? null;
  seen.add(authorization);
  if (key && authorization !== `Bearer ${key}`) return answer(401, { error: { message: 'Invalid API key', type: 'authentication_error' } });
  if (request.method === 'GET' && request.url === '/v1/models') return answer(200, { object: 'list', data: [{ id: model, object: 'model' }] });
  return answer(404, { error: { message: 'Not found', type: 'invalid_request_error' } });
});

server.listen(0, '127.0.0.1', () => console.log(server.address().port));
