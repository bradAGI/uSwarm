// A stand-in for huggingface.co on this machine: a real HTTP server that answers each
// request with the document the hub itself gave for that URL, as saved under
// tests/fixtures/hf-model-info (each file holds the URL, the day it was fetched, the
// status, any `Location`, and the body, byte for byte). A node pointed at it speaks real
// HTTP to a real peer, so nothing in the node is replaced; only the address differs.
import { once } from 'node:events';
import { readFile, readdir } from 'node:fs/promises';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';

import { ROOT } from './helpers.ts';

const FIXTURES = join(ROOT, 'tests/fixtures/hf-model-info');
// Asked for by `seen`, to know that every request sent before it has arrived.
const MARKER_PATH = '/seen';

const names = (await readdir(FIXTURES)).filter(name => name.endsWith('.json'));
// What the hub answered, by the name of the file that holds it.
export const HUB_ANSWERS: Record<string, any> = Object.fromEntries(await Promise.all(names.map(async name =>
  [name.slice(0, -'.json'.length), JSON.parse(await readFile(join(FIXTURES, name), 'utf8'))])));

const pathOf = url => url.slice(new URL(url).origin.length);
// The repository and revision a saved answer is about.
export const targetOf = answer => {
  const [, repo, revision] = /^\/api\/models\/(.+)\/revision\/([^/?]+)\?/.exec(pathOf(answer.url));
  return { repo, revision };
};

// Starts the server. Resolves to:
//   url        its base URL, to give a node in place of the hub's
//   requests   every request received, as { path, headers, at }
//   seen()     resolves to `requests` once everything sent so far has arrived
//   script     answers to give in place of the saved ones, first in first out: each
//              { status, headers, body }, or 'hang' to accept the request and say nothing
// A URL the hub was never asked about gets what the hub says of a repository that does not exist.
export async function startHubReplay(t) {
  const byPath = new Map(Object.values(HUB_ANSWERS).map(answer => [pathOf(answer.url), answer]));
  const requests = [];
  const script = [];
  const server = createServer((request, response) => {
    if (request.url === MARKER_PATH) return void response.end();
    requests.push({ path: request.url, headers: request.headers, at: Date.now() });
    const scripted = script.shift();
    if (scripted === 'hang') return;
    if (scripted) return void response.writeHead(scripted.status, scripted.headers).end(scripted.body);
    const { status, location, body } = byPath.get(request.url) ?? HUB_ANSWERS['missing-repo'];
    response.writeHead(status, location ? { Location: location } : {}).end(body);
  }).listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => {
    server.closeAllConnections();
    server.close();
  });
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  return {
    url,
    requests,
    script,
    async seen() {
      await fetch(url + MARKER_PATH);
      return requests;
    },
  };
}
