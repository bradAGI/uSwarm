import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';

import { ACTIVITY_PERIODS } from '../lib/activity.js';
import { InvalidRequest } from '../lib/protocol.js';
import * as anthropic from './anthropic-api.js';
import { ApiKeyError } from './api-keys.js';
import { ClusterError } from './cluster.js';
import { GroupError } from './groups.js';
import * as openai from './openai-api.js';
import { PaymentError } from './payments.js';
import { InvalidSettings } from './settings.js';
import { ChatError } from './sidecar.js';
import { StarterError } from './starter.js';

const APP_ROOT = new URL('..', import.meta.url);

// The page gets these files and nothing else on disk.
const STATIC_FILES = {
  '/': ['index.html', 'text/html; charset=utf-8'],
  '/lib/activity.js': ['lib/activity.js', 'text/javascript; charset=utf-8'],
  '/icon.svg': ['icon.svg', 'image/svg+xml'],
  '/sidecar.png': ['sidecar.png', 'image/png'],
  '/lib/conversations.js': ['lib/conversations.js', 'text/javascript; charset=utf-8'],
  '/lib/explore.js': ['lib/explore.js', 'text/javascript; charset=utf-8'],
  '/lib/html.js': ['lib/html.js', 'text/javascript; charset=utf-8'],
  '/lib/listings.js': ['lib/listings.js', 'text/javascript; charset=utf-8'],
  '/lib/quantization.js': ['lib/quantization.js', 'text/javascript; charset=utf-8'],
  '/lib/standard-copy.js': ['lib/standard-copy.js', 'text/javascript; charset=utf-8'],
  '/lib/markdown.js': ['lib/markdown.js', 'text/javascript; charset=utf-8'],
  '/lib/model-name.js': ['lib/model-name.js', 'text/javascript; charset=utf-8'],
  '/lib/model-status.js': ['lib/model-status.js', 'text/javascript; charset=utf-8'],
  '/lib/model-view.js': ['lib/model-view.js', 'text/javascript; charset=utf-8'],
  '/lib/money.js': ['lib/money.js', 'text/javascript; charset=utf-8'],
  '/lib/sse.js': ['lib/sse.js', 'text/javascript; charset=utf-8'],
};
const EVENT_STREAM_HEADERS = { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store' };

// Requests must name this machine in the Host header, which defeats DNS rebinding.
const LOCAL_HOSTNAMES = ['localhost', '127.0.0.1', '[::1]'];
// Room for a request at its largest (MAX_REQUEST_BYTES in lib/protocol.js) in any client's wording.
export const MAX_BODY_BYTES = 8 * 1024 * 1024;
const WALLET_ADDRESS = /^0x[0-9a-fA-F]{40}$/;
// An export is offered as a file to keep, under a name that says what it is.
const csvHeaders = name => ({ 'Content-Type': 'text/csv; charset=utf-8', 'Content-Disposition': `attachment; filename="${name}"`, 'Cache-Control': 'no-store' });
// The inference routes, each a translator from its API's wording to the node's one request
// shape and back (server/openai-api.js, server/anthropic-api.js).
const INFERENCE_ROUTES = {
  '/v1/chat/completions': openai.chatCompletions,
  '/v1/completions': openai.completions,
  '/v1/embeddings': openai.embeddings,
  '/v1/messages': anthropic.messages,
};
// Anthropic's SDKs name the version of the API they speak on every request, and OpenAI's never do.
const speaksAnthropic = (request, pathname) => pathname === '/v1/messages' || request.headers['anthropic-version'] !== undefined;

class HttpError extends Error {
  constructor(status, message, details = {}) {
    super(message);
    this.status = status;
    this.details = details;
  }
}

function assertLocalHost(request) {
  const host = request.headers.host ?? '';
  const hostname = URL.canParse(`http://${host}`) ? new URL(`http://${host}`).hostname : null;
  if (!LOCAL_HOSTNAMES.includes(hostname)) throw new HttpError(403, 'This server only answers requests addressed to localhost');
}

// A request that changes anything must come from this server's own page, or from no page at
// all. Since a chat can spend the wallet and a setting can redirect what is earned, every
// request that is not a GET is held to this, on top of two checks that were here before money
// was: the Host check above, which stops a website that rebinds its name to 127.0.0.1, and
// the JSON requirement below, which makes a browser ask permission (a preflight) that this
// server never gives. Those two rest on each browser enforcing them without a gap. This one
// reads what the browser itself states: it sends Origin with every cross-origin request and
// with every same-origin request that is not a GET or HEAD, and a page cannot forge it. A
// page on another port of this machine is another origin and is refused like any website.
// A program that is not a browser sends no Origin; it runs as the owner and needs no page to
// reach the data directory, so it is let through.
function assertOwnPage(request) {
  const { origin, host } = request.headers;
  if (request.method !== 'GET' && origin !== undefined && origin !== `http://${host}`) {
    throw new HttpError(403, 'This server takes changes only from its own page');
  }
}

// Requiring JSON keeps other websites from posting here: a cross-site JSON request needs a
// preflight, and this server grants none.
async function readJson(request) {
  if ((request.headers['content-type'] ?? '').split(';')[0].trim() !== 'application/json') {
    throw new HttpError(415, 'Content-Type must be application/json');
  }
  const chunks = [];
  let size = 0;
  for await (const chunk of request) {
    size += chunk.length;
    if (size > MAX_BODY_BYTES) throw new HttpError(413, 'Request body is too large');
    chunks.push(chunk);
  }
  let body;
  try {
    body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch (e) {
    if (e instanceof SyntaxError) throw new HttpError(400, 'Request body is not valid JSON');
    throw e;
  }
  // Every route reads fields of the body, and none of a null, a list or a number.
  if (body === null || typeof body !== 'object' || Array.isArray(body)) throw new HttpError(400, 'The body must be a JSON object');
  return body;
}

// Answers an inference route through `infer` (`Sidecar.infer`, or its keyed form): `translate`
// reads the body into the node's request and says how to write the reply, whole (`whole(result)`)
// or streamed (`chunks(send)`, then `delta` per piece and `end(result)`). Nothing is streamed
// before the first piece of the reply, so a request that fails before then is still answered with
// an ordinary error status. A client that hangs up cancels its request, down to the engine that is answering it.
async function answerInference(infer, request, response, translate, anthropicEvents) {
  const { model, mode, route, stream, request: inference, whole, chunks } = translate(await readJson(request));
  const client = new AbortController();
  response.on('close', () => client.abort());
  const asked = { model, mode, route, request: inference, signal: client.signal };
  if (!stream) return sendJson(response, 200, whole(await infer(asked)));
  const writer = chunks((data, event) => {
    if (!response.headersSent) response.writeHead(200, EVENT_STREAM_HEADERS);
    response.write(`${event ? `event: ${event}\n` : ''}data: ${JSON.stringify(data)}\n\n`);
  });
  const result = await infer({ ...asked, onDelta: writer.delta });
  if (response.destroyed) return;
  writer.end(result);
  // OpenAI's stream ends with a marker; Anthropic's with its message_stop event.
  response.end(anthropicEvents ? '' : 'data: [DONE]\n\n');
}

// Reports the download of a starter model as server-sent events: its progress as it moves,
// then how it ended, as { outcome } or { error }. `share` in the request says whether the
// model is to be offered to peers once it is there. Nothing is sent before the first progress,
// so a download that cannot begin is answered with an ordinary error status. A client that
// hangs up cancels its download.
async function streamStarterPull(sidecar, request, response) {
  const { model, share } = await readJson(request);
  if (share !== undefined && typeof share !== 'boolean') throw new HttpError(400, 'share must be true or false');
  const client = new AbortController();
  response.on('close', () => client.abort());
  const send = event => {
    if (!response.headersSent) response.writeHead(200, EVENT_STREAM_HEADERS);
    response.write(`data: ${JSON.stringify(event)}\n\n`);
  };
  let ending;
  try {
    ending = { outcome: await sidecar.pullStarterModel(model, { share: share === true, onProgress: send, signal: client.signal }) };
  } catch (e) {
    if (!(e instanceof StarterError) || !response.headersSent) throw e;
    ending = { error: { message: e.message } };
  }
  if (response.destroyed) return;
  send(ending);
  response.end('data: [DONE]\n\n');
}

function sendJson(response, status, body) {
  response.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(body));
}

// Pushes the node's state to the page whenever it changes, so the page never polls.
function streamState(sidecar, request, response) {
  response.writeHead(200, EVENT_STREAM_HEADERS);
  const push = () => response.write(`data: ${JSON.stringify(sidecar.state())}\n\n`);
  push();
  sidecar.on('changed', push);
  request.on('close', () => sidecar.off('changed', push));
}

// The local server: the page, the OpenAI-compatible API, and the page's own API.
export function createHttpServer(sidecar) {
  const routes = {
    'GET /api/state': () => sidecar.state(),
    'GET /api/engines': request => sidecar.detectEngines(request.socket.localPort),
    'POST /api/refresh': async () => {
      await sidecar.refreshEngines();
      return sidecar.state();
    },
    'PUT /api/settings': async request => {
      await sidecar.updateSettings(await readJson(request));
      return sidecar.state();
    },
    // One path for both kinds of client, each answered in its own shape.
    'GET /v1/models': request => (speaksAnthropic(request, '/v1/models') ? anthropic : openai).modelList(sidecar.state()),
    'GET /api/starter': () => sidecar.starterStatus(),
    // The body says nothing; reading it is what keeps another website from posting here.
    'POST /api/starter/start': async request => {
      await readJson(request);
      return sidecar.startStarterEngine();
    },
    'POST /api/starter/cancel': async request => {
      await readJson(request);
      sidecar.cancelStarterPull();
      return sidecar.starterStatus();
    },
    // Running one model across the owner's own machines. Each body is read, which is what keeps
    // another website from posting here.
    'POST /api/cluster/pairing': async request => {
      await readJson(request);
      return sidecar.openClusterPairing();
    },
    'POST /api/cluster/pair': async request => {
      const { peer_id: peerId, code } = await readJson(request);
      if (typeof peerId !== 'string' || typeof code !== 'string') throw new HttpError(400, 'peer_id and code must be strings');
      return sidecar.pairClusterMachine(peerId, code);
    },
    'POST /api/cluster/start': async request => {
      await readJson(request);
      return sidecar.startClusterEngine();
    },
    'POST /api/cluster/stop': async request => {
      await readJson(request);
      return sidecar.stopClusterEngine();
    },
    // Payments. Nothing here sends money: that happens only between nodes, within the owner's
    // limits. These show the wallet and the records, and take the owner's acceptance of the disclosure.
    'GET /api/wallet': () => sidecar.walletStatus(),
    'GET /api/payments': () => sidecar.payments(),
    'GET /api/wallet/binding-statement': request => {
      const address = new URL(request.url, 'http://localhost').searchParams.get('address') ?? '';
      if (!WALLET_ADDRESS.test(address)) throw new HttpError(400, 'address must be 0x and 40 hexadecimal digits');
      return { statement: sidecar.walletBindingStatement(address) };
    },
    'POST /api/payments/disclosure': async request => {
      await sidecar.acceptPaymentDisclosure((await readJson(request)).version);
      return sidecar.state();
    },
    // Private groups. An invite holds the group's secret, so it is handed only to the page that asks for it.
    'POST /api/groups': async request => {
      await sidecar.createGroup((await readJson(request)).name);
      return sidecar.state();
    },
    'POST /api/groups/invite': async request => {
      const { group_id: groupId, peer_id: peerId } = await readJson(request);
      return { invite: await sidecar.inviteToGroup(groupId, peerId) };
    },
    'POST /api/groups/remove': async request => {
      const { group_id: groupId, peer_id: peerId } = await readJson(request);
      await sidecar.removeFromGroup(groupId, peerId);
      return sidecar.state();
    },
    'POST /api/groups/join': async request => {
      await sidecar.joinGroup((await readJson(request)).invite);
      return sidecar.state();
    },
    'POST /api/groups/leave': async request => {
      await sidecar.leaveGroup((await readJson(request)).group_id);
      return sidecar.state();
    },
    'PUT /api/groups/models': async request => {
      const { group_id: groupId, shared_models: names } = await readJson(request);
      await sidecar.shareWithGroup(groupId, names);
      return sidecar.state();
    },
    // The one place the wallet's key leaves the node: to its owner's own page, when asked in so many words.
    'POST /api/wallet/recovery-key': async request => {
      if ((await readJson(request)).confirm !== true) throw new HttpError(400, 'confirm must be true');
      return { recovery_key: await sidecar.walletRecoveryKey() };
    },
    // API keys for the keyed listener. A new key is in this answer and nowhere else, ever.
    'POST /api/keys': async request => {
      const { name, limits } = await readJson(request);
      return sidecar.createApiKey(name, limits);
    },
    'POST /api/keys/revoke': async request => {
      await sidecar.revokeApiKey((await readJson(request)).id);
      return sidecar.state();
    },
  };

  async function handle(request, response) {
    assertLocalHost(request);
    assertOwnPage(request);
    const { pathname } = new URL(request.url, 'http://localhost');
    if (request.method === 'GET' && pathname === '/api/payments/export') return response.writeHead(200, csvHeaders('sidecar-payments.csv')).end(sidecar.paymentsCsv());
    if (request.method === 'GET' && pathname === '/api/activity/export') {
      const days = Number(new URL(request.url, 'http://localhost').searchParams.get('days'));
      if (!ACTIVITY_PERIODS.includes(days)) throw new HttpError(400, `days must be one of: ${ACTIVITY_PERIODS.join(', ')}`);
      return response.writeHead(200, csvHeaders(`sidecar-activity-${days}-days.csv`)).end(sidecar.activityCsv(days));
    }
    if (request.method === 'GET' && pathname === '/api/events') return streamState(sidecar, request, response);
    if (request.method === 'POST' && Object.hasOwn(INFERENCE_ROUTES, pathname)) {
      return answerInference(asked => sidecar.infer(asked), request, response, INFERENCE_ROUTES[pathname], pathname === '/v1/messages');
    }
    if (request.method === 'POST' && pathname === '/api/starter/pull') return streamStarterPull(sidecar, request, response);
    if (request.method === 'GET' && Object.hasOwn(STATIC_FILES, pathname)) {
      const [file, type] = STATIC_FILES[pathname];
      return response.writeHead(200, { 'Content-Type': type, 'Cache-Control': 'no-store' })
        .end(await readFile(fileURLToPath(new URL(file, APP_ROOT))));
    }
    const route = routes[`${request.method} ${pathname}`];
    if (!route) throw new HttpError(404, 'Not found');
    return sendJson(response, 200, await route(request));
  }

  return createServer((request, response) => {
    handle(request, response).catch(e => answerError(request, response, e));
  });
}

// The key a client presents: Anthropic's SDKs send it as x-api-key, OpenAI's as a bearer token.
function presentedKey({ headers }) {
  return headers['x-api-key'] ?? headers.authorization?.match(/^Bearer (\S+)$/)?.[1];
}

// The keyed API: the inference routes and the model list, to whoever holds one of the owner's
// keys (server/api-keys.js), and nothing else. It answers whatever host a request names, since it
// is reached through the owner's own proxy or tunnel, and takes no page's word for anything: the
// key is all that lets a request in. Every request is held to its key's limits before its body is
// read, and is then answered as the owner's own would be, except that what it says is checked
// as a stranger's is and it never pays (`Sidecar.inferForKey`).
export function createKeyServer(sidecar) {
  async function handle(request, response) {
    const key = sidecar.apiKey(presentedKey(request));
    const { pathname } = new URL(request.url, 'http://localhost');
    if (request.method === 'GET' && pathname === '/v1/models') {
      return sendJson(response, 200, (speaksAnthropic(request, pathname) ? anthropic : openai).modelList(sidecar.modelsFor(key)));
    }
    if (request.method !== 'POST' || !Object.hasOwn(INFERENCE_ROUTES, pathname)) throw new HttpError(404, 'Not found');
    sidecar.admitKey(key);
    return answerInference(asked => sidecar.inferForKey(key, asked), request, response, INFERENCE_ROUTES[pathname], pathname === '/v1/messages');
  }

  return createServer((request, response) => {
    handle(request, response).catch(e => answerError(request, response, e));
  });
}

// Answers a request that failed, in its API's own error shape, with the status that says why.
function answerError(request, response, e) {
  const status = e instanceof HttpError || e instanceof ChatError || e instanceof StarterError || e instanceof ClusterError || e instanceof ApiKeyError ? e.status
    : e instanceof InvalidSettings || e instanceof GroupError || e instanceof InvalidRequest ? 400
      // A payments request that cannot be met as things stand, such as accepting a disclosure that is no longer in force.
      : e instanceof PaymentError ? 409 : 500;
  if (status === 500) console.error('[http]', e);
  // A reply that has begun, or a client that has left, cannot be given an error status any more.
  if (response.headersSent || response.destroyed) return response.destroy();
  const message = status === 500 ? 'Internal error' : e.message;
  // Node drops a connection whose request was answered before its body was read, and a client
  // that is not told so sends its next request on it and has that one reset.
  if (!request.complete) response.setHeader('Connection', 'close');
  if (e instanceof ApiKeyError && e.retryAfter !== null) response.setHeader('Retry-After', String(e.retryAfter));
  const { pathname } = new URL(request.url, 'http://localhost');
  if (speaksAnthropic(request, pathname)) return sendJson(response, status, anthropic.errorBody(status, message));
  const details = e instanceof InvalidSettings ? { errors: e.errors } : e instanceof ChatError ? e.details : {};
  sendJson(response, status, openai.errorBody(status, message, details));
}
