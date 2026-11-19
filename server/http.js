import { randomUUID } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';

import { chatMessages } from '../lib/protocol.js';
import { InvalidSettings } from './settings.js';
import { CHAT_MODES, ChatError } from './sidecar.js';
import { StarterError } from './starter.js';

const APP_ROOT = new URL('..', import.meta.url);

// The page gets these files and nothing else on disk.
const STATIC_FILES = {
  '/': ['index.html', 'text/html; charset=utf-8'],
  '/icon.svg': ['icon.svg', 'image/svg+xml'],
  '/sidecar.png': ['sidecar.png', 'image/png'],
  '/lib/conversations.js': ['lib/conversations.js', 'text/javascript; charset=utf-8'],
  '/lib/html.js': ['lib/html.js', 'text/javascript; charset=utf-8'],
  '/lib/markdown.js': ['lib/markdown.js', 'text/javascript; charset=utf-8'],
  '/lib/sse.js': ['lib/sse.js', 'text/javascript; charset=utf-8'],
};
const EVENT_STREAM_HEADERS = { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store' };

// Requests must name this machine in the Host header, which defeats DNS rebinding.
const LOCAL_HOSTNAMES = ['localhost', '127.0.0.1', '[::1]'];
const MAX_BODY_BYTES = 4 * 1024 * 1024;
const DEFAULT_MAX_TOKENS = 512;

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
  try {
    return JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch (e) {
    if (e instanceof SyntaxError) throw new HttpError(400, 'Request body is not valid JSON');
    throw e;
  }
}

function chatRequest(body) {
  const messages = chatMessages(body?.messages);
  if (!messages) throw new HttpError(400, 'messages must be a non-empty list of { role, content } with text content');
  const maxTokens = body.max_tokens ?? DEFAULT_MAX_TOKENS;
  if (!Number.isInteger(maxTokens) || maxTokens <= 0) throw new HttpError(400, 'max_tokens must be a positive integer');
  const mode = body.mode ?? CHAT_MODES[0];
  if (!CHAT_MODES.includes(mode)) throw new HttpError(400, `mode must be one of: ${CHAT_MODES.join(', ')}`);
  if (body.model !== undefined && typeof body.model !== 'string') throw new HttpError(400, 'model must be a string');
  if (body.stream != null && typeof body.stream !== 'boolean') throw new HttpError(400, 'stream must be true or false');
  return {
    chat: { model: body.model, messages, maxTokens, mode },
    stream: body.stream === true,
    includeUsage: body.stream_options?.include_usage === true,
  };
}

// What the closing part of a reply says, streamed or not. A reply that was cut short has no
// usage, because no engine reported one, and ends with the reason OpenAI gives for an unfinished reply.
const closing = ({ usage, source, peer, nickname, price, credits, truncated }) => ({
  finish_reason: truncated ? 'length' : 'stop',
  usage: usage && { ...usage, total_tokens: usage.prompt_tokens + usage.completion_tokens },
  // Who answered: an engine on this device for nothing, or a peer at its price per token.
  sidecar: { mode: source, peer, nickname, price, credits, truncated },
});

const newCompletion = object => ({ id: `chatcmpl-${randomUUID()}`, object, created: Math.floor(Date.now() / 1000) });

function completion(result) {
  const { finish_reason, usage, sidecar } = closing(result);
  return {
    ...newCompletion('chat.completion'),
    model: result.model,
    choices: [{ index: 0, message: { role: 'assistant', content: result.text }, finish_reason }],
    ...(usage && { usage }),
    sidecar,
  };
}

// Answers in OpenAI's streaming format. Nothing is sent before the first text, so a chat
// that fails before then is still answered with an ordinary error status.
async function streamCompletion(sidecar, chat, includeUsage, response) {
  const base = newCompletion('chat.completion.chunk');
  const send = chunk => response.write(`data: ${JSON.stringify({ ...base, ...chunk })}\n\n`);
  const result = await sidecar.chat({
    ...chat,
    onText: (content, model) => {
      const delta = response.headersSent ? { content } : { role: 'assistant', content };
      if (!response.headersSent) response.writeHead(200, EVENT_STREAM_HEADERS);
      send({ model, choices: [{ index: 0, delta, finish_reason: null }] });
    },
  });
  if (response.destroyed) return;
  if (!response.headersSent) response.writeHead(200, EVENT_STREAM_HEADERS);
  const { finish_reason, usage, sidecar: answeredBy } = closing(result);
  send({ model: result.model, choices: [{ index: 0, delta: {}, finish_reason }], sidecar: answeredBy });
  if (includeUsage && usage) send({ model: result.model, choices: [], usage });
  response.end('data: [DONE]\n\n');
}

// A client that hangs up cancels its chat, down to the engine that is generating it.
async function answerChat(sidecar, request, response) {
  const { chat, stream, includeUsage } = chatRequest(await readJson(request));
  const client = new AbortController();
  response.on('close', () => client.abort());
  if (stream) return streamCompletion(sidecar, { ...chat, signal: client.signal }, includeUsage, response);
  return sendJson(response, 200, completion(await sidecar.chat({ ...chat, signal: client.signal })));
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

function modelList({ engines, network_models }) {
  const entry = owner => model => ({ id: model.name, object: 'model', owned_by: owner, sidecar: { model_id: model.model_id, verified: model.verified } });
  return {
    object: 'list',
    data: [...engines.flatMap(engine => engine.models).map(entry('local')), ...network_models.map(entry('network'))],
  };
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
    'GET /v1/models': () => modelList(sidecar.state()),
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
  };

  async function handle(request, response) {
    assertLocalHost(request);
    const { pathname } = new URL(request.url, 'http://localhost');
    if (request.method === 'GET' && pathname === '/api/events') return streamState(sidecar, request, response);
    if (request.method === 'POST' && pathname === '/v1/chat/completions') return answerChat(sidecar, request, response);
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
    handle(request, response).catch(e => {
      const status = e instanceof HttpError || e instanceof ChatError || e instanceof StarterError ? e.status : e instanceof InvalidSettings ? 400 : 500;
      if (status === 500) console.error('[http]', e);
      // A reply that has begun, or a client that has left, cannot be given an error status any more.
      if (response.headersSent || response.destroyed) return response.destroy();
      const details = e instanceof InvalidSettings ? { errors: e.errors } : {};
      sendJson(response, status, { error: { message: status === 500 ? 'Internal error' : e.message, ...details } });
    });
  });
}
