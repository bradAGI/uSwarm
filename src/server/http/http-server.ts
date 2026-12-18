// The node's HTTP server: the guards every request passes (Host, control token, origin), the
// table of routes, and the error mapper; and the keyed listener. The page's files are in
// static-files.ts, and the routes in routes/, one file per tag of docs/openapi.yaml.
import { createServer } from 'node:http';
import type { IncomingMessage, ServerResponse } from 'node:http';

import { InvalidRequestError } from '../../shared/protocol/inference-request.ts';
import { UswarmError } from '../core/uswarm-error.ts';
import { InvalidSettingsError } from '../config/settings-store.ts';
import { ChatError } from '../facade/chat-error.ts';
import { isLoopbackAddress } from '../system/is-loopback-address.ts';
import { speaksAnthropic } from './answer-inference.ts';
import * as anthropic from './anthropic-api.ts';
import { ApiKeyError } from './api-keys.ts';
import { admitsControl, controlCookie, hasProxyHeaders, isControlToken } from './control-access.ts';
import { healthRoutes } from './health-routes.ts';
import { HttpError } from './http-error.ts';
import { metricsOf } from './node-metrics.ts';
import type { NodeMetrics } from './node-metrics.ts';
import * as openai from './openai-api.ts';
import { PROBLEM_CONTENT_TYPE, problemBody } from './problem-details.ts';
import { parseRemoteControlPath } from './remote-control.ts';
import type { RemoteTarget } from './remote-control.ts';
import { SECURITY_HEADERS, sendJson } from './send-json.ts';
import { createStateStream } from './state-stream.ts';
import { isStaticFile, sendStaticFile } from './static-files.ts';
import { activityRoutes } from './routes/activity-routes.ts';
import { anthropicRoutes } from './routes/anthropic-routes.ts';
import { apiKeysRoutes } from './routes/api-keys-routes.ts';
import { clustersRoutes } from './routes/clusters-routes.ts';
import { desktopRoutes } from './routes/desktop-routes.ts';
import { downloadsRoutes } from './routes/downloads-routes.ts';
import { groupsRoutes } from './routes/groups-routes.ts';
import { logsRoutes } from './routes/logs-routes.ts';
import { peersRoutes } from './routes/peers-routes.ts';
import { managedEngineRoutes } from './routes/managed-engine-routes.ts';
import { metricsRoutes } from './routes/metrics-routes.ts';
import { modelsRoutes } from './routes/models-routes.ts';
import { openaiRoutes } from './routes/openai-routes.ts';
import type { Routes } from './routes/route.ts';
import { settingsRoutes } from './routes/settings-routes.ts';
import { starterRoutes } from './routes/starter-routes.ts';
import { stateRoutes } from './routes/state-routes.ts';
import { currentLogger, log, runWithLogger } from '../core/logger.ts';
import { REQUEST_ID_HEADER, requestIdOf } from '../core/request-id.ts';

// Requests must name this machine in the Host header, which defeats DNS rebinding.
const LOCAL_HOST_HEADER = /^(?:localhost|127\.0\.0\.1|\[::1\])(?::\d{1,5})?$/i;

function assertLocalHost(request: IncomingMessage) {
  if (!LOCAL_HOST_HEADER.test(request.headers.host ?? '')) throw new HttpError(403, 'host_not_local', 'This server only answers requests addressed to localhost');
}

function parseUrl(request: IncomingMessage) {
  if (typeof request.url !== 'string' || !URL.canParse(request.url, 'http://localhost')) throw new HttpError(400, 'invalid_url', 'Invalid request URL');
  return new URL(request.url, 'http://localhost');
}

// A request that changes anything must come from this server's own page, or from no page at
// all. Every request that is not a GET is held to this, on top of the Host check above (which
// stops DNS rebinding to 127.0.0.1) and the JSON requirement (read-json.ts), which makes a
// browser ask permission (a preflight) that this server never gives. This check reads what the
// browser itself states: it sends Origin with every cross-origin request and with every
// same-origin request that is not a GET or HEAD, and a page cannot forge it. A page on another
// port of this machine is another origin and is refused like any website.
// A program that is not a browser sends no Origin; it runs as the owner and needs no page to
// reach the data directory, so it is let through.
const MAX_HTTP_CONNECTIONS = 256;
const MAX_KEY_IN_FLIGHT = 16;

function assertOwnPage(request: IncomingMessage, pathname: string) {
  const { origin, host } = request.headers;
  const lowerHost = (host ?? '').toLowerCase();
  const lowerOrigin = origin?.toLowerCase();
  if (lowerOrigin !== undefined && lowerOrigin !== `http://${lowerHost}` && lowerOrigin !== `https://${lowerHost}`) {
    throw new HttpError(403, 'foreign_origin', 'This server takes requests only from its own page');
  }
  if (request.headers['sec-fetch-site'] === 'cross-site' && (pathname.startsWith('/api/') || pathname.startsWith('/v1/'))) {
    throw new HttpError(403, 'foreign_origin', 'This server refuses cross-site browser requests to its API');
  }
}

// Runs the route `METHOD /path` names, and sends what it answers as JSON unless it wrote its own answer.
async function runRoute(routes: Routes, request: IncomingMessage, response: ServerResponse, url: URL) {
  const key = `${request.method} ${url.pathname}`;
  if (!Object.hasOwn(routes, key)) throw new HttpError(404, 'not_found', 'Not found');
  const body = await routes[key](request, response, url);
  if (!response.headersSent && !response.writableEnded) sendJson(response, 200, body);
}

interface Answering {
  listener: 'local' | 'keyed';
  metrics: NodeMetrics;
  // The route a request matched, as its metrics label it: its path, `static`, or `unmatched`.
  routeOf: (request: IncomingMessage) => string;
  problems?: boolean;
}

// The label of the route `routes` answers a request with, or null when none does.
const matched = (routes: Routes, request: IncomingMessage) => {
  const path = typeof request.url === 'string' ? request.url.split('?')[0] : '';
  return Object.hasOwn(routes, `${request.method} ${path}`) ? path : null;
};

// A server that answers each request with `handle`, under its request id: returned as
// `x-request-id`, put in an error's body, and on every line logged while it is answered (at
// debug, one line when it is done, with its path but never its query, which can hold a token).
// Each request's duration goes to the node's metrics once it is answered.
function answering(handle: (request: IncomingMessage, response: ServerResponse) => Promise<unknown>, { listener, metrics, routeOf, problems = true }: Answering) {
  return createServer((request, response) => {
    const requestId = requestIdOf(request.headers[REQUEST_ID_HEADER]);
    response.setHeader('X-Request-Id', requestId);
    const started = performance.now();
    runWithLogger(currentLogger().child({ request_id: requestId }), () => {
      response.once('close', () => {
        const ms = performance.now() - started;
        metrics.observeRequest({ listener, method: request.method ?? 'GET', route: routeOf(request), status: response.statusCode, seconds: ms / 1000 });
        log.debug(`[http] ${request.method} ${request.url?.split('?')[0]} ${response.statusCode} ${Math.round(ms)} ms`);
      });
      handle(request, response).catch(e => answerError(request, response, e, { problems, requestId }));
    });
  });
}

// The local server: the page, the OpenAI-compatible API, and the page's own API.
// `controlToken` is null when the node listens on loopback alone, else what a request from
// another machine must carry (control-access.ts).
export function createHttpServer(facade, {
  controlToken = null,
  requireControlToken = false,
  remoteControl = null,
}: {
  controlToken?: string | null;
  requireControlToken?: boolean;
  remoteControl?: ((target: RemoteTarget, request: IncomingMessage, response: ServerResponse) => Promise<void>) | null;
} = {}) {
  const events = createStateStream(facade);
  const health = healthRoutes(facade);
  const metrics = metricsOf(facade);
  const infer = asked => facade.infer(asked);
  const routes: Routes = {
    ...openaiRoutes(infer),
    ...anthropicRoutes(infer),
    ...modelsRoutes(() => facade.state()),
    ...stateRoutes(facade, events),
    ...settingsRoutes(facade),
    ...downloadsRoutes(facade),
    ...starterRoutes(facade),
    ...managedEngineRoutes(facade),
    ...clustersRoutes(facade),
    ...groupsRoutes(facade),
    ...peersRoutes(facade),
    ...apiKeysRoutes(facade),
    ...activityRoutes(facade),
    ...logsRoutes(facade),
    ...desktopRoutes(facade),
    ...metricsRoutes(metrics),
  };
  const routeOf = request => {
    const path = request.url?.split('?')[0] ?? '';
    if (path.startsWith('/api/remote/')) return '/api/remote';
    return matched(health, request) ?? matched(routes, request)
      ?? (request.method === 'GET' && isStaticFile(path) ? 'static' : 'unmatched');
  };

  async function handle(request: IncomingMessage, response: ServerResponse) {
    // From this machine, the Host check stops a website that rebinds its name to 127.0.0.1. From
    // another machine (or through a reverse proxy carrying Forwarded / X-Forwarded-For / Via),
    // the control token does that work, and the Host is whatever name it used.
    const proxied = hasProxyHeaders(request);
    const remote = controlToken !== null && (!isLoopbackAddress(request.socket.remoteAddress) || proxied || requireControlToken);
    if (!remote) assertLocalHost(request);
    const url = parseUrl(request);
    const { pathname } = url;
    // The health routes reveal nothing, and a supervisor on another machine holds no token.
    if (Object.hasOwn(health, `${request.method} ${pathname}`)) return runRoute(health, request, response, url);
    // Opening `/?token=<token>` from another machine signs that browser in, and drops the token from the address bar.
    const secure = Boolean((request.socket as any).encrypted) || String(request.headers['x-forwarded-proto'] ?? '').split(',')[0].trim().toLowerCase() === 'https';
    if (request.method === 'GET' && pathname === '/' && isControlToken(url.searchParams.get('token'), controlToken)) {
      return response.writeHead(303, { Location: '/', 'Set-Cookie': controlCookie(controlToken, { secure }), 'Cache-Control': 'no-store', ...SECURITY_HEADERS }).end();
    }
    if (!admitsControl(request, controlToken, { requireOnLoopback: requireControlToken })) {
      throw new HttpError(401, 'control_token_required', 'This node takes requests from other machines only with its control token: open /?token=<token> once, or send it as a bearer token');
    }
    assertOwnPage(request, pathname);
    const remoteTarget = parseRemoteControlPath(url);
    if (remoteTarget) {
      if (!remoteControl) throw new HttpError(404, 'not_found', 'Remote control is not enabled on this server');
      return remoteControl(remoteTarget, request, response);
    }
    if (request.method === 'GET' && isStaticFile(pathname)) return sendStaticFile(response, pathname);
    return runRoute(routes, request, response, url);
  }

  const server = answering(handle, { listener: 'local', metrics, routeOf });
  server.maxConnections = MAX_HTTP_CONNECTIONS;
  server.on('close', () => events.close());
  return server;
}

// The key a client presents: Anthropic's SDKs send it as x-api-key, OpenAI's as a bearer token.
function presentedKey({ headers }: IncomingMessage) {
  return headers['x-api-key'] ?? headers.authorization?.match(/^Bearer (\S+)$/)?.[1];
}

// The keyed API: the inference routes and the model list, to whoever holds one of the owner's
// keys (src/server/http/api-keys.ts), and nothing else. It answers whatever host a request names, since it
// is reached through the owner's own proxy or tunnel, and takes no page's word for anything: the
// key is all that lets a request in. Every request is held to its key's limits before its body is
// read, and is then answered as the owner's own would be, except that what it says is checked
// as a stranger's is (`NodeFacade.inferForKey`). Its errors are always in
// OpenAI's or Anthropic's shape, since it serves nothing else.
export function createKeyServer(facade) {
  const keyedRoutes = { ...openaiRoutes(() => null), ...anthropicRoutes(() => null), ...modelsRoutes(() => null) };
  const inFlight = new Map<string, number>();
  async function handle(request: IncomingMessage, response: ServerResponse) {
    const key = facade.apiKey(presentedKey(request));
    const url = parseUrl(request);
    if (request.method === 'GET' && url.pathname === '/v1/models') {
      facade.admitKeyRate(key);
      return runRoute(modelsRoutes(() => facade.modelsFor(key)), request, response, url);
    }
    const infer = asked => facade.inferForKey(key, asked);
    const routes = { ...openaiRoutes(infer), ...anthropicRoutes(infer) };
    if (!Object.hasOwn(routes, `${request.method} ${url.pathname}`)) throw new HttpError(404, 'not_found', 'Not found');
    const active = inFlight.get(key.id) ?? 0;
    if (active >= MAX_KEY_IN_FLIGHT) {
      throw new HttpError(429, 'rate_limited', 'Too many concurrent requests for this API key');
    }
    facade.admitKey(key);
    inFlight.set(key.id, active + 1);
    try {
      return await runRoute(routes, request, response, url);
    } finally {
      const left = (inFlight.get(key.id) ?? 1) - 1;
      if (left > 0) inFlight.set(key.id, left);
      else inFlight.delete(key.id);
    }
  }

  const server = answering(handle, { listener: 'keyed', metrics: metricsOf(facade), routeOf: request => matched(keyedRoutes, request) ?? 'unmatched', problems: false });
  server.maxConnections = MAX_HTTP_CONNECTIONS;
  return server;
}

// The error a client may be shown, or null for one it may not (answered as `internal_error`).
const shownError = (e): UswarmError | null => (e instanceof UswarmError && e.exposed && e.status !== 500 ? e
  : e instanceof InvalidRequestError ? new HttpError(400, 'invalid_request', e.message) : null);

// Answers a request that failed with the status that says why: in Anthropic's shape to its
// clients, in OpenAI's on `/v1/*`, and as Problem Details everywhere else (problem-details.ts).
function answerError(request: IncomingMessage, response: ServerResponse, e, { problems = true, requestId }: { problems?: boolean; requestId?: string } = {}) {
  const shown = shownError(e);
  const status = shown?.status ?? 500;
  if (status === 500) log.error('[http]', e);
  // A reply that has begun, or a client that has left, cannot be given an error status any more.
  if (response.headersSent || response.destroyed) return response.destroy();
  const message = shown?.message ?? 'Internal error';
  // Node drops a connection whose request was answered before its body was read, and a client
  // that is not told so sends its next request on it and has that one reset.
  if (!request.complete) response.setHeader('Connection', 'close');
  if (e instanceof ApiKeyError && e.retryAfter !== null) response.setHeader('Retry-After', String(e.retryAfter));
  const pathname = typeof request.url === 'string' && URL.canParse(request.url, 'http://localhost')
    ? new URL(request.url, 'http://localhost').pathname : '';
  // What the OpenAI- and Anthropic-style bodies carried before Problem Details, and still do.
  const legacy = e instanceof InvalidSettingsError ? { errors: e.errors } : e instanceof ChatError ? e.details : {};
  if (speaksAnthropic(request, pathname)) return sendJson(response, status, anthropic.errorBody(status, message, legacy));
  if (!problems || pathname.startsWith('/v1/')) return sendJson(response, status, openai.errorBody(status, message, legacy));
  const problem = { status, code: shown?.code ?? 'internal_error', detail: message, instance: pathname, requestId, extensions: shown?.details, legacy } as const;
  sendJson(response, status, problemBody(problem), PROBLEM_CONTENT_TYPE);
}
