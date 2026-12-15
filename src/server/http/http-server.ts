// The node's HTTP server: the page's files, the control API under `/api/`, and the OpenAI and
// Anthropic inference routes, behind the Host, origin and token checks; and the keyed listener.
import { createServer } from 'node:http';
import type { ServerResponse } from 'node:http';
import { fileURLToPath } from 'node:url';

import { ACTIVITY_PERIODS } from '../../shared/economy/activity.ts';
import { InvalidRequestError } from '../../shared/protocol/inference-request.ts';
import * as anthropic from './anthropic-api.ts';
import { ApiKeyError } from './api-keys.ts';
import { ClusterError } from '../cluster/cluster-error.ts';
import { GroupError } from '../network/groups.ts';
import { ManagedEngineError } from '../engines/managed-engine.ts';
import { TransferError } from '../transfer/transfer-error.ts';
import * as openai from './openai-api.ts';
import { readPageFile } from './read-page-file.ts';
import { admitsControl, controlCookie, isControlToken } from './control-access.ts';
import { isLoopbackAddress } from '../system/is-loopback-address.ts';
import { PaymentError } from '../payments/payment-error.ts';
import { InvalidSettingsError } from '../config/settings-store.ts';
import { ChatError } from '../facade/node-facade.ts';
import { StarterError } from '../engines/starter.ts';
import { PipelineEnvError } from '../pipeline/pipeline-env.ts';
import { FeatureUnavailableError } from '../facade/feature-unavailable-error.ts';

const APP_ROOT = new URL('../../..', import.meta.url);

// The page gets these files and nothing else on disk.
const STATIC_FILES = {
  '/': ['src/page/index.html', 'text/html; charset=utf-8'],
  '/boot.ts': ['src/page/boot.ts', 'text/javascript; charset=utf-8'],
  '/app.ts': ['src/page/app.ts', 'text/javascript; charset=utf-8'],
  '/components/alert-strip.ts': ['src/page/components/alert-strip.ts', 'text/javascript; charset=utf-8'],
  '/components/badge.ts': ['src/page/components/badge.ts', 'text/javascript; charset=utf-8'],
  '/components/button.ts': ['src/page/components/button.ts', 'text/javascript; charset=utf-8'],
  '/components/computed-styles.ts': ['src/page/components/computed-styles.ts', 'text/javascript; charset=utf-8'],
  '/components/confirm-dialog.ts': ['src/page/components/confirm-dialog.ts', 'text/javascript; charset=utf-8'],
  '/components/context-menu.ts': ['src/page/components/context-menu.ts', 'text/javascript; charset=utf-8'],
  '/components/copy-button.ts': ['src/page/components/copy-button.ts', 'text/javascript; charset=utf-8'],
  '/components/data-table.ts': ['src/page/components/data-table.ts', 'text/javascript; charset=utf-8'],
  '/components/dialog.ts': ['src/page/components/dialog.ts', 'text/javascript; charset=utf-8'],
  '/components/disclosure.ts': ['src/page/components/disclosure.ts', 'text/javascript; charset=utf-8'],
  '/components/dom.ts': ['src/page/components/dom.ts', 'text/javascript; charset=utf-8'],
  '/components/download-strip.ts': ['src/page/components/download-strip.ts', 'text/javascript; charset=utf-8'],
  '/components/empty-state.ts': ['src/page/components/empty-state.ts', 'text/javascript; charset=utf-8'],
  '/components/form-field.ts': ['src/page/components/form-field.ts', 'text/javascript; charset=utf-8'],
  '/components/splitter.ts': ['src/page/components/splitter.ts', 'text/javascript; charset=utf-8'],
  '/components/state-chip.ts': ['src/page/components/state-chip.ts', 'text/javascript; charset=utf-8'],
  '/components/switch.ts': ['src/page/components/switch.ts', 'text/javascript; charset=utf-8'],
  '/components/tabs.ts': ['src/page/components/tabs.ts', 'text/javascript; charset=utf-8'],
  '/components/toast.ts': ['src/page/components/toast.ts', 'text/javascript; charset=utf-8'],
  '/components/tooltip.ts': ['src/page/components/tooltip.ts', 'text/javascript; charset=utf-8'],
  '/lib/format.ts': ['src/page/lib/format.ts', 'text/javascript; charset=utf-8'],
  '/node-api/client.ts': ['src/page/node-api/client.ts', 'text/javascript; charset=utf-8'],
  '/node-api/events.ts': ['src/page/node-api/events.ts', 'text/javascript; charset=utf-8'],
  '/store/actions/chat.ts': ['src/page/store/actions/chat.ts', 'text/javascript; charset=utf-8'],
  '/store/actions/gpu-pool-models.ts': ['src/page/store/actions/gpu-pool-models.ts', 'text/javascript; charset=utf-8'],
  '/store/actions/gpu-pool.ts': ['src/page/store/actions/gpu-pool.ts', 'text/javascript; charset=utf-8'],
  '/store/actions/models.ts': ['src/page/store/actions/models.ts', 'text/javascript; charset=utf-8'],
  '/store/actions/node.ts': ['src/page/store/actions/node.ts', 'text/javascript; charset=utf-8'],
  '/store/actions/payments.ts': ['src/page/store/actions/payments.ts', 'text/javascript; charset=utf-8'],
  '/store/actions/settings.ts': ['src/page/store/actions/settings.ts', 'text/javascript; charset=utf-8'],
  '/store/conversations.ts': ['src/page/store/conversations.ts', 'text/javascript; charset=utf-8'],
  '/store/gpu-pool-models.ts': ['src/page/store/gpu-pool-models.ts', 'text/javascript; charset=utf-8'],
  '/store/selectors.ts': ['src/page/store/selectors.ts', 'text/javascript; charset=utf-8'],
  '/store/storage.ts': ['src/page/store/storage.ts', 'text/javascript; charset=utf-8'],
  '/store/store.ts': ['src/page/store/store.ts', 'text/javascript; charset=utf-8'],
  '/views/activity/activity-view.ts': ['src/page/views/activity/activity-view.ts', 'text/javascript; charset=utf-8'],
  '/views/chat/composer.ts': ['src/page/views/chat/composer.ts', 'text/javascript; charset=utf-8'],
  '/views/chat/conversation-list.ts': ['src/page/views/chat/conversation-list.ts', 'text/javascript; charset=utf-8'],
  '/views/chat/messages.ts': ['src/page/views/chat/messages.ts', 'text/javascript; charset=utf-8'],
  '/views/chat/model-picker.ts': ['src/page/views/chat/model-picker.ts', 'text/javascript; charset=utf-8'],
  '/views/cluster/pairing.ts': ['src/page/views/cluster/pairing.ts', 'text/javascript; charset=utf-8'],
  '/views/discover/discover-controls.ts': ['src/page/views/discover/discover-controls.ts', 'text/javascript; charset=utf-8'],
  '/views/discover/discover-detail.ts': ['src/page/views/discover/discover-detail.ts', 'text/javascript; charset=utf-8'],
  '/views/discover/discover-list.ts': ['src/page/views/discover/discover-list.ts', 'text/javascript; charset=utf-8'],
  '/views/gpu-pool/gpu-pool-view.ts': ['src/page/views/gpu-pool/gpu-pool-view.ts', 'text/javascript; charset=utf-8'],
  '/views/gpu-pool/pool-controls.ts': ['src/page/views/gpu-pool/pool-controls.ts', 'text/javascript; charset=utf-8'],
  '/views/gpu-pool/pool-models.ts': ['src/page/views/gpu-pool/pool-models.ts', 'text/javascript; charset=utf-8'],
  '/views/groups/groups-view.ts': ['src/page/views/groups/groups-view.ts', 'text/javascript; charset=utf-8'],
  '/views/models/model-facts.ts': ['src/page/views/models/model-facts.ts', 'text/javascript; charset=utf-8'],
  '/views/models/model-pane.ts': ['src/page/views/models/model-pane.ts', 'text/javascript; charset=utf-8'],
  '/views/models/model-table.ts': ['src/page/views/models/model-table.ts', 'text/javascript; charset=utf-8'],
  '/views/models/models-view.ts': ['src/page/views/models/models-view.ts', 'text/javascript; charset=utf-8'],
  '/views/models/network-filters.ts': ['src/page/views/models/network-filters.ts', 'text/javascript; charset=utf-8'],
  '/views/models/row-menu.ts': ['src/page/views/models/row-menu.ts', 'text/javascript; charset=utf-8'],
  '/views/models/starter.ts': ['src/page/views/models/starter.ts', 'text/javascript; charset=utf-8'],
  '/views/models/torrent-limits.ts': ['src/page/views/models/torrent-limits.ts', 'text/javascript; charset=utf-8'],
  '/views/models/wanted.ts': ['src/page/views/models/wanted.ts', 'text/javascript; charset=utf-8'],
  '/views/peers/peers-view.ts': ['src/page/views/peers/peers-view.ts', 'text/javascript; charset=utf-8'],
  '/views/settings/api-keys.ts': ['src/page/views/settings/api-keys.ts', 'text/javascript; charset=utf-8'],
  '/views/settings/desktop.ts': ['src/page/views/settings/desktop.ts', 'text/javascript; charset=utf-8'],
  '/views/settings/engines.ts': ['src/page/views/settings/engines.ts', 'text/javascript; charset=utf-8'],
  '/views/settings/path-pickers.ts': ['src/page/views/settings/path-pickers.ts', 'text/javascript; charset=utf-8'],
  '/views/settings/payments.ts': ['src/page/views/settings/payments.ts', 'text/javascript; charset=utf-8'],
  '/views/settings/setting-readers.ts': ['src/page/views/settings/setting-readers.ts', 'text/javascript; charset=utf-8'],
  '/views/settings/settings-form.ts': ['src/page/views/settings/settings-form.ts', 'text/javascript; charset=utf-8'],
  '/views/shell/dialogs.ts': ['src/page/views/shell/dialogs.ts', 'text/javascript; charset=utf-8'],
  '/views/shell/node-state.ts': ['src/page/views/shell/node-state.ts', 'text/javascript; charset=utf-8'],
  '/views/shell/sidebar.ts': ['src/page/views/shell/sidebar.ts', 'text/javascript; charset=utf-8'],
  '/views/shell/status-bar.ts': ['src/page/views/shell/status-bar.ts', 'text/javascript; charset=utf-8'],
  '/views/shell/theme.ts': ['src/page/views/shell/theme.ts', 'text/javascript; charset=utf-8'],
  '/views/welcome/welcome-screen.ts': ['src/page/views/welcome/welcome-screen.ts', 'text/javascript; charset=utf-8'],
  '/shared/economy/activity.ts': ['src/shared/economy/activity.ts', 'text/javascript; charset=utf-8'],
  '/styles/tokens.css': ['src/page/styles/tokens.css', 'text/css; charset=utf-8'],
  '/styles/base.css': ['src/page/styles/base.css', 'text/css; charset=utf-8'],
  '/styles/components/utilities.css': ['src/page/styles/components/utilities.css', 'text/css; charset=utf-8'],
  '/styles/components/buttons.css': ['src/page/styles/components/buttons.css', 'text/css; charset=utf-8'],
  '/styles/components/toolbar.css': ['src/page/styles/components/toolbar.css', 'text/css; charset=utf-8'],
  '/styles/components/sidebar.css': ['src/page/styles/components/sidebar.css', 'text/css; charset=utf-8'],
  '/styles/components/tables.css': ['src/page/styles/components/tables.css', 'text/css; charset=utf-8'],
  '/styles/components/strips.css': ['src/page/styles/components/strips.css', 'text/css; charset=utf-8'],
  '/styles/components/menus.css': ['src/page/styles/components/menus.css', 'text/css; charset=utf-8'],
  '/styles/components/chips.css': ['src/page/styles/components/chips.css', 'text/css; charset=utf-8'],
  '/styles/components/segmented.css': ['src/page/styles/components/segmented.css', 'text/css; charset=utf-8'],
  '/styles/components/bars.css': ['src/page/styles/components/bars.css', 'text/css; charset=utf-8'],
  '/styles/components/tabs.css': ['src/page/styles/components/tabs.css', 'text/css; charset=utf-8'],
  '/styles/components/splitter.css': ['src/page/styles/components/splitter.css', 'text/css; charset=utf-8'],
  '/styles/components/facts.css': ['src/page/styles/components/facts.css', 'text/css; charset=utf-8'],
  '/styles/components/forms.css': ['src/page/styles/components/forms.css', 'text/css; charset=utf-8'],
  '/styles/components/empty-state.css': ['src/page/styles/components/empty-state.css', 'text/css; charset=utf-8'],
  '/styles/components/code.css': ['src/page/styles/components/code.css', 'text/css; charset=utf-8'],
  '/styles/components/markdown.css': ['src/page/styles/components/markdown.css', 'text/css; charset=utf-8'],
  '/styles/components/dialogs.css': ['src/page/styles/components/dialogs.css', 'text/css; charset=utf-8'],
  '/styles/components/update-banner.css': ['src/page/styles/components/update-banner.css', 'text/css; charset=utf-8'],
  '/styles/components/status-bar.css': ['src/page/styles/components/status-bar.css', 'text/css; charset=utf-8'],
  '/styles/components/toast.css': ['src/page/styles/components/toast.css', 'text/css; charset=utf-8'],
  '/styles/components/tooltip.css': ['src/page/styles/components/tooltip.css', 'text/css; charset=utf-8'],
  '/styles/views/chat.css': ['src/page/styles/views/chat.css', 'text/css; charset=utf-8'],
  '/styles/views/models.css': ['src/page/styles/views/models.css', 'text/css; charset=utf-8'],
  '/styles/views/discover.css': ['src/page/styles/views/discover.css', 'text/css; charset=utf-8'],
  '/styles/views/gpu-pool.css': ['src/page/styles/views/gpu-pool.css', 'text/css; charset=utf-8'],
  '/styles/views/groups.css': ['src/page/styles/views/groups.css', 'text/css; charset=utf-8'],
  '/styles/views/peers.css': ['src/page/styles/views/peers.css', 'text/css; charset=utf-8'],
  '/styles/views/activity.css': ['src/page/styles/views/activity.css', 'text/css; charset=utf-8'],
  '/styles/views/settings.css': ['src/page/styles/views/settings.css', 'text/css; charset=utf-8'],
  '/styles/views/welcome.css': ['src/page/styles/views/welcome.css', 'text/css; charset=utf-8'],
  '/styles/views/layout.css': ['src/page/styles/views/layout.css', 'text/css; charset=utf-8'],
  '/icon.svg': ['src/page/icon.svg', 'image/svg+xml'],
  '/favicon.ico': ['src/page/icons/favicon.ico', 'image/x-icon'],
  '/icons/apple-touch-icon.png': ['src/page/icons/apple-touch-icon.png', 'image/png'],
  '/icons/icon-192.png': ['src/page/icons/icon-192.png', 'image/png'],
  '/icons/icon-512.png': ['src/page/icons/icon-512.png', 'image/png'],
  '/manifest.webmanifest': ['src/page/manifest.webmanifest', 'application/manifest+json'],
  '/robots.txt': ['src/page/robots.txt', 'text/plain; charset=utf-8'],
  '/images/splash-hero.jpg': ['src/page/images/splash-hero.jpg', 'image/jpeg'],
  '/images/splash-hero-light.jpg': ['src/page/images/splash-hero-light.jpg', 'image/jpeg'],
  '/images/splash-how.jpg': ['src/page/images/splash-how.jpg', 'image/jpeg'],
  '/images/splash-how-light.jpg': ['src/page/images/splash-how-light.jpg', 'image/jpeg'],
  '/images/splash-step2.jpg': ['src/page/images/splash-step2.jpg', 'image/jpeg'],
  '/images/splash-step2-light.jpg': ['src/page/images/splash-step2-light.jpg', 'image/jpeg'],
  '/images/splash-step3.jpg': ['src/page/images/splash-step3.jpg', 'image/jpeg'],
  '/images/splash-step3-light.jpg': ['src/page/images/splash-step3-light.jpg', 'image/jpeg'],
  '/shared/ui/conversations.ts': ['src/shared/ui/conversations.ts', 'text/javascript; charset=utf-8'],
  '/shared/ui/explore.ts': ['src/shared/ui/explore.ts', 'text/javascript; charset=utf-8'],
  '/shared/ui/escape-html.ts': ['src/shared/ui/escape-html.ts', 'text/javascript; charset=utf-8'],
  '/shared/models/listings.ts': ['src/shared/models/listings.ts', 'text/javascript; charset=utf-8'],
  '/shared/models/quantization.ts': ['src/shared/models/quantization.ts', 'text/javascript; charset=utf-8'],
  '/shared/models/standard-copy.ts': ['src/shared/models/standard-copy.ts', 'text/javascript; charset=utf-8'],
  '/shared/ui/markdown.ts': ['src/shared/ui/markdown.ts', 'text/javascript; charset=utf-8'],
  '/shared/models/model-name.ts': ['src/shared/models/model-name.ts', 'text/javascript; charset=utf-8'],
  '/shared/models/model-status.ts': ['src/shared/models/model-status.ts', 'text/javascript; charset=utf-8'],
  '/shared/ui/model-view.ts': ['src/shared/ui/model-view.ts', 'text/javascript; charset=utf-8'],
  '/shared/economy/money.ts': ['src/shared/economy/money.ts', 'text/javascript; charset=utf-8'],
  '/shared/protocol/sse-events.ts': ['src/shared/protocol/sse-events.ts', 'text/javascript; charset=utf-8'],
  '/shared/ui/table-sort.ts': ['src/shared/ui/table-sort.ts', 'text/javascript; charset=utf-8'],
};
const SECURITY_HEADERS = {
  'X-Content-Type-Options': 'nosniff',
  'Cross-Origin-Resource-Policy': 'same-origin',
  'Referrer-Policy': 'no-referrer',
};
const EVENT_STREAM_HEADERS = { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store', ...SECURITY_HEADERS };

// Requests must name this machine in the Host header, which defeats DNS rebinding.
const LOCAL_HOST_HEADER = /^(?:localhost|127\.0\.0\.1|\[::1\])(?::\d{1,5})?$/i;
const MAX_SSE_CLIENTS = 32;
const MAX_SSE_BACKLOG_BYTES = 2 * 1024 * 1024;
const SSE_COALESCE_MS = 50;
// Room for a request at its largest (MAX_REQUEST_BYTES in src/shared/protocol/inference-request.ts) in any client's wording.
export const MAX_BODY_BYTES = 8 * 1024 * 1024;
const WALLET_ADDRESS = /^0x[0-9a-fA-F]{40}$/;
// An export is offered as a file to keep, under a name that says what it is.
const csvHeaders = name => ({
  'Content-Type': 'text/csv; charset=utf-8',
  'Content-Disposition': `attachment; filename="${name}"`,
  'Cache-Control': 'no-store',
  'X-Frame-Options': 'DENY',
  ...SECURITY_HEADERS,
});
// The inference routes, each a translator from its API's wording to the node's one request
// shape and back (src/server/http/openai-api.ts, src/server/http/anthropic-api.ts).
const INFERENCE_ROUTES = {
  '/v1/chat/completions': openai.chatCompletions,
  '/v1/completions': openai.completions,
  '/v1/embeddings': openai.embeddings,
  '/v1/messages': anthropic.messages,
};
// Anthropic's SDKs name the version of the API they speak on every request, and OpenAI's never do.
const speaksAnthropic = (request, pathname) => pathname === '/v1/messages' || request.headers['anthropic-version'] !== undefined;

class HttpError extends Error {
  declare status: number;
  declare details: Record<string, any>;
  constructor(status, message, details = {}) {
    super(message);
    this.status = status;
    this.details = details;
  }
}

function assertLocalHost(request) {
  const host = request.headers.host ?? '';
  if (!LOCAL_HOST_HEADER.test(host)) throw new HttpError(403, 'This server only answers requests addressed to localhost');
}

function parseUrl(request) {
  if (typeof request.url !== 'string' || !URL.canParse(request.url, 'http://localhost')) {
    throw new HttpError(400, 'Invalid request URL');
  }
  return new URL(request.url, 'http://localhost');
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
function assertOwnPage(request, pathname) {
  const { origin, host } = request.headers;
  const fetchSite = request.headers['sec-fetch-site'];
  if (origin !== undefined && origin.toLowerCase() !== `http://${(host ?? '').toLowerCase()}`) {
    throw new HttpError(403, 'This server takes requests only from its own page');
  }
  if (fetchSite === 'cross-site' && (pathname.startsWith('/api/') || pathname.startsWith('/v1/'))) {
    throw new HttpError(403, 'This server refuses cross-site browser requests to its API');
  }
}

// Requiring JSON keeps other websites from posting here: a cross-site JSON request needs a
// preflight, and this server grants none.
async function readJson(request) {
  if ((request.headers['content-type'] ?? '').split(';')[0].trim().toLowerCase() !== 'application/json') {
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

// Answers an inference route through `infer` (`NodeFacade.infer`, or its keyed form): `translate`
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
    if (response.destroyed || response.writableEnded) return;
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
async function streamStarterPull(facade, request, response) {
  const { model, share } = await readJson(request);
  if (share !== undefined && typeof share !== 'boolean') throw new HttpError(400, 'share must be true or false');
  const client = new AbortController();
  response.on('close', () => client.abort());
  const send = event => {
    if (response.destroyed || response.writableEnded) return;
    if (!response.headersSent) response.writeHead(200, EVENT_STREAM_HEADERS);
    response.write(`data: ${JSON.stringify(event)}\n\n`);
  };
  let ending;
  try {
    ending = { outcome: await facade.pullStarterModel(model, { share: share === true, onProgress: send, signal: client.signal }) };
  } catch (e) {
    if (!(e instanceof StarterError) || !response.headersSent) throw e;
    ending = { error: { message: e.message } };
  }
  if (response.destroyed) return;
  send(ending);
  response.end('data: [DONE]\n\n');
}

function sendJson(response, status, body) {
  response.writeHead(status, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store', ...SECURITY_HEADERS }).end(JSON.stringify(body));
}

// One shared SSE broadcaster per HTTP server: coalesces bursts, serializes state once for all
// connected pages, enforces a client cap, and drops stalled clients before memory builds up.
function createStateStream(facade) {
  const clients = new Set<ServerResponse>();
  let timer = null;

  const flush = () => {
    timer = null;
    if (!clients.size) return;
    let payload;
    try {
      payload = `data: ${JSON.stringify(facade.state())}\n\n`;
    } catch (e) {
      console.error('[http] could not serialize state:', e);
      return;
    }
    for (const res of [...clients]) {
      if (res.destroyed || res.writableEnded || res.writableLength > MAX_SSE_BACKLOG_BYTES) {
        clients.delete(res);
        res.destroy();
        continue;
      }
      res.write(payload);
    }
  };

  const schedule = () => {
    if (!clients.size || timer) return;
    timer = setTimeout(flush, SSE_COALESCE_MS);
    timer.unref();
  };

  facade.on('changed', schedule);

  return {
    add(response) {
      if (clients.size >= MAX_SSE_CLIENTS) throw new HttpError(503, 'Too many open event streams');
      response.writeHead(200, { ...EVENT_STREAM_HEADERS, 'X-Content-Type-Options': 'nosniff' });
      response.write(`data: ${JSON.stringify(facade.state())}\n\n`);
      clients.add(response);
      response.on('close', () => clients.delete(response));
    },
    close() {
      if (timer) clearTimeout(timer);
      timer = null;
      facade.off('changed', schedule);
      clients.clear();
    },
  };
}

// The local server: the page, the OpenAI-compatible API, and the page's own API.
// `controlToken` is null when the node listens on loopback alone, else what a request from
// another machine must carry (control-access.ts).
export function createHttpServer(facade, { controlToken = null }: { controlToken?: string | null } = {}) {
  const events = createStateStream(facade);
  const routes = {
    'GET /api/state': () => facade.state(),
    'GET /api/engines': request => facade.detectEngines(request.socket.localPort),
    'POST /api/refresh': async request => {
      await readJson(request);
      await facade.refreshEngines();
      return facade.state();
    },
    'POST /api/sharing/toggle': async request => {
      await readJson(request);
      facade.toggleSharing();
      return facade.state();
    },
    'POST /api/updates/check': async request => {
      await readJson(request);
      return facade.checkForUpdates();
    },
    'POST /api/updates/install': async request => {
      await readJson(request);
      return facade.installUpdate();
    },
    'PUT /api/settings': async request => {
      await facade.updateSettings(await readJson(request));
      return facade.state();
    },
    // One path for both kinds of client, each answered in its own shape.
    'GET /v1/models': request => (speaksAnthropic(request, '/v1/models') ? anthropic : openai).modelList(facade.state()),
    'GET /api/starter': () => facade.starterStatus(),
    // The body says nothing; reading it is what keeps another website from posting here.
    'POST /api/starter/start': async request => {
      await readJson(request);
      return facade.startStarterEngine();
    },
    'POST /api/starter/cancel': async request => {
      await readJson(request);
      facade.cancelStarterPull();
      return facade.starterStatus();
    },
    // Direct P2P model file downloads over iroh QUIC, swarm-wide DHT/Nostr lookup, and HF HTTPS web-seed fallback.
    'POST /api/models/download': async request => {
      const body = await readJson(request);
      return facade.downloadModel(body.model_id, { allowHfFallback: body.allow_hf_fallback === true });
    },
    'POST /api/models/download/cancel': async request => facade.cancelDownload((await readJson(request)).model_id),
    'POST /api/models/download/dismiss': async request => facade.dismissDownload((await readJson(request)).model_id),
    'POST /api/models/delete': async request => {
      const body = await readJson(request);
      return facade.deleteLocalModel({
        modelId: typeof body.model_id === 'string' ? body.model_id : null,
        path: typeof body.path === 'string' ? body.path : null,
      });
    },
    'POST /api/models/find': async request => facade.findModel((await readJson(request)).query),
    'GET /api/models/discover': request => {
      const url = parseUrl(request);
      const rawSource = url.searchParams.get('source') ?? 'all';
      const source = rawSource === 'bt_index' ? 'pirateface' : rawSource;
      const defaultLimit = source === 'pirateface' ? 100 : 50;
      const parsedLimit = Number.parseInt(url.searchParams.get('limit') ?? String(defaultLimit), 10) || defaultLimit;
      const offset = Math.max(0, Number.parseInt(url.searchParams.get('offset') ?? '0', 10) || 0);
      return facade.discoverModels({
        query: url.searchParams.get('q') ?? '',
        format: url.searchParams.get('format') ?? 'all',
        source,
        sort: url.searchParams.get('sort') ?? 'downloads',
        direction: url.searchParams.get('dir') === 'asc' ? 'asc' : 'desc',
        limit: Math.min(200, Math.max(1, parsedLimit)),
        offset,
      });
    },
    'GET /api/models/hf-files': request => {
      const url = parseUrl(request);
      const repo = url.searchParams.get('repo') ?? '';
      const revision = url.searchParams.get('revision') ?? 'main';
      return facade.listHfFiles(repo, revision);
    },
    'POST /api/models/pull-hf': async request => {
      const body = await readJson(request);
      return facade.pullFromHuggingFace({
        repo: body.repo,
        revision: body.revision,
        file: body.file,
        autoStart: Boolean(body.auto_start),
        autoShare: Boolean(body.auto_share),
      });
    },
    'POST /api/bt-index/sync': async request => {
      const body = await readJson(request);
      return facade.syncPirateFace({ force: body.force !== false });
    },
    'POST /api/bt-index/download': async request => {
      const body = await readJson(request);
      return facade.downloadPirateFace({
        repo: typeof body.repo === 'string' ? body.repo : null,
        magnet: typeof body.magnet === 'string' ? body.magnet : null,
        filename: typeof body.filename === 'string' ? body.filename : null,
      });
    },
    'POST /api/pirateface/sync': async request => {
      const body = await readJson(request);
      return facade.syncPirateFace({ force: body.force !== false });
    },
    'POST /api/pirateface/download': async request => {
      const body = await readJson(request);
      return facade.downloadPirateFace({
        repo: typeof body.repo === 'string' ? body.repo : null,
        magnet: typeof body.magnet === 'string' ? body.magnet : null,
        filename: typeof body.filename === 'string' ? body.filename : null,
      });
    },
    'POST /api/external-link': async request => {
      const body = await readJson(request);
      if (typeof body.url !== 'string') throw new HttpError(400, 'url must be a string');
      return facade.receiveExternalLink(body.url);
    },
    'DELETE /api/external-link': async request => {
      const id = new URL(request.url, 'http://localhost').searchParams.get('id');
      return facade.clearExternalLink(id || null);
    },
    // Running one model across the owner's own machines. Each body is read, which is what keeps
    // another website from posting here.
    'POST /api/cluster/pairing': async request => {
      await readJson(request);
      return facade.openClusterPairing();
    },
    'POST /api/cluster/pair': async request => {
      const { peer_id: peerId, code } = await readJson(request);
      if (typeof peerId !== 'string' || typeof code !== 'string') throw new HttpError(400, 'peer_id and code must be strings');
      return facade.pairClusterMachine(peerId, code);
    },
    'POST /api/cluster/start': async request => {
      await readJson(request);
      return facade.startClusterEngine();
    },
    'POST /api/cluster/stop': async request => {
      await readJson(request);
      return facade.stopClusterEngine();
    },
    'POST /api/pipeline/start': async request => {
      const body = await readJson(request);
      return facade.startPipeline(body && typeof body === 'object' ? body : {});
    },
    'POST /api/pipeline/stop': async request => {
      await readJson(request);
      return facade.stopPipeline();
    },
    'POST /api/pipeline/env/install': async request => {
      await readJson(request);
      return facade.installPipelineEnv();
    },
    'POST /api/pipeline/env/uninstall': async request => {
      await readJson(request);
      return facade.uninstallPipelineEnv();
    },
    'POST /api/dialog/pick': async request => {
      const body = await readJson(request);
      const kind = body?.kind === 'file' ? 'file' : 'directory';
      const title = typeof body?.title === 'string' ? body.title : '';
      const defaultPath = typeof body?.default_path === 'string' ? body.default_path : '';
      const extensions = Array.isArray(body?.extensions) ? body.extensions : [];
      return facade.pickPath({ kind, title, defaultPath, extensions });
    },
    'GET /api/local-models': () => facade.localModels(),
    // On-demand managed llama-server engine (download, start on a local GGUF, stop).
    'POST /api/managed-engine/install': async request => {
      await readJson(request);
      return facade.installManagedEngine();
    },
    'POST /api/managed-engine/start': async request => {
      const { model_path: modelPath } = await readJson(request);
      if (modelPath !== undefined && modelPath !== null && typeof modelPath !== 'string') {
        throw new HttpError(400, 'model_path must be a string');
      }
      return facade.startManagedEngine(modelPath ?? null);
    },
    'POST /api/managed-engine/stop': async request => {
      await readJson(request);
      return facade.stopManagedEngine();
    },
    'POST /api/managed-engine/cancel': async request => {
      await readJson(request);
      return facade.cancelManagedEngineInstall();
    },
    'POST /api/managed-engine/uninstall': async request => {
      await readJson(request);
      return facade.uninstallManagedEngine();
    },
    // Payments. Nothing here sends money: that happens only between nodes, within the owner's
    // limits. These show the wallet and the records, and take the owner's acceptance of the disclosure.
    'GET /api/wallet': () => facade.walletStatus(),
    'GET /api/payments': () => facade.payments(),
    'GET /api/wallet/binding-statement': request => {
      const address = new URL(request.url, 'http://localhost').searchParams.get('address') ?? '';
      if (!WALLET_ADDRESS.test(address)) throw new HttpError(400, 'address must be 0x and 40 hexadecimal digits');
      return { statement: facade.walletBindingStatement(address) };
    },
    'POST /api/payments/disclosure': async request => {
      await facade.acceptPaymentDisclosure((await readJson(request)).version);
      return facade.state();
    },
    // Private groups. An invite holds the group's secret, so it is handed only to the page that asks for it.
    'POST /api/groups': async request => {
      await facade.createGroup((await readJson(request)).name);
      return facade.state();
    },
    'POST /api/groups/invite': async request => {
      const { group_id: groupId, peer_id: peerId } = await readJson(request);
      return { invite: await facade.inviteToGroup(groupId, peerId) };
    },
    'POST /api/groups/remove': async request => {
      const { group_id: groupId, peer_id: peerId } = await readJson(request);
      await facade.removeFromGroup(groupId, peerId);
      return facade.state();
    },
    'POST /api/groups/join': async request => {
      await facade.joinGroup((await readJson(request)).invite);
      return facade.state();
    },
    'POST /api/groups/leave': async request => {
      await facade.leaveGroup((await readJson(request)).group_id);
      return facade.state();
    },
    'PUT /api/groups/models': async request => {
      const { group_id: groupId, shared_models: names } = await readJson(request);
      await facade.shareWithGroup(groupId, names);
      return facade.state();
    },
    // The one place the wallet's key leaves the node: to its owner's own page, when asked in so many words.
    'POST /api/wallet/recovery-key': async request => {
      if ((await readJson(request)).confirm !== true) throw new HttpError(400, 'confirm must be true');
      return { recovery_key: await facade.walletRecoveryKey() };
    },
    'POST /api/wallet/withdraw': async request => {
      const { to, amount, confirm } = await readJson(request);
      if (confirm !== true) throw new HttpError(400, 'confirm must be true');
      if (typeof to !== 'string' || !WALLET_ADDRESS.test(to)) throw new HttpError(400, 'to must be 0x and 40 hexadecimal digits');
      const amt = Number(amount);
      if (!Number.isInteger(amt) || amt <= 0 || amt > 1e12) throw new HttpError(400, 'amount must be a positive integer in USDC base units');
      return facade.withdrawFromWallet({ to, amount: amt });
    },
    // API keys for the keyed listener. A new key is in this answer and nowhere else, ever.
    'POST /api/keys': async request => {
      const { name, limits } = await readJson(request);
      return facade.createApiKey(name, limits);
    },
    'POST /api/keys/revoke': async request => {
      await facade.revokeApiKey((await readJson(request)).id);
      return facade.state();
    },
  };

  async function handle(request, response) {
    // From this machine, the Host check stops a website that rebinds its name to 127.0.0.1. From
    // another machine, the control token does that work, and the Host is whatever name it used.
    const remote = controlToken !== null && !isLoopbackAddress(request.socket.remoteAddress);
    if (!remote) assertLocalHost(request);
    const url = parseUrl(request);
    const { pathname } = url;
    // Opening `/?token=<token>` from another machine signs that browser in, and drops the token from the address bar.
    if (request.method === 'GET' && pathname === '/' && isControlToken(url.searchParams.get('token'), controlToken)) {
      return response.writeHead(303, { Location: '/', 'Set-Cookie': controlCookie(controlToken), 'Cache-Control': 'no-store', ...SECURITY_HEADERS }).end();
    }
    if (!admitsControl(request, controlToken)) {
      throw new HttpError(401, 'This node takes requests from other machines only with its control token: open /?token=<token> once, or send it as a bearer token');
    }
    assertOwnPage(request, pathname);
    if (request.method === 'GET' && pathname === '/api/payments/export') return response.writeHead(200, csvHeaders('uswarm-payments.csv')).end(facade.paymentsCsv());
    if (request.method === 'GET' && pathname === '/api/activity/export') {
      const days = Number(url.searchParams.get('days'));
      if (!ACTIVITY_PERIODS.includes(days)) throw new HttpError(400, `days must be one of: ${ACTIVITY_PERIODS.join(', ')}`);
      return response.writeHead(200, csvHeaders(`uswarm-activity-${days}-days.csv`)).end(facade.activityCsv(days));
    }
    if (request.method === 'GET' && pathname === '/api/events') return events.add(response);
    if (request.method === 'POST' && Object.hasOwn(INFERENCE_ROUTES, pathname)) {
      return answerInference(asked => facade.infer(asked), request, response, INFERENCE_ROUTES[pathname], pathname === '/v1/messages');
    }
    if (request.method === 'POST' && pathname === '/api/starter/pull') return streamStarterPull(facade, request, response);
    if (request.method === 'GET' && Object.hasOwn(STATIC_FILES, pathname)) {
      const [file, type] = STATIC_FILES[pathname];
      const headers = {
        'Content-Type': type,
        'Cache-Control': 'no-store',
        'X-Frame-Options': 'DENY',
        ...SECURITY_HEADERS,
        ...(pathname === '/' && {
          'Content-Security-Policy': "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; object-src 'none'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
        }),
      };
      return response.writeHead(200, headers)
        .end(await readPageFile(fileURLToPath(new URL(file, APP_ROOT))));
    }
    const route = routes[`${request.method} ${pathname}`];
    if (!route) throw new HttpError(404, 'Not found');
    return sendJson(response, 200, await route(request));
  }

  const server = createServer((request, response) => {
    handle(request, response).catch(e => answerError(request, response, e));
  });
  server.on('close', () => events.close());
  return server;
}

// The key a client presents: Anthropic's SDKs send it as x-api-key, OpenAI's as a bearer token.
function presentedKey({ headers }) {
  return headers['x-api-key'] ?? headers.authorization?.match(/^Bearer (\S+)$/)?.[1];
}

// The keyed API: the inference routes and the model list, to whoever holds one of the owner's
// keys (src/server/http/api-keys.ts), and nothing else. It answers whatever host a request names, since it
// is reached through the owner's own proxy or tunnel, and takes no page's word for anything: the
// key is all that lets a request in. Every request is held to its key's limits before its body is
// read, and is then answered as the owner's own would be, except that what it says is checked
// as a stranger's is and it never pays (`NodeFacade.inferForKey`).
export function createKeyServer(facade) {
  async function handle(request, response) {
    const key = facade.apiKey(presentedKey(request));
    const { pathname } = parseUrl(request);
    if (request.method === 'GET' && pathname === '/v1/models') {
      facade.admitKeyRate(key);
      return sendJson(response, 200, (speaksAnthropic(request, pathname) ? anthropic : openai).modelList(facade.modelsFor(key)));
    }
    if (request.method !== 'POST' || !Object.hasOwn(INFERENCE_ROUTES, pathname)) throw new HttpError(404, 'Not found');
    facade.admitKey(key);
    return answerInference(asked => facade.inferForKey(key, asked), request, response, INFERENCE_ROUTES[pathname], pathname === '/v1/messages');
  }

  return createServer((request, response) => {
    handle(request, response).catch(e => answerError(request, response, e));
  });
}

// Answers a request that failed, in its API's own error shape, with the status that says why.
function answerError(request, response, e) {
  const status = e instanceof HttpError || e instanceof ChatError || e instanceof StarterError || e instanceof ClusterError || e instanceof ApiKeyError || e instanceof TransferError || e instanceof ManagedEngineError || e instanceof PipelineEnvError || e instanceof FeatureUnavailableError ? (e as { status: number }).status
    : e instanceof InvalidSettingsError || e instanceof GroupError || e instanceof InvalidRequestError ? 400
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
  const pathname = typeof request.url === 'string' && URL.canParse(request.url, 'http://localhost')
    ? new URL(request.url, 'http://localhost').pathname : '';
  const details = e instanceof InvalidSettingsError ? { errors: e.errors } : e instanceof ChatError ? e.details : {};
  if (speaksAnthropic(request, pathname)) return sendJson(response, status, anthropic.errorBody(status, message, details));
  sendJson(response, status, openai.errorBody(status, message, details));
}
