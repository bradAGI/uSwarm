// The Starter tag: a first model through an Ollama already on this device. Each body is read,
// which is what keeps another website from posting here.
import { StarterError } from '../../engines/starter.ts';
import { HttpError } from '../http-error.ts';
import { readJson } from '../read-json.ts';
import { EVENT_STREAM_HEADERS } from '../send-json.ts';
import type { Routes } from './route.ts';

// Reports the download of a starter model as server-sent events: its progress as it moves,
// then how it ended, as { outcome } or { error }. `share` in the request says whether the
// model is to be offered to peers once it is there. Nothing is sent before the first progress,
// so a download that cannot begin is answered with an ordinary error status. A client that
// hangs up cancels its download.
async function streamStarterPull(facade, request, response) {
  const { model, share } = await readJson(request);
  if (share !== undefined && typeof share !== 'boolean') throw new HttpError(400, 'invalid_request', 'share must be true or false');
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

export const starterRoutes = (facade): Routes => ({
  'GET /api/starter': () => facade.starterStatus(),
  'POST /api/starter/start': async request => {
    await readJson(request);
    return facade.startStarterEngine();
  },
  'POST /api/starter/cancel': async request => {
    await readJson(request);
    facade.cancelStarterPull();
    return facade.starterStatus();
  },
  'POST /api/starter/pull': (request, response) => streamStarterPull(facade, request, response),
});
