// One shared SSE broadcaster per HTTP server (`GET /api/events`): coalesces bursts, serializes
// state once for all connected pages, enforces a client cap, and drops stalled clients before
// memory builds up. The state goes out as unnamed events (`data:` alone), which the page reads;
// each typed event of the node (src/server/facade/node-events.ts) goes out at once as a named
// event (`event: peer.connected`), which a browser's `onmessage` never sees.
import type { ServerResponse } from 'node:http';

import { NODE_EVENTS } from '../facade/node-events.ts';
import { HttpError } from './http-error.ts';
import { EVENT_STREAM_HEADERS } from './send-json.ts';
import { log } from '../core/logger.ts';

const MAX_SSE_CLIENTS = 32;
const MAX_SSE_BACKLOG_BYTES = 2 * 1024 * 1024;
const SSE_COALESCE_MS = 50;

export function createStateStream(facade) {
  const clients = new Set<ServerResponse>();
  let timer = null;

  const flush = () => {
    timer = null;
    if (!clients.size) return;
    let payload;
    try {
      payload = `data: ${JSON.stringify(facade.state())}\n\n`;
    } catch (e) {
      log.error('[http] could not serialize state:', e);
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
  const typed = NODE_EVENTS.map(name => [name, event => {
    if (!clients.size) return;
    const payload = `event: ${name}\ndata: ${JSON.stringify(event)}\n\n`;
    for (const res of clients) if (!res.destroyed && !res.writableEnded) res.write(payload);
  }] as const);
  for (const [name, listener] of typed) facade.on(name, listener);

  return {
    add(response: ServerResponse) {
      if (clients.size >= MAX_SSE_CLIENTS) throw new HttpError(503, 'too_many_streams', 'Too many open event streams');
      response.writeHead(200, { ...EVENT_STREAM_HEADERS, 'X-Content-Type-Options': 'nosniff' });
      response.write(`data: ${JSON.stringify(facade.state())}\n\n`);
      clients.add(response);
      response.on('close', () => clients.delete(response));
    },
    close() {
      if (timer) clearTimeout(timer);
      timer = null;
      facade.off('changed', schedule);
      for (const [name, listener] of typed) facade.off(name, listener);
      clients.clear();
    },
  };
}
