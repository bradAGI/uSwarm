// Remote control of the owner's own paired machines (`own_machines`) over an authenticated
// secondary iroh QUIC stream ("RC01").
//
// Security invariants:
// - Strictly limited to peers mutually listed in `own_machines` (paired by HMAC code); never
//   friends, private groups, or public peers.
// - Controlled node must also have `allow_own_control` enabled (default true).
// - Only `/api/*` and `/v1/*` paths are forwarded; `/api/remote/*` is never chained, and
//   host-desktop-only actions (`/api/pick-path`, `/api/models/reveal`, `/api/external-link`)
//   are refused remotely.
// - Streaming responses (SSE `/api/events`, `/api/starter/pull`, `/v1/chat/completions`) are
//   forwarded chunk-by-chunk and cancelled cleanly when either side disconnects.
import { request as httpRequest } from 'node:http';
import type { IncomingMessage, ServerResponse } from 'node:http';

import { log } from '../core/logger.ts';
import { HttpError } from './http-error.ts';
import {
  OP_CLOSE,
  OP_ERROR,
  OP_FORWARD,
  OP_INFO,
  OP_OK,
  OP_OPEN,
  readIrohFrame,
  writeIrohChunked,
  writeIrohFrame,
} from '../pipeline/pipeline-wire.ts';

export const REMOTE_CONTROL_MAGIC = Buffer.from('RC01', 'ascii');

const ALLOWED_METHODS = new Set(['GET', 'POST', 'PUT', 'DELETE']);
const SAFE_RESPONSE_HEADERS = new Set(['content-type', 'content-disposition', 'cache-control']);
// Routes that act on this machine's own desktop (its file picker, its file manager, its browser),
// which a paired machine must never drive.
const LOCAL_ONLY_PATHS = new Set(['/api/dialog/pick', '/api/models/reveal', '/api/external-link']);
const MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024;
const STREAM_OPEN_TIMEOUT_MS = 8_000;
const PEER_ID_RE = /^[0-9a-f]{32}$/i;

export interface RemoteTarget {
  peerId: string;
  targetPath: string;
}

// Parses `/api/remote/<peerId>/<rest>` into `{ peerId, targetPath }`, or returns null if the path
// is not a remote-control proxy path. Throws HttpError on malformed peer id or disallowed target.
export function parseRemoteControlPath(url: URL): RemoteTarget | null {
  const prefix = '/api/remote/';
  if (!url.pathname.startsWith(prefix)) return null;
  const rest = url.pathname.slice(prefix.length);
  const slash = rest.indexOf('/');
  if (slash <= 0) throw new HttpError(400, 'invalid_url', 'Remote control path must include a peer id and target route');
  const peerId = rest.slice(0, slash).toLowerCase();
  if (!PEER_ID_RE.test(peerId)) throw new HttpError(400, 'invalid_url', 'Invalid remote peer id');
  const pathname = rest.slice(slash);
  assertAllowedRemotePath(pathname);
  return { peerId, targetPath: `${pathname}${url.search}` };
}

function assertAllowedRemotePath(pathname: string) {
  if (!pathname || pathname.includes('\0') || pathname.includes('..') || pathname.includes('//')) {
    throw new HttpError(400, 'invalid_url', 'Invalid remote path');
  }
  if (pathname.startsWith('/api/remote/') || pathname === '/api/remote') {
    throw new HttpError(403, 'cluster_refused', 'Remote control cannot be chained through another node');
  }
  if (!pathname.startsWith('/api/') && !pathname.startsWith('/v1/')) {
    throw new HttpError(403, 'cluster_refused', 'Remote control may only access /api/* and /v1/* routes');
  }
  if (LOCAL_ONLY_PATHS.has(pathname)) {
    throw new HttpError(403, 'cluster_refused', 'This action is only available directly on the machine');
  }
}

async function readBody(request: IncomingMessage): Promise<Buffer> {
  if (request.method === 'GET' || request.method === 'DELETE') return Buffer.alloc(0);
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const chunk of request) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    total += buf.length;
    if (total > MAX_REQUEST_BODY_BYTES) {
      throw new HttpError(413, 'payload_too_large', 'Remote request body is too large');
    }
    chunks.push(buf);
  }
  return chunks.length ? Buffer.concat(chunks) : Buffer.alloc(0);
}

// Target side: registers the "RC01" secondary stream handler on `network`, authenticating that
// `peerId` is in `own_machines` and `allow_own_control` is enabled, then forwarding the request
// locally to this node's own loopback HTTP server and streaming the answer back.
export function registerRemoteControlHost({
  network,
  settings,
  localPort,
  controlToken = null,
}: {
  network: any;
  settings: any;
  localPort: () => number;
  controlToken?: string | null;
}) {
  network.handleStream(REMOTE_CONTROL_MAGIC, async (peerId: string, stream: any) => {
    const fail = async (status: number, error: string) => {
      await writeIrohFrame(stream.send, OP_ERROR, { status, error }).catch(() => {});
      await stream.send.finish?.().catch(() => {});
    };

    const own: string[] = settings.get('own_machines') ?? [];
    if (!own.includes(peerId)) {
      await fail(403, 'Remote control is allowed only from your own paired devices');
      return;
    }
    if (settings.get('allow_own_control') === false) {
      await fail(403, 'Remote control from paired devices is turned off on this machine');
      return;
    }

    let reqFrame: any;
    try {
      reqFrame = await readIrohFrame(stream.recv);
    } catch {
      return;
    }
    if (reqFrame.op !== OP_OPEN) {
      await fail(400, 'Expected remote control open frame');
      return;
    }

    const method = String(reqFrame.meta?.method || '').toUpperCase();
    const rawPath = String(reqFrame.meta?.path || '');
    if (!ALLOWED_METHODS.has(method) || !rawPath.startsWith('/')) {
      await fail(400, 'Invalid remote control request');
      return;
    }

    let parsedPath: URL;
    try {
      parsedPath = new URL(rawPath, 'http://localhost');
      assertAllowedRemotePath(parsedPath.pathname);
    } catch (err) {
      await fail(err instanceof HttpError ? err.status : 400, err instanceof Error ? err.message : 'Invalid remote path');
      return;
    }

    const port = localPort();
    if (!port) {
      await fail(503, 'Target HTTP server is not ready');
      return;
    }

    const headers: Record<string, string> = {
      host: `localhost:${port}`,
      origin: `http://localhost:${port}`,
    };
    if (typeof reqFrame.meta?.content_type === 'string' && reqFrame.meta.content_type) {
      headers['content-type'] = reqFrame.meta.content_type;
    }
    if (reqFrame.payload?.length) {
      headers['content-length'] = String(reqFrame.payload.length);
    }
    if (controlToken) {
      headers.authorization = `Bearer ${controlToken}`;
    }

    let aborted = false;
    const localReq = httpRequest({
      hostname: '127.0.0.1',
      port,
      method,
      path: `${parsedPath.pathname}${parsedPath.search}`,
      headers,
    });

    const cancelLocal = () => {
      if (aborted) return;
      aborted = true;
      localReq.destroy();
    };

    // Watch for the controller closing the stream (e.g. closing an SSE EventSource) so we tear
    // down the local HTTP request immediately instead of leaking a state-stream subscriber.
    const watchCancel = (async () => {
      try {
        for (;;) {
          const ctrl = await readIrohFrame(stream.recv);
          if (ctrl.op === OP_CLOSE) { cancelLocal(); break; }
        }
      } catch {
        cancelLocal();
      }
    })();

    try {
      await new Promise<void>((resolve, reject) => {
        localReq.once('error', err => {
          if (aborted) resolve();
          else reject(err);
        });
        localReq.once('response', localRes => {
          (async () => {
            const outHeaders: Record<string, string> = {};
            for (const key of SAFE_RESPONSE_HEADERS) {
              const val = localRes.headers[key];
              if (typeof val === 'string' && val) outHeaders[key] = val;
            }
            await writeIrohFrame(stream.send, OP_INFO, {
              status: localRes.statusCode ?? 200,
              headers: outHeaders,
            });
            for await (const chunk of localRes) {
              if (aborted) break;
              const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
              if (buf.length) await writeIrohFrame(stream.send, OP_FORWARD, {}, buf);
            }
            if (!aborted) {
              await writeIrohFrame(stream.send, OP_OK, {});
              await stream.send.finish?.().catch(() => {});
            }
            resolve();
          })().catch(err => {
            cancelLocal();
            reject(err);
          });
        });
        if (reqFrame.payload?.length) localReq.end(reqFrame.payload);
        else localReq.end();
      });
    } catch (err) {
      if (!aborted) {
        log.warn(`[remote-control] local dispatch ${method} ${parsedPath.pathname} failed: ${err instanceof Error ? err.message : err}`);
        await fail(502, 'Could not complete remote request');
      }
    } finally {
      cancelLocal();
      stream.recv.stop?.(0n)?.catch?.(() => {});
      await watchCancel.catch(() => {});
    }
  });
}

// Controller side: proxies an authorized browser request for `/api/remote/<peerId>/...` over
// an authenticated "RC01" iroh QUIC stream to the paired peer, streaming SSE or JSON back.
export async function proxyRemoteControlRequest({
  network,
  settings,
  target,
  request,
  response,
}: {
  network: any;
  settings: any;
  target: RemoteTarget;
  request: IncomingMessage;
  response: ServerResponse;
}) {
  const own: string[] = settings.get('own_machines') ?? [];
  if (!own.includes(target.peerId)) {
    throw new HttpError(403, 'cluster_refused', 'Remote control is allowed only for your own paired devices');
  }
  const method = (request.method ?? 'GET').toUpperCase();
  if (!ALLOWED_METHODS.has(method)) {
    throw new HttpError(405, 'invalid_request', 'Method not allowed');
  }
  const body = await readBody(request);
  const contentType = typeof request.headers['content-type'] === 'string' ? request.headers['content-type'] : '';

  let qStream: any;
  try {
    qStream = await Promise.race([
      network.openStreamTo(target.peerId),
      new Promise((_, reject) => {
        const timer = setTimeout(() => reject(new Error('Timed out connecting to paired device')), STREAM_OPEN_TIMEOUT_MS);
        timer.unref?.();
      }),
    ]);
  } catch (err) {
    throw new HttpError(502, 'upstream_failed', err instanceof Error ? err.message : 'Paired device is not reachable');
  }

  let clientClosed = false;
  const closeStream = () => {
    if (clientClosed) return;
    clientClosed = true;
    writeIrohFrame(qStream.send, OP_CLOSE, {}).catch(() => {});
    qStream.send.reset?.(0n)?.catch?.(() => {});
    qStream.recv.stop?.(0n)?.catch?.(() => {});
  };
  response.once('close', closeStream);

  try {
    await writeIrohChunked(qStream.send, REMOTE_CONTROL_MAGIC);
    await writeIrohFrame(qStream.send, OP_OPEN, {
      method,
      path: target.targetPath,
      ...(contentType ? { content_type: contentType } : {}),
    }, body.length ? body : null);

    let headSent = false;
    for (;;) {
      let frame: any;
      try {
        frame = await readIrohFrame(qStream.recv);
      } catch (err) {
        if (clientClosed || response.destroyed) break;
        if (!headSent) {
          throw new HttpError(502, 'upstream_failed', 'Paired device closed the connection');
        }
        break;
      }

      if (frame.op === OP_ERROR) {
        const status = Number(frame.meta?.status) || 502;
        const msg = String(frame.meta?.error || 'Paired device refused the request');
        if (!headSent) {
          throw new HttpError(status >= 400 && status < 600 ? status : 502, status === 403 ? 'cluster_refused' : 'upstream_failed', msg);
        }
        break;
      }

      if (frame.op === OP_INFO && !headSent) {
        headSent = true;
        const status = Number(frame.meta?.status) || 200;
        const headers: Record<string, string> = {};
        if (frame.meta?.headers && typeof frame.meta.headers === 'object') {
          for (const key of SAFE_RESPONSE_HEADERS) {
            const val = frame.meta.headers[key];
            if (typeof val === 'string' && val) headers[key] = val;
          }
        }
        if (headers['content-type']?.includes('text/event-stream')) {
          headers['cache-control'] = 'no-cache';
          headers.connection = 'keep-alive';
        }
        response.writeHead(status, headers);
        response.flushHeaders?.();
        continue;
      }

      if (frame.op === OP_FORWARD) {
        if (!headSent) {
          headSent = true;
          response.writeHead(200);
        }
        if (frame.payload?.length && !response.writableEnded && !response.destroyed) {
          response.write(frame.payload);
        }
        continue;
      }

      if (frame.op === OP_OK) {
        if (!headSent) {
          headSent = true;
          response.writeHead(200);
        }
        if (!response.writableEnded && !response.destroyed) response.end();
        break;
      }
    }
  } finally {
    response.off('close', closeStream);
    closeStream();
    if (!response.writableEnded && !response.destroyed && response.headersSent) {
      response.end();
    }
  }
}
