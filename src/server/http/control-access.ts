// Who may use the page and the control API.
//
// A request from this machine (a loopback peer address) is let in as before, held only to the
// Host and origin checks in http-server.ts. A request from anywhere else, which happens only
// when the node listens beyond loopback (`--host 0.0.0.0`, as in the container image), must
// carry the node's control token. It can send it in one of three ways:
// - as `Authorization: Bearer <token>`, which is how SDKs send an API key;
// - as `x-api-key: <token>`;
// - in the `uswarm_control` cookie, which `/?token=<token>` sets for a browser.
// Without this, anyone who could reach the port could send `Host: localhost` and control the
// node or read its settings and API keys.
import { randomBytes, timingSafeEqual } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import type { IncomingMessage } from 'node:http';

import { isLoopbackAddress } from '../system/is-loopback-address.ts';

export const CONTROL_COOKIE = 'uswarm_control';

// The token kept in `path`, made on first use. The file is readable by its owner alone.
export async function loadOrCreateControlToken(path: string): Promise<string> {
  try {
    const kept = (await readFile(path, 'utf8')).trim();
    if (kept.length >= 32) return kept;
  } catch (e) {
    if (e.code !== 'ENOENT') throw e;
  }
  const token = randomBytes(32).toString('base64url');
  await writeFile(path, `${token}\n`, { mode: 0o600 });
  return token;
}

function sameToken(presented: string | undefined, token: string): boolean {
  if (typeof presented !== 'string') return false;
  const a = Buffer.from(presented);
  const b = Buffer.from(token);
  return a.length === b.length && timingSafeEqual(a, b);
}

function cookieValue(request: IncomingMessage, name: string): string | undefined {
  for (const part of (request.headers.cookie ?? '').split(';')) {
    const at = part.indexOf('=');
    if (at > 0 && part.slice(0, at).trim() === name) return part.slice(at + 1).trim();
  }
  return undefined;
}

// Whether a request passed through a reverse proxy (which connects from loopback but carries
// traffic from another machine). Treat any such request as remote so a plain reverse proxy
// in front of 127.0.0.1 can never bypass the control token.
export function hasProxyHeaders(request: IncomingMessage): boolean {
  return Boolean(request.headers['x-forwarded-for'] || request.headers.forwarded || request.headers.via);
}

// Whether `request` may use the page and the control API.
// Proxied loopback requests (`X-Forwarded-For`, `Forwarded`, `Via`) are treated as remote even
// when the socket peer is 127.0.0.1, and are refused when no token is configured.
// When `requireOnLoopback` is true, even direct loopback requests must present the token.
export function admitsControl(request: IncomingMessage, token: string | null, { requireOnLoopback = false } = {}): boolean {
  const proxied = hasProxyHeaders(request);
  if (token === null) return !proxied && !requireOnLoopback;
  if (!requireOnLoopback && !proxied && isLoopbackAddress(request.socket.remoteAddress)) return true;
  const bearer = request.headers.authorization?.match(/^Bearer (\S+)$/)?.[1];
  const apiKey = request.headers['x-api-key'];
  return sameToken(bearer, token)
    || sameToken(typeof apiKey === 'string' ? apiKey : undefined, token)
    || sameToken(cookieValue(request, CONTROL_COOKIE), token);
}

// The cookie that keeps a browser signed in after it opens `/?token=<token>`. It is never sent
// to another site, and the page's scripts cannot read it.
export function controlCookie(token: string, { secure = false } = {}): string {
  return `${CONTROL_COOKIE}=${token}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000${secure ? '; Secure' : ''}`;
}

export function isControlToken(presented: string | null, token: string | null): boolean {
  return token !== null && sameToken(presented ?? undefined, token);
}
