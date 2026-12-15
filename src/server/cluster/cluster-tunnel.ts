// The only way into a helper's rpc-server from the network. llama.cpp's rpc-server has no
// authentication at all, so it listens on loopback only, and a helper puts this tunnel on the
// network interface its owner chose. Each connection must first answer a fresh random
// challenge with an HMAC keyed by a token that the main node sent over the owners' signed,
// encrypted peer link; only then is it joined to rpc-server. The main node runs the other end
// on its own loopback, which is what llama-server is pointed at. The bytes that follow are not
// encrypted: the network still has to be one the owner trusts.
import { createHmac, randomBytes, timingSafeEqual } from 'node:crypto';
import { once } from 'node:events';
import { connect, createServer } from 'node:net';
import type { AddressInfo, Socket } from 'node:net';
import { UswarmError } from '../core/uswarm-error.ts';
import { log } from '../core/logger.ts';

export const CHALLENGE_BYTES = 32;
const ANSWER_BYTES = 32; // an HMAC-SHA256
// Keeps an answer for this tunnel from passing for anything else keyed by the same token.
const CONTEXT = 'sidecar-cluster-tunnel-v1\n';
const AUTH_TIMEOUT_MS = 10_000;
const MAX_TUNNEL_CONNECTIONS = 64;
// Unauthenticated handshaking sockets are capped separately so LAN attackers cannot starve active tunnels.
const MAX_UNAUTH_CONNECTIONS = 16;
const LOOPBACK = '127.0.0.1';

class TunnelClosedError extends UswarmError {
  static code = 'tunnel_closed' as const;
}

const answerTo = (token, challenge) => createHmac('sha256', Buffer.from(token, 'hex')).update(CONTEXT).update(challenge).digest();

// Resolves to the next `size` bytes of `socket`, leaving the rest for whoever reads it next.
function readExactly(socket: Socket, size: number): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const attempt = () => {
      const bytes = socket.read(size);
      if (bytes === null) return;
      if (bytes.length < size) {
        done();
        return reject(new TunnelClosedError('The connection ended before the handshake completed'));
      }
      done();
      resolve(bytes);
    };
    const closed = () => {
      done();
      reject(new TunnelClosedError('The connection closed during the handshake'));
    };
    const done = () => {
      socket.off('readable', attempt);
      socket.off('end', closed);
      socket.off('close', closed);
    };
    socket.on('readable', attempt);
    socket.on('end', closed);
    socket.on('close', closed);
    attempt();
  });
}

// When either socket ends or fails, both are closed.
function bind(a, b) {
  a.on('close', () => b.destroy());
  b.on('close', () => a.destroy());
}

const join = (a, b) => a.pipe(b).pipe(a);

// One end of a connection failed. The other is closed by `join`; what happened is logged
// unless it was only the far side going away, which is how every connection ends.
function logFailure(e) {
  if (e instanceof TunnelClosedError || ['ECONNRESET', 'EPIPE'].includes(e.code)) return;
  log.warn('[cluster] tunnel:', e.message);
}

// A TCP server that keeps track of its connections, so that closing it ends them too.
async function trackedServer(host, onConnection) {
  const sockets = new Set<Socket>();
  const track = (socket: Socket) => {
    sockets.add(socket);
    socket.on('error', logFailure);
    socket.on('close', () => sockets.delete(socket));
    return socket;
  };
  const server = createServer(socket => {
    if (sockets.size >= MAX_TUNNEL_CONNECTIONS) {
      socket.destroy();
      return;
    }
    Promise.resolve(onConnection(track(socket), track)).catch(e => {
      logFailure(e);
      socket.destroy();
    });
  });
  server.listen(0, host);
  await once(server, 'listening');
  return {
    port: (server.address() as AddressInfo).port,
    async close() {
      const closed = new Promise(resolve => server.close(resolve));
      for (const socket of sockets) socket.destroy();
      await closed;
    },
  };
}

// The helper's end: listens on `host` and joins each connection that proves it holds `token`
// to 127.0.0.1:`targetPort`. Resolves to { address: 'host:port', close() }.
export async function listenTunnel({ host, token, targetPort, authTimeoutMs = AUTH_TIMEOUT_MS }) {
  const handshaking = new Set();
  const server = await trackedServer(host, async (socket, track) => {
    if (handshaking.size >= MAX_UNAUTH_CONNECTIONS) {
      socket.destroy();
      return;
    }
    handshaking.add(socket);
    // Hard wall-clock deadline so trickling 1 byte at a time cannot stretch the auth window.
    const authTimer = setTimeout(() => socket.destroy(), authTimeoutMs);
    authTimer.unref();
    const finishAuth = () => {
      clearTimeout(authTimer);
      handshaking.delete(socket);
    };
    socket.once('close', finishAuth);
    const challenge = randomBytes(CHALLENGE_BYTES);
    socket.write(challenge);
    try {
      const answer = await readExactly(socket, ANSWER_BYTES);
      if (!timingSafeEqual(answer, answerTo(token, challenge))) return socket.destroy();
    } catch (e) {
      socket.destroy();
      return logFailure(e);
    } finally {
      finishAuth();
    }
    if (socket.destroyed) return;
    const target = track(connect(targetPort, LOOPBACK));
    bind(socket, target);
    join(socket, target);
  });
  const address = host.includes(':') ? `[${host}]:${server.port}` : `${host}:${server.port}`;
  return { address, close: server.close };
}

// The main node's end: listens on loopback and carries each connection to the helper's
// tunnel at `address`, answering its challenge with `token`. Resolves to { port, close() }.
export async function openTunnel({ address, token, authTimeoutMs = AUTH_TIMEOUT_MS }) {
  const { hostname, port } = new URL(`tcp://${address}`);
  const host = hostname.replace(/^\[|\]$/g, '');
  return trackedServer(LOOPBACK, async (local, track) => {
    const remote = track(connect(Number(port), host));
    const authTimer = setTimeout(() => remote.destroy(), authTimeoutMs);
    authTimer.unref();
    remote.once('close', () => clearTimeout(authTimer));
    bind(local, remote);
    try {
      remote.write(answerTo(token, await readExactly(remote, CHALLENGE_BYTES)));
    } catch (e) {
      remote.destroy();
      return logFailure(e);
    } finally {
      clearTimeout(authTimer);
    }
    if (local.destroyed || remote.destroyed) return;
    join(local, remote);
  });
}
