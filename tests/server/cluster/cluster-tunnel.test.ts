// The authenticated tunnel between a cluster's main node and a helper, over real sockets.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import { connect, createServer } from 'node:net';
import type { AddressInfo, Socket } from 'node:net';

import { CHALLENGE_BYTES, listenTunnel, openTunnel } from '../../../src/server/cluster/cluster-tunnel.ts';

const TOKEN = randomBytes(32).toString('hex');

// A real TCP service that sends back whatever it receives, standing where rpc-server would.
async function echoServer(t) {
  const sockets = new Set<Socket>();
  const server = createServer(socket => {
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
    socket.pipe(socket);
  }).listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => {
    for (const socket of sockets) socket.destroy();
    server.close();
  });
  return { port: (server.address() as AddressInfo).port, connections: () => sockets.size };
}

// Writes `bytes` through a connection to 127.0.0.1:`port` and resolves to what comes back before it closes.
async function roundTrip(port, bytes) {
  const socket = connect(port, '127.0.0.1');
  const received = [];
  socket.on('data', chunk => {
    received.push(chunk);
    if (Buffer.concat(received).length >= bytes.length) socket.end();
  });
  socket.write(bytes);
  await once(socket, 'close');
  return Buffer.concat(received);
}

test('a main node holding the token reaches the service behind a helper\'s tunnel, both ways and in order', async t => {
  const echo = await echoServer(t);
  const tunnel = await listenTunnel({ host: '127.0.0.1', token: TOKEN, targetPort: echo.port });
  t.after(() => tunnel.close());
  const local = await openTunnel({ address: tunnel.address, token: TOKEN });
  t.after(() => local.close());

  // More than one chunk's worth, so the bytes that follow the handshake are not lost or reordered.
  const payload = randomBytes(1 << 20);
  assert.ok((await roundTrip(local.port, payload)).equals(payload));
  // Each connection is authenticated on its own.
  assert.ok((await roundTrip(local.port, Buffer.from('again'))).equals(Buffer.from('again')));
});

test('without the token nothing reaches the service: a wrong token, a replayed answer and silence are all cut off', async t => {
  const echo = await echoServer(t);
  const tunnel = await listenTunnel({ host: '127.0.0.1', token: TOKEN, targetPort: echo.port, authTimeoutMs: 500 });
  t.after(() => tunnel.close());
  const [host, port] = [tunnel.address.split(':')[0], Number(tunnel.address.split(':')[1])];

  const wrong = await openTunnel({ address: tunnel.address, token: randomBytes(32).toString('hex') });
  t.after(() => wrong.close());
  assert.equal((await roundTrip(wrong.port, Buffer.from('hello'))).length, 0);

  // An answer seen on the network is worth nothing on a later connection: every challenge is fresh.
  const sniffed = connect(port, host);
  const [firstChallenge] = await once(sniffed, 'data');
  assert.equal(firstChallenge.length, CHALLENGE_BYTES);
  sniffed.destroy();
  const replay = connect(port, host);
  const [secondChallenge] = await once(replay, 'data');
  assert.ok(!secondChallenge.equals(firstChallenge));

  // A peer that says nothing is dropped once the handshake's time is up.
  await once(replay, 'close');
  assert.equal(echo.connections(), 0);
});

test('closing a tunnel drops the connections it carries and refuses new ones', async t => {
  const echo = await echoServer(t);
  const tunnel = await listenTunnel({ host: '127.0.0.1', token: TOKEN, targetPort: echo.port });
  const local = await openTunnel({ address: tunnel.address, token: TOKEN });
  t.after(() => local.close());

  const open = connect(local.port, '127.0.0.1');
  open.write('x');
  await once(open, 'data');
  assert.equal(echo.connections(), 1);
  await tunnel.close();
  await once(open, 'close');
  const [port] = tunnel.address.split(':').slice(1).map(Number);
  const refused = connect(port, '127.0.0.1');
  const [error] = await once(refused, 'error');
  assert.equal(error.code, 'ECONNREFUSED');
});
