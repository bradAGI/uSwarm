import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import type { AddressInfo } from 'node:net';
import { networkInterfaces, tmpdir } from 'node:os';
import { join } from 'node:path';
import { admitsControl, CONTROL_COOKIE, isLoopbackAddress, loadOrCreateControlToken } from '../../../src/server/http/control-access.ts';
import { createHttpServer } from '../../../src/server/http/http-server.ts';

const TOKEN = 'a'.repeat(43);
const asked = (remoteAddress, headers = {}) => ({ socket: { remoteAddress }, headers }) as any;

test('isLoopbackAddress knows this machine from the rest', () => {
  for (const address of ['127.0.0.1', '127.8.9.10', '::1', '[::1]', '::ffff:127.0.0.1', 'localhost', 'LOCALHOST']) assert.equal(isLoopbackAddress(address), true, address);
  for (const address of ['0.0.0.0', '::', '192.168.1.5', '172.17.0.1', '::ffff:10.0.0.1', '127.0.0.1.evil', '', undefined]) assert.equal(isLoopbackAddress(address), false, String(address));
});

test('admitsControl lets in this machine, and others only with the token', () => {
  assert.equal(admitsControl(asked('10.0.0.2'), null), true, 'no token: listening on loopback alone');
  assert.equal(admitsControl(asked('127.0.0.1'), TOKEN), true);
  assert.equal(admitsControl(asked('::ffff:127.0.0.1'), TOKEN), true);
  assert.equal(admitsControl(asked('10.0.0.2'), TOKEN), false);
  assert.equal(admitsControl(asked('10.0.0.2', { authorization: `Bearer ${TOKEN}` }), TOKEN), true);
  assert.equal(admitsControl(asked('10.0.0.2', { authorization: `Bearer ${TOKEN}x` }), TOKEN), false);
  assert.equal(admitsControl(asked('10.0.0.2', { authorization: 'Bearer unused' }), TOKEN), false);
  assert.equal(admitsControl(asked('10.0.0.2', { 'x-api-key': TOKEN }), TOKEN), true);
  assert.equal(admitsControl(asked('10.0.0.2', { cookie: `theme=dark; ${CONTROL_COOKIE}=${TOKEN}` }), TOKEN), true);
  assert.equal(admitsControl(asked('10.0.0.2', { cookie: `other_${CONTROL_COOKIE}=${TOKEN}` }), TOKEN), false);
});

test('loadOrCreateControlToken makes a token once, readable by its owner alone, and keeps it', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'uswarm-control-'));
  try {
    const path = join(dir, 'control-token');
    const token = await loadOrCreateControlToken(path);
    assert.match(token, /^[A-Za-z0-9_-]{43}$/);
    assert.equal(await loadOrCreateControlToken(path), token);
    assert.equal((await readFile(path, 'utf8')).trim(), token);
    if (process.platform !== 'win32') assert.equal((await stat(path)).mode & 0o777, 0o600);
    await writeFile(path, 'short\n');
    assert.notEqual(await loadOrCreateControlToken(path), 'short', 'a token too short to be safe is replaced');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

// A request from another machine is made here from this machine's own network address.
const lanAddress = Object.values(networkInterfaces()).flat().find(i => i && i.family === 'IPv4' && !i.internal)?.address;

test('a node listening beyond loopback asks other machines for the token', { skip: !lanAddress && 'no network address to call from' }, async () => {
  const server = createHttpServer({ on() {}, off() {}, state: () => ({ ok: true }) }, { controlToken: TOKEN });
  await new Promise<void>(r => server.listen(0, '0.0.0.0', r));
  try {
    const base = `http://${lanAddress}:${(server.address() as AddressInfo).port}`;
    assert.equal((await fetch(`${base}/api/state`)).status, 401);
    assert.equal((await fetch(`${base}/api/state`, { headers: { host: 'localhost' } })).status, 401, 'naming localhost is not enough');
    assert.equal((await fetch(`${base}/?token=wrong`, { redirect: 'manual' })).status, 401);

    const signIn = await fetch(`${base}/?token=${TOKEN}`, { redirect: 'manual' });
    assert.equal(signIn.status, 303);
    assert.equal(signIn.headers.get('location'), '/');
    const cookie = signIn.headers.get('set-cookie');
    assert.match(cookie, /HttpOnly/);
    assert.match(cookie, /SameSite=Strict/);
    assert.deepEqual(await (await fetch(`${base}/api/state`, { headers: { cookie: cookie.split(';')[0] } })).json(), { ok: true });
    assert.equal((await fetch(`${base}/api/state`, { headers: { authorization: `Bearer ${TOKEN}` } })).status, 200);

    // This machine needs no token, and is still held to the Host check.
    const local = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    assert.equal((await fetch(`${local}/api/state`)).status, 200);
  } finally {
    await new Promise(r => server.close(r));
  }
});
