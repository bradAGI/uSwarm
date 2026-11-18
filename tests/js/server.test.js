import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, stat } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { generateKeyPair, identityFrom } from '../../lib/identity.js';
import { WireSession } from '../../lib/peer-wire.js';
import { loadOrCreateIdentity } from '../../server/identity-store.js';
import { Ledger } from '../../server/ledger.js';

const scratchDir = () => mkdtemp(join(tmpdir(), 'sidecar-test-'));
const newIdentity = () => generateKeyPair().then(identityFrom);

// Two sessions joined back to back, as the two ends of one connection.
async function connect(identityA, identityB, tap = frame => frame) {
  const inbox = { a: [], b: [] };
  const ready = { a: Promise.withResolvers(), b: Promise.withResolvers() };
  let a, b;
  a = new WireSession({ identity: identityA, write: frame => b.receive(tap(frame)), onReady: ready.a.resolve, onMessage: m => inbox.a.push(m) });
  b = new WireSession({ identity: identityB, write: frame => a.receive(frame), onReady: ready.b.resolve, onMessage: m => inbox.b.push(m) });
  return { a, b, inbox, ready };
}

test('two sessions learn each other\'s key-derived id and deliver messages in order', async () => {
  const [alice, bob] = await Promise.all([newIdentity(), newIdentity()]);
  const { a, b, inbox, ready } = await connect(alice, bob);
  a.hello();
  b.hello();
  await Promise.all([ready.a.promise, ready.b.promise]);
  assert.equal(a.remotePeerId, bob.peerId);
  assert.equal(b.remotePeerId, alice.peerId);

  a.send({ type: 'interested' });
  a.send({ type: 'request', job_id: 'j1', model_id: 'm', messages: [{ role: 'user', content: 'hi' }], max_tokens: 4 });
  await a.send({ type: 'not_interested' });
  await b.receive('{}');
  assert.deepEqual(inbox.b.map(m => m.type), ['interested', 'request', 'not_interested']);
});

test('nothing is sent or accepted before the hello, and altered frames are dropped', async () => {
  const [alice, bob] = await Promise.all([newIdentity(), newIdentity()]);
  let tamper = false;
  const { a, b, inbox, ready } = await connect(alice, bob, frame =>
    tamper ? frame.replace('interested', 'unchoke') : frame);

  await a.send({ type: 'interested' });
  await b.receive(JSON.stringify({ type: 'signed', payload: '{"type":"interested"}', seq: 1, signature: 'AAAA' }));
  assert.deepEqual(inbox.b, []);

  a.hello();
  b.hello();
  await Promise.all([ready.a.promise, ready.b.promise]);
  tamper = true;
  await a.send({ type: 'interested' });
  await b.receive('{}');
  assert.deepEqual(inbox.b, []);
  tamper = false;
  await a.send({ type: 'choke' });
  await b.receive('{}');
  assert.deepEqual(inbox.b, [{ type: 'choke' }]);
});

test('a session never pairs with its own key', async () => {
  const me = await newIdentity();
  const { a, b } = await connect(me, me);
  a.hello();
  b.hello();
  await a.receive('{}');
  await b.receive('{}');
  assert.equal(a.remotePeerId, null);
  assert.equal(b.remotePeerId, null);
});

test('the node keeps the same peer id across restarts, in a file only its owner can read', async () => {
  const path = join(await scratchDir(), 'identity.json');
  const first = await loadOrCreateIdentity(path);
  const second = await loadOrCreateIdentity(path);
  assert.equal(second.peerId, first.peerId);
  assert.equal(second.publicKey, first.publicKey);
  assert.equal((await stat(path)).mode & 0o777, 0o600);
});

test('the ledger survives a restart and a peer\'s balance is what it has been served, negated', async () => {
  const path = join(await scratchDir(), 'ledger.json');
  const ledger = await Ledger.open(path);
  assert.equal(ledger.balanceOf('peer-a'), 0);
  ledger.recordServed('peer-a', 10);
  ledger.recordServed('peer-b', 4);
  await ledger.recordServed('peer-a', 5);

  const reopened = await Ledger.open(path);
  assert.equal(reopened.balanceOf('peer-a'), -15);
  assert.equal(reopened.balanceOf('peer-b'), -4);
  assert.equal(reopened.totalServed(), 19);
  assert.deepEqual(JSON.parse(await readFile(path, 'utf8')), { 'peer-a': 15, 'peer-b': 4 });
});
