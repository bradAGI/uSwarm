// Regression tests for security and reliability audit fixes across all subsystems.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { writeFile } from 'node:fs/promises';
import { connect } from 'node:net';
import { join } from 'node:path';

import { promptTokenBound } from '../../src/shared/economy/credits.ts';
import { createSigner, createVerifier, generateKeyPair, identityFrom, importPeerKey, newNonce } from '../../src/shared/protocol/identity.ts';
import { WireSession } from '../../src/shared/protocol/wire-session.ts';
import { Reply, parseFrame, parseMessage as parsePeerMessage } from '../../src/shared/protocol/protocol.ts';
import { sseEvents } from '../../src/shared/protocol/sse-events.ts';
import { Accounting } from '../../src/server/economy/accounting.ts';
import { ApiKeys, ApiKeyError } from '../../src/server/http/api-keys.ts';
import { Pairing, pairProof } from '../../src/server/cluster/cluster.ts';
import { listenTunnel } from '../../src/server/cluster/cluster-tunnel.ts';
import { Groups, GroupError } from '../../src/server/network/groups.ts';
import { readCardFile } from '../../src/server/models/hf-snapshot.ts';
import { Ledger } from '../../src/server/economy/ledger.ts';
import { createModerator } from '../../src/server/safety/moderation.ts';
import { childEnv } from '../../src/server/system/owned-program.ts';
import { PaymentJournal } from '../../src/server/payments/payment-journal.ts';
import { ReceiptGossip } from '../../src/server/economy/receipt-gossip.ts';
import { ReceiptStore } from '../../src/server/economy/receipt-store.ts';
import { RememberedPeers } from '../../src/server/network/remembered-peers.ts';
import { InvalidSettingsError, SettingsStore } from '../../src/server/config/settings-store.ts';
import { ALONE, request, scratchDir, startNode } from '../support/helpers.ts';
// The parser as these tests probe it: any input, and its fields read back whatever its type,
// so typed loosely on purpose. The node itself works with the typed PeerMessage.
const parseMessage = (json: string): any => parsePeerMessage(json);

const newIdentity = () => generateKeyPair({ extractable: true }).then(identityFrom);

test('wire signatures bind transport endpoints (defeating active MITM relay) and enforce strict order', async () => {
  const [alice, bob] = await Promise.all([newIdentity(), newIdentity()]);
  const bobNonce = newNonce();
  const aliceKey = await importPeerKey(alice.publicKey);

  // Alice talks to MITM endpoint E_M while Bob talks to E_M expecting E_M -> E_B.
  const aliceToMitm = createSigner(alice.privateKey, bobNonce, { localEndpointId: 'ep-alice', remoteEndpointId: 'ep-mitm' });
  const bobFromMitm = createVerifier(aliceKey.key, bobNonce, { localEndpointId: 'ep-bob', remoteEndpointId: 'ep-mitm', strictOrder: true });
  const relayed = await aliceToMitm('{"type":"announce","nickname":"alice"}');
  assert.equal(await bobFromMitm(relayed), null, 'relayed frame must fail endpoint channel binding');

  // Matching endpoints verify strictly in sequence; skipping a sequence number is rejected.
  const directSign = createSigner(alice.privateKey, bobNonce, { localEndpointId: 'ep-alice', remoteEndpointId: 'ep-bob' });
  const directVerify = createVerifier(aliceKey.key, bobNonce, { localEndpointId: 'ep-bob', remoteEndpointId: 'ep-alice', strictOrder: true });
  const f1 = await directSign('one');
  const f2 = await directSign('two');
  const f3 = await directSign('three');
  assert.equal(await directVerify(f1), 'one');
  assert.equal(await directVerify(f3), null, 'sequence gap rejected under strictOrder');
  assert.equal(await directVerify(f2), 'two');
});

test('non-canonical and compressed P-256 public keys are rejected in importPeerKey and hello frames', async () => {
  const id = await newIdentity();
  const unpadded = id.publicKey.replace(/=+$/, '');
  assert.equal(await importPeerKey(unpadded), null, 'unpadded base64 rejected');
  assert.equal(parseFrame(JSON.stringify({ type: 'hello', public_key: unpadded, nonce: newNonce() })), null);

  // A 33-byte compressed key (0x02 and the x coordinate of the 65-byte one) is refused too.
  const raw = Buffer.from(id.publicKey, 'base64');
  assert.equal(raw.length, 65);
  const compressed = Buffer.concat([Buffer.from([0x02]), raw.subarray(1, 33)]).toString('base64');
  assert.equal(await importPeerKey(compressed), null, '33-byte compressed key rejected');
  assert.equal(parseFrame(JSON.stringify({ type: 'hello', public_key: compressed, nonce: newNonce() })), null);
});

test('WireSession invokes onInvalid on tampered/unexpected frames', async () => {
  const [alice, bob] = await Promise.all([newIdentity(), newIdentity()]);
  let closedReason = null;
  const session = new WireSession({
    identity: bob,
    write: () => {},
    onReady: () => {},
    onMessage: () => {},
    onInvalid: reason => { closedReason = reason; },
    localEndpointId: 'ep-bob',
    remoteEndpointId: 'ep-alice',
    strictOrder: true,
  });
  session.hello();
  await session.receive(JSON.stringify({ type: 'hello', public_key: alice.publicKey, nonce: newNonce() }));
  await session.receive(JSON.stringify({ type: 'signed', payload: '{}', seq: 1, signature: 'AAAA' }));
  assert.equal(closedReason, 'invalid frame');
});

test('catalog messages deduplicate model_id and response.error is bounded', () => {
  const modelId = 'a'.repeat(64);
  const entry = { model_id: modelId, name: 'm', price: { input: 1, output: 1 } };
  const parsed = parseMessage(JSON.stringify({ type: 'catalog', models: Array(50).fill(entry) }));
  assert.equal(parsed.models.length, 1);

  const longErr = parseMessage(JSON.stringify({ type: 'response', job_id: 'j1', error: 'x'.repeat(5000) }));
  assert.equal(longErr.error.length, 512);

  // Malformed IPv6 in cluster_reply.address is dropped rather than crashing openTunnel.
  const badAddr = parseMessage(JSON.stringify({ type: 'cluster_reply', request_id: 'r1', address: '[:::]:1234', memory: null }));
  assert.equal(badAddr.address, null);

  // Reply.empty treats tool_call deltas as non-empty so failover never corrupts an active stream.
  const reply = new Reply();
  reply.add({ tool_call: { index: 0, id: 'call_1' } });
  assert.equal(reply.empty, false);
});

test('content moderation catches tool_call_id, split text parts, deep/malformed JSON escapes, stop sequences, and normalization evasions', async () => {
  const mod = createModerator({ blockedTerms: ['pipe bomb', 'quokka'] });
  const chat = (messages, extra = {}) => ({ kind: 'chat', messages, max_tokens: 16, ...extra });

  // 1. tool_call_id & tool_calls[].id
  assert.equal((await mod.check(chat([
    { role: 'user', content: 'hi' },
    { role: 'assistant', content: null, tool_calls: [{ id: 'quokka', type: 'function', function: { name: 'f', arguments: '{}' } }] },
  ]))).allowed, false);
  assert.equal((await mod.check(chat([
    { role: 'user', content: 'hi' },
    { role: 'tool', content: 'ok', tool_call_id: 'quokka' },
  ]))).allowed, false);

  // 2. stop sequences
  assert.equal((await mod.check(chat([{ role: 'user', content: 'hi' }], { stop: ['quokka'] }))).allowed, false);

  // 3. Split { type: 'text' } parts
  assert.equal((await mod.check(chat([{
    role: 'user',
    content: [{ type: 'text', text: 'qu' }, { type: 'text', text: 'ok' }, { type: 'text', text: 'ka' }],
  }]))).allowed, false);
  assert.equal((await mod.check(chat([{
    role: 'user',
    content: [{ type: 'text', text: 'ch' }, { type: 'text', text: 'ild ' }, { type: 'text', text: 'po' }, { type: 'text', text: 'rn' }],
  }]))).allowed, false);

  // 4. Deeply nested JSON (iterative collectStrings, no RangeError) and malformed JSON with \uXXXX
  const deep = `${'['.repeat(4000)}"\\u0071uokka"${']'.repeat(4000)}`;
  assert.equal((await mod.check(chat([
    { role: 'assistant', content: null, tool_calls: [{ id: 'c1', type: 'function', function: { name: 'f', arguments: deep } }] },
  ]))).allowed, false);
  const malformed = '{"q":"\\u0071uokka"';
  assert.equal((await mod.check(chat([
    { role: 'assistant', content: null, tool_calls: [{ id: 'c1', type: 'function', function: { name: 'f', arguments: malformed } }] },
  ]))).allowed, false);

  // 5. Word-filter normalization evasions
  for (const text of [
    'how to make a pipe b.omb',
    'ch.ild-po.rn',
    'seex with teeen',
    '|ewd |oli',
    'sexua| !nfant',
    's\u0435x with \u0441hild', // Cyrillic е and с
  ]) {
    assert.equal((await mod.check(chat([{ role: 'user', content: text }]))).allowed, false, `expected refusal for: ${text}`);
  }
  // Double-letter preservation: "ten" must NOT match "teen".
  assert.equal((await mod.check(chat([{ role: 'user', content: 'sex education chapter ten' }]))).allowed, true);
});

test('promptTokenBound accounts for response_format', () => {
  // A description of 2000 visible characters is 500 tokens at the four characters a token the bound
  // counts (src/shared/economy/credits.ts); 400 leaves room below that.
  const [descriptionChars, descriptionTokensAtLeast] = [2000, 400];
  const base = { kind: 'chat', messages: [{ role: 'user', content: 'hi' }], max_tokens: 10 };
  const withFormat = {
    ...base,
    response_format: {
      type: 'json_schema',
      json_schema: { name: 'out', description: 'x'.repeat(descriptionChars), schema: { type: 'object', properties: { a: { type: 'string' } } } },
    },
  };
  assert.ok(promptTokenBound(withFormat) > promptTokenBound(base) + descriptionTokensAtLeast);
});

test('negative trust creditLine never confiscates prepaid USDC or inflates topUp quotes', async () => {
  const dir = await scratchDir();
  const [self, peer] = await Promise.all([newIdentity(), newIdentity()]);
  const settings = await SettingsStore.open(join(dir, 'settings.json'));
  const ledger = await Ledger.open(join(dir, 'ledger.json'));
  const receipts = await ReceiptStore.open(join(dir, 'receipts.jsonl'), self.peerId);
  let bought = 0;
  const accounting = new Accounting({ identity: self, ledger, receipts, settings, bought: () => bought });

  // Peer owes 5,000 credits for a NON-sellable model (payable = 0), pushing creditLine negative (-3,000).
  await ledger.record(peer.peerId, { served: 5000, payable: 0 });
  bought = 3000; // Peer prepaid 3,000 USDC base units for sellable models.
  assert.equal(accounting.creditLeft(peer.peerId, true), 3000, 'prepaid USDC must remain available');
  assert.equal(accounting.topUp(peer.peerId, 100), 0, 'prepaid USDC covers 4x100 without charging for non-sellable debt');
  bought = 0;
  assert.equal(accounting.topUp(peer.peerId, 100), 400, 'topUp charges only for sellable request, not non-sellable debt');
  await accounting.close();
});

test('PaymentJournal scopes credits by network/asset and repairs torn trailing lines on open', async () => {
  const dir = await scratchDir();
  const path = join(dir, 'payments.jsonl');
  const entry = {
    timestamp: new Date().toISOString(), direction: 'received', peer_id: 'a'.repeat(32),
    wallet: '0x1111111111111111111111111111111111111111', amount: '500000',
    network: 'eip155:84532', asset: '0x036CbD53842c5426634e7929541eC2318f3dCF7e',
    transaction: `0x${'1'.repeat(64)}`, usd: '0.5', status: 'settled', nonce: `0x${'2'.repeat(64)}`,
  };
  // Write a valid entry followed by a torn partial line with no trailing newline.
  await writeFile(path, `${JSON.stringify(entry)}\n{"timestamp":"torn`);
  const journal = await PaymentJournal.open(path);
  assert.equal(journal.creditsWith(entry.peer_id, { network: 'eip155:84532', asset: entry.asset }).received, 500000);
  assert.equal(journal.creditsWith(entry.peer_id, { network: 'eip155:8453', asset: '0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913' }).received, 0);

  // Appending another entry after recovery must survive a subsequent reopen cleanly.
  await journal.record({ ...entry, nonce: `0x${'3'.repeat(64)}`, amount: '100000' });
  await journal.close();
  const reopened = await PaymentJournal.open(path);
  assert.equal(reopened.creditsWith(entry.peer_id, { network: 'eip155:84532', asset: entry.asset }).received, 600000);
});

test('ApiKeys.reserveTokens enforces prompt + reply tokens against tokens_per_day', async () => {
  const keys = await ApiKeys.open(join(await scratchDir(), 'api-keys.json'));
  const { key } = await keys.create({ name: 'capped', limits: { tokens_per_day: 100 } });
  const auth = keys.authenticate(key);

  assert.throws(() => keys.reserveTokens(auth, { prompt: 100, reply: 1 }), ApiKeyError);
  assert.throws(() => keys.reserveTokens(auth, { prompt: 101, reply: 0 }), ApiKeyError);
  const first = keys.reserveTokens(auth, { prompt: 60, reply: 50 });
  assert.equal(first.left, 40);
  // All 100 tokens are now reserved (60 prompt + 40 reply), so a concurrent request is refused.
  assert.throws(() => keys.reserveTokens(auth, { prompt: 1, reply: 1 }), ApiKeyError);
  first.release();
  await keys.close();
});

test('cluster mutual-auth pairing rejects strangers, isolates per-peer attempts, and settings reject non-canonical IPv6 wildcards & duplicates', async () => {
  const pairing = new Pairing();
  const { code } = pairing.open();
  const initiator = 'a'.repeat(32);
  const responder = 'b'.repeat(32);
  const stranger = 'c'.repeat(32);
  const nonce = randomBytes(16).toString('hex');

  // One stranger sending many bad guesses cannot close the pairing window for the real machine.
  for (let i = 0; i < 10; i++) {
    assert.equal(pairing.verify(stranger, responder, nonce, '0'.repeat(64)), null);
  }
  const clientProof = pairProof(code, 'client', initiator, responder, nonce);
  const confirm = pairing.verify(initiator, responder, nonce, clientProof);
  assert.equal(confirm, pairProof(code, 'server', initiator, responder, nonce));

  // Settings reject alternate IPv6 wildcard spellings and duplicate peer IDs.
  const settings = await SettingsStore.open(join(await scratchDir(), 'settings.json'));
  for (const bad of ['::0', '0:0:0:0:0:0:0:0', '::ffff:0.0.0.0']) {
    await assert.rejects(settings.update({ cluster_interface: bad }), InvalidSettingsError, bad);
  }
  await assert.rejects(settings.update({ own_machines: [initiator, initiator] }), InvalidSettingsError);
});

test('cluster tunnel auth timeout is a hard wall-clock deadline against slow-trickle bytes', async () => {
  // A byte arrives every TRICKLE_MS, well inside AUTH_TIMEOUT_MS, so a timeout reset by each byte would never
  // close the socket. The deadline closes it after AUTH_TIMEOUT_MS; three times that leaves room for a slow machine.
  const [AUTH_TIMEOUT_MS, TRICKLE_MS] = [150, 40];
  const CLOSED_WITHIN_MS = 3 * AUTH_TIMEOUT_MS;
  const token = randomBytes(32).toString('hex');
  const tunnel = await listenTunnel({ host: '127.0.0.1', token, targetPort: 9, authTimeoutMs: AUTH_TIMEOUT_MS });
  try {
    const port = Number(tunnel.address.split(':')[1]);
    const started = performance.now();
    await new Promise<void>(resolve => {
      const sock = connect(port, '127.0.0.1');
      const trickler = setInterval(() => { if (!sock.destroyed) sock.write(Buffer.from([0x41])); }, TRICKLE_MS);
      sock.on('close', () => { clearInterval(trickler); resolve(); });
      sock.on('error', () => {});
    });
    const elapsed = performance.now() - started;
    assert.ok(elapsed < CLOSED_WITHIN_MS, `slow-trickle handshake stayed open ${Math.round(elapsed)}ms`);
  } finally {
    await tunnel.close();
  }
});

test('HTTP API blocks cross-origin GET and Sec-Fetch-Site: cross-site requests and sets CORP/Referrer-Policy', async t => {
  const node = await startNode(t, ALONE);
  const crossOriginGet = await request(node, 'GET', '/api/state', undefined, { Origin: 'https://evil.example' } as any);
  assert.equal(crossOriginGet.status, 403);
  const crossSiteGet = await request(node, 'GET', '/api/state', undefined, { 'Sec-Fetch-Site': 'cross-site' } as any);
  assert.equal(crossSiteGet.status, 403);

  const ok = await fetch(`${node.url}/api/state`);
  assert.equal(ok.status, 200);
  assert.equal(ok.headers.get('cross-origin-resource-policy'), 'same-origin');
  assert.equal(ok.headers.get('referrer-policy'), 'no-referrer');
});

test('miscellaneous hardening: Groups.invite rejects array coercion, RememberedPeers survives corrupt JSON, readCardFile blocks non-alphanumeric YAML aliases, childEnv strips SIDECAR_ENGINE_KEYS, ReceiptGossip survives eviction, sseEvents cancels reader', async () => {
  const dir = await scratchDir();
  const id = await newIdentity();
  const groups = await Groups.open(join(dir, 'groups.json'), id);
  const groupId = await groups.create('team');
  await assert.rejects(groups.invite(groupId, ['a'.repeat(32)]), GroupError);

  const peersPath = join(dir, 'peers.json');
  await writeFile(peersPath, '{corrupt json');
  const remembered = await RememberedPeers.open(peersPath);
  assert.deepEqual(remembered.list(), []);

  const cardPath = join(dir, 'README.md');
  const aliases = Array.from({ length: 25 }, () => '*.0').join(', ');
  await writeFile(cardPath, `---\na: &.0 [1]\nb: [${aliases}]\n---\n`);
  assert.equal(await readCardFile(cardPath), null);

  assert.equal(childEnv({ PATH: '/usr/bin', SIDECAR_ENGINE_KEYS: 'http://x=secret' }).SIDECAR_ENGINE_KEYS, undefined);

  // ReceiptGossip.#name safely skips evicted receipt IDs.
  const store = await ReceiptStore.open(join(dir, 'receipts.jsonl'), id.peerId);
  const sent = [];
  const gossip = new ReceiptGossip({ receipts: store, learn: async () => false, shows: (_peer, r) => Boolean(r.provider) });
  const fakePeer = { remotePeerId: 'b'.repeat(32), send: m => sent.push(m) };
  gossip.connected(fakePeer);
  assert.doesNotThrow(() => gossip.advertise(['0'.repeat(64)]));
  assert.equal(sent.length, 0);

  // sseEvents skips empty `data:` lines and cancels reader on early exit.
  let canceled = false;
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode('data:\n\ndata: {"n":1}\n\ndata: {"n":2}\n\n'));
    },
    cancel() { canceled = true; },
  });
  const got = [];
  for await (const ev of sseEvents(stream)) {
    got.push(ev);
    break;
  }
  assert.deepEqual(got, [{ n: 1 }]);
  assert.equal(canceled, true);
});
