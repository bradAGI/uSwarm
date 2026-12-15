// The connection layer on its own: real QUIC endpoints on this machine, a real local Nostr relay and a real private DHT.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { EventEmitter, once } from 'node:events';
import { createServer } from 'node:net';
import type { AddressInfo } from 'node:net';
import { join as joinPath } from 'node:path';

import { EndpointAddr, EndpointTicket, SecretKey } from '@number0/iroh';
import { generateSecretKey, getPublicKey } from 'nostr-tools/pure';

import { generateKeyPair, identityFrom } from '../../../src/shared/protocol/identity.ts';
import { MAX_EXCHANGED_PEERS } from '../../../src/shared/protocol/protocol.ts';
import { PUBLIC_CHANNEL, announcer, joinBulletin } from '../../../src/server/network/discovery.ts';
import { RememberedPeers } from '../../../src/server/network/remembered-peers.ts';
import { MAX_INTRODUCTIONS_PER_PEER, connectionOver, joinSwarm } from '../../../src/server/network/swarm.ts';
import { freePort, scratchDir, startDht, startRelay } from '../../support/helpers.ts';

const TIMEOUT_MS = 120_000;
// Joining at the same moment is a race, so it is run more than once.
const ROUNDS = 5;
const LARGE_TEXT = 'x'.repeat(1_500_000);

const newIdentity = async () => identityFrom(await generateKeyPair({ extractable: true }));

// A place on the public channel under a fresh Nostr key, announcing what `address()` returns.
function publicPlace(address) {
  const secretKey = generateSecretKey();
  return { channel: PUBLIC_CHANNEL, self: getPublicKey(secretKey), announcement: announcer(secretKey, PUBLIC_CHANNEL, address) };
}

interface JoinOptions {
  nostrRelays?: string[];
  dhtBootstrap?: string[];
  identity?: any;
  admits?: (peerId: string) => boolean;
  mayIntroduce?: (peerId: string, otherPeerId: string) => boolean;
}

// A member of the swarm that records what the layer above would see. It uses no iroh relay, and only the discovery it is given.
async function join(t, { nostrRelays = [], dhtBootstrap = [], identity: given, admits, mayIntroduce }: JoinOptions = {}) {
  const identity = given ?? await newIdentity();
  const path = joinPath(await scratchDir(), 'peers.json');
  const member: EventEmitter & { lost?: number } = new EventEmitter();
  const links = new Set<any>();
  const met = new Set(); // the id of every peer that ever authenticated
  const inbox = [];
  const swarm = await joinSwarm({
    identity,
    nostrRelays,
    dhtBootstrap,
    irohRelays: [],
    remembered: await RememberedPeers.open(path),
    admits,
    mayIntroduce,
    onPeer: link => member.emit('changed', links.add(link), met.add(link.remotePeerId)),
    onMessage: (link, message) => member.emit('changed', inbox.push({ from: link.remotePeerId, message })),
    onPathChanged: () => member.emit('changed'),
    onPeerGone: link => member.emit('changed', links.delete(link), member.lost++),
  });
  let leaving = null;
  const leave = () => (leaving ??= swarm.leave());
  t.after(leave);
  // What the member would dial after a restart; complete once it has left.
  const remembered = async () => (await RememberedPeers.open(path)).list();
  return Object.assign(member, { identity, links, met, inbox, lost: 0, leave, remembered });
}

async function when(member, accept) {
  while (!accept()) await once(member, 'changed');
}

const linkTo = (member, other) => [...member.links].find(link => link.remotePeerId === other.identity.peerId);
const linked = (member, ...others) => when(member, () => others.every(other => linkTo(member, other)));
const peerIds = members => members.map(member => member.identity.peerId).sort();

// Where a member that is alone on `relay` can be reached, as a passer-by that connected to it learned.
async function introductionTo(t, relay) {
  const witness = await join(t, { nostrRelays: [relay] });
  await when(witness, () => witness.links.size > 0);
  await witness.leave();
  const [introduction] = await witness.remembered();
  return introduction;
}

// An address nobody answers at, for a peer that does not exist.
const nobody = () => ({
  peer_id: randomBytes(16).toString('hex'),
  address: EndpointTicket.fromAddr(new EndpointAddr(SecretKey.generate().public(), null, ['127.0.0.1:9'])).toString(),
});

test('nodes that join at the same moment get one link each way round, carry large messages, and notice a leaver', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  for (let round = 0; round < ROUNDS; round++) {
    const started = performance.now();
    const [a, b] = await Promise.all([join(t, { nostrRelays: [relay.url] }), join(t, { nostrRelays: [relay.url] })]);
    await Promise.all([a, b].map(member => when(member, () => member.links.size > 0)));
    if (round === 0) t.diagnostic(`first contact through a Nostr relay: ${Math.round(performance.now() - started)} ms`);

    // Each asks the other, so a link that only one end believes in would lose a message.
    const request = from => ({ type: 'request', job_id: `job-${round}`, model_id: 'model', price: { input: 1, output: 4 }, nonce: `nonce-${round}`, request: { kind: 'chat', messages: [{ role: 'user', content: `${from}${LARGE_TEXT}` }], max_tokens: 1 } });
    for (const [from, to] of [[a, b], [b, a]]) {
      [...from.links][0].send(request(from.identity.peerId));
      await when(to, () => to.inbox.length > 0);
      assert.deepEqual(to.inbox, [{ from: from.identity.peerId, message: request(from.identity.peerId) }]);
    }
    assert.deepEqual([a, b].map(member => [...member.links].map(link => link.remotePeerId)), [[b.identity.peerId], [a.identity.peerId]]);

    const left = a.leave();
    await when(b, () => b.links.size === 0);
    await Promise.all([left, b.leave()]);
  }
});

// A path as the binding reports one (`PathSnapshot` in @number0/iroh's index.d.ts): a relay path's
// address is the relay's URL, a direct one's the peer's ip:port.
const path = (remoteAddr, isSelected) => {
  const isRelay = remoteAddr.startsWith('http');
  return { id: remoteAddr, isSelected, remoteAddr, isIp: !isRelay, isRelay, rttMs: 1, stats: {} };
};

test('a connection is direct or relayed by the one path its traffic takes, whatever else stays open beside it', () => {
  const relay = 'https://use1-1.relay.n0.iroh-canary.iroh.link./';
  // A connection opened through a relay starts there, before a direct path is found.
  assert.deepEqual(connectionOver([path(relay, true)]), { kind: 'relayed', relay, address: null });
  assert.deepEqual(connectionOver([path(relay, true), path('192.168.0.68:53635', false)]), { kind: 'relayed', relay, address: null });
  // Once it is, iroh keeps the relay open as a fallback, and the traffic goes direct.
  assert.deepEqual(connectionOver([path(relay, false), path('192.168.0.68:53635', true), path('73.60.252.193:55514', false)]), { kind: 'direct', relay: null, address: '192.168.0.68:53635' });
  assert.deepEqual(connectionOver([path('[::1]:63652', true)]), { kind: 'direct', relay: null, address: '[::1]:63652' });
  assert.equal(connectionOver([path(relay, false)]), null);
  assert.equal(connectionOver([]), null);
});

test('a link says where its traffic goes: to an address the peer is remembered at, when the two reach each other directly', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  const [a, b] = await Promise.all([join(t, { nostrRelays: [relay.url] }), join(t, { nostrRelays: [relay.url] })]);
  await Promise.all([linked(a, b), linked(b, a)]);
  for (const link of [linkTo(a, b), linkTo(b, a)]) {
    const connection = link.connection();
    assert.deepEqual([connection.kind, connection.relay], ['direct', null]);
    assert.ok(EndpointTicket.fromString(link.address()).endpointAddr().directAddresses().includes(connection.address), `reached at ${connection.address}`);
  }
});

test('a node that leaves while a relay has yet to answer its connection leaves quietly', { timeout: TIMEOUT_MS }, async t => {
  // A server that takes the connection and never speaks: the WebSocket handshake stays open.
  const reached = new EventEmitter();
  const silent = createServer(socket => {
    socket.resume();
    reached.emit('socket', socket);
  }).listen(0, '127.0.0.1');
  t.after(() => silent.close());
  await once(silent, 'listening');
  const bulletin = joinBulletin({ relays: [`ws://127.0.0.1:${(silent.address() as AddressInfo).port}`], places: () => [publicPlace(() => 'an address')], onAddress() {} });
  const [socket] = await once(reached, 'socket');
  // An error nobody listens for would end the process, and with it this test.
  bulletin.stop();
  await once(socket, 'close');
});

test('a node hears of the others, never of itself, through a relay that came up after it started, beside a relay that never answers', { timeout: TIMEOUT_MS }, async t => {
  const [port, deadPort] = [await freePort(), await freePort()];
  const relays = [`ws://127.0.0.1:${deadPort}`, `ws://127.0.0.1:${port}`];
  const heard = new EventEmitter();
  const members = ['a', 'b'].map(name => {
    const seen = [];
    const place = publicPlace(() => `address of ${name}`);
    const bulletin = joinBulletin({ relays, places: () => [place], onAddress: address => heard.emit('address', seen.push(address)), refreshMs: 200 });
    t.after(() => bulletin.stop());
    bulletin.announce();
    return { seen };
  });

  await startRelay(t, port);
  while (members.some(member => member.seen.length === 0)) await once(heard, 'address');
  assert.deepEqual(members.map(member => [...new Set(member.seen)]), [['address of b'], ['address of a']]);
});

test('two fresh nodes find each other through the DHT alone', { timeout: TIMEOUT_MS }, async t => {
  const dhtBootstrap = await startDht(t);
  const a = await join(t, { dhtBootstrap });
  const started = performance.now();
  const b = await join(t, { dhtBootstrap });
  await Promise.all([linked(a, b), linked(b, a)]);
  t.diagnostic(`first contact through the DHT: ${Math.round(performance.now() - started)} ms`);
  assert.ok([linkTo(a, b).foundBy, linkTo(b, a).foundBy].includes('dht'));
});

test('an address a peer passes on is neither remembered nor passed on until the peer it names has authenticated there', { timeout: TIMEOUT_MS }, async t => {
  const [relay, relayC, relayHonest] = [await startRelay(t), await startRelay(t), await startRelay(t)];
  const [a, b, c, honest] = await Promise.all([relay, relay, relayC, relayHonest].map(({ url }) => join(t, { nostrRelays: [url] })));
  const [toC, toHonest] = [await introductionTo(t, relayC.url), await introductionTo(t, relayHonest.url)];
  await Promise.all([linked(a, b), linked(b, a)]);

  // A real address under a false name, something that is no address, and then an honest introduction.
  linkTo(a, b).send({ type: 'peers', peers: [{ peer_id: 'f'.repeat(32), address: toC.address }, { peer_id: toC.peer_id, address: 'not an address' }] });
  linkTo(a, b).send({ type: 'peers', peers: [toHonest] });
  await linked(b, honest);
  assert.equal(linkTo(b, honest).foundBy, 'exchange');

  // A newcomer hears from B of the peers B has verified, and of nobody else.
  const newcomer = await join(t, { nostrRelays: [relay.url] });
  await linked(newcomer, a, b, honest);
  for (const member of [b, newcomer]) assert.ok(!member.met.has(c.identity.peerId), member === b ? 'B heard of C' : 'the newcomer heard of C');

  await Promise.all([b.leave(), newcomer.leave()]);
  assert.deepEqual((await b.remembered()).map(peer => peer.peer_id).sort(), peerIds([a, honest, newcomer]));
  assert.deepEqual((await newcomer.remembered()).map(peer => peer.peer_id).sort(), peerIds([a, b, honest]));
});

test('one peer can start only so many dials: per message, and over the life of its link', { timeout: TIMEOUT_MS }, async t => {
  const [relay, relayC, relayD] = [await startRelay(t), await startRelay(t), await startRelay(t)];
  const [a, b, other, c, d] = await Promise.all([relay, relay, relay, relayC, relayD].map(({ url }) => join(t, { nostrRelays: [url] })));
  const [toC, toD] = [await introductionTo(t, relayC.url), await introductionTo(t, relayD.url)];
  await Promise.all([linked(a, b), linked(b, a, other), linked(other, b)]);

  // C comes after as many addresses as one message may carry, and again after as many as one peer may have dialed.
  const full = () => Array.from({ length: MAX_EXCHANGED_PEERS }, nobody);
  linkTo(a, b).send({ type: 'peers', peers: [...full(), toC] });
  for (let sent = MAX_EXCHANGED_PEERS; sent < MAX_INTRODUCTIONS_PER_PEER; sent += MAX_EXCHANGED_PEERS) linkTo(a, b).send({ type: 'peers', peers: full() });
  linkTo(a, b).send({ type: 'peers', peers: [toC] });
  linkTo(a, b).send({ type: 'announce', nickname: 'done' });
  await when(b, () => b.inbox.some(({ message }) => message.nickname === 'done'));

  // Another peer's introductions still count, so the limit is each peer's own. D is dialed after C would have been.
  linkTo(other, b).send({ type: 'peers', peers: [toD] });
  await linked(b, d);
  assert.ok(!b.met.has(c.identity.peerId));
  linkTo(other, b).send({ type: 'peers', peers: [toC] });
  await linked(b, c);
});

test('losing the Nostr relay breaks no connection, and a node that joins afterwards still finds the others', { timeout: TIMEOUT_MS }, async t => {
  const [relay, dhtBootstrap] = [await startRelay(t), await startDht(t)];
  const discovery = { nostrRelays: [relay.url], dhtBootstrap };
  const [a, b] = await Promise.all([join(t, discovery), join(t, discovery)]);
  await Promise.all([linked(a, b), linked(b, a)]);

  await relay.stop();
  const started = performance.now();
  const late = await join(t, discovery);
  await Promise.all([linked(late, a, b), linked(a, late), linked(b, late)]);
  t.diagnostic(`first contact with the relay gone: ${Math.round(performance.now() - started)} ms, by ${[a, b].map(member => linkTo(late, member).foundBy).join(' and ')}`);
  assert.deepEqual([a.lost, b.lost], [0, 0]);
  assert.ok([a, b].every(member => ['dht', 'exchange', 'inbound'].includes(linkTo(late, member).foundBy)));
});

test('a peer the layer above does not admit is let go once it has authenticated, and peers it may not introduce to each other are not', { timeout: TIMEOUT_MS }, async t => {
  const [left, right] = [await startRelay(t), await startRelay(t)];
  const [b, c, d, stranger] = await Promise.all(Array.from({ length: 4 }, newIdentity));
  const apart = new Set([b.peerId, c.peerId]);
  const mayIntroduce = (peerId, otherPeerId) => !(apart.has(peerId) && apart.has(otherPeerId));
  // The hub is asked about a peer only once it has authenticated, so being asked about the stranger shows it got that far.
  const decisions = new EventEmitter();
  const refused = new Set();
  const admits = peerId => {
    if (peerId !== stranger.peerId) return true;
    refused.add(peerId);
    decisions.emit('changed');
    return false;
  };
  const hub = await join(t, { nostrRelays: [left.url, right.url], admits, mayIntroduce });
  // D comes to know both B and C as well, and keeps to the same rule, as every node that knows why they are apart does.
  const [memberC, memberD] = await Promise.all([join(t, { nostrRelays: [right.url], identity: c }), join(t, { nostrRelays: [right.url], identity: d, mayIntroduce })]);
  await Promise.all([linked(hub, memberC, memberD), linked(memberC, hub), linked(memberD, hub)]);

  // B hears from the hub of D, in the same message that would have named C.
  const memberB = await join(t, { nostrRelays: [left.url], identity: b });
  await Promise.all([linked(memberB, hub, memberD), linked(memberD, memberB)]);
  assert.ok([linkTo(memberB, memberD).foundBy, linkTo(memberD, memberB).foundBy].includes('exchange'));
  assert.ok(!memberB.met.has(c.peerId) && !memberC.met.has(b.peerId));

  // The outsider may never read the hub's hello: the hub closes the connection as soon as it has read the outsider's.
  const outsider = await join(t, { nostrRelays: [left.url], identity: stranger });
  await when(decisions, () => refused.has(stranger.peerId));
  await when(outsider, () => linkTo(outsider, memberB) && linkTo(outsider, memberD) && !linkTo(outsider, hub));
  assert.ok(!hub.met.has(stranger.peerId));
});
