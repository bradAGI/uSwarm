// The connection layer on its own: real QUIC endpoints on this machine, a real local Nostr relay and a real private DHT.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash, randomBytes } from 'node:crypto';
import { EventEmitter, once } from 'node:events';
import { createServer } from 'node:net';
import type { AddressInfo } from 'node:net';
import { join as joinPath } from 'node:path';

import { EndpointAddr, EndpointTicket, SecretKey } from '@number0/iroh';
import DHT from 'bittorrent-dht';
import krpc from 'k-rpc';
import { generateSecretKey, getPublicKey } from 'nostr-tools/pure';
import WebSocket from 'ws';

import { generateKeyPair, identityFrom } from '../../../src/shared/protocol/identity.ts';
import { MAX_EXCHANGED_PEERS } from '../../../src/shared/protocol/protocol.ts';
import { PUBLIC_CHANNEL, announcedAddress, announcer, joinBulletin } from '../../../src/server/network/discovery.ts';
import { RememberedPeers } from '../../../src/server/network/remembered-peers.ts';
import { MAX_INTRODUCTIONS_PER_PEER, connectionOver, joinSwarm } from '../../../src/server/network/swarm.ts';
import { createLogger, runWithLogger } from '../../../src/server/core/logger.ts';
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
  irohRelays?: string[];
  relayOnly?: boolean;
  identity?: any;
  admits?: (peerId: string) => boolean;
  mayIntroduce?: (peerId: string, otherPeerId: string) => boolean;
}

// A member of the swarm that records what the layer above would see. It uses no iroh relay unless
// given one, and only the discovery it is given. `toldOf` holds the id of every peer another
// introduced to it in a `peers` message, in the order they came. `port` is the UDP port it
// listens on, as it logs it, so that a test can dial it directly whatever it announces.
async function join(t, { nostrRelays = [], dhtBootstrap = [], irohRelays = [], relayOnly = false, identity: given, admits, mayIntroduce }: JoinOptions = {}) {
  const identity = given ?? await newIdentity();
  const path = joinPath(await scratchDir(), 'peers.json');
  const member: EventEmitter & { lost?: number } = new EventEmitter();
  const links = new Set<any>();
  const met = new Set(); // the id of every peer that ever authenticated
  const inbox = [];
  const toldOf = [];
  const lines = [];
  const logger = createLogger({ write: line => { lines.push(line); process.stderr.write(line); } });
  const remembered = await RememberedPeers.open(path);
  const swarm = await runWithLogger(logger, () => joinSwarm({
    identity,
    nostrRelays,
    dhtBootstrap,
    irohRelays,
    relayOnly,
    remembered,
    admits,
    mayIntroduce,
    // Asked about every peer a `peers` message names, before it is dialed.
    refuses: peerId => { member.emit('changed', toldOf.push(peerId)); return false; },
    onPeer: link => member.emit('changed', links.add(link), met.add(link.remotePeerId)),
    onMessage: (link, message) => member.emit('changed', inbox.push({ from: link.remotePeerId, message })),
    onPathChanged: () => member.emit('changed'),
    onPeerGone: link => member.emit('changed', links.delete(link), member.lost++),
  }));
  let leaving = null;
  const leave = () => (leaving ??= swarm.leave());
  t.after(leave);
  // What the member would dial after a restart; complete once it has left.
  const rememberedNow = async () => (await RememberedPeers.open(path)).list();
  const port = Number(lines.join('').match(/listening for peers on UDP \S*?:(\d+)/)[1]);
  return Object.assign(member, { identity, links, met, inbox, toldOf, lost: 0, leave, remembered: rememberedNow, port, address: () => swarm.address(), reach: ticket => swarm.reach(ticket) });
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
    const deadline = Date.now() + 5_000;
    while (!link.connection() && Date.now() < deadline) await new Promise(r => setTimeout(r, 25));
    const connection = link.connection();
    assert.ok(connection, 'expected a selected path on direct link');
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

// Relay-only mode (`privacy_relay_only`, passed to joinSwarm as `relayOnly`) needs an iroh relay.
// No iroh relay runs in these tests (`iroh-relay` is not installed, and @number0/iroh serves none),
// so the relay-only nodes are given one that refuses every connection: they never have a relay
// path, and what they tell others shows only that no direct address is in it.
const NO_IROH_RELAY = 'http://127.0.0.1:9/';

// An address of `member` that only a test could know: its endpoint id and the port it listens on,
// on this machine. A relay-only member announces neither, so this is how a peer reaches it here.
const directTicket = member => EndpointTicket.fromAddr(
  new EndpointAddr(EndpointTicket.fromString(member.address()).endpointAddr().id(), null, [`127.0.0.1:${member.port}`]),
).toString();

// Every announcement on the public channel that reaches `relayUrl`, read and opened as another
// node reads it (`announcedAddress`), as the endpoint address it carries.
function announcementsOn(t, relayUrl) {
  const heard: EventEmitter & { addresses?: any[] } = new EventEmitter();
  heard.addresses = [];
  const socket = new WebSocket(relayUrl);
  t.after(() => socket.close());
  socket.on('open', () => socket.send(JSON.stringify(['REQ', 'watch', { kinds: [30078], '#d': [PUBLIC_CHANNEL.tag] }])));
  socket.on('message', async data => {
    const [type, , event] = JSON.parse(String(data));
    if (type !== 'EVENT') return;
    const address = await announcedAddress(event, PUBLIC_CHANNEL, null);
    if (address) heard.emit('changed', heard.addresses.push(EndpointTicket.fromString(address).endpointAddr()));
  });
  return heard as EventEmitter & { addresses: any[] };
}

test('a relay-only node announces on Nostr no direct address, though it can be reached at one, where the same node without the setting announces where it listens', { timeout: TIMEOUT_MS }, async t => {
  const [relayHidden, relayOpen] = [await startRelay(t), await startRelay(t)];
  const [heardHidden, heardOpen] = [announcementsOn(t, relayHidden.url), announcementsOn(t, relayOpen.url)];
  const [hidden, open] = await Promise.all([
    join(t, { nostrRelays: [relayHidden.url], irohRelays: [NO_IROH_RELAY], relayOnly: true }),
    join(t, { nostrRelays: [relayOpen.url], irohRelays: [NO_IROH_RELAY] }),
  ]);
  // Without the setting, the announcement says where the node listens.
  await when(heardOpen, () => heardOpen.addresses.some(addr => addr.directAddresses().some(direct => direct.endsWith(`:${open.port}`))));

  // The relay-only node has direct addresses all the same: a peer that dials one reaches it, directly.
  const visitor = await join(t);
  assert.ok(visitor.reach(directTicket(hidden)));
  await linked(visitor, hidden);
  assert.equal(linkTo(visitor, hidden).connection().kind, 'direct');

  // Yet none of them is in anything it announced, nor in the address its owner would hand on.
  await when(heardHidden, () => heardHidden.addresses.length > 0);
  for (const addr of heardHidden.addresses) {
    assert.deepEqual(addr.directAddresses(), []);
    assert.ok([null, NO_IROH_RELAY].includes(addr.relayUrl()), `announced relay ${addr.relayUrl()}`);
  }
  assert.deepEqual(EndpointTicket.fromString(hidden.address()).endpointAddr().directAddresses(), []);
  assert.ok(EndpointTicket.fromString(open.address()).endpointAddr().directAddresses().length > 0);
});

// A DHT node of this test's own, which records every query it is sent and every port announced to it.
async function watchedDht(t) {
  const watched: EventEmitter & { queries?: string[]; announced?: string[]; entry?: string } = new EventEmitter();
  watched.queries = [];
  watched.announced = []; // info hashes, in hex
  const rpc = krpc({ bootstrap: [] });
  rpc.on('query', query => watched.emit('changed', watched.queries.push(String(query.q))));
  const dht = new DHT({ krpc: rpc, bootstrap: false });
  dht.on('announce', (peer, infoHash) => watched.emit('changed', watched.announced.push(Buffer.from(infoHash).toString('hex'))));
  t.after(() => new Promise(resolve => dht.destroy(resolve)));
  dht.listen(0, '127.0.0.1');
  await once(dht, 'listening');
  watched.entry = `127.0.0.1:${dht.address().port}`;
  return watched as EventEmitter & { queries: string[]; announced: string[]; entry: string };
}

test('a relay-only node sends the Mainline DHT nothing, where the same node without the setting announces itself there', { timeout: TIMEOUT_MS }, async t => {
  // The key nodes announce under on the public channel (`topicOf` in src/server/network/dht.ts).
  const topic = createHash('sha1').update(PUBLIC_CHANNEL.tag).digest('hex');
  const [dhtHidden, dhtOpen] = [await watchedDht(t), await watchedDht(t)];
  await Promise.all([
    join(t, { dhtBootstrap: [dhtHidden.entry], irohRelays: [NO_IROH_RELAY], relayOnly: true }),
    join(t, { dhtBootstrap: [dhtOpen.entry], irohRelays: [NO_IROH_RELAY] }),
  ]);
  await when(dhtOpen, () => dhtOpen.announced.includes(topic));
  assert.ok(dhtOpen.queries.includes('announce_peer'));
  // Both joined at the same moment, and the relay-only node has not so much as asked its entry point for other nodes.
  assert.deepEqual(dhtHidden.queries, []);
  assert.deepEqual(dhtHidden.announced, []);
});

test('a relay-only node passes on no direct address of its peers (with no relay path to them, it introduces them not at all), where the same node without the setting introduces them by the address they reached it from', { timeout: TIMEOUT_MS }, async t => {
  for (const relayOnly of [false, true]) {
    const hub = await join(t, { irohRelays: [NO_IROH_RELAY], relayOnly });
    const [a, b] = [await join(t), await join(t)];
    a.reach(directTicket(hub));
    await Promise.all([linked(a, hub), linked(hub, a)]);
    b.reach(directTicket(hub));
    await Promise.all([linked(b, hub), linked(hub, b)]);
    if (!relayOnly) {
      // Each hears of the other, and reaches it directly at the address the hub passed on.
      await Promise.all([when(a, () => a.toldOf.includes(b.identity.peerId)), when(b, () => b.toldOf.includes(a.identity.peerId))]);
      await Promise.all([linked(a, b), linked(b, a)]);
      assert.ok([linkTo(a, b).foundBy, linkTo(b, a).foundBy].includes('exchange'));
    } else {
      // An introduction is sent as a peer authenticates, before anything else on the same stream, so
      // once a later message from the hub has arrived, any introduction would have been read first.
      for (const member of [a, b]) linkTo(hub, member).send({ type: 'announce', nickname: 'after any introduction' });
      await Promise.all([a, b].map(member => when(member, () => member.inbox.some(({ message }) => message.nickname === 'after any introduction'))));
      // The hub knows each only by a direct path, and passes on none: neither is introduced to the other.
      assert.deepEqual([a.toldOf, b.toldOf], [[], []]);
      assert.ok(!linkTo(a, b) && !linkTo(b, a));
    }
    await Promise.all([hub, a, b].map(member => member.leave()));
  }
});
