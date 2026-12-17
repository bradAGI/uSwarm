// PeerNetwork as its owner steers it: peers blocked by hand, peers added by the address their owner
// handed on, and the peers met before that are away now. Real nodes on a local relay and a private DHT.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { EndpointAddr, EndpointTicket } from '@number0/iroh';

import { request, scratchDir, startDht, startNode, startRelay, stateWhen } from '../../support/helpers.ts';

const TIMEOUT_MS = 120_000;
const ALONE = { nostr_relays: [], dht_bootstrap: [], iroh_relays: [] };
const idOf = node => node.facade.peerId;
const peerRow = (state, peerId) => state.peers.find(peer => peer.peer_id === peerId);

test('a blocked peer is let go at once, refused when it comes back, and met again once unblocked', { timeout: TIMEOUT_MS }, async t => {
  const [relay, dht] = await Promise.all([startRelay(t), startDht(t)]);
  const swarm = { nostr_relays: [relay.url], dht_bootstrap: dht, iroh_relays: [] };
  const pestDir = await scratchDir();
  const [owner, pest, friend] = await Promise.all([
    startNode(t, { ...swarm, nickname: 'owner' }),
    startNode(t, { ...swarm, nickname: 'pest' }, pestDir),
    startNode(t, { ...swarm, nickname: 'friend' }),
  ]);
  await stateWhen(owner, state => peerRow(state, idOf(pest)) && peerRow(state, idOf(friend)));
  await stateWhen(pest, state => peerRow(state, idOf(owner)));
  const pestId = idOf(pest);

  const blocked = await request(owner, 'PUT', '/api/settings', { blocked_peers: [pestId] });
  assert.equal(blocked.status, 200, JSON.stringify(blocked.body));
  await stateWhen(owner, state => !peerRow(state, pestId));
  await stateWhen(pest, state => !peerRow(state, idOf(owner)));
  // Started again, it dials the owner where it remembers it, and finds it on the relay and the
  // DHT, and is let go each time it says who it is.
  await pest.close();
  const again = await startNode(t, { ...swarm, nickname: 'pest' }, pestDir);
  await stateWhen(owner, state => state.refused_peers > 0);
  await stateWhen(again, state => peerRow(state, idOf(friend)));
  assert.ok(!peerRow(owner.facade.state(), pestId));
  // It may see the owner for the moment before the owner's closing reaches it.
  await stateWhen(again, state => !peerRow(state, idOf(owner)));
  assert.ok(peerRow(owner.facade.state(), idOf(friend)), 'the friend stays');
  // A blocked peer is listed among those met before, never among those connected.
  assert.ok(owner.facade.state().seen_peers.some(peer => peer.peer_id === pestId));

  // A bad list is refused whole.
  assert.equal((await request(owner, 'PUT', '/api/settings', { blocked_peers: ['not a peer id'] })).status, 400);

  assert.equal((await request(owner, 'PUT', '/api/settings', { blocked_peers: [] })).status, 200);
  await stateWhen(owner, state => peerRow(state, pestId));
});

test('a peer added by the address its owner handed on connects, is remembered, and is listed as seen before once it leaves', { timeout: TIMEOUT_MS }, async t => {
  const [here, there] = await Promise.all([startNode(t, { ...ALONE, nickname: 'here' }), startNode(t, { ...ALONE, nickname: 'there' })]);
  const address = there.facade.state().swarm_address;
  assert.equal(typeof address, 'string');

  assert.equal((await request(here, 'POST', '/api/peers/add', { address: 'not an address' })).status, 400);
  assert.equal((await request(here, 'POST', '/api/peers/add', { address: idOf(there) })).status, 400, 'a peer id is no address');
  assert.equal((await request(here, 'POST', '/api/peers/add', { address: here.facade.state().swarm_address })).status, 400, 'nor is its own');
  assert.equal((await request(here, 'POST', '/api/peers/add', {})).status, 400);

  const added = await request(here, 'POST', '/api/peers/add', { address });
  assert.equal(added.status, 200, JSON.stringify(added.body));
  assert.deepEqual(added.body, { connected: true, peer_id: idOf(there) });
  const seen = await stateWhen(here, state => peerRow(state, idOf(there))?.nickname === 'there');
  assert.equal(peerRow(seen, idOf(there)).found_by, 'manual');
  // Adding it again while it is connected answers at once.
  assert.deepEqual((await request(here, 'POST', '/api/peers/add', { address })).body, { connected: true, peer_id: idOf(there) });

  const before = Date.now();
  await there.close();
  const away = await stateWhen(here, state => state.seen_peers.some(peer => peer.peer_id === idOf(there)));
  const row = away.seen_peers.find(peer => peer.peer_id === idOf(there));
  assert.equal(row.remembered, true);
  assert.equal(row.nickname, 'there');
  assert.ok(row.last_seen <= before && row.last_seen > before - TIMEOUT_MS);
});

test('a blocked peer added by its address is not admitted', { timeout: TIMEOUT_MS }, async t => {
  const there = await startNode(t, { ...ALONE, nickname: 'there' });
  const here = await startNode(t, { ...ALONE, nickname: 'here', blocked_peers: [idOf(there)] });
  const added = await request(here, 'POST', '/api/peers/add', { address: there.facade.state().swarm_address });
  assert.equal(added.status, 200);
  assert.deepEqual(added.body, { connected: false, peer_id: null });
  assert.ok(here.facade.state().refused_peers > 0);
  assert.ok(!peerRow(here.facade.state(), idOf(there)));
});

// Relay-only mode needs an iroh relay, and none runs in the tests: this one refuses every
// connection, so the node never has a relay path and is reached here only by a direct address.
const NO_IROH_RELAY = 'http://127.0.0.1:9/';

// An address of `node` only a test could know: its endpoint id, from the address it shows its owner,
// and the UDP port it logged that it listens on, on this machine.
function directAddressOf(node) {
  const id = EndpointTicket.fromString(node.facade.state().swarm_address).endpointAddr().id();
  const logged = node.facade.recentLogs({ level: 'info' }).lines.map(line => line.text).join('\n');
  const port = logged.match(/listening for peers on UDP \S*?:(\d+)/)[1];
  return EndpointTicket.fromAddr(new EndpointAddr(id, null, [`127.0.0.1:${port}`])).toString();
}

test('a relay-only node tells its peers no nickname, and shows its owner an address without a direct one, where the same node without the setting tells its nickname', { timeout: TIMEOUT_MS }, async t => {
  const visitor = await startNode(t, { ...ALONE, nickname: 'visitor' });
  for (const privacy_relay_only of [false, true]) {
    const node = await startNode(t, { ...ALONE, iroh_relays: [NO_IROH_RELAY], privacy_relay_only, nickname: 'kim' });
    const added = await request(visitor, 'POST', '/api/peers/add', { address: directAddressOf(node) });
    assert.deepEqual(added.body, { connected: true, peer_id: idOf(node) });
    // A node tells a new peer its nickname, then its catalog, then what the peer may spend there, in
    // that order on one stream: once the credit has arrived, so has whatever nickname it was told.
    const seen = await stateWhen(visitor, state => peerRow(state, idOf(node))?.credit_to_spend != null);
    assert.equal(peerRow(seen, idOf(node)).nickname, privacy_relay_only ? '' : 'kim');
    // By now the node has long known where it listens, and the address it shows its owner to hand on says so only without the setting.
    const shown = EndpointTicket.fromString(node.facade.state().swarm_address).endpointAddr().directAddresses();
    assert.equal(shown.length > 0, !privacy_relay_only, `shown ${JSON.stringify(shown)}`);
    // Its owner still sees the nickname set.
    assert.equal(node.facade.state().settings.nickname, 'kim');
    await node.close();
    await stateWhen(visitor, state => !peerRow(state, idOf(node)));
  }
});
