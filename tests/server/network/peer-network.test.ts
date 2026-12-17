// PeerNetwork as its owner steers it: peers blocked by hand, peers added by the address their owner
// handed on, and the peers met before that are away now. Real nodes on a local relay and a private DHT.
import { test } from 'node:test';
import assert from 'node:assert/strict';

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
