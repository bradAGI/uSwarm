// The connection layer on its own: real QUIC endpoints on this machine and a real local Nostr relay.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter, once } from 'node:events';

import { generateSecretKey } from 'nostr-tools/pure';

import { generateKeyPair, identityFrom } from '../../lib/identity.js';
import { joinBulletin } from '../../server/discovery.js';
import { joinSwarm } from '../../server/swarm.js';
import { freePort, startRelay } from './helpers.js';

const TIMEOUT_MS = 120_000;
// Joining at the same moment is a race, so it is run more than once.
const ROUNDS = 5;
const LARGE_TEXT = 'x'.repeat(1_500_000);

const newIdentity = async () => identityFrom(await generateKeyPair({ extractable: true }));

// A member of the swarm that records what the layer above would see.
async function join(t, relay) {
  const identity = await newIdentity();
  const member = new EventEmitter();
  const links = new Set();
  const inbox = [];
  const swarm = await joinSwarm({
    identity,
    nostrRelays: [relay],
    irohRelays: [],
    onPeer: link => member.emit('changed', links.add(link)),
    onMessage: (link, message) => member.emit('changed', inbox.push({ from: link.remotePeerId, message })),
    onPeerGone: link => member.emit('changed', links.delete(link)),
  });
  let leaving = null;
  const leave = () => (leaving ??= swarm.leave());
  t.after(leave);
  return Object.assign(member, { identity, links, inbox, leave });
}

async function when(member, accept) {
  while (!accept()) await once(member, 'changed');
}

test('nodes that join at the same moment get one link each way round, carry large messages, and notice a leaver', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  for (let round = 0; round < ROUNDS; round++) {
    const [a, b] = await Promise.all([join(t, relay), join(t, relay)]);
    await Promise.all([a, b].map(member => when(member, () => member.links.size > 0)));

    // Each asks the other, so a link that only one end believes in would lose a message.
    const request = from => ({ type: 'request', job_id: `job-${round}`, model_id: 'model', messages: [{ role: 'user', content: `${from}${LARGE_TEXT}` }], max_tokens: 1, price: 1 });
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

test('a node hears of the others, never of itself, through a relay that came up after it started', { timeout: TIMEOUT_MS }, async t => {
  const port = await freePort();
  const relays = [`ws://127.0.0.1:${port}`];
  const heard = new EventEmitter();
  const members = ['a', 'b'].map(name => {
    const seen = [];
    const bulletin = joinBulletin({ relays, secretKey: generateSecretKey(), address: () => `address of ${name}`, onAddress: address => heard.emit('address', seen.push(address)), refreshMs: 200 });
    t.after(() => bulletin.stop());
    bulletin.announce();
    return { seen };
  });

  await startRelay(t, port);
  while (members.some(member => member.seen.length === 0)) await once(heard, 'address');
  assert.deepEqual(members.map(member => [...new Set(member.seen)]), [['address of b'], ['address of a']]);
});
