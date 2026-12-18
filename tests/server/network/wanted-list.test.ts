// Models asked for that nobody served: the list itself, and real nodes telling each other.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { MAX_WANTED_MODELS } from '../../../src/shared/protocol/protocol.ts';
import { modelIdOf } from '../../../src/server/engines/engine-registry.ts';
import { WANTED_MIN_GAP_MS, WANTED_TTL_MS, WantedList } from '../../../src/server/network/wanted-list.ts';
import { ALONE, CHAT, joinAsPeer, request, startNode, startRelay, stateWhen } from '../../support/helpers.ts';

const TIMEOUT_MS = 300_000;
const SELF = 's'.repeat(32);
const peer = i => `${i}`.padStart(32, 'p');
const named = name => ({ model_id: modelIdOf(null, name), name });
const T0 = 1_000_000;

test('demand counts each peer once per model, keeps its bounds, drops a claim that does not add up, and expires', () => {
  const wanted = new WantedList(SELF);
  const model = named('gone-model');
  for (let i = 0; i < 5; i++) wanted.asked(model, peer(1), T0 + i);
  wanted.asked(model, SELF, T0 + 5);
  assert.deepEqual(wanted.list(T0 + 5).map(({ name, peers, asked_here, requests }) => ({ name, peers, asked_here, requests })), [{ name: 'gone-model', peers: 1, asked_here: true, requests: 6 }]);

  // One peer floods requests for models of its own making: it fills only its own share of the list.
  for (let i = 0; i < 500; i++) wanted.asked(named(`junk-${i}`), peer(2), T0 + 10 + i);
  assert.equal(wanted.list(T0 + 600).length, 1 + MAX_WANTED_MODELS);
  assert.ok(wanted.list(T0 + 600).some(entry => entry.model_id === model.model_id));

  // Claims replace each other, come no faster than the gap allows, and add a peer once.
  assert.equal(wanted.claimed(peer(3), [model, named('claimed-model')], T0 + 1000), true);
  assert.equal(wanted.claimed(peer(3), [], T0 + 1000 + WANTED_MIN_GAP_MS - 1), false);
  assert.equal(wanted.list(T0 + 2000).find(entry => entry.model_id === model.model_id).peers, 2);
  assert.equal(wanted.claimed(peer(3), [model], T0 + 1000 + WANTED_MIN_GAP_MS), true);
  assert.equal(wanted.list(T0 + 1000 + WANTED_MIN_GAP_MS).some(entry => entry.name === 'claimed-model'), false);
  // An id that does not follow from the name given would let a claim pass one model off as another.
  wanted.claimed(peer(4), [{ ...named('real-name'), name: 'other-name' }], T0 + 2000);
  assert.equal(wanted.list(T0 + 2000).some(entry => entry.name === 'other-name' || entry.name === 'real-name'), false);

  // What this node tells peers is its latest demand, as much as one message holds.
  assert.equal(wanted.summary(T0 + 2000).length, MAX_WANTED_MODELS);

  // Demand not seen again for the time it is kept is gone, here and in peers' word.
  assert.deepEqual(wanted.list(T0 + 1000 + WANTED_MIN_GAP_MS + WANTED_TTL_MS + 1), []);
  assert.deepEqual(wanted.summary(T0 + 1000 + WANTED_MIN_GAP_MS + WANTED_TTL_MS + 1), []);
});

test('a model nobody serves is wanted where it was asked for and at its peers, and a flood from one peer counts once and stays bounded', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  const swarm = { ...ALONE, nostr_relays: [relay.url] };
  const asker = await startNode(t, swarm);
  const other = await startNode(t, swarm);
  await stateWhen(asker, state => state.peers.length === 1);
  const name = 'model-nobody-serves';
  const modelId = modelIdOf(null, name);
  const wantedOf = (state, id = modelId) => state.wanted.find(entry => entry.model_id === id);

  const reply = await request(asker, 'POST', '/v1/chat/completions', { ...CHAT, model: name });
  assert.equal(reply.status, 404);
  const here = wantedOf(asker.facade.state());
  assert.deepEqual([here.name, here.asked_here, here.peers, here.requests], [name, true, 0, 1]);
  // The asker's peer is told and counts it as one peer that wants the model.
  const there = wantedOf((await stateWhen(other, state => wantedOf(state))));
  assert.deepEqual([there.name, there.asked_here, there.peers], [name, false, 1]);

  // A peer driven by hand claims the model over and over, beside more models than a message may name.
  const flooder = await joinAsPeer(t, relay.url);
  const link = (): any => [...flooder.links].find((candidate: any) => candidate.remotePeerId === other.facade.peerId);
  await flooder.until(link);
  const junk = Array.from({ length: MAX_WANTED_MODELS - 1 }, (_, i) => named(`junk-${i}`));
  link().send({ type: 'wanted', models: Array.from({ length: MAX_WANTED_MODELS + 1 }, (_, i) => named(`too-many-${i}`)) });
  for (let i = 0; i < 50; i++) link().send({ type: 'wanted', models: [named(name), ...junk] });
  // And asks for it, again and again, as a request this node cannot serve.
  const requests = 20;
  for (let i = 0; i < requests; i++) {
    link().send({ type: 'request', job_id: `job-${i}`, model_id: modelId, request: { kind: 'chat', messages: CHAT.messages, max_tokens: 4 }, price: { input: 1, output: 4 }, nonce: `nonce-${i}` });
  }
  await flooder.until(() => flooder.inbox.filter(message => message.type === 'response').length === requests);
  const flooded = other.facade.state();
  // PeerServer caps unserved unknown-model demand recording at 10 per peer per window (anti-flood).
  assert.deepEqual([wantedOf(flooded).peers, wantedOf(flooded).requests], [2, 10]);
  assert.equal(flooded.wanted.some(entry => entry.name?.startsWith('too-many-')), false);
  assert.ok(flooded.wanted.length <= 1 + MAX_WANTED_MODELS, String(flooded.wanted.length));
});
