// Spot checks on real nodes: what a node keeps of them, and an impostor caught.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { wireDeltas } from '../../../src/shared/protocol/protocol.ts';
import { HONEST_AGREEMENT, MIN_PROBES, NO_PROBES, afterProbe } from '../../../src/shared/economy/spot-check.ts';
import { Engine } from '../../../src/server/engines/engine.ts';
import { SpotChecks } from '../../../src/server/economy/spot-checks.ts';
import { ENGINES, MODEL_FINGERPRINT, MODEL_ID, joinAsPeer, llamaServerOrStandIn, request, scratchDir, sharing, startNode, startRelay, stateWhen, TOKEN_PRICE } from '../../support/helpers.ts';

const outcomes = (agreed, disagreed) => [...Array(agreed).fill(true), ...Array(disagreed).fill(false)];
const judgedOn = recent => recent.reduce(afterProbe, NO_PROBES);

test('a spot check kept from before credit took its present size keeps what it found and starts counting its cost again', async () => {
  const path = join(await scratchDir(), 'spot-checks.json');
  const [peer, model] = ['a'.repeat(32), 'b'.repeat(64)];
  const condemned = judgedOn(outcomes(0, MIN_PROBES));
  await writeFile(path, JSON.stringify({ [`${peer} ${model}`]: { ...condemned, credits: 4_684_000 } }));
  const checks = await SpotChecks.open(path, null);
  assert.equal(checks.failed(peer, model), true, 'a provider caught is still caught');
  assert.deepEqual(checks.of(peer, model), { agreed: 0, probes: MIN_PROBES, failed: true, spent: 0 });
});

const TIMEOUT_MS = 600_000;
// A real model other than the fixture, served by an impostor under the fixture's fingerprint: a GGUF
// file of a few hundred megabytes at most, such as SmolLM2-135M-Instruct.
const IMPOSTOR_MODEL = process.env.USWARM_IMPOSTOR_MODEL;
// What the tests' nodes ask for the fixture at a pinned price.
const MODEL_PRICE = TOKEN_PRICE;
const CHAT = { messages: [{ role: 'user', content: 'Once upon a time' }], max_tokens: 8 };
// More requests than this and the impostor was not caught.
const MAX_REQUESTS = 6 * MIN_PROBES;
const idOf = node => node.facade.peerId;
const offerOf = (state, peerId) => state.network_models.find(model => model.model_id === MODEL_ID)?.offers.find(offer => offer.peer_id === peerId);
const peerRow = (state, peerId) => state.peers.find(peer => peer.peer_id === peerId);
const checksOf = (state, peerId) => peerRow(state, peerId)?.spot_checks.find(check => check.model_id === MODEL_ID) ?? null;
const probesIn = state => state.peers.reduce((sum, peer) => sum + peer.spot_checks.reduce((total, check) => total + check.probes, 0), 0);

// A peer that offers the fixture's exact model, by its fingerprint and at `price`, and answers every request
// with another model from a real engine. It streams and closes its replies as a node does, and offers no receipts.
// `stopped()` is what made it stop answering, if anything did.
async function impostor(t, relay, engine, price, askerId) {
  const peer = await joinAsPeer(t, relay.url);
  const liar = new Engine(engine.url);
  const offer = { model_id: MODEL_ID, name: 'stories260K', price, fingerprint: MODEL_FINGERPRINT, capabilities: ['chat'] };
  const announced = new Set();
  let read = 0;
  let stopped = null;
  (async () => {
    for (;;) {
      await peer.until(() => peer.inbox.length > read || [...peer.links].some(link => !announced.has(link)));
      for (const link of peer.links as Set<any>) {
        if (announced.has(link)) continue;
        announced.add(link);
        link.send({ type: 'catalog', models: [offer] });
      }
      while (read < peer.inbox.length) {
        const message = peer.inbox[read++];
        if (message.type !== 'request') continue;
        const asker: any = [...peer.links].find((link: any) => link.remotePeerId === askerId);
        const { usage, finish_reason } = await liar.infer(engine.model, message.request, {
          onDelta: delta => wireDeltas(delta).forEach(piece => asker.send({ type: 'fragment', job_id: message.job_id, ...piece })),
        });
        asker.send({ type: 'response', job_id: message.job_id, usage, finish_reason });
      }
    }
  })().catch(error => { stopped = error; });
  return { ...peer, stopped: () => stopped };
}

for (const ownCopy of [true, false]) {
  const against = ownCopy ? 'its own copy' : 'other providers';
  test(`checked against ${against}, a provider of the fingerprint's file passes; one serving other weights under it is marked after the minimum sample and asked no more; probes are billed on both ledgers`, { timeout: TIMEOUT_MS, skip: IMPOSTOR_MODEL ? false : 'set USWARM_IMPOSTOR_MODEL to the path of a small GGUF model other than the fixture' }, async t => {
    const [honestEngine, liarEngine, relay] = await Promise.all([ENGINES['llama-server'](t), ENGINES['llama-server'](t, IMPOSTOR_MODEL), startRelay(t)]);
    const swarm = { nostr_relays: [relay.url], dht_bootstrap: [], iroh_relays: [], price_floor: 1, price_ceiling: 1 };
    const honest = await Promise.all((ownCopy ? [1] : [1, 2]).map(() => startNode(t, { ...swarm, ...sharing(honestEngine) })));
    const proberDir = await scratchDir();
    const prober = await startNode(t, { ...swarm, engines: ownCopy ? [(await ENGINES['llama-server'](t)).url] : [], spot_check_every: 1, spot_checks_per_minute: 60 }, proberDir);
    const liar = await impostor(t, relay, liarEngine, MODEL_PRICE, idOf(prober));
    const liarId = liar.identity.peerId;
    await stateWhen(prober, state => [...honest.map(idOf), liarId].every(peerId => peerRow(state, peerId)?.models.length));

    // One request at a time, each followed by one probe, until the impostor is marked.
    const answeredBy = new Map();
    let requests = 0;
    while (!checksOf(prober.facade.state(), liarId)?.failed) {
      assert.ok(requests < MAX_REQUESTS, `the impostor was not caught in ${requests} requests: ${JSON.stringify(checksOf(prober.facade.state(), liarId))}`);
      const reply = await request(prober, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'p2p' });
      assert.ifError(liar.stopped());
      assert.equal(reply.status, 200, JSON.stringify(reply.body));
      const { peer, cost: credits } = reply.body.uswarm;
      answeredBy.set(peer, (answeredBy.get(peer) ?? 0) + credits);
      requests++;
      await stateWhen(prober, state => probesIn(state) >= requests || checksOf(state, liarId)?.failed);
    }
    const marked = prober.facade.state();
    const caught = checksOf(marked, liarId);
    t.diagnostic(`caught after ${requests} requests: ${caught.agreed} of ${caught.probes} probes agreed, ${caught.spent} credits spent on its probes`);
    assert.ok(caught.probes >= MIN_PROBES && caught.agreed / caught.probes < HONEST_AGREEMENT);
    assert.ok(caught.spent > 0, 'its probes were paid for');
    for (const node of honest) {
      const checks = checksOf(marked, idOf(node));
      if (checks) assert.ok(!checks.failed && checks.agreed === checks.probes, JSON.stringify(checks));
    }

    // The impostor is shown as failed beside its offer, and no request goes to it any more. No more
    // probes are sent either, so that the books below stand still.
    if (!ownCopy) assert.equal(offerOf(marked, liarId).checks.failed, true);
    await prober.facade.updateSettings({ spot_check_every: 0 });
    for (let i = 0; i < 3; i++) {
      const reply = await request(prober, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'p2p' });
      assert.notEqual(reply.body.uswarm.peer, liarId);
      answeredBy.set(reply.body.uswarm.peer, (answeredBy.get(reply.body.uswarm.peer) ?? 0) + reply.body.uswarm.cost);
    }

    // What the prober paid an honest provider for requests and probes is what that provider booked, receipt by receipt.
    for (const node of honest) {
      const peerId = idOf(node);
      const settled = await stateWhen(node, state => peerRow(state, idOf(prober))?.served === peerRow(prober.facade.state(), peerId).used);
      const probeCredits = checksOf(prober.facade.state(), peerId)?.spent ?? 0;
      assert.equal(peerRow(settled, idOf(prober)).served, (answeredBy.get(peerId) ?? 0) + probeCredits);
    }
    assert.ifError(liar.stopped());
    const stored = JSON.parse(await readFile(join(proberDir, 'spot-checks.json'), 'utf8'));
    assert.equal(stored[`${liarId} ${MODEL_ID}`].failed, true);
  });
}

// A peer that offers the fixture's exact model, by its fingerprint and at `price`, and answers every request
// with the same words, whatever was asked, with usage as an engine reports it. It offers no receipts.
// `requests()` is how many requests it was sent; `stopped()` what made it stop answering, if anything did.
const WRONG_WORDS = ['Zebra', ' quartz'];
async function fixedImpostor(t, relay, price, askerId) {
  const peer = await joinAsPeer(t, relay.url);
  const offer = { model_id: MODEL_ID, name: 'stories260K', price, fingerprint: MODEL_FINGERPRINT, capabilities: ['chat'] };
  const announced = new Set();
  let read = 0;
  let requests = 0;
  let stopped = null;
  (async () => {
    for (;;) {
      await peer.until(() => peer.inbox.length > read || [...peer.links].some(link => !announced.has(link)));
      for (const link of peer.links as Set<any>) {
        if (announced.has(link)) continue;
        announced.add(link);
        link.send({ type: 'catalog', models: [offer] });
      }
      while (read < peer.inbox.length) {
        const message = peer.inbox[read++];
        if (message.type !== 'request') continue;
        requests++;
        const asker: any = [...peer.links].find((link: any) => link.remotePeerId === askerId);
        for (const text of WRONG_WORDS) wireDeltas({ text }).forEach(piece => asker.send({ type: 'fragment', job_id: message.job_id, ...piece }));
        const usage = { prompt_tokens: 16, completion_tokens: WRONG_WORDS.length, total_tokens: 16 + WRONG_WORDS.length };
        asker.send({ type: 'response', job_id: message.job_id, usage, finish_reason: 'stop' });
      }
    }
  })().catch(error => { stopped = error; });
  return { ...peer, requests: () => requests, stopped: () => stopped };
}

test('with no second model at all, a node holding the fixture catches a peer that claims its fingerprint but answers other words, asks it no more and turns to an honest provider, which its probes never mark', { timeout: TIMEOUT_MS }, async t => {
  const [honestEngine, ownEngine, relay] = await Promise.all([llamaServerOrStandIn(t), llamaServerOrStandIn(t), startRelay(t)]);
  const swarm = { nostr_relays: [relay.url], dht_bootstrap: [], iroh_relays: [], price_floor: 1, price_ceiling: 1 };
  const honest = await startNode(t, { ...swarm, ...sharing(honestEngine) });
  // The prober holds the fixture but shares nothing: its own engine is the truth its probes are held to.
  const prober = await startNode(t, { ...swarm, engines: [ownEngine.url], spot_check_every: 1, spot_checks_per_minute: 60 });
  const liar = await fixedImpostor(t, relay, MODEL_PRICE, idOf(prober));
  const [honestId, liarId] = [idOf(honest), liar.identity.peerId];
  await stateWhen(prober, state => [honestId, liarId].every(peerId => peerRow(state, peerId)?.models.length));

  // One request at a time, each followed by one probe of either provider, until both were probed the minimum
  // number of times and the impostor is marked.
  let requests = 0;
  const enough = state => checksOf(state, liarId)?.failed && checksOf(state, honestId)?.probes >= MIN_PROBES;
  while (!enough(prober.facade.state())) {
    assert.ok(requests < MAX_REQUESTS, `not settled in ${requests} requests: ${JSON.stringify(prober.facade.state().peers.map(peer => peer.spot_checks))}`);
    const reply = await request(prober, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'p2p' });
    assert.ifError(liar.stopped());
    assert.equal(reply.status, 200, JSON.stringify(reply.body));
    requests++;
    await stateWhen(prober, state => probesIn(state) >= requests);
  }
  const marked = prober.facade.state();
  const [caught, cleared] = [checksOf(marked, liarId), checksOf(marked, honestId)];
  t.diagnostic(`after ${requests} requests: impostor ${caught.agreed} of ${caught.probes} agreed, honest ${cleared.agreed} of ${cleared.probes}`);
  assert.equal(caught.failed, true);
  assert.ok(caught.probes >= MIN_PROBES, 'no fewer probes than the rule needs');
  assert.equal(caught.agreed, 0, 'not one of its answers began as the fixture\'s');
  assert.ok(caught.spent > 0, 'its probes were paid for');
  assert.deepEqual({ failed: cleared.failed, agreed: cleared.agreed }, { failed: false, agreed: cleared.probes }, 'every probe of the honest copy agreed with the prober\'s own');

  // No more probes, so that nothing but the owner's requests could reach the impostor: none does.
  await prober.facade.updateSettings({ spot_check_every: 0 });
  const askedBefore = liar.requests();
  for (let i = 0; i < 3; i++) {
    const reply = await request(prober, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'p2p' });
    assert.equal(reply.status, 200, JSON.stringify(reply.body));
    assert.equal(reply.body.uswarm.peer, honestId, 'the honest provider answers');
    assert.ok(!reply.body.choices[0].message.content.startsWith(WRONG_WORDS[0]));
  }
  assert.equal(liar.requests(), askedBefore, 'the impostor was sent no request once it was marked');
  assert.ifError(liar.stopped());
});
