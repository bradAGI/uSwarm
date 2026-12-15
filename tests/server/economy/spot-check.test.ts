// Spot checks: the rule on its own, what it takes to mark a provider and to clear it again, then real nodes and an impostor.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { wireDeltas } from '../../../src/shared/protocol/protocol.ts';
import { FAIL_LEVEL, HONEST_AGREEMENT, MIN_PROBES, NO_PROBES, RECENT_PROBES, afterProbe, binomialAtMost, firstWord, probeMessages, sameAnswer } from '../../../src/shared/economy/spot-check.ts';
import { Engine } from '../../../src/server/engines/engine-registry.ts';
import { SpotChecks } from '../../../src/server/economy/spot-checks.ts';
import { ENGINES, MODEL_FINGERPRINT, MODEL_ID, joinAsPeer, request, scratchDir, sharing, startNode, startRelay, stateWhen, TOKEN_PRICE } from '../../support/helpers.ts';

// A fixed seed keeps a failure reproducible.
function generator(seed) {
  let state = seed;
  return () => (state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32;
}

// Runs `probes` spot checks of a provider whose answers agree with probability `agreement`.
// Resolves to the probe at which it was first marked failed, or null.
function firstFailure(random, agreement, probes) {
  let record: { recent: readonly any[]; failed: boolean } = NO_PROBES;
  for (let i = 1; i <= probes; i++) {
    record = afterProbe(record, random() < agreement);
    if (record.failed) return i;
  }
  return null;
}

const outcomes = (agreed, disagreed) => [...Array(agreed).fill(true), ...Array(disagreed).fill(false)];
const judgedOn = recent => recent.reduce(afterProbe, NO_PROBES);

test('the binomial tail is a probability that grows with the count and sums to one', () => {
  for (const n of [1, 7, MIN_PROBES, RECENT_PROBES]) {
    for (const p of [0.01, 0.3, HONEST_AGREEMENT, 0.99]) {
      let last = 0;
      for (let k = 0; k <= n; k++) {
        const tail = binomialAtMost(k, n, p);
        assert.ok(tail >= last - 1e-12 && tail <= 1 + 1e-12, `n=${n} p=${p} k=${k}`);
        last = tail;
      }
      assert.ok(Math.abs(last - 1) < 1e-9);
    }
  }
});

test('nobody is marked before the minimum number of probes, however they went', () => {
  for (let n = 1; n < MIN_PROBES; n++) {
    for (let mask = 0; mask < 2 ** n; mask++) {
      const recent = Array.from({ length: n }, (_, i) => Boolean(mask & (1 << i)));
      assert.equal(judgedOn(recent).failed, false, recent.join());
    }
  }
});

test('one or two unlucky probes never condemn a provider, at any sample size', () => {
  for (let n = MIN_PROBES; n <= 2 * RECENT_PROBES; n++) {
    for (const misses of [1, 2]) {
      for (let at = 0; at + misses <= n; at++) {
        const recent = Array(n).fill(true).fill(false, at, at + misses);
        assert.equal(judgedOn(recent).failed, false, `${misses} of ${n} at ${at}`);
      }
    }
  }
});

test('more agreement never turns a pass into a failure', () => {
  for (let n = MIN_PROBES; n <= RECENT_PROBES; n++) {
    let failedBefore = true;
    for (let agreed = 0; agreed <= n; agreed++) {
      const failed = judgedOn(outcomes(agreed, n - agreed)).failed;
      assert.ok(failedBefore || !failed, `${agreed} of ${n}`);
      failedBefore = failed;
    }
  }
});

test('a provider that answers with every probe wrong is marked at the minimum sample', () => {
  assert.equal(judgedOn(outcomes(0, MIN_PROBES)).failed, true);
  assert.equal(judgedOn(outcomes(0, MIN_PROBES - 1)).failed, false);
});

test('honest copies are almost never marked, and other weights are marked within a few dozen probes', () => {
  const random = generator(17);
  const runs = 400;
  const probes = 4 * RECENT_PROBES;
  // What the same file reached across engines at the worst and on average, and agreement far below either.
  for (const agreement of [0.86, 0.96, 1]) {
    const marked = Array.from({ length: runs }, () => firstFailure(random, agreement, probes)).filter(at => at !== null).length;
    assert.ok(marked / runs <= FAIL_LEVEL * 10, `${marked} of ${runs} honest providers at ${agreement} marked`);
  }
  for (const [agreement, within] of [[0, MIN_PROBES], [0.3, 2 * MIN_PROBES], [0.5, RECENT_PROBES]]) {
    const caught = Array.from({ length: runs }, () => firstFailure(random, agreement, within)).filter(at => at !== null).length;
    assert.ok(caught / runs >= 0.95, `${caught} of ${runs} providers at ${agreement} caught within ${within} probes`);
  }
});

test('a marked provider is cleared once enough recent probes agree, and not by one agreement', () => {
  let record = judgedOn(outcomes(0, MIN_PROBES));
  assert.equal(record.failed, true);
  record = afterProbe(record, true);
  assert.equal(record.failed, true);
  let probes = 1;
  while (record.failed) {
    record = afterProbe(record, true);
    probes++;
    assert.ok(probes <= RECENT_PROBES, 'still marked after a full window of agreement');
  }
  assert.ok(record.recent.length <= RECENT_PROBES);
});

test('a spot check kept from before credit took its present size keeps what it found and starts counting its cost again', async () => {
  const path = join(await scratchDir(), 'spot-checks.json');
  const [peer, model] = ['a'.repeat(32), 'b'.repeat(64)];
  const condemned = judgedOn(outcomes(0, MIN_PROBES));
  await writeFile(path, JSON.stringify({ [`${peer} ${model}`]: { ...condemned, credits: 4_684_000 } }));
  const checks = await SpotChecks.open(path, null);
  assert.equal(checks.failed(peer, model), true, 'a provider caught is still caught');
  assert.deepEqual(checks.of(peer, model), { agreed: 0, probes: MIN_PROBES, failed: true, spent: 0 });
});

test('answers are compared by their first word, whatever its case or the punctuation around it', () => {
  const same = [['Paris is the capital', '"paris."'], ['  Here, it is', 'here!'], ['<think>hmm</think>Blue sky', 'blue'], ['', '   ']];
  for (const [a, b] of same) assert.ok(sameAnswer(a, b), `${a} / ${b}`);
  for (const [a, b] of [['Paris', 'London'], ['The cat', 'A cat'], ['', 'word']]) assert.ok(!sameAnswer(a, b), `${a} / ${b}`);
  const random = generator(5);
  for (let i = 0; i < 200; i++) {
    const text = Array.from({ length: 1 + Math.floor(random() * 30) }, () => String.fromCharCode(32 + Math.floor(random() * 95))).join('');
    assert.equal(firstWord(firstWord(text)), firstWord(text), JSON.stringify(text));
  }
});

const TIMEOUT_MS = 600_000;
// A real model other than the fixture, served by an impostor under the fixture's fingerprint: a GGUF
// file of a few hundred megabytes at most, such as SmolLM2-135M-Instruct.
const IMPOSTOR_MODEL = process.env.SIDECAR_IMPOSTOR_MODEL;
// What the tests' nodes ask for the fixture at a pinned price.
const MODEL_PRICE = TOKEN_PRICE;
const CHAT = { messages: [{ role: 'user', content: 'Once upon a time' }], max_tokens: 8 };
// More requests than this and the impostor was not caught.
const MAX_REQUESTS = 6 * MIN_PROBES;
const idOf = node => node.sidecar.peerId;
const offerOf = (state, peerId) => state.network_models.find(model => model.model_id === MODEL_ID)?.offers.find(offer => offer.peer_id === peerId);
const peerRow = (state, peerId) => state.peers.find(peer => peer.peer_id === peerId);
const checksOf = (state, peerId) => peerRow(state, peerId)?.spot_checks.find(check => check.model_id === MODEL_ID) ?? null;
const probesIn = state => state.peers.reduce((sum, peer) => sum + peer.spot_checks.reduce((total, check) => total + check.probes, 0), 0);

// A peer that offers the fixture's exact model, by its fingerprint and at `price`, and answers every request
// with another model from a real engine. It streams and closes its replies as a node does, and offers no receipts.
async function impostor(t, relay, engine, price, askerId) {
  const peer = await joinAsPeer(t, relay.url);
  const liar = new Engine(engine.url);
  const offer = { model_id: MODEL_ID, name: 'stories260K', price, fingerprint: MODEL_FINGERPRINT, capabilities: ['chat'] };
  const announced = new Set();
  let read = 0;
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
  })().catch(e => console.error('[impostor] stopped:', e));
  return peer;
}

for (const ownCopy of [true, false]) {
  const against = ownCopy ? 'its own copy' : 'other providers';
  test(`checked against ${against}, a provider of the fingerprint's file passes; one serving other weights under it is marked after the minimum sample and asked no more; probes are billed on both ledgers`, { timeout: TIMEOUT_MS, skip: IMPOSTOR_MODEL ? false : 'set SIDECAR_IMPOSTOR_MODEL to the path of a small GGUF model other than the fixture' }, async t => {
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
    while (!checksOf(prober.sidecar.state(), liarId)?.failed) {
      assert.ok(requests < MAX_REQUESTS, `the impostor was not caught in ${requests} requests: ${JSON.stringify(checksOf(prober.sidecar.state(), liarId))}`);
      const reply = await request(prober, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'p2p' });
      assert.equal(reply.status, 200, JSON.stringify(reply.body));
      const { peer, cost: credits } = reply.body.sidecar;
      answeredBy.set(peer, (answeredBy.get(peer) ?? 0) + credits);
      requests++;
      await stateWhen(prober, state => probesIn(state) >= requests || checksOf(state, liarId)?.failed);
    }
    const marked = prober.sidecar.state();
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
    await prober.sidecar.updateSettings({ spot_check_every: 0 });
    for (let i = 0; i < 3; i++) {
      const reply = await request(prober, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'p2p' });
      assert.notEqual(reply.body.sidecar.peer, liarId);
      answeredBy.set(reply.body.sidecar.peer, (answeredBy.get(reply.body.sidecar.peer) ?? 0) + reply.body.sidecar.cost);
    }

    // What the prober paid an honest provider for requests and probes is what that provider booked, receipt by receipt.
    for (const node of honest) {
      const peerId = idOf(node);
      const settled = await stateWhen(node, state => peerRow(state, idOf(prober))?.served === peerRow(prober.sidecar.state(), peerId).used);
      const probeCredits = checksOf(prober.sidecar.state(), peerId)?.spent ?? 0;
      assert.equal(peerRow(settled, idOf(prober)).served, (answeredBy.get(peerId) ?? 0) + probeCredits);
    }
    const stored = JSON.parse(await readFile(join(proberDir, 'spot-checks.json'), 'utf8'));
    assert.equal(stored[`${liarId} ${MODEL_ID}`].failed, true);
  });
}

test('probes are drawn afresh each time, so a provider cannot learn to recognize a fixed set', () => {
  const prompts = Array.from({ length: 200 }, () => probeMessages());
  for (const messages of prompts) assert.deepEqual(messages.map(m => m.role), ['user']);
  assert.ok(new Set(prompts.map(([m]) => m.content)).size >= 180);
});
