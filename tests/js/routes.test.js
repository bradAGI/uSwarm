// What a client asks of the peers that answer it: a route (cheapest, fastest writer, quickest
// start), the peers it names, a price limit, and models to fall back on, between real nodes.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { join } from 'node:path';

import { postedPrice } from '../../lib/pricing.js';
import { RECENT_REQUESTS } from '../../lib/provider-score.js';
import { modelIdOf } from '../../server/engines.js';
import {
  CHAT, ENGINES, MODEL, MODEL_ID, TOKEN_PRICE, idOf, offering, pinned, request, rewrittenGguf, scratchDir, sha256OfFile, sharing,
  startKeyedEngine, startNode, startRelay, startUsagelessEngine, stateWhen,
} from './helpers.js';

const TIMEOUT_MS = 300_000;
// How long the engine that is slow to start waits before its first token, and how long the
// slow writer waits between tokens: far apart from what llama-server takes for the fixture.
const SLOW_START_MS = 1500;
const SLOW_PIECE_MS = 200;

test('a route puts first the cheaper, the faster or the quicker provider where the balanced order would not, and a request\'s peers and price limit are honored', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  // Three engines that hold the same file: llama-server, and two that name it but are slow,
  // one to start and one to write. The fast one asks twice the others' price.
  const [fastEngine, startEngine, writerEngine, untriedEngine] = await Promise.all([
    ENGINES['llama-server'](t),
    startKeyedEngine(t, '', 'slow-start', MODEL, { firstPauseMs: SLOW_START_MS }),
    startKeyedEngine(t, '', 'slow-writer', MODEL, { piecePauseMs: SLOW_PIECE_MS }),
    ENGINES['llama-server'](t),
  ]);
  const serving = (engine, nickname, price = TOKEN_PRICE) => startNode(t, { ...pinned(relay), ...sharing(engine), model_prices: { [engine.model]: price }, nickname });
  const [fast, slowStart, slowWriter, untried] = await Promise.all([
    serving(fastEngine, 'fast', postedPrice(TOKEN_PRICE, 2)), serving(startEngine, 'slow start'), serving(writerEngine, 'slow writer'), serving(untriedEngine, 'untried'),
  ]);
  const consumer = await startNode(t, pinned(relay));
  await offering(consumer, fast, slowStart, slowWriter, untried);
  const ask = async (provider, sidecar) => {
    const answer = await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'p2p', provider, sidecar });
    assert.equal(answer.status, 200, JSON.stringify(answer.body));
    return answer.body.sidecar;
  };
  const ids = (...nodes) => nodes.map(idOf);

  // Each is asked once by name, which is all `only` lets through, so each has a record.
  for (const node of [fast, slowStart, slowWriter]) assert.equal((await ask({ only: ids(node) })).peer, idOf(node));

  // Between the fast writer and the cheap slow one, balanced takes the cheap one and throughput the fast one.
  const writers = { ignore: ids(slowStart, untried) };
  assert.equal((await ask(writers)).peer, idOf(slowWriter));
  assert.equal((await ask({ ...writers, sort: 'throughput' })).peer, idOf(fast));

  // Between the quick starter and the cheap one that is slow to start, latency takes the quick one.
  const starters = { ignore: ids(slowWriter, untried) };
  const cheapStart = await ask(starters);
  assert.equal(cheapStart.peer, idOf(slowStart));
  assert.ok(cheapStart.first_token_ms >= SLOW_START_MS, JSON.stringify(cheapStart));
  const quickStart = await ask({ ...starters, sort: { by: 'latency' } });
  assert.equal(quickStart.peer, idOf(fast));
  assert.ok(quickStart.first_token_ms < SLOW_START_MS, JSON.stringify(quickStart));
  const seen = (await request(consumer, 'GET', '/api/state')).body.peers;
  const firstToken = node => seen.find(peer => peer.peer_id === idOf(node)).first_token_ms;
  assert.ok(firstToken(slowStart) >= SLOW_START_MS && firstToken(fast) < SLOW_START_MS, JSON.stringify(seen));

  // A full record makes the dearer peer the balanced choice over an untried one; price still takes the cheaper.
  for (let i = 0; i < RECENT_REQUESTS; i++) await ask({ only: ids(fast) });
  const proven = { only: ids(fast, untried) };
  assert.equal((await ask(proven)).peer, idOf(fast));
  assert.equal((await ask({ ...proven, sort: 'price' })).peer, idOf(untried));

  // The peers named first are asked first; without fallbacks, only they are.
  assert.equal((await ask({ order: ids(slowWriter, fast) })).peer, idOf(slowWriter));
  assert.equal((await ask({ order: ids(slowStart), allow_fallbacks: false, sort: 'latency' })).peer, idOf(slowStart));

  // A price limit of the request's own leaves out whoever asks more, part by part.
  const cheapOnly = await ask({ sort: 'throughput' }, { max_price: { output: TOKEN_PRICE.output } });
  assert.notEqual(cheapOnly.peer, idOf(fast));
  assert.deepEqual(cheapOnly.price, TOKEN_PRICE);
  // A request whose rules leave nobody is refused as finding no provider, and nobody is asked.
  const before = (await request(consumer, 'GET', '/api/state')).body.totals.used;
  for (const [provider, sidecar] of [
    [{ ignore: ids(fast, slowStart, slowWriter, untried) }, undefined],
    [{ only: [] }, undefined],
    [undefined, { max_price: { output: TOKEN_PRICE.output - 1 } }],
    [undefined, { max_price: { input: TOKEN_PRICE.input - 1 } }],
  ]) {
    const refused = await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'p2p', provider, sidecar });
    assert.equal(refused.status, 404, JSON.stringify(refused.body));
  }
  assert.equal((await request(consumer, 'GET', '/api/state')).body.totals.used, before);
});

test('a request falls back on the models it lists, in order, when one finds no provider that answers, and never once a reply has begun', { timeout: TIMEOUT_MS }, async t => {
  const otherFile = await rewrittenGguf(MODEL, join(await scratchDir(), 'other.gguf'), { 'general.description': 'The same tensors under another header' });
  const [storiesEngine, otherEngine, unmeteredUrl, relay] = await Promise.all([
    ENGINES['llama-server'](t), ENGINES['llama-server'](t, otherFile, { alias: 'other' }), startUsagelessEngine(t), startRelay(t),
  ]);
  const [stories, busy, unmetered] = await Promise.all([
    startNode(t, { ...pinned(relay), ...sharing(storiesEngine) }),
    startNode(t, { ...pinned(relay), ...sharing(otherEngine) }),
    startNode(t, { ...pinned(relay), engines: [unmeteredUrl], shared_models: ['unmetered-stories'] }),
  ]);
  // Its owner has stopped serving peers: it still lists the model, and refuses every request as busy.
  busy.sidecar.toggleSharing();
  const consumer = await startNode(t, pinned(relay));
  await offering(consumer, stories, busy, unmetered);
  const otherId = modelIdOf({ kind: 'sha256', value: await sha256OfFile(otherFile) });
  const unmeteredId = modelIdOf(null, 'unmetered-stories');
  const ask = body => request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, mode: 'p2p', ...body });
  const answered = ({ status, body }) => [status, body.model, body.sidecar?.model_id, body.sidecar?.peer];
  const storiesName = (await stateWhen(consumer, state => state.network_models.length === 3)).network_models.find(model => model.model_id === MODEL_ID).name;

  // A model nobody serves, and one whose only provider refuses, give way to the next; the reply says which answered.
  assert.deepEqual(answered(await ask({ model: 'nobody-serves-this', models: [MODEL_ID] })), [200, storiesName, MODEL_ID, idOf(stories)]);
  assert.equal((await ask({ model: otherId })).status, 503);
  assert.deepEqual(answered(await ask({ model: otherId, models: ['nobody-serves-this', MODEL_ID] })), [200, storiesName, MODEL_ID, idOf(stories)]);
  // With no model named, the first of the list is the one asked for.
  assert.deepEqual(answered(await ask({ models: [otherId, MODEL_ID] })), [200, storiesName, MODEL_ID, idOf(stories)]);
  // A reply that began is that model's, even cut short.
  const cut = await ask({ model: unmeteredId, models: [MODEL_ID] });
  assert.deepEqual(answered(cut), [200, 'unmetered-stories', unmeteredId, idOf(unmetered)]);
  assert.equal(cut.body.sidecar.truncated, true);
  // When every model fails, the last one's failure is the answer.
  const none = await ask({ model: MODEL_ID, models: [otherId], provider: { ignore: [idOf(stories)] } });
  assert.equal(none.status, 503, JSON.stringify(none.body));
  assert.equal((await ask({ models: [otherId, 'nobody-serves-this'] })).status, 404);
});
