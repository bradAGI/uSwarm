// What a client asks of the peers that answer it: a route (cheapest, fastest writer, quickest
// start), the peers it names, a price limit, and models to fall back on, between real nodes.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { promisify } from 'node:util';

import { postedPrice } from '../../lib/pricing.js';
import { RECENT_REQUESTS } from '../../lib/provider-score.js';
import { modelIdOf } from '../../server/engines.js';
import {
  ALONE, CHAT, ENGINES, MODEL, MODEL_ID, TOKEN_PRICE, idOf, offering, pinned, request, rewrittenGguf, scratchDir, sha256OfFile, sharing,
  startKeyedEngine, startNode, startRelay, startUsagelessEngine, stateWhen,
} from './helpers.js';

const TIMEOUT_MS = 300_000;
// How long the engine that is slow to start waits before its first token, and how long the
// slow writer waits between tokens: far apart from what llama-server takes for the fixture.
const SLOW_START_MS = 1500;
const SLOW_PIECE_MS = 200;
// Where the fixture's weights come from: the repository its copies below say they were converted from, written
// in a case of its own, which the hub takes as the same repository.
const SOURCE_REPO = 'Karpathy/TinyLlamas';
const run = promisify(execFile);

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

  // Every route the state offers a page is one a request may ask for.
  const { route_sorts: sorts } = (await request(consumer, 'GET', '/api/state')).body;
  assert.ok(sorts.length > 0);
  for (const sort of sorts) await ask({ sort, ignore: ids(untried) });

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

test('copies that declare the same source are one listing, which routes across them within a least bits per weight while each file is billed as itself', { timeout: TIMEOUT_MS }, async t => {
  const dir = await scratchDir();
  // Two copies of the fixture's weights that say where they were converted from, as llama.cpp's
  // converter writes it: one at full precision, one quantized to eight bits. The fixture itself says nothing.
  const source = { 'general.source.repo_url': `https://huggingface.co/${SOURCE_REPO}` };
  await run('llama-quantize', [MODEL, join(dir, 'q8-bare.gguf'), 'Q8_0']);
  const [fullCopy, q8Copy] = await Promise.all([
    rewrittenGguf(MODEL, join(dir, 'full.gguf'), source), rewrittenGguf(join(dir, 'q8-bare.gguf'), join(dir, 'q8.gguf'), source),
  ]);
  const [fullEngine, q8Engine, bareEngine, relay] = await Promise.all([
    ENGINES['llama-server'](t, fullCopy, { alias: 'full' }), ENGINES['llama-server'](t, q8Copy, { alias: 'q8' }), ENGINES['llama-server'](t), startRelay(t),
  ]);
  const serving = (engine, price = TOKEN_PRICE) => startNode(t, { ...pinned(relay), ...sharing(engine), model_prices: { [engine.model]: price } });
  const [full, q8, bare] = await Promise.all([serving(fullEngine, postedPrice(TOKEN_PRICE, 2)), serving(q8Engine), serving(bareEngine)]);
  const consumerDir = await scratchDir();
  const consumer = await startNode(t, pinned(relay), consumerDir);
  await offering(consumer, full, q8, bare);
  const [fullId, q8Id] = await Promise.all([fullCopy, q8Copy].map(async path => modelIdOf({ kind: 'sha256', value: await sha256OfFile(path) })));
  const listingId = `hf:${SOURCE_REPO.toLowerCase()}`;

  const { network_listings: listings } = await stateWhen(consumer, state => state.network_listings.length === 2);
  const listing = listings.find(entry => entry.listing_id === listingId);
  assert.deepEqual([listing.base, listing.name, listing.providers], [SOURCE_REPO, SOURCE_REPO, 2]);
  assert.deepEqual(listing.copies.map(copy => copy.model_id).sort(), [fullId, q8Id].sort());
  const bits = Object.fromEntries(listing.copies.map(copy => [copy.model_id, copy.bits_per_weight]));
  assert.ok(bits[q8Id] < 16 && bits[fullId] === 32, JSON.stringify(bits));
  assert.deepEqual(listing.price_range.output, { min: TOKEN_PRICE.output, max: 2 * TOKEN_PRICE.output });
  assert.ok(listing.copies.every(copy => copy.format === 'gguf' && copy.providers === 1));
  // The fixture declares no source: its own listing, under its own id.
  assert.deepEqual(listings.find(entry => entry.listing_id !== listingId).copies.map(copy => copy.model_id), [MODEL_ID]);
  // A provider lists its own copy under the same listing.
  assert.deepEqual(full.sidecar.state().local_listings.map(entry => [entry.listing_id, entry.copies.length]), [[listingId, 1]]);

  const ask = (model, provider, sidecar) => request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model, mode: 'p2p', provider, sidecar });
  const answeredBy = async (...asked) => {
    const answer = await ask(...asked);
    assert.equal(answer.status, 200, JSON.stringify(answer.body));
    return [answer.body.sidecar.model_id, answer.body.sidecar.peer];
  };
  // The cheapest copy answers a listing asked for by price; a least bits per weight leaves it out.
  assert.deepEqual(await answeredBy(listingId, { sort: 'price' }), [q8Id, idOf(q8)]);
  assert.deepEqual(await answeredBy(listingId, { sort: 'price' }, { min_bits_per_weight: 16 }), [fullId, idOf(full)]);
  assert.equal((await ask(listingId, undefined, { min_bits_per_weight: 33 })).status, 404);
  // One exact file can still be asked for.
  assert.deepEqual(await answeredBy(q8Id, { sort: 'price' }), [q8Id, idOf(q8)]);
  // When one copy's provider refuses, another copy answers.
  q8.sidecar.toggleSharing();
  assert.deepEqual(await answeredBy(listingId, { sort: 'price' }), [fullId, idOf(full)]);
  // A node that holds a copy answers a listing from it, whatever case the repository is asked for in.
  const own = await request(full, 'POST', '/v1/chat/completions', { ...CHAT, model: `hf:${SOURCE_REPO}` });
  assert.deepEqual([own.status, own.body.sidecar.mode, own.body.sidecar.model_id], [200, 'local', fullId]);

  // Each reply was billed and receipted as the exact file that gave it.
  await stateWhen(consumer, state => state.receipts_held === 4);
  await consumer.close();
  const receipts = (await readFile(join(consumerDir, 'receipts.jsonl'), 'utf8')).trimEnd().split('\n').map(line => JSON.parse(line));
  assert.deepEqual(receipts.map(receipt => receipt.model_id).sort(), [q8Id, fullId, q8Id, fullId].sort());
});

test('weights nothing can be read of join the listing of the source their owner states, which peers are told and a restart keeps, and are still billed as their own model', { timeout: TIMEOUT_MS }, async t => {
  // An engine of custom weights that reports only a name, beside a file that declares the source itself.
  const declaring = await rewrittenGguf(MODEL, join(await scratchDir(), 'declaring.gguf'), { 'general.source.repo_url': `https://huggingface.co/${SOURCE_REPO}` });
  const [custom, declared, relay] = await Promise.all([startKeyedEngine(t, '', 'flashnext'), ENGINES['llama-server'](t, declaring, { alias: 'declared' }), startRelay(t)]);
  const ownerDir = await scratchDir();
  const owner = await startNode(t, { ...pinned(relay), ...sharing(custom), model_sources: { flashnext: SOURCE_REPO } }, ownerDir);
  const other = await startNode(t, { ...pinned(relay), ...sharing(declared) });
  const consumerDir = await scratchDir();
  const consumer = await startNode(t, pinned(relay), consumerDir);
  await offering(consumer, owner, other);
  const listingId = `hf:${SOURCE_REPO.toLowerCase()}`;
  const customId = modelIdOf(null, 'flashnext');

  const ownFacts = node => node.sidecar.state().engines[0].models[0].facts;
  assert.deepEqual([ownFacts(owner).converted_from, ownFacts(owner).source_stated], [SOURCE_REPO, true]);
  assert.deepEqual(owner.sidecar.state().local_listings.map(listing => [listing.listing_id, listing.base]), [[listingId, SOURCE_REPO]]);
  // Peers are told the source as a claim like any other, and group the model with the copies that declare it.
  const { network_models: models, network_listings: listings } = await stateWhen(consumer, state => state.network_listings.some(listing => listing.listing_id === listingId && listing.copies.length === 2));
  const offered = models.find(model => model.model_id === customId);
  assert.deepEqual([offered.converted_from, offered.verified], [SOURCE_REPO, false]);
  assert.deepEqual(listings.find(listing => listing.listing_id === listingId).copies.map(copy => copy.model_id).sort(), [customId, ...models.filter(model => model.model_id !== customId).map(model => model.model_id)].sort());

  // Asked for by the listing, it answers as itself, and is billed and receipted as itself.
  const answer = await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: listingId, mode: 'p2p', provider: { only: [idOf(owner)] } });
  assert.equal(answer.status, 200, JSON.stringify(answer.body));
  assert.deepEqual([answer.body.sidecar.model_id, answer.body.sidecar.peer], [customId, idOf(owner)]);
  await stateWhen(consumer, state => state.receipts_held === 1);
  await consumer.close();
  const [receipt] = (await readFile(join(consumerDir, 'receipts.jsonl'), 'utf8')).trimEnd().split('\n').map(line => JSON.parse(line));
  assert.equal(receipt.model_id, customId);

  // The statement is a setting, so the model is in the same listing after a restart.
  await owner.close();
  const restarted = await startNode(t, ALONE, ownerDir);
  assert.deepEqual([ownFacts(restarted).converted_from, ownFacts(restarted).source_stated], [SOURCE_REPO, true]);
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
