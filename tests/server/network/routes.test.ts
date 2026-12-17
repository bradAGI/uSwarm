// What a client asks of the peers that answer it: a route (cheapest, fastest writer, quickest
// start), the peers it names, a price limit, and models to fall back on, between real nodes.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { promisify } from 'node:util';

import { fromBaseUnits } from '../../../src/shared/economy/money.ts';
import { postedPrice } from '../../../src/shared/economy/pricing.ts';
import { RECENT_REQUESTS, ROUTE_SORTS } from '../../../src/shared/economy/provider-score.ts';
import { modelIdOf } from '../../../src/server/engines/engine-registry.ts';
import {
  ALONE, CHAT, llamaServerOrStandIn, MODEL, MODEL_ID, TOKEN_MAX_PRICE, TOKEN_PRICE, idOf, offering, pinned, pushedStateWhen, request, rewrittenGguf, scratchDir,
  sha256OfFile, sharing, startKeyedEngine, startNode, startNodeProcess, startRelay, startUsagelessEngine, stateWhen,
} from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';

const TIMEOUT_MS = 300_000;
// How long the engine that is slow to start waits before its first token, and how long the
// slow writer waits between tokens: far apart from what llama-server takes for the fixture.
const SLOW_START_MS = 1500;
// Far slower than llama-server writes even on a loaded machine, so throughput tells them apart.
const SLOW_PIECE_MS = 500;
// Where the fixture's weights come from: the repository its copies below say they were converted from, written
// in a case of its own, which the hub takes as the same repository.
const SOURCE_REPO = 'Karpathy/TinyLlamas';
const run = promisify(execFile);

test('a route puts first the cheaper, the faster or the quicker provider where the balanced order would not, and a request\'s peers and price limit are honored', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  // Three engines that hold the same file: llama-server, and two that name it but are slow,
  // one to start and one to write. The fast one asks twice the others' price.
  const [fastEngine, startEngine, writerEngine, untriedEngine] = await Promise.all([
    llamaServerOrStandIn(t),
    startKeyedEngine(t, '', 'slow-start', MODEL, { firstPauseMs: SLOW_START_MS }),
    startKeyedEngine(t, '', 'slow-writer', MODEL, { piecePauseMs: SLOW_PIECE_MS }),
    llamaServerOrStandIn(t),
  ]);
  const serving = (engine, nickname, price = TOKEN_PRICE) => startNode(t, { ...pinned(relay), ...sharing(engine), model_base_prices: { [engine.model]: price }, nickname });
  const [fast, slowStart, slowWriter, untried] = await Promise.all([
    serving(fastEngine, 'fast', postedPrice(TOKEN_PRICE, 2)), serving(startEngine, 'slow start'), serving(writerEngine, 'slow writer'), serving(untriedEngine, 'untried'),
  ]);
  const consumer = await startNode(t, pinned(relay));
  await offering(consumer, fast, slowStart, slowWriter, untried);
  const ask = async (provider, uswarm?) => {
    const answer = await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'p2p', provider, uswarm });
    assert.equal(answer.status, 200, JSON.stringify(answer.body));
    return answer.body.uswarm;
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
  // The slow starter waits SLOW_START_MS on purpose; the fast one is compared with it rather than with
  // a fixed bound, which a loaded machine can pass for llama-server too.
  assert.ok(quickStart.first_token_ms < cheapStart.first_token_ms, JSON.stringify([quickStart, cheapStart]));
  const seen = (await request(consumer, 'GET', '/api/state')).body.network_models[0].offers;
  const firstToken = node => seen.find(offer => offer.peer_id === idOf(node)).first_token_ms;
  assert.ok(firstToken(slowStart) >= SLOW_START_MS && firstToken(fast) < firstToken(slowStart), JSON.stringify(seen));

  // Every route the state offers a page is one a request may ask for. Between the fast, dear peer and
  // the cheap, slow writer, price picks the cheap one (throughput and latency are checked above).
  const { route_sorts: sorts } = (await request(consumer, 'GET', '/api/state')).body;
  assert.deepEqual([...sorts].sort(), [...ROUTE_SORTS].sort());
  // Throughput between these two is checked above; under load a second timing check of it is noise.
  const expected = { price: slowWriter };
  for (const sort of sorts) {
    const chosen = await ask({ sort, ...writers });
    if (expected[sort]) assert.equal(chosen.peer, idOf(expected[sort]), `sort ${sort}`);
  }

  // A full record makes the dearer peer the balanced choice over an untried one; price still takes the cheaper.
  for (let i = 0; i < RECENT_REQUESTS; i++) await ask({ only: ids(fast) });
  const proven = { only: ids(fast, untried) };
  assert.equal((await ask(proven)).peer, idOf(fast));
  assert.equal((await ask({ ...proven, sort: 'price' })).peer, idOf(untried));

  // The peers named first are asked first; without fallbacks, only they are.
  assert.equal((await ask({ order: ids(slowWriter, fast) })).peer, idOf(slowWriter));
  assert.equal((await ask({ order: ids(slowStart), allow_fallbacks: false, sort: 'latency' })).peer, idOf(slowStart));

  // A price limit of the request's own, per million tokens as OpenRouter takes it (each 1 a million base units of credit), leaves out whoever asks more, part by part.
  const perMillion = credits => Number(fromBaseUnits(credits, 6));
  const cheapOnly = await ask({ sort: 'throughput', max_price: { completion: perMillion(TOKEN_PRICE.output) } });
  assert.notEqual(cheapOnly.peer, idOf(fast));
  assert.deepEqual(cheapOnly.price, TOKEN_PRICE);
  // A request whose rules leave nobody is refused as finding no provider, and nobody is asked.
  const before = (await request(consumer, 'GET', '/api/state')).body.totals.used;
  for (const [provider, uswarm] of [
    [{ ignore: ids(fast, slowStart, slowWriter, untried) }, undefined],
    [{ only: [] }, undefined],
    [{ max_price: { completion: perMillion(TOKEN_PRICE.output - 1) } }, undefined],
    [{ max_price: { prompt: perMillion(TOKEN_PRICE.input - 1) } }, undefined],
  ]) {
    const refused = await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'p2p', provider, uswarm });
    assert.equal(refused.status, 404, JSON.stringify(refused.body));
  }
  assert.equal((await request(consumer, 'GET', '/api/state')).body.totals.used, before);
});

test('copies that declare the same source are one listing, which routes across them within a least bits per weight while each file is billed as itself', { timeout: TIMEOUT_MS, skip: await absent('llama-quantize') }, async t => {
  const dir = await scratchDir();
  // Two copies of the fixture's weights that say where they were converted from, as llama.cpp's
  // converter writes it: one at full precision, one quantized to eight bits. The fixture itself says nothing.
  const source = { 'general.source.repo_url': `https://huggingface.co/${SOURCE_REPO}` };
  await run('llama-quantize', [MODEL, join(dir, 'q8-bare.gguf'), 'Q8_0']);
  const [fullCopy, q8Copy] = await Promise.all([
    rewrittenGguf(MODEL, join(dir, 'full.gguf'), source), rewrittenGguf(join(dir, 'q8-bare.gguf'), join(dir, 'q8.gguf'), source),
  ]);
  const [fullEngine, q8Engine, bareEngine, relay] = await Promise.all([
    llamaServerOrStandIn(t, fullCopy, { alias: 'full' }), llamaServerOrStandIn(t, q8Copy, { alias: 'q8' }), llamaServerOrStandIn(t), startRelay(t),
  ]);
  const serving = (engine, price = TOKEN_PRICE) => startNode(t, { ...pinned(relay), ...sharing(engine), model_base_prices: { [engine.model]: price } });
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
  assert.deepEqual(full.facade.state().local_listings.map(entry => [entry.listing_id, entry.copies.length]), [[listingId, 1]]);

  const ask = (model, provider?, uswarm?) => request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model, mode: 'p2p', provider, uswarm });
  const answeredBy = async (...asked: Parameters<typeof ask>) => {
    const answer = await ask(...asked);
    assert.equal(answer.status, 200, JSON.stringify(answer.body));
    return [answer.body.uswarm.model_id, answer.body.uswarm.peer];
  };
  // The cheapest copy answers a listing asked for by price; a least bits per weight leaves it out.
  assert.deepEqual(await answeredBy(listingId, { sort: 'price' }), [q8Id, idOf(q8)]);
  assert.deepEqual(await answeredBy(listingId, { sort: 'price' }, { min_bits_per_weight: 16 }), [fullId, idOf(full)]);
  assert.equal((await ask(listingId, undefined, { min_bits_per_weight: 33 })).status, 404);
  // One exact file can still be asked for.
  assert.deepEqual(await answeredBy(q8Id, { sort: 'price' }), [q8Id, idOf(q8)]);
  // When one copy's provider refuses, another copy answers.
  q8.facade.toggleSharing();
  assert.deepEqual(await answeredBy(listingId, { sort: 'price' }), [fullId, idOf(full)]);
  // A node that holds a copy answers a listing from it, whatever case the repository is asked for in.
  const own = await request(full, 'POST', '/v1/chat/completions', { ...CHAT, model: `hf:${SOURCE_REPO}` });
  assert.deepEqual([own.status, own.body.uswarm.mode, own.body.uswarm.model_id], [200, 'local', fullId]);

  // Each reply was billed and receipted as the exact file that gave it.
  await stateWhen(consumer, state => state.receipts_held === 4);
  await consumer.close();
  const receipts = (await readFile(join(consumerDir, 'receipts.jsonl'), 'utf8')).trimEnd().split('\n').map(line => JSON.parse(line));
  assert.deepEqual(receipts.map(receipt => receipt.model_id).sort(), [q8Id, fullId, q8Id, fullId].sort());
});

test('a request takes only the copies in the quantization levels it names, by what each copy\'s file states or its owner says of weights nothing can read', { timeout: TIMEOUT_MS, skip: await absent('llama-quantize') }, async t => {
  const dir = await scratchDir();
  const source = { 'general.source.repo_url': `https://huggingface.co/${SOURCE_REPO}` };
  await run('llama-quantize', [MODEL, join(dir, 'q8-bare.gguf'), 'Q8_0']);
  const [fullCopy, q8Copy] = await Promise.all([
    rewrittenGguf(MODEL, join(dir, 'full.gguf'), source), rewrittenGguf(join(dir, 'q8-bare.gguf'), join(dir, 'q8.gguf'), source),
  ]);
  const [fullEngine, q8Engine, custom, relay] = await Promise.all([
    llamaServerOrStandIn(t, fullCopy, { alias: 'full' }), llamaServerOrStandIn(t, q8Copy, { alias: 'q8' }), startKeyedEngine(t, '', 'flashnext'), startRelay(t),
  ]);
  const serving = (engine, settings?) => startNode(t, { ...pinned(relay), ...sharing(engine), ...settings });
  // The full-precision copy asks twice the eight-bit one's price, so a route by price takes the eight-bit one when it may.
  const [full, q8, stated] = await Promise.all([
    serving(fullEngine, { model_base_prices: { [fullEngine.model]: postedPrice(TOKEN_PRICE, 2) } }), serving(q8Engine), serving(custom, { model_quantizations: { flashnext: 'Q4_K_M' } }),
  ]);
  const consumer = await startNode(t, pinned(relay));
  await Promise.all([offering(consumer, full, q8, stated), offering(full, q8, stated)]);
  const [fullId, q8Id] = await Promise.all([fullCopy, q8Copy].map(async path => modelIdOf({ kind: 'sha256', value: await sha256OfFile(path) })));
  const customId = modelIdOf(null, 'flashnext');
  const listingId = `hf:${SOURCE_REPO.toLowerCase()}`;

  // Each provider tells what its copy is stored as: the fixture's 32-bit floats and llama-quantize's Q8_0 as their
  // files have them, and the custom weights as their owner states them, which nothing checks.
  assert.deepEqual([stated.facade.state().engines[0].models[0].facts.quantization_stated], [true]);
  const { network_models: models } = await stateWhen(consumer, state => state.network_models.length === 3);
  const claimed = Object.fromEntries(models.map(model => [model.model_id, model.quantization]));
  assert.deepEqual([claimed[fullId], claimed[q8Id], claimed[customId]], [
    { label: 'F32', bits: 32, scheme: 'fp' }, { label: 'Q8_0', bits: 8, scheme: 'int' }, { label: 'Q4_K_M', bits: 4, scheme: 'int' },
  ]);

  const ask = (node, model, provider) => request(node, 'POST', '/v1/chat/completions', { ...CHAT, model, mode: node === consumer ? 'p2p' : undefined, provider });
  const answeredBy = async (...asked: Parameters<typeof ask>) => {
    const answer = await ask(...asked);
    assert.equal(answer.status, 200, JSON.stringify(answer.body));
    return [answer.body.uswarm.model_id, answer.body.uswarm.peer];
  };
  // OpenRouter's levels, as a client of it writes them, choose among the copies of the listing.
  assert.deepEqual(await answeredBy(consumer, listingId, { sort: 'price' }), [q8Id, idOf(q8)]);
  assert.deepEqual(await answeredBy(consumer, listingId, { sort: 'price', quantizations: ['fp32'] }), [fullId, idOf(full)]);
  assert.deepEqual(await answeredBy(consumer, listingId, { sort: 'price', quantizations: ['fp32', 'int8'] }), [q8Id, idOf(q8)]);
  // A copy whose quantization is stated is in its level; one whose quantization is known is never "unknown".
  assert.deepEqual(await answeredBy(consumer, customId, { quantizations: ['int4'] }), [customId, idOf(stated)]);
  const before = (await request(consumer, 'GET', '/api/state')).body.totals.used;
  for (const [model, quantizations] of [[listingId, ['int4']], [listingId, ['unknown']], [listingId, []], [customId, ['int8', 'unknown']]]) {
    const refused = await ask(consumer, model, { quantizations });
    assert.equal(refused.status, 404, `${model} ${quantizations}: ${JSON.stringify(refused.body)}`);
  }
  assert.equal((await request(consumer, 'GET', '/api/state')).body.totals.used, before);
  // A node's own copy that the request rules out is passed over for a peer's, as a peer's would be.
  assert.deepEqual(await answeredBy(full, listingId, { quantizations: ['int8'] }), [q8Id, idOf(q8)]);
  assert.deepEqual(await answeredBy(full, listingId, { quantizations: ['fp32'] }), [fullId, null]);
});

test('weights nothing can be read of join the listing of the source their owner states, which peers are told and a restart keeps, and are still billed as their own model', { timeout: TIMEOUT_MS }, async t => {
  // An engine of custom weights that reports only a name, beside a file that declares the source itself.
  const declaring = await rewrittenGguf(MODEL, join(await scratchDir(), 'declaring.gguf'), { 'general.source.repo_url': `https://huggingface.co/${SOURCE_REPO}` });
  const [custom, declared, relay] = await Promise.all([startKeyedEngine(t, '', 'flashnext'), llamaServerOrStandIn(t, declaring, { alias: 'declared' }), startRelay(t)]);
  const ownerDir = await scratchDir();
  const owner = await startNode(t, { ...pinned(relay), ...sharing(custom), model_sources: { flashnext: SOURCE_REPO } }, ownerDir);
  const other = await startNode(t, { ...pinned(relay), ...sharing(declared) });
  const consumerDir = await scratchDir();
  const consumer = await startNode(t, pinned(relay), consumerDir);
  await offering(consumer, owner, other);
  const listingId = `hf:${SOURCE_REPO.toLowerCase()}`;
  const customId = modelIdOf(null, 'flashnext');

  const ownFacts = node => node.facade.state().engines[0].models[0].facts;
  assert.deepEqual([ownFacts(owner).converted_from, ownFacts(owner).source_stated], [SOURCE_REPO, true]);
  assert.deepEqual(owner.facade.state().local_listings.map(listing => [listing.listing_id, listing.base]), [[listingId, SOURCE_REPO]]);
  // Peers are told the source as a claim like any other, marked as its owner's statement, and group the model with the copies that declare it.
  const { network_models: models, network_listings: listings } = await stateWhen(consumer, state => state.network_listings.some(listing => listing.listing_id === listingId && listing.copies.length === 2));
  const offered = models.find(model => model.model_id === customId);
  assert.deepEqual([offered.converted_from, offered.source_stated, offered.verified], [SOURCE_REPO, true, false]);
  assert.deepEqual(models.filter(model => model.model_id !== customId).map(model => [model.converted_from, model.source_stated]), [[SOURCE_REPO, false]]);
  assert.deepEqual(listings.find(listing => listing.listing_id === listingId).copies.map(copy => copy.model_id).sort(), [customId, ...models.filter(model => model.model_id !== customId).map(model => model.model_id)].sort());

  // Asked for by the listing, it answers as itself, and is billed and receipted as itself.
  const answer = await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model: listingId, mode: 'p2p', provider: { only: [idOf(owner)] } });
  assert.equal(answer.status, 200, JSON.stringify(answer.body));
  assert.deepEqual([answer.body.uswarm.model_id, answer.body.uswarm.peer], [customId, idOf(owner)]);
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
    llamaServerOrStandIn(t), llamaServerOrStandIn(t, otherFile, { alias: 'other' }), startUsagelessEngine(t), startRelay(t),
  ]);
  const [stories, busy, unmetered] = await Promise.all([
    startNode(t, { ...pinned(relay), ...sharing(storiesEngine) }),
    startNode(t, { ...pinned(relay), ...sharing(otherEngine) }),
    startNode(t, { ...pinned(relay), engines: [unmeteredUrl], shared_models: ['unmetered-stories'], public_override: ['unmetered-stories'] }),
  ]);
  // Its owner has stopped serving peers: it still lists the model, and refuses every request as busy.
  busy.facade.toggleSharing();
  const consumer = await startNode(t, pinned(relay));
  await offering(consumer, stories, busy, unmetered);
  const otherId = modelIdOf({ kind: 'sha256', value: await sha256OfFile(otherFile) });
  const unmeteredId = modelIdOf(null, 'unmetered-stories');
  const ask = body => request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, mode: 'p2p', ...body });
  const answered = ({ status, body }) => [status, body.model, body.uswarm?.model_id, body.uswarm?.peer];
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
  assert.equal(cut.body.uswarm.truncated, true);
  // When every model fails, the last one's failure is the answer.
  const none = await ask({ model: MODEL_ID, models: [otherId], provider: { ignore: [idOf(stories)] } });
  assert.equal(none.status, 503, JSON.stringify(none.body));
  assert.equal((await ask({ models: [otherId, 'nobody-serves-this'] })).status, 404);
});

// Read after a graceful stop, which a process on Windows cannot be given.
test('what a provider answered is kept per model: each offer has its own speed and first token, a model never asked has none, and the fastest is chosen per model across a restart', { timeout: TIMEOUT_MS , skip: await absent('posix') }, async t => {
  const dir = await scratchDir();
  // A second model: the fixture's tensors under other metadata, a different file that still loads.
  const other = await rewrittenGguf(MODEL, join(dir, 'other.gguf'), { 'general.name': 'other' });
  const otherId = modelIdOf({ kind: 'sha256', value: await sha256OfFile(other) });
  // Each provider writes one of the two models fast and the other slowly, the other way round
  // from the other provider, so that one figure per provider would put the same one first for both.
  const [relay, fastFixture, slowOther, slowFixture, fastOther] = await Promise.all([
    startRelay(t),
    llamaServerOrStandIn(t),
    startKeyedEngine(t, '', 'slow-other', other, { piecePauseMs: SLOW_PIECE_MS }),
    startKeyedEngine(t, '', 'slow-fixture', MODEL, { piecePauseMs: SLOW_PIECE_MS }),
    llamaServerOrStandIn(t, other, { alias: 'other' }),
  ]);
  const serving = (nickname, ...engines) => startNode(t, {
    ...pinned(relay), nickname, engines: engines.map(engine => engine.url), shared_models: engines.map(engine => engine.model), public_override: engines.map(engine => engine.model),
    model_base_prices: Object.fromEntries(engines.map(engine => [engine.model, TOKEN_PRICE])),
  });
  const [first, second] = await Promise.all([serving('first', fastFixture, slowOther), serving('second', slowFixture, fastOther)]);
  const consumerDir = await scratchDir();
  const consumerOptions = ['--nostr-relays', relay.url, '--dht-bootstrap', '', '--iroh-relays', '', '--no-license-lookup', '--spot-check-every', '0', '--max-price', String(TOKEN_MAX_PRICE)];
  const bothServed = state => [MODEL_ID, otherId].every(modelId => state.network_models.find(model => model.model_id === modelId)?.offers.length === 2);
  let consumer = await startNodeProcess(t, consumerDir, consumerOptions);
  await pushedStateWhen(consumer, bothServed);
  const ask = async (model, provider) => {
    const answer = await request(consumer, 'POST', '/v1/chat/completions', { ...CHAT, model, mode: 'p2p', provider });
    assert.equal(answer.status, 200, JSON.stringify(answer.body));
    return answer.body.uswarm.peer;
  };
  const state = async () => (await request(consumer, 'GET', '/api/state')).body;
  const offer = (seen, modelId, node) => seen.network_models.find(model => model.model_id === modelId).offers.find(entry => entry.peer_id === idOf(node));
  const figures = ({ success_rate, tokens_per_second, first_token_ms }) => ({ success_rate, tokens_per_second, first_token_ms });

  for (const node of [first, second]) assert.equal(await ask(MODEL_ID, { only: [idOf(node)] }), idOf(node));
  const askedOnce = await state();
  // The model nobody was asked for has no figures, though both its providers answered for the other one.
  for (const node of [first, second]) {
    assert.deepEqual(figures(offer(askedOnce, otherId, node)), { success_rate: null, tokens_per_second: null, first_token_ms: null });
    assert.equal(offer(askedOnce, MODEL_ID, node).success_rate, 1);
    assert.equal(askedOnce.peers.find(peer => peer.peer_id === idOf(node)).success_rate, 1);
  }
  assert.equal(askedOnce.network_listings.find(listing => listing.listing_id === otherId).best_tokens_per_second, null);
  assert.ok(offer(askedOnce, MODEL_ID, first).tokens_per_second > offer(askedOnce, MODEL_ID, second).tokens_per_second, JSON.stringify(askedOnce.network_models));

  for (const node of [first, second]) assert.equal(await ask(otherId, { only: [idOf(node)] }), idOf(node));
  const learned = await state();
  const speed = (modelId, node) => offer(learned, modelId, node).tokens_per_second;
  // Each provider's two offers carry what each model did, not one figure for the provider.
  assert.ok(speed(MODEL_ID, first) > speed(otherId, first) && speed(otherId, second) > speed(MODEL_ID, second), JSON.stringify(learned.network_models));
  assert.notEqual(offer(learned, otherId, first).first_token_ms, null);
  // A peer's own figure pools every model it was asked for, so it lies between its models' and stands for neither.
  const overall = learned.peers.find(peer => peer.peer_id === idOf(first)).tokens_per_second;
  assert.ok(overall < speed(MODEL_ID, first) && overall > speed(otherId, first), JSON.stringify(learned.peers));
  assert.equal(learned.network_listings.find(listing => listing.listing_id === otherId).best_tokens_per_second, speed(otherId, second));

  // The fastest writer of each model is asked first for it.
  assert.equal(await ask(MODEL_ID, { sort: 'throughput' }), idOf(first));
  assert.equal(await ask(otherId, { sort: 'throughput' }), idOf(second));
  const before = await state();
  await consumer.stop();
  // Figures only: nothing of what was asked or answered is kept.
  assert.ok(!(await readFile(join(consumerDir, 'network-memory.json'), 'utf8')).includes(CHAT.messages[0].content));

  consumer = await startNodeProcess(t, consumerDir, consumerOptions);
  const restarted = await pushedStateWhen(consumer, bothServed);
  for (const modelId of [MODEL_ID, otherId]) {
    for (const node of [first, second]) assert.deepEqual(figures(offer(restarted, modelId, node)), figures(offer(before, modelId, node)));
  }
  assert.equal(await ask(MODEL_ID, { sort: 'throughput' }), idOf(first));
  assert.equal(await ask(otherId, { sort: 'throughput' }), idOf(second));
});
