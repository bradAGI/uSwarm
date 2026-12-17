import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

import {
  DEFAULT_FILTERS, EXPLORE_SORTS, OTHER_LEVEL, SIZE_BUCKETS, apiKindOf, apiSnippet, catalogCapabilities, catalogEntries, catalogQuantizations, filteredCatalog, highestOutputPrice,
  sortedCatalog,
} from '../../../src/shared/ui/explore.ts';
import { STATED_QUANTIZATIONS, statedQuantization } from '../../../src/shared/models/quantization.ts';
import { networkListings } from '../../../src/shared/models/listings.ts';
import { generator } from '../../support/receipt-fixtures.ts';
import { absent, requirement } from '../../support/requirements.ts';

const UNKNOWN = { license: 'unknown', sharing: 'unknown', paid_serving: 'unknown' };
const APACHE = { license: 'Apache-2.0', sharing: 'allowed', paid_serving: 'allowed' };
const NO_SALE = { license: 'Llama-3.1', sharing: 'allowed', paid_serving: 'forbidden' };

const offer = (peer_id, nickname, output, figures = {}) => ({
  peer_id, nickname, price: { input: output / 4, output }, loaded: null, far_above_typical: false, standing: 0,
  success_rate: null, tokens_per_second: null, first_token_ms: null, checks: null, ...figures,
});

// A network model as the state lists it (PeerNetwork.models()).
const networkModel = (model_id, overrides: any = {}) => {
  const offers = overrides.offers ?? [offer('p1', 'one', 100)];
  return {
    model_id, name: model_id, fingerprint: null, verified: true, format: 'gguf', bits_per_weight: 4, quantization: null, file_bytes: 1e9, active_bytes: 1e9, context_length: null,
    converted_from: null, repository: null, declared_name: null, parameters: null, license: null, ollama_tag: null,
    capabilities: ['chat'], license_terms: UNKNOWN, answered: 0, typical_price: offers[0].price, price: offers[0].price,
    ...overrides, offers, peers: offers.length,
  };
};

const entriesOf = models => catalogEntries(networkListings(models), models);
const ids = entries => entries.map(entry => entry.id);

test('a listing of several copies is one entry asked for by the listing, a model alone by its own id, with its best figures and every copy\'s offers', () => {
  const models = [
    networkModel('q4', { converted_from: 'Qwen/Qwen3-0.6B', bits_per_weight: 4.5, capabilities: ['chat', 'tools'], answered: 3, license_terms: APACHE,
      offers: [offer('p1', 'alpha', 200, { tokens_per_second: 40, first_token_ms: 300, success_rate: 0.5 })] }),
    networkModel('q8', { converted_from: 'qwen/qwen3-0.6b', bits_per_weight: 8.5, verified: false, capabilities: ['chat', 'images'], answered: 2,
      offers: [offer('p2', 'beta', 100, { tokens_per_second: 90, first_token_ms: 500, success_rate: 1 }), offer('p3', 'gamma', 400)] }),
    networkModel('solo', { offers: [offer('p1', 'alpha', 50)] }),
  ];
  const [listing, solo] = entriesOf(models);
  assert.equal(listing.id, 'hf:qwen/qwen3-0.6b');
  assert.equal(listing.target, 'hf:qwen/qwen3-0.6b');
  assert.deepEqual(listing.copies.map(copy => copy.model_id), ['q4', 'q8']);
  assert.deepEqual(listing.offers.map(found => [found.peer_id, found.model_id]), [['p1', 'q4'], ['p2', 'q8'], ['p3', 'q8']]);
  assert.equal(listing.providers, 3);
  assert.deepEqual(listing.price, { input: 25, output: 100 });
  assert.equal(listing.tokens_per_second, 90);
  assert.equal(listing.first_token_ms, 300);
  assert.equal(listing.success_rate, 1);
  assert.deepEqual(listing.capabilities, ['chat', 'tools', 'images']);
  assert.equal(listing.answered, 5);
  assert.equal(listing.verified, 1);
  assert.deepEqual(listing.licenses, [APACHE, UNKNOWN]);
  assert.deepEqual(listing.nicknames, ['alpha', 'beta', 'gamma']);
  // Nobody has answered for this one: its figures are unknown, never zero.
  assert.equal(solo.target, 'solo');
  assert.deepEqual([solo.tokens_per_second, solo.first_token_ms, solo.success_rate], [null, null, null]);
});

test('an entry is named by what its copies say they are, and a model alone says the id its engine serves it as where that differs', () => {
  const models = [
    networkModel('q4', { name: 'qwen-q4', converted_from: 'Qwen/Qwen3-0.6B' }),
    networkModel('q8', { name: 'qwen-q8', converted_from: 'Qwen/Qwen3-0.6B' }),
    networkModel('flash', { name: 'flashnext', converted_from: 'Qwen/Qwen3.8-Flash-Next' }),
    networkModel('declared', { name: 'tunnel', declared_name: 'Stories 260K' }),
    networkModel('bare', { name: 'org/bare-model' }),
  ];
  const named = Object.fromEntries(entriesOf(models).map(entry => [entry.target, [entry.title, entry.publisher, entry.served_as]]));
  assert.deepEqual(named, {
    'hf:qwen/qwen3-0.6b': ['Qwen3-0.6B', 'Qwen', null],
    flash: ['Qwen3.8-Flash-Next', 'Qwen', 'flashnext'],
    declared: ['Stories 260K', null, 'tunnel'],
    bare: ['org/bare-model', null, null],
  });
  // Search finds a model by the name shown as well as by the id it is served as.
  for (const query of ['stories', 'tunnel']) assert.deepEqual(ids(filteredCatalog(entriesOf(models), { ...DEFAULT_FILTERS, query })), ['declared']);
});

test('search finds a listing by its model, its publisher, a copy\'s name or a provider\'s nickname, every word in any case', () => {
  const models = [
    networkModel('qwen-copy', { converted_from: 'Qwen/Qwen3-0.6B', offers: [offer('p1', 'Kitchen Box', 100)] }),
    networkModel('llama3.2:1b', { offers: [offer('p2', 'attic', 100)] }),
  ];
  const entries = entriesOf(models);
  const found = query => ids(filteredCatalog(entries, { ...DEFAULT_FILTERS, query }));
  assert.deepEqual(found('qwen3'), ['hf:qwen/qwen3-0.6b']);
  assert.deepEqual(found('QWEN '), ['hf:qwen/qwen3-0.6b']);
  assert.deepEqual(found('qwen-copy'), ['hf:qwen/qwen3-0.6b']);
  assert.deepEqual(found('kitchen'), ['hf:qwen/qwen3-0.6b']);
  assert.deepEqual(found('kitchen llama'), []);
  assert.deepEqual(found('attic llama'), ['llama3.2:1b']);
  assert.deepEqual(found(''), ['hf:qwen/qwen3-0.6b', 'llama3.2:1b']);
});

test('each filter keeps exactly the listings that meet it', () => {
  const models = [
    networkModel('tools-apache', { capabilities: ['chat', 'tools'], license_terms: APACHE, file_bytes: 2e9, quantization: statedQuantization('Q4_K_M'), offers: [offer('p1', 'a', 100), offer('p2', 'b', 100)] }),
    networkModel('images-nosale', { capabilities: ['chat', 'images'], license_terms: NO_SALE, file_bytes: 8e9, quantization: statedQuantization('Q8_0'), offers: [offer('p1', 'a', 300)] }),
    networkModel('embed-unknown', { capabilities: ['embeddings'], verified: false, file_bytes: null, offers: [offer('p3', 'c', 50)] }),
    networkModel('big', { file_bytes: 40e9, license_terms: APACHE, quantization: statedQuantization('Q6_K'), offers: [offer('p1', 'a', 900)] }),
  ];
  const entries = entriesOf(models);
  const kept = change => ids(filteredCatalog(entries, { ...DEFAULT_FILTERS, ...change })).sort();
  assert.deepEqual(kept({}), ['big', 'embed-unknown', 'images-nosale', 'tools-apache']);
  assert.deepEqual(kept({ capabilities: ['chat', 'tools'] }), ['tools-apache']);
  assert.deepEqual(kept({ capabilities: ['embeddings'] }), ['embed-unknown']);
  assert.deepEqual(kept({ maxOutputPrice: 300 }), ['embed-unknown', 'images-nosale', 'tools-apache']);
  assert.deepEqual(kept({ sizes: ['small'] }), ['tools-apache']);
  assert.deepEqual(kept({ sizes: ['medium', 'large'] }), ['big', 'images-nosale']);
  assert.deepEqual(kept({ sharing: true }), ['big', 'embed-unknown', 'images-nosale', 'tools-apache']);
  assert.deepEqual(kept({ sharing: true, unknownLicense: false }), ['big', 'images-nosale', 'tools-apache']);
  assert.deepEqual(kept({ paidServing: true, unknownLicense: false }), ['big', 'tools-apache']);
  assert.deepEqual(kept({ unknownLicense: false }), ['big', 'images-nosale', 'tools-apache']);
  assert.deepEqual(kept({ severalProviders: true }), ['tools-apache']);
  assert.deepEqual(kept({ verifiedOnly: true }), ['big', 'images-nosale', 'tools-apache']);
  // By OpenRouter's levels, as a request names them, beside one for a quantization no level names and one for none known.
  assert.deepEqual(catalogQuantizations(entries), ['int4', 'int8', OTHER_LEVEL, 'unknown']);
  assert.deepEqual(kept({ quantizations: ['int4'] }), ['tools-apache']);
  assert.deepEqual(kept({ quantizations: ['int4', 'int8'] }), ['images-nosale', 'tools-apache']);
  assert.deepEqual(kept({ quantizations: [OTHER_LEVEL] }), ['big']);
  assert.deepEqual(kept({ quantizations: ['unknown'] }), ['embed-unknown']);
});

test('a listing is in the quantization level of each of its copies, and shows each label its copies claim once', () => {
  const models = [
    networkModel('q4', { converted_from: 'a/one', quantization: statedQuantization('Q4_K_M') }),
    networkModel('q4-again', { converted_from: 'a/one', quantization: statedQuantization('Q4_K_M') }),
    networkModel('mx', { converted_from: 'a/one', quantization: statedQuantization('MXFP4_MOE') }),
    networkModel('none', { converted_from: 'a/one' }),
  ];
  const [entry] = entriesOf(models);
  assert.deepEqual(entry.quantizations, ['int4', 'mxfp4', 'unknown']);
  assert.deepEqual(entry.quantization_labels, ['Q4_K_M', 'MXFP4_MOE']);
});

test('a listing\'s context is the least its copies claim, so that every copy takes what it shows, and none when no copy claims one', () => {
  const [entry] = entriesOf([
    networkModel('long', { converted_from: 'a/one', context_length: 262_144 }),
    networkModel('short', { converted_from: 'a/one', context_length: 32_768 }),
    networkModel('unsaid', { converted_from: 'a/one' }),
  ]);
  assert.equal(entry.context_length, 32_768);
  assert.equal(entriesOf([networkModel('unsaid')])[0].context_length, null);
});

test('the size buckets meet end to end, so every known size falls in exactly one', () => {
  const random = generator(7);
  for (let i = 0; i < 500; i++) {
    const bytes = Math.floor(random() * 80e9) + 1;
    assert.equal(SIZE_BUCKETS.filter(bucket => (bucket.min ?? 0) <= bytes && bytes < (bucket.max ?? Infinity)).length, 1, `${bytes} bytes`);
  }
  for (const [lower, upper] of SIZE_BUCKETS.slice(0, -1).map((bucket, i) => [bucket, SIZE_BUCKETS[i + 1]])) assert.equal(lower.max, upper.min);
});

// A catalog of random listings, the same for a seed.
function randomCatalog(seed) {
  const random = generator(seed);
  const pick = list => list[Math.floor(random() * list.length)];
  const maybe = value => (random() < 0.3 ? null : value);
  const models = Array.from({ length: 1 + Math.floor(random() * 12) }, (_, i) => networkModel(`m${i}`, {
    converted_from: pick(['a/one', 'b/two', null, null]),
    capabilities: ['chat', 'tools', 'images', 'embeddings'].filter(() => random() < 0.5),
    license_terms: pick([UNKNOWN, APACHE, NO_SALE]),
    verified: random() < 0.6,
    file_bytes: maybe(Math.floor(random() * 50e9)),
    quantization: maybe(statedQuantization(pick(STATED_QUANTIZATIONS))),
    answered: Math.floor(random() * 5),
    offers: Array.from({ length: 1 + Math.floor(random() * 3) }, (_, j) => offer(`p${j}`, pick(['x', 'y', 'z']), 1 + Math.floor(random() * 1000), {
      tokens_per_second: maybe(random() * 100), first_token_ms: maybe(random() * 2000), success_rate: maybe(random()),
    })),
  }));
  const filters = {
    ...DEFAULT_FILTERS,
    query: pick(['', 'm1', 'x', 'one']),
    capabilities: ['chat', 'tools'].filter(() => random() < 0.3),
    maxOutputPrice: random() < 0.5 ? null : Math.floor(random() * 1000),
    sizes: SIZE_BUCKETS.map(bucket => bucket.key).filter(() => random() < 0.3),
    sharing: random() < 0.3, paidServing: random() < 0.3, unknownLicense: random() < 0.7,
    severalProviders: random() < 0.3, verifiedOnly: random() < 0.3,
    quantizations: ['int4', 'fp8', OTHER_LEVEL, 'unknown'].filter(() => random() < 0.2),
  };
  return { entries: entriesOf(models), filters };
}

test('filtering only ever takes listings away, keeps their order, and gives the same answer again', () => {
  for (let seed = 1; seed <= 300; seed++) {
    const { entries, filters } = randomCatalog(seed);
    const kept = filteredCatalog(entries, filters);
    assert.deepEqual(ids(kept), ids(entries).filter(id => ids(kept).includes(id)), `seed ${seed}`);
    assert.deepEqual(ids(filteredCatalog(kept, filters)), ids(kept), `seed ${seed}`);
    assert.deepEqual(ids(filteredCatalog(entries, DEFAULT_FILTERS)), ids(entries), `seed ${seed}`);
  }
});

test('every sort orders the whole catalog by its own measure, unknown figures last, and does not depend on the order it was given', () => {
  const measures = {
    popular: entry => [-entry.answered, -entry.providers],
    cheapest: entry => [entry.price.output, entry.price.input],
    fastest: entry => [entry.tokens_per_second === null ? Infinity : -entry.tokens_per_second, entry.first_token_ms ?? Infinity],
  };
  assert.deepEqual(EXPLORE_SORTS, Object.keys(measures));
  const before = (a, b) => {
    for (const [i, value] of a.entries()) if (value !== b[i]) return value < b[i];
    return true;
  };
  for (let seed = 1; seed <= 300; seed++) {
    const { entries } = randomCatalog(seed);
    for (const sort of EXPLORE_SORTS) {
      const sorted = sortedCatalog(entries, sort);
      assert.deepEqual(ids(sorted).sort(), ids(entries).sort(), `seed ${seed}, ${sort}`);
      for (let i = 1; i < sorted.length; i++) assert.ok(before(measures[sort](sorted[i - 1]), measures[sort](sorted[i])), `seed ${seed}, ${sort}`);
      assert.deepEqual(ids(sortedCatalog([...entries].reverse(), sort)), ids(sorted), `seed ${seed}, ${sort}`);
    }
  }
});

test('the price filter reaches every listing\'s price, and the catalog offers every capability one of its listings has, once', () => {
  for (let seed = 1; seed <= 100; seed++) {
    const { entries } = randomCatalog(seed);
    assert.deepEqual(ids(filteredCatalog(entries, { ...DEFAULT_FILTERS, maxOutputPrice: highestOutputPrice(entries) })), ids(entries));
    const offered = catalogCapabilities(entries);
    assert.equal(new Set(offered).size, offered.length);
    assert.deepEqual([...offered].sort(), [...new Set(entries.flatMap(entry => entry.capabilities))].sort());
  }
  assert.equal(highestOutputPrice([]), 0);
});

test('a listing is asked for through the API as a chat when it chats, else as what it does', () => {
  assert.equal(apiKindOf(['tools', 'chat', 'completions']), 'chat');
  assert.equal(apiKindOf(['completions', 'embeddings']), 'completions');
  assert.equal(apiKindOf(['embeddings']), 'embeddings');
});

const SNIPPET_MODELS = ['hf:qwen/qwen3-0.6b', 'a "quoted" \\ name\nwith a line', 'llama3.2:1b'];
const snippets = () => SNIPPET_MODELS.flatMap(model => ['chat', 'completions', 'embeddings'].flatMap(kind => [null, 'throughput'].map(sort => ({
  model, kind, sort, code: apiSnippet({ baseUrl: 'http://127.0.0.1:47600', model, kind, sort }),
}))));

test('the API snippet names the node\'s API and the model whatever it is called, and asks for the route only when one is chosen', () => {
  for (const { model, kind, sort, code } of snippets()) {
    const where = `${kind}, sort ${sort}, model ${JSON.stringify(model)}`;
    assert.ok(code.includes(JSON.stringify('http://127.0.0.1:47600/v1')), where);
    assert.ok(code.includes(JSON.stringify(model)), where);
    assert.equal(code.includes('"sort"'), sort !== null, where);
  }
});

test('the API snippet is Python that parses, whatever the model is called', { skip: await absent('python') }, async () => {
  const python = await requirement('python') as string;
  for (const { model, kind, sort, code } of snippets()) {
    await promisify(execFile)(python, ['-c', 'import ast, sys; ast.parse(sys.argv[1])', code]).catch(err => {
      throw new Error(`${kind}, sort ${sort}, model ${JSON.stringify(model)}: ${err.stderr}`);
    });
  }
});
