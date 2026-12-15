import { test } from 'node:test';
import assert from 'node:assert/strict';

import { groupedByListing, isListingId, listingIdOf, listingOf,localListings, meetsBits, networkListings, priceRange } from '../../../src/shared/models/listings.ts';
import { generator } from '../../support/receipt-fixtures.ts';

const file = fill => ({ kind: 'sha256', value: fill.repeat(64) });
const revision = repo => ({ kind: 'hf-revision', value: `${repo}@${'c'.repeat(40)}` });
const model = (model_id, overrides = {}): any => ({ model_id, name: model_id, fingerprint: file(model_id[0]), converted_from: null, ...overrides });

test('a model is listed under the repository it declares its weights a copy of, a repository\'s own model under that repository, and anything else alone', () => {
  assert.deepEqual(listingOf(model('a', { converted_from: 'qwen/qwen3-0.6b' })), { listing_id: 'hf:qwen/qwen3-0.6b', base: 'qwen/qwen3-0.6b' });
  assert.deepEqual(listingOf(model('b', { fingerprint: revision('qwen/qwen3-0.6b') })), { listing_id: 'hf:qwen/qwen3-0.6b', base: 'qwen/qwen3-0.6b' });
  // A conversion served from its own repository is listed under what it converted.
  assert.deepEqual(listingOf(model('c', { fingerprint: revision('mlx-community/qwen3-0.6b-4bit'), converted_from: 'qwen/qwen3-0.6b' })).listing_id, 'hf:qwen/qwen3-0.6b');
  assert.deepEqual(listingOf(model('d')), { listing_id: 'd', base: null });
  assert.deepEqual(listingOf(model('e', { fingerprint: null })), { listing_id: 'e', base: null });
  assert.equal(isListingId('hf:qwen/qwen3-0.6b'), true);
  assert.equal(isListingId('qwen3:0.6b'), false);
});

test('copies are grouped by what they declare and never by name, and every model is in exactly one listing', () => {
  const sameName = [model('a', { name: 'Qwen3 0.6B' }), model('b', { name: 'Qwen3 0.6B' })];
  assert.equal(groupedByListing(sameName).length, 2, 'two files that only share a name are two listings');
  const grouped = groupedByListing([
    model('a', { name: 'one name', converted_from: 'qwen/qwen3-0.6b' }),
    model('b', { name: 'another', fingerprint: revision('qwen/qwen3-0.6b') }),
    model('c', { name: 'one name' }),
  ]);
  assert.deepEqual(grouped.map(listing => [listing.listing_id, listing.name, listing.copies.map(copy => copy.model_id)]), [
    ['hf:qwen/qwen3-0.6b', 'qwen/qwen3-0.6b', ['a', 'b']], ['c', 'one name', ['c']],
  ]);

  const random = generator(3);
  const bases = ['x/one', 'x/two', null];
  for (let run = 0; run < 200; run++) {
    const models = Array.from({ length: Math.floor(random() * 12) }, (_, i) => model(`${i}`.padStart(2, 'm'), {
      name: ['same', 'other'][Math.floor(random() * 2)],
      converted_from: bases[Math.floor(random() * bases.length)],
      fingerprint: random() < 0.3 ? revision(bases[Math.floor(random() * 2)]) : file('f'),
    }));
    const listings = groupedByListing(models);
    assert.deepEqual(listings.flatMap(listing => listing.copies).map(copy => copy.model_id).sort(), models.map(copy => copy.model_id).sort());
    assert.equal(new Set(listings.map(listing => listing.listing_id)).size, listings.length);
    for (const listing of listings) for (const copy of listing.copies) assert.equal(listingOf(copy).listing_id, listing.listing_id);
  }
});

test('a listing is keyed by its repository in any case and named by it as its copies write it: the form most providers declare, then the first in code-point order', () => {
  assert.deepEqual(listingOf(model('a', { converted_from: 'Qwen/Qwen3-0.6B' })), { listing_id: 'hf:qwen/qwen3-0.6b', base: 'Qwen/Qwen3-0.6B' });
  // A repository's own model is named as the engine serving it writes it; its fingerprint holds it in lowercase.
  assert.deepEqual(listingOf(model('b', { fingerprint: revision('qwen/qwen3-0.6b'), repository: 'Qwen/Qwen3-0.6B' })), { listing_id: 'hf:qwen/qwen3-0.6b', base: 'Qwen/Qwen3-0.6B' });
  assert.equal(listingIdOf('HF:Qwen/Qwen3-0.6B'), null);
  assert.equal(listingIdOf('hf:Qwen/Qwen3-0.6B'), 'hf:qwen/qwen3-0.6b');

  const forms = ['Qwen/Qwen3-0.6B', 'qwen/qwen3-0.6b', 'QWEN/Qwen3-0.6b'];
  const random = generator(5);
  const named = copies => networkListings(copies.map(copy => ({ ...copy, offers: [], typical_price: null })))[0];
  for (let run = 0; run < 200; run++) {
    const copies = Array.from({ length: 1 + Math.floor(random() * 6) }, (_, i) => model(`c${i}`, { converted_from: forms[Math.floor(random() * forms.length)], peers: 1 + Math.floor(random() * 4) }));
    const votes = new Map();
    for (const copy of copies) votes.set(copy.converted_from, (votes.get(copy.converted_from) ?? 0) + copy.peers);
    const most = Math.max(...votes.values());
    const expected = [...votes].filter(([, count]) => count === most).map(([form]) => form).sort()[0];
    const listing = named(copies);
    assert.deepEqual([listing.listing_id, listing.base, listing.name], ['hf:qwen/qwen3-0.6b', expected, expected]);
    // Every node names it alike, whatever order its copies came in.
    assert.equal(named([...copies].reverse()).base, expected);
  }
  // On this device each copy counts once, however many peers serve the same file.
  const local = (model_id, converted_from, peers) => ({ ...model(model_id), facts: { converted_from, repository: null }, price: { input: 1, output: 4 }, peers });
  assert.equal(localListings([local('a', 'qwen/qwen3-0.6b', 9), local('b', 'Qwen/Qwen3-0.6B', 0), local('c', 'Qwen/Qwen3-0.6B', 0)])[0].base, 'Qwen/Qwen3-0.6B');
});

test('a network listing counts each provider once across its copies, and gives each part\'s price range and the best speed measured', () => {
  const offer = (peer_id, output, tokens_per_second = null) => ({ peer_id, price: { input: output / 4, output }, tokens_per_second });
  const copy = (model_id, offers, overrides?) => ({ ...model(model_id), verified: true, format: 'gguf', bits_per_weight: 4.5, file_bytes: 1e9, peers: offers.length, typical_price: offers[0].price, offers, ...overrides });
  const [listing, alone] = networkListings([
    copy('a', [offer('p1', 400, 30), offer('p2', 800)], { converted_from: 'x/base' }),
    copy('b', [offer('p1', 200, 55)], { converted_from: 'x/base', bits_per_weight: 8 }),
    copy('c', [offer('p3', 100)]),
  ]);
  assert.deepEqual([listing.listing_id, listing.providers, listing.best_tokens_per_second], ['hf:x/base', 2, 55]);
  assert.deepEqual(listing.price_range, { input: { min: 50, max: 200 }, output: { min: 200, max: 800 } });
  assert.deepEqual(listing.copies.map(entry => [entry.model_id, entry.bits_per_weight, entry.providers, entry.price_range.output]), [
    ['a', 4.5, 2, { min: 400, max: 800 }], ['b', 8, 1, { min: 200, max: 200 }],
  ]);
  assert.deepEqual([alone.listing_id, alone.base, alone.providers, alone.best_tokens_per_second], ['c', null, 1, null]);
});

test('a device\'s listings keep sharing and price per copy and give the range across copies', () => {
  const local = (model_id, output, converted_from) => ({
    ...model(model_id), facts: { format: 'gguf', bits_per_weight: 4, file_bytes: 1e6, converted_from }, verified: true,
    price: { input: output / 4, output }, shared: model_id === 'a', share_requested: model_id === 'a', peers: 0,
  });
  const [listing, alone] = localListings([local('a', 400, 'x/base'), local('b', 800, 'x/base'), local('c', 100, null)]);
  assert.deepEqual(listing.copies.map(copy => [copy.model_id, copy.shared, copy.price.output]), [['a', true, 400], ['b', false, 800]]);
  assert.deepEqual(listing.price_range.output, { min: 400, max: 800 });
  assert.deepEqual(alone.copies.length, 1);
  assert.equal(priceRange([]), null);
});

test('a least bits per weight is met only by a copy that states at least that many', () => {
  assert.equal(meetsBits(null, null), true);
  assert.equal(meetsBits(4.5, 4), true);
  assert.equal(meetsBits(3.9, 4), false);
  assert.equal(meetsBits(null, 4), false);
});
