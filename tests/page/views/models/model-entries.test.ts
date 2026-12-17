// views/models/model-entries.ts: how what the owner types about a model is read.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../../support/page-imports.ts';

// The module reads the page's saved views as it loads: an empty browser store.
Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: { getItem: () => null, setItem: () => {}, removeItem: () => {} } });
const { numberIn, typedPrice } = await pageModule('views/models/model-entries.ts');
const field = (value: string) => ({ value });

test('a number typed in a field is read with its thousands commas, and an empty field is no number', () => {
  assert.equal(numberIn(field('')), undefined);
  assert.equal(numberIn(field('   ')), undefined);
  assert.equal(numberIn(field('7.5')), 7.5);
  assert.equal(numberIn(field(' 12 ')), 12);
  assert.equal(numberIn(field('1,500')), 1500);
  assert.equal(numberIn(field('2,500,000.5')), 2_500_000.5);
  // A comma that does not part thousands is not read as one: "1,5" is not fifteen.
  assert.ok(Number.isNaN(numberIn(field('1,5'))));
  assert.ok(Number.isNaN(numberIn(field('12,34,567'))));
  assert.ok(Number.isNaN(numberIn(field('lots'))));
});

test('a typed price is read as base units for each part filled in, and nothing when neither is', () => {
  assert.equal(typedPrice([field(''), field('  ')]), undefined);
  assert.deepEqual(typedPrice([field('0.5'), field('2')]), { input: 5_000, output: 20_000 });
  assert.deepEqual(typedPrice([field(''), field('1.5k')]), { output: 15_000_000 });
  // Text that is no amount of credits is sent as typed, for the node to refuse.
  assert.deepEqual(typedPrice([field('1,5'), field('')]), { input: '1,5' });
});
