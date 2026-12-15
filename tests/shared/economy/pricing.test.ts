import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  DEMAND_DECAY, DEMAND_RISE, MIN_PRICE, OUTPUT_PRICE_PER_INPUT_PRICE, TOKENS_PER_PRICE, UNSIZED_OUTPUT_PRICE,
  basePrice, cheaperFirst, cost, farAboveTypical, postedPrice, samePrice, steppedMultiplier, suggestedPrice, typicalPrice, withinPriceLimit,
} from '../../../src/shared/economy/pricing.ts';
import { samplePrice } from '../../support/protocol-fixtures.ts';
import { generator } from '../../support/receipt-fixtures.ts';

const MEGABYTE = 1e6;
const GIGABYTE = 1e9;

test('the suggested price is twenty credits per million tokens written for every started megabyte of active weights, a quarter of that for reading, and a gigabyte\'s when the size is not known', () => {
  const prices = [
    [1, 20], [MEGABYTE, 20], [MEGABYTE + 1, 40], [140 * MEGABYTE, 2800], [270_898_672, 5420], [GIGABYTE, 20_000],
    [4_920_739_232, 98_420], [42.5 * GIGABYTE, 850_000],
    [null, UNSIZED_OUTPUT_PRICE], [0, UNSIZED_OUTPUT_PRICE], [undefined, UNSIZED_OUTPUT_PRICE],
  ];
  for (const [bytes, output] of prices) assert.deepEqual(suggestedPrice(bytes), { input: output / OUTPUT_PRICE_PER_INPUT_PRICE, output }, String(bytes));
  // A model of unknown size is priced as a gigabyte of weights.
  assert.equal(UNSIZED_OUTPUT_PRICE, suggestedPrice(GIGABYTE).output);
});

test('a suggested price is whole and positive in both parts and never falls as the active size grows', () => {
  const random = generator(3);
  const sizes = Array.from({ length: 400 }, () => Math.floor(10 ** (random() * 12))).sort((a, b) => a - b);
  let smaller = { input: MIN_PRICE, output: MIN_PRICE };
  for (const bytes of sizes) {
    const price = suggestedPrice(bytes);
    for (const part of ['input', 'output']) {
      assert.ok(Number.isInteger(price[part]) && price[part] >= MIN_PRICE, `${bytes} bytes cost ${price[part]}`);
      assert.ok(price[part] >= smaller[part], `${bytes} bytes cost ${price[part]}, less than a smaller model`);
    }
    assert.ok(price.input * OUTPUT_PRICE_PER_INPUT_PRICE >= price.output && price.input <= price.output);
    smaller = price;
  }
});

test('each part of a model\'s base price is what its owner set, else what its size suggests', () => {
  const random = generator(7);
  for (let run = 0; run < 200; run++) {
    const bytes = random() < 0.2 ? null : Math.floor(10 ** (random() * 12));
    const owner = samplePrice(random);
    const suggested = suggestedPrice(bytes);
    // The owner's price stands whatever the size, large or small, known or not.
    assert.deepEqual(basePrice(bytes, owner), owner);
    assert.deepEqual(basePrice(bytes, { input: owner.input }), { input: owner.input, output: suggested.output });
    assert.deepEqual(basePrice(bytes, { output: owner.output }), { input: suggested.input, output: owner.output });
    assert.deepEqual(basePrice(bytes, {}), suggested);
    assert.deepEqual(basePrice(bytes, undefined), suggested);
  }
});

test('a cost is whole credits, the same wherever it is worked out, never zero for anything billed, never less for more tokens or a higher price, and less than a credit above the exact figure', () => {
  const random = generator(12);
  assert.equal(cost({ prompt: 0, reply: 0 }, { input: 5, output: 9 }), 0);
  assert.equal(cost({ prompt: 1, reply: 0 }, { input: 1, output: 1 }), 1);
  // Four tokens read and one written of a gigabyte's model come to a twenty-fifth of a credit, billed as one.
  assert.equal(cost({ prompt: 4, reply: 1 }, suggestedPrice(GIGABYTE)), 1);
  assert.equal(cost({ prompt: 400, reply: 200 }, suggestedPrice(4_920_739_232)), 30);
  assert.equal(cost({ prompt: TOKENS_PER_PRICE, reply: TOKENS_PER_PRICE }, { input: 3, output: 7 }), 10);
  for (let run = 0; run < 5000; run++) {
    const tokens = { prompt: Math.floor(random() * 1e5), reply: Math.floor(random() * 1e4) };
    const price = samplePrice(random, random() < 0.5 ? 50 : 1e9);
    const credits = cost(tokens, price);
    assert.ok(Number.isSafeInteger(credits) && credits >= 0);
    assert.equal(credits > 0, tokens.prompt + tokens.reply > 0, 'anything billed costs at least a credit, and nothing costs nothing');
    // The other side of the wire holds the same numbers after a round through JSON and reaches the same cost.
    assert.equal(cost(JSON.parse(JSON.stringify(tokens)), JSON.parse(JSON.stringify(price))), credits);
    const exact = BigInt(tokens.prompt) * BigInt(price.input) + BigInt(tokens.reply) * BigInt(price.output);
    const perPrice = BigInt(TOKENS_PER_PRICE);
    assert.ok(BigInt(credits) * perPrice >= exact && (BigInt(credits) - 1n) * perPrice < exact || credits === 0, `${credits} for ${exact}`);
    assert.ok(cost({ ...tokens, prompt: tokens.prompt + 1 + Math.floor(random() * 100) }, price) >= credits);
    assert.ok(cost({ ...tokens, reply: tokens.reply + 1 + Math.floor(random() * 100) }, price) >= credits);
    assert.ok(cost(tokens, { ...price, input: price.input + 1 }) >= credits);
    assert.ok(cost(tokens, { ...price, output: price.output + 1 }) >= credits);
  }
});

test('a buyer measures each part of a price against what the other providers of that exact model ask, and against its own ceiling', () => {
  const limits = { multiple: 4, ceiling: 256_000 };
  const within = (price, others, activeBytes = null) => withinPriceLimit(price, { ...limits, others, activeBytes });
  const market = [{ input: 100, output: 1000 }, { input: 100, output: 1000 }];

  // With a market, the size a provider claims counts for nothing: only what the others ask does.
  assert.deepEqual([4000, 4001].map(output => within({ input: 100, output }, market, 400 * GIGABYTE)), [true, false]);
  // Either part past its limit is enough, however cheap the other.
  assert.deepEqual([400, 401].map(input => within({ input, output: 1 }, market)), [true, false]);
  // Without one, the suggested price of the size at hand is the yardstick.
  assert.deepEqual([160, 161].map(output => within({ input: 1, output }, [], 2 * MEGABYTE)), [true, false]);
  assert.deepEqual([40, 41].map(input => within({ input, output: 1 }, [], 2 * MEGABYTE)), [true, false]);
  // The ceiling holds whatever the yardstick says.
  assert.deepEqual([256_000, 256_001].map(output => within({ input: 1, output }, [], 400 * GIGABYTE)), [true, false]);
  assert.deepEqual([256_000, 256_001].map(input => within({ input, output: 1 }, [{ input: 1e6, output: 1e6 }])), [true, false]);

  const random = generator(5);
  for (let run = 0; run < 500; run++) {
    const honest = samplePrice(random, 40_000);
    const others = Array.from({ length: 2 + Math.floor(random() * 6) }, () => honest);
    const asked = samplePrice(random, 400_000);
    const claimed = Math.floor(random() * 1e12);
    // One provider cannot widen its own limit by what it claims or by what it asks.
    const fits = part => asked[part] <= limits.ceiling && asked[part] <= limits.multiple * honest[part];
    assert.equal(within(asked, others, claimed), fits('input') && fits('output'));
    // Dearer is never acceptable where cheaper is not.
    if (!within(asked, others, claimed)) {
      assert.equal(within({ ...asked, input: asked.input + 1 }, others, claimed), false);
      assert.equal(within({ ...asked, output: asked.output + 1 }, others, claimed), false);
    }
  }
});

test('the typical price is the median of each part of those posted, and only a price well above it in either part stands out', () => {
  assert.equal(typicalPrice([]), null);
  assert.deepEqual(typicalPrice([{ input: 7, output: 9 }]), { input: 7, output: 9 });
  assert.deepEqual(typicalPrice([{ input: 1, output: 10 }, { input: 4, output: 20 }]), { input: 2.5, output: 15 });
  assert.deepEqual(typicalPrice([{ input: 9, output: 1 }, { input: 1, output: 9 }, { input: 2, output: 2 }]), { input: 2, output: 2 });
  const typicalOfTwo = { input: 2, output: 2 };
  assert.deepEqual([1, 2, 4, 5].map(output => farAboveTypical({ input: 1, output }, typicalOfTwo)), [false, false, false, true]);
  assert.deepEqual([4, 5].map(input => farAboveTypical({ input, output: 1 }, typicalOfTwo)), [false, true]);
  assert.equal(farAboveTypical({ input: 1000, output: 1000 }, null), false);

  const random = generator(6);
  for (let run = 0; run < 500; run++) {
    const prices = Array.from({ length: 1 + Math.floor(random() * 9) }, () => samplePrice(random, 50));
    const typical = typicalPrice(prices);
    for (const part of ['input', 'output']) {
      assert.ok(prices.filter(price => price[part] <= typical[part]).length * 2 >= prices.length);
      assert.ok(prices.filter(price => price[part] >= typical[part]).length * 2 >= prices.length);
    }
    assert.deepEqual(typicalPrice([...prices].reverse()), typical, 'the order they arrive in does not matter');
    // One peer asking any amount cannot make itself look typical among three honest ones.
    const honest = [typical, typical, typical];
    assert.deepEqual(typicalPrice([...honest, { input: 1e12, output: 1e12 }]), typical);
    assert.equal(farAboveTypical(typical, typical), false);
    const cheapest = [...prices].sort(cheaperFirst)[0];
    assert.ok(prices.every(price => cheaperFirst(cheapest, price) <= 0));
  }
});

test('demand moves both parts of a price only between their floor and ceiling, up when busy and back down when served', () => {
  const random = generator(4);
  for (let run = 0; run < 200; run++) {
    const floor = 0.5 + random() * 3;
    const ceiling = floor + random() * 4;
    const model = random() < 0.5 ? suggestedPrice(Math.floor(random() * 400 * GIGABYTE)) : samplePrice(random);
    let multiplier = floor;
    for (let step = 0; step < 60; step++) {
      const busy = random() < 0.5;
      const next = steppedMultiplier(multiplier, busy, floor, ceiling);
      assert.ok(next >= floor && next <= ceiling);
      const [before, after] = [postedPrice(model, multiplier), postedPrice(model, next)];
      for (const part of ['input', 'output']) {
        assert.ok(Number.isInteger(after[part]) && after[part] >= MIN_PRICE);
        assert.ok(busy ? after[part] >= before[part] : after[part] <= before[part]);
      }
      assert.ok(busy ? next >= multiplier : next <= multiplier);
      multiplier = next;
    }
    // Enough refusals reach the ceiling, and enough served requests come all the way back.
    for (let i = 0; i < (ceiling - floor) / DEMAND_RISE + 1; i++) multiplier = steppedMultiplier(multiplier, true, floor, ceiling);
    assert.equal(multiplier, ceiling);
    for (let i = 0; i < (ceiling - floor) / DEMAND_DECAY + 1; i++) multiplier = steppedMultiplier(multiplier, false, floor, ceiling);
    assert.equal(multiplier, floor);
  }
  // Bounds that moved since the last request pull the multiplier back inside them.
  assert.equal(steppedMultiplier(4, false, 1, 2), 2);
  assert.equal(steppedMultiplier(1, true, 3, 4), 3);
  assert.deepEqual(postedPrice(suggestedPrice(70 * GIGABYTE), 1.5), { input: 525_000, output: 2_100_000 });
  assert.deepEqual(postedPrice({ input: MIN_PRICE, output: MIN_PRICE }, 0.2), { input: MIN_PRICE, output: MIN_PRICE });
  assert.deepEqual(postedPrice(basePrice(null, { input: 7, output: 70 }), 2), { input: 14, output: 140 });
  assert.equal(samePrice({ input: 1, output: 2 }, { input: 1, output: 2 }), true);
  assert.deepEqual([{ input: 2, output: 2 }, { input: 1, output: 3 }].map(other => samePrice({ input: 1, output: 2 }, other)), [false, false]);
});
