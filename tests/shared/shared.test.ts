import { test } from 'node:test';
import assert from 'node:assert/strict';

import { esc } from '../../src/shared/ui/html.ts';
import { ACTIVITY_PERIODS, activityRows, dayOf, summarize } from '../../src/shared/economy/activity.ts';
import { IMAGE_PROMPT_TOKENS, billedPromptTokens, billedRequest, billedTokens, interruptedTokens, longestReplyWithin, promptTokenBound, textTokenBound, worstCaseTokens } from '../../src/shared/economy/credits.ts';
import { CREDIT_DECIMALS, TOKEN_DECIMALS, UNITS_PER_CREDIT, compactCredits, formatCredits, formatTokenAmount, fromBaseUnits, sumDecimals, toBaseUnits, typedCount, typedCredits } from '../../src/shared/economy/money.ts';
import { MAX_PAYMENT_OPTIONS } from '../../src/shared/protocol/payment-wire.ts';
import {
  DEMAND_DECAY, DEMAND_RISE, MIN_PRICE, OUTPUT_PRICE_PER_INPUT_PRICE, TOKENS_PER_PRICE, UNSIZED_OUTPUT_PRICE,
  basePrice, cheaperFirst, cost, farAboveTypical, median, postedPrice, samePrice, steppedMultiplier, suggestedPrice, typicalPrice, withinPriceLimit,
} from '../../src/shared/economy/pricing.ts';
import {
  FINGERPRINT_KINDS, InvalidRequestError, MAX_EMBEDDING_INPUTS, MAX_EXCHANGED_PEERS, MAX_FRAGMENT_LENGTH, MAX_FRAME_BYTES, MAX_IMAGES, MAX_IMAGE_BYTES, MAX_REQUEST_BYTES, MAX_SCHEMA_CHARS, MAX_STOP_SEQUENCES, MAX_TOOLS, MAX_WANTED_MODELS, Reply, UNMETERED_REFUSAL,
  DEFAULT_ROUTE, MAX_FALLBACK_MODELS, MAX_ROUTE_PEERS, capabilitiesNeeded, contentText, imageCount, inferenceRequest, normalizeFingerprint, parseFrame, parseMessage as parsePeerMessage, routePreferences, wireDeltas,
} from '../../src/shared/protocol/protocol.ts';
import type { ChatRequest, EmbeddingRequest } from '../../src/shared/protocol/protocol.ts';
import { QUANTIZATION_LEVELS } from '../../src/shared/models/quantization.ts';
import {
  NO_OBSERVATIONS, RECENT_REQUESTS, ROUTE_SORTS, afterFailure, afterSuccess, firstTokenMs, inCooldown, rankProviders, routeProviders, successRate, tokensPerSecond,
} from '../../src/shared/economy/provider-score.ts';
import { MAX_RECEIPT_IDS, MAX_RECEIPTS_PER_MESSAGE, receiptId } from '../../src/shared/economy/receipts.ts';
import { sseEvents } from '../../src/shared/protocol/sse.ts';
import { createSigner, createVerifier, generateKeyPair, identityFrom, importPeerKey, newNonce } from '../../src/shared/protocol/identity.ts';
import { newIdentities, signedReceipt } from '../support/receipt-fixtures.ts';
// The parser as these tests probe it: any input, and its fields read back whatever its type,
// so typed loosely on purpose. The node itself works with the typed PeerMessage.
const parseMessage = (json: string): any => parsePeerMessage(json);

test('esc leaves no character that can break out of text or a quoted attribute', () => {
  for (const hostile of ['"><img src=x onerror=alert(1)>', "' onmouseover='x", '&lt;', '<script>', null, undefined, 42]) {
    assert.doesNotMatch(esc(hostile).replace(/&(amp|lt|gt|quot|#39);/g, ''), /[&<>"']/);
  }
});

// A fixed seed keeps a failure reproducible.
function generator(seed) {
  let state = seed;
  return () => (state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32;
}

const MEGABYTE = 1e6;
const GIGABYTE = 1e9;
const samplePrice = (random, most = 5e6) => ({ input: 1 + Math.floor(random() * most), output: 1 + Math.floor(random() * most) });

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

type Observations = { recent: readonly any[]; strikes: number; cooldownUntil: number };
// A provider as the ranking sees it; `history` lists outcomes, oldest first.
function provider(overrides = {}, history = []) {
  let observations = NO_OBSERVATIONS;
  let now = 0;
  for (const outcome of history) {
    now += 1000;
    observations = outcome === 'fail' ? afterFailure(observations, now) : afterSuccess(observations, outcome.tokens, outcome.ms, outcome.wait ?? null);
  }
  return { cost: 1, standing: 0, observations, ...overrides };
}
const ok = { tokens: 20, ms: 1000 };
const LONG_AFTER = 1e12;

test('what a node saw of a peer gives its success rate, its speed and its cooldown', () => {
  assert.equal(successRate(NO_OBSERVATIONS), null);
  assert.equal(tokensPerSecond(NO_OBSERVATIONS), null);
  assert.equal(inCooldown(NO_OBSERVATIONS, 0), false);

  const mixed = provider({}, [ok, 'fail', { tokens: 60, ms: 1000 }, ok]).observations;
  assert.equal(successRate(mixed), 0.75);
  assert.equal(tokensPerSecond(mixed), 100 / 3);
  assert.equal(tokensPerSecond(provider({}, ['fail']).observations), null);
  assert.equal(tokensPerSecond(afterSuccess(NO_OBSERVATIONS, 5, 0)), null, 'an instant reply measures nothing');

  // Each failure in a row keeps the peer back for longer, up to a limit; one success clears it.
  let failing = NO_OBSERVATIONS;
  let previousWait = 0;
  for (let i = 0; i < 40; i++) {
    failing = afterFailure(failing, 1000);
    assert.ok(inCooldown(failing, 1000));
    const wait = failing.cooldownUntil - 1000;
    assert.ok(wait >= previousWait && wait <= 3_600_000, `a wait of ${wait} ms after ${i + 1} failures`);
    previousWait = wait;
  }
  const firstWait = afterFailure(NO_OBSERVATIONS, 1000).cooldownUntil - 1000;
  assert.ok(previousWait > firstWait);
  assert.equal(inCooldown(failing, LONG_AFTER), false);
  const cleared = afterSuccess(failing, 20, 1000);
  assert.equal(inCooldown(cleared, 1000), false);
  assert.equal(afterFailure(cleared, 1000).cooldownUntil - 1000, firstWait);

  // Only recent requests count.
  const recovered = provider({}, [...Array(50).fill('fail'), ...Array(50).fill(ok)]).observations;
  assert.equal(successRate(recovered), 1);
});

test('providers are ranked by what was observed of them, what the request would cost with them and their standing', () => {
  const first = (a, b, now = LONG_AFTER) => {
    assert.equal(rankProviders([a, b], now)[0], a);
    assert.equal(rankProviders([b, a], now)[0], a);
  };
  first(provider({ cost: 1 }), provider({ cost: 2 }));
  first(provider({ standing: 100 }), provider({ standing: 0 }));
  first(provider({ standing: 0 }), provider({ standing: -100 }));
  first(provider({}, [ok, ok, ok]), provider());
  first(provider(), provider({}, ['fail', 'fail', 'fail']));
  first(provider({}, [ok, ok, 'fail', ok]), provider({}, [ok, 'fail', 'fail', ok]));
  first(provider({}, [{ tokens: 80, ms: 1000 }]), provider({}, [{ tokens: 8, ms: 1000 }]));
  // A cheap, fast peer that owes us still waits its turn while it is cooling down.
  const cooling = provider({ cost: 1, standing: 1e6 }, [...Array(10).fill({ tokens: 500, ms: 1000 }), 'fail']);
  first(provider({ cost: 4, standing: -1e6 }, ['fail', ok]), cooling, cooling.observations.cooldownUntil - 1);
  assert.deepEqual(rankProviders([], 0), []);
});

test('ranking leaves out every provider that failed spot checks and keeps every other, puts none that is cooling down ahead of one that is not, and prefers the cheaper and the one this node stands better with', () => {
  const random = generator(5);
  const outcomes = [ok, 'fail', { tokens: 200, ms: 1000 }, { tokens: 0, ms: 1000 }];
  const now = 60_000;
  for (let run = 0; run < 500; run++) {
    const candidates = Array.from({ length: 1 + Math.floor(random() * 6) }, () => provider(
      { cost: 1 + Math.floor(random() * 8), standing: Math.floor((random() - 0.5) * 8000) },
      Array.from({ length: Math.floor(random() * 30) }, () => outcomes[Math.floor(random() * outcomes.length)])));
    const failed = candidates.map(candidate => ({ ...candidate, failedChecks: true }));
    const ranked = rankProviders([...failed.filter(() => random() < 0.5), ...candidates], now);
    assert.deepEqual(new Set(ranked), new Set(candidates));
    const cooling = ranked.map(candidate => inCooldown(candidate.observations, now));
    assert.deepEqual(cooling, [...cooling].sort(), 'cooling providers come last');

    const costlier = { ...candidates[0], cost: candidates[0].cost + 1 };
    const withCostlier = rankProviders([costlier, ...candidates], now);
    assert.ok(withCostlier.indexOf(candidates[0]) < withCostlier.indexOf(costlier));
    const welcoming = { ...candidates[0], standing: candidates[0].standing + 500 };
    const withWelcoming = rankProviders([...candidates, welcoming], now);
    assert.ok(withWelcoming.indexOf(welcoming) < withWelcoming.indexOf(candidates[0]));
  }
});

test('a peer\'s time to its first token is the middle of its recent answers\' waits, and only answers count', () => {
  assert.equal(firstTokenMs(NO_OBSERVATIONS), null);
  let seen: Observations = NO_OBSERVATIONS;
  for (const wait of [300, 100, 200]) seen = afterSuccess(seen, 10, 500, wait);
  seen = afterFailure(seen, 0);
  assert.equal(firstTokenMs(seen), 200);
  assert.equal(firstTokenMs(afterSuccess(seen, 10, 500, 400)), 250);
  assert.equal(firstTokenMs(afterFailure(NO_OBSERVATIONS, 0)), null);
});

// Candidates that differ in one thing each, so that every order below is a sort's own doing.
const routed = (peerId, overrides, history?) => ({ peerId, ...provider(overrides, history) });

test('each route puts first what it is named for, and the balanced order decides between equals', () => {
  const now = LONG_AFTER;
  const ids = ranked => ranked.map(candidate => candidate.peerId);
  // Proven and quick to start but dearer, against untried and cheap.
  const proven = routed('proven', { cost: 2 }, Array(RECENT_REQUESTS).fill({ tokens: 200, ms: 1000, wait: 50 }));
  const cheap = routed('cheap', { cost: 1 });
  assert.deepEqual(ids(rankProviders([cheap, proven], now)), ['proven', 'cheap']);
  assert.deepEqual(ids(rankProviders([proven, cheap], now, 'price')), ['cheap', 'proven']);

  const fast = routed('fast', { cost: 3 }, [{ tokens: 200, ms: 1000, wait: 900 }]);
  const slow = routed('slow', { cost: 1 }, [{ tokens: 5, ms: 1000, wait: 50 }]);
  assert.deepEqual(ids(rankProviders([fast, slow], now)), ['slow', 'fast']);
  assert.deepEqual(ids(rankProviders([slow, fast], now, 'throughput')), ['fast', 'slow']);
  const quick = routed('quick', { cost: 3 }, [{ tokens: 5, ms: 1000, wait: 10 }]);
  assert.deepEqual(ids(rankProviders([quick, slow], now)), ['slow', 'quick']);
  assert.deepEqual(ids(rankProviders([slow, quick], now, 'latency')), ['quick', 'slow']);

  // Equal on what the route sorts by, the balanced order still applies.
  const twin = routed('twin', { cost: 1, standing: 1000 });
  assert.deepEqual(ids(rankProviders([cheap, twin], now, 'price')), ['twin', 'cheap']);
  // A route changes the order and nothing else: a peer cooling down stays behind, and one that failed spot checks stays out.
  const cooling = routed('cooling', { cost: 1 }, [{ tokens: 500, ms: 1000, wait: 1 }, 'fail']);
  const impostor = { ...routed('impostor', { cost: 1 }), failedChecks: true };
  for (const sort of ROUTE_SORTS) {
    assert.deepEqual(ids(rankProviders([cooling, impostor, proven], cooling.observations.cooldownUntil - 1, sort)), ['proven', 'cooling'], sort);
  }
});

test('a request\'s choice of peers narrows and orders the ranking, and never adds a peer to it', () => {
  const now = LONG_AFTER;
  const ids = ranked => ranked.map(candidate => candidate.peerId);
  const [a, b, c] = [routed('a', { cost: 1 }), routed('b', { cost: 2 }), routed('c', { cost: 3 })];
  const all = [c, b, a];
  assert.deepEqual(ids(routeProviders(all, now, DEFAULT_ROUTE)), ['a', 'b', 'c']);
  assert.deepEqual(ids(routeProviders(all, now, { ...DEFAULT_ROUTE, only: ['c', 'a', 'stranger'] })), ['a', 'c']);
  assert.deepEqual(ids(routeProviders(all, now, { ...DEFAULT_ROUTE, ignore: ['a'] })), ['b', 'c']);
  assert.deepEqual(ids(routeProviders(all, now, { ...DEFAULT_ROUTE, order: ['c', 'stranger', 'b'] })), ['c', 'b', 'a']);
  // Without fallbacks, only the peers named, or the one the ranking puts first.
  assert.deepEqual(ids(routeProviders(all, now, { ...DEFAULT_ROUTE, order: ['c', 'b'], allow_fallbacks: false })), ['c', 'b']);
  assert.deepEqual(ids(routeProviders(all, now, { ...DEFAULT_ROUTE, allow_fallbacks: false })), ['a']);
  assert.deepEqual(ids(routeProviders(all, now, { ...DEFAULT_ROUTE, sort: 'price', ignore: ['a'], allow_fallbacks: false })), ['b']);

  // Whatever is asked, the result is drawn from the candidates, each at most once, none ignored and none outside `only`.
  const random = generator(11);
  const peers = ['a', 'b', 'c', 'd', 'e'];
  const some = () => peers.filter(() => random() < 0.4);
  for (let run = 0; run < 300; run++) {
    const candidates = peers.filter(() => random() < 0.7).map((peerId, i) => routed(peerId, { cost: 1 + i }));
    const route = { ...DEFAULT_ROUTE, sort: [null, ...ROUTE_SORTS][Math.floor(random() * 4)], order: some(), ignore: some(), only: random() < 0.5 ? some() : null, allow_fallbacks: random() < 0.5 };
    const result = ids(routeProviders(candidates, now, route));
    assert.equal(new Set(result).size, result.length);
    for (const peerId of result) {
      assert.ok(candidates.some(candidate => candidate.peerId === peerId) && !route.ignore.includes(peerId) && (!route.only || route.only.includes(peerId)));
    }
    const named = route.order.filter(peerId => result.includes(peerId));
    assert.deepEqual(result.slice(0, named.length), named, 'the peers named come first, in their order');
  }
});

test('a peer that says it has the model loaded wins a tie and nothing more', () => {
  const now = LONG_AFTER;
  const cold = provider({ cost: 2 });
  const warm = { ...provider({ cost: 2 }), warm: true };
  assert.deepEqual([rankProviders([cold, warm], now)[0], rankProviders([warm, cold], now)[0]], [warm, warm]);
  // Unknown is not warm.
  const unknown = { ...cold, warm: null };
  assert.equal(rankProviders([unknown, warm], now)[0], warm);
  // A cheaper or better-proven cold peer still comes first.
  assert.equal(rankProviders([warm, provider({ cost: 1 })], now)[0].cost, 1);
  const proven = provider({ cost: 2 }, [ok, ok, ok]);
  assert.equal(rankProviders([warm, proven], now)[0], proven);
});

const TEXT_PIECES = ['the', 'a', 'story', 'Once upon a time', '.', ' ', '\n', '\t', '    ', ' '.repeat(40), '。', '\u{1F642}', 'ß', ' ', '{"k": 1}', '\uD800'];
const sampleText = random =>
  Array.from({ length: Math.floor(random() * 40) }, () => TEXT_PIECES[Math.floor(random() * TEXT_PIECES.length)]).join('');
const whitespaceIn = text => text.length - text.replace(/\s/g, '').length;

test('the tokens a text can hold grow with its visible characters and barely with whitespace', () => {
  const random = generator(1);
  for (let i = 0; i < 2000; i++) {
    const text = sampleText(random);
    const whitespace = whitespaceIn(text);
    const beyondEmpty = textTokenBound(text) - textTokenBound('');
    assert.ok(Number.isInteger(beyondEmpty));
    assert.ok(beyondEmpty >= (text.length - whitespace) / 4, 'every four visible characters count as a token');
    assert.ok(beyondEmpty <= (text.length - whitespace) / 4 + whitespace / 16 + 2, 'nothing else counts for much');
    const padding = Math.floor(random() * 500);
    assert.ok(textTokenBound(text + ' '.repeat(padding)) - textTokenBound(text) <= Math.ceil(padding / 16));
    assert.ok(textTokenBound(text + sampleText(random)) >= textTokenBound(text), 'more text never counts for less');
  }
});

// A reply as it crosses the wire: fragments of any size, each parsed by the asking side.
function overTheWire(text, random) {
  let received = '';
  for (let at = 0; at < text.length;) {
    const piece = text.slice(at, at += 1 + Math.floor(random() * 40));
    received += parseMessage(JSON.stringify({ type: 'fragment', job_id: 'j', text: piece })).text;
  }
  return received;
}

test('the billed count respects all three bounds, is the same on both ends of the wire, and cannot be padded', () => {
  const random = generator(2);
  for (let i = 0; i < 2000; i++) {
    const text = sampleText(random);
    const reported = Math.floor(random() * 300);
    const maxTokens = 1 + Math.floor(random() * 300);
    const billed = billedTokens(text, reported, maxTokens);
    assert.ok(Number.isInteger(billed) && billed >= 0);
    assert.equal(billed, text ? Math.min(reported, maxTokens, textTokenBound(text)) : 0);

    const { usage } = parseMessage(JSON.stringify({ type: 'response', job_id: 'j', usage: { completion_tokens: reported, prompt_tokens: 0 } }));
    assert.equal(billedTokens(overTheWire(text, random), usage.completion_tokens, maxTokens), billed);

    for (const padded of [text + ' '.repeat(5000), '\n'.repeat(5000) + text, text.repeat(50), sampleText(random).repeat(200)]) {
      assert.ok(billedTokens(padded, 1e12, maxTokens) <= maxTokens);
    }
  }
  for (const bogus of [-5, 1.5, NaN, Infinity, '50', null, undefined]) assert.equal(billedTokens('x'.repeat(4000), bogus, 256), 0);
});

test('a reply that stopped early is billed for its text alone, the same on both ends, and never more than was asked for', () => {
  const random = generator(3);
  for (let i = 0; i < 2000; i++) {
    const text = sampleText(random);
    const maxTokens = 1 + Math.floor(random() * 300);
    const billed = interruptedTokens(text, 'Peer disconnected', maxTokens);
    assert.ok(Number.isInteger(billed) && billed >= 0 && billed <= maxTokens);
    assert.equal(billed > 0, text.length > 0, 'text is billed, and nothing else is');
    assert.equal(interruptedTokens(overTheWire(text, random), 'Peer disconnected', maxTokens), billed);
    assert.ok(interruptedTokens(text + sampleText(random), 'Peer disconnected', maxTokens) >= billed, 'more text never costs less');
    // Stopping a reply early never costs more than letting the engine finish and report the same text.
    assert.ok(billed >= billedTokens(text, Math.floor(random() * 300), maxTokens) || text === '');
    assert.equal(interruptedTokens(text, UNMETERED_REFUSAL, maxTokens), 0, 'a reply nobody could meter is free');
  }
});

const pick = (random, list) => list[Math.floor(random() * list.length)];
const toolCall = (random, i) => ({ id: `call_${i}`, type: 'function', function: { name: 'get_weather', arguments: JSON.stringify({ city: sampleText(random) }) } });
const PIXEL = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
const TOOLS = [{ type: 'function', function: { name: 'get_weather', description: 'The weather in a city', parameters: { type: 'object', properties: { city: { type: 'string' } } } } }];

// A message of any kind a conversation can hold: plain text, text and images, tool calls and their results.
function sampleMessage(random, i) {
  const role = pick(random, ['system', 'user', 'assistant', 'tool']);
  if (role === 'tool') return { role, content: sampleText(random), tool_call_id: `call_${i}` };
  if (role === 'assistant' && random() < 0.4) return { role, content: random() < 0.5 ? null : sampleText(random), tool_calls: [toolCall(random, i)] };
  if (role === 'user' && random() < 0.4) return { role, content: [{ type: 'text', text: sampleText(random) }, { type: 'image_url', image_url: { url: PIXEL } }] };
  return { role, content: random() < 0.5 ? sampleText(random) : [{ type: 'text', text: sampleText(random) }] };
}

const sampleChat = (random): ChatRequest => inferenceRequest({
  kind: 'chat',
  messages: Array.from({ length: 1 + Math.floor(random() * 6) }, (_, i) => sampleMessage(random, i)),
  max_tokens: 1 + Math.floor(random() * 300),
  ...(random() < 0.5 && { tools: TOOLS }),
}) as ChatRequest;

// A reply of text, tool calls or both, as the pieces an engine streams it in.
function sampleDeltas(random) {
  const deltas = [];
  if (random() < 0.7) deltas.push({ text: sampleText(random) });
  for (let index = 0; random() < 0.4 && index < 3; index++) {
    deltas.push({ tool_call: { index, id: `call_${index}`, name: 'get_weather' } }, { tool_call: { index, arguments: sampleText(random) } });
  }
  return deltas.filter(delta => delta.text !== '');
}

const replyOf = deltas => {
  const reply = new Reply();
  for (const delta of deltas) reply.add(delta);
  return reply;
};

// A reply as the asking side puts it together: the provider's pieces cut to what the wire takes, each parsed on arrival.
const replyOverTheWire = deltas => replyOf(deltas.flatMap(wireDeltas).map(delta => {
  const { type, job_id, ...parsed } = parseMessage(JSON.stringify({ type: 'fragment', job_id: 'j', ...delta }));
  return parsed;
}));

test('a request is billed for its prompt too: from the text both ends hold, capped by the engine\'s count, images at their flat figure, and only when a reply came', () => {
  const random = generator(7);
  const stopped = 'Peer disconnected';
  for (let i = 0; i < 2000; i++) {
    const request = sampleChat(random);
    const bound = promptTokenBound(request);
    const images = imageCount(request) * IMAGE_PROMPT_TOKENS;
    assert.ok(Number.isInteger(bound) && bound > 0);
    assert.ok(promptTokenBound({ ...request, messages: [...request.messages, { role: 'user', content: '' }] }) > bound, 'every message counts for something');
    const longer = { ...request, messages: request.messages.map((message, at) => (at ? message : { ...message, content: `${contentText(message.content)}${sampleText(random)}` })) };
    assert.ok(promptTokenBound(longer) >= bound, 'more text never counts for less');

    const reported = Math.floor(random() * 2 * bound);
    assert.equal(billedPromptTokens(request, reported), Math.min(reported, bound) + images);
    for (const bogus of [undefined, null, -1, 1.5, NaN, Infinity, '9']) assert.equal(billedPromptTokens(request, bogus), bound + images);

    const deltas = sampleDeltas(random);
    const reply = replyOf(deltas);
    const maxTokens = request.max_tokens;
    const usage = { completion_tokens: Math.floor(random() * 300), prompt_tokens: reported };
    const price = samplePrice(random);
    const whole = billedRequest(request, reply, { usage });
    // Tool calls are written by the model like any text, and billed as such.
    assert.equal(whole.reply, billedTokens(reply.written, usage.completion_tokens, maxTokens));
    assert.equal(whole.prompt, whole.reply ? Math.min(reported, bound) + images : 0);
    // No engine counted the prompt of a reply that stopped early, so it is billed at its bound.
    const cut = billedRequest(request, reply, { error: stopped });
    assert.equal(cut.reply, interruptedTokens(reply.written, stopped, maxTokens));
    assert.equal(cut.prompt, cut.reply ? bound + images : 0);
    assert.deepEqual(billedRequest(request, reply, { error: UNMETERED_REFUSAL }), { prompt: 0, reply: 0 });
    assert.deepEqual(billedRequest(request, new Reply(), { usage }), { prompt: 0, reply: 0 }, 'a prompt nobody answered is free');

    const worstCase = worstCaseTokens(request);
    assert.deepEqual(worstCase, { prompt: bound + images, reply: maxTokens });
    for (const bill of [whole, cut]) {
      assert.ok(Number.isInteger(bill.prompt) && bill.prompt <= worstCase.prompt && bill.reply <= worstCase.reply);
      assert.equal(cost(bill, price) > 0, bill.reply > 0, 'a reply costs something, and a request without one nothing');
      assert.ok(cost(bill, price) <= cost(worstCase, price), 'never more than was set aside before serving');
    }

    // The asking side bills from what crossed the wire and reaches the same figures.
    const sent = parseMessage(JSON.stringify({ ...REQUEST, request })).request;
    const response = parseMessage(JSON.stringify({ type: 'response', job_id: 'j', usage }));
    assert.deepEqual(sent, request, 'the request crosses the wire unchanged');
    const { price: agreed } = parseMessage(JSON.stringify({ ...REQUEST, price, request }));
    for (const [outcome, bill] of [[{ usage: response.usage }, whole], [{ error: stopped }, cut]] as [{ usage?: any; error?: string }, typeof whole][]) {
      const theirs = billedRequest(sent, replyOverTheWire(deltas), outcome);
      assert.deepEqual(theirs, bill);
      assert.equal(cost(theirs, agreed), cost(bill, price), 'both ends book the same credits');
    }
  }
});

test('the reply suggested within a credit is the longest shorter one whose worst case fits it, or none when not even one token does', () => {
  const random = generator(11);
  for (let i = 0; i < 2000; i++) {
    const request = sampleChat(random);
    const price = samplePrice(random);
    const credit = Math.floor(random() * 2 * cost(worstCaseTokens(request), price));
    const fits = maxTokens => cost(worstCaseTokens({ ...request, max_tokens: maxTokens }), price) <= credit;
    const longest = longestReplyWithin(request, credit, price);
    if (longest === null) {
      assert.ok(request.max_tokens === 1 || !fits(1), `${credit} credits hold a reply of one token`);
      continue;
    }
    assert.ok(Number.isInteger(longest) && longest >= 1 && longest < request.max_tokens);
    assert.ok(fits(longest), `${longest} tokens could cost more than ${credit} credits`);
    assert.ok(longest === request.max_tokens - 1 || !fits(longest + 1), `${longest + 1} tokens would fit ${credit} credits too`);
  }
  assert.equal(longestReplyWithin(inferenceRequest({ kind: 'embedding', input: ['one'] }), 1e9, { input: 1, output: 1 }), null, 'an embedding writes no reply to shorten');
});

test('embeddings are billed as prompt tokens, input by input as each embedding is delivered, the same on both ends', () => {
  const random = generator(8);
  for (let i = 0; i < 500; i++) {
    const request = inferenceRequest({ kind: 'embedding', input: Array.from({ length: 1 + Math.floor(random() * 8) }, () => `${sampleText(random)}x`) }) as EmbeddingRequest;
    const delivered = request.input.map((_, index) => index).filter(() => random() < 0.7);
    const deltas = delivered.map(index => ({ embedding: { index, vector: [random(), -random(), 0] } }));
    const reported = Math.floor(random() * 2 * promptTokenBound(request));
    const bound = delivered.reduce((sum, index) => sum + textTokenBound(request.input[index]), 0);
    const whole = billedRequest(request, replyOf(deltas), { usage: { prompt_tokens: reported, completion_tokens: 0 } });
    assert.deepEqual(whole, { prompt: delivered.length ? Math.min(reported, bound) : 0, reply: 0 });
    const price = samplePrice(random);
    assert.ok(cost(whole, price) <= cost(worstCaseTokens(request), price));
    assert.equal(cost(whole, price), Math.ceil(whole.prompt * price.input / TOKENS_PER_PRICE), 'only the price for reading counts');
    assert.deepEqual(billedRequest(request, replyOverTheWire(deltas), { usage: { prompt_tokens: reported, completion_tokens: 0 } }), whole);
    assert.deepEqual(billedRequest(request, replyOverTheWire(deltas), { error: 'gone' }), { prompt: delivered.length ? bound : 0, reply: 0 });
  }
});

test('a reply cut into wire-sized pieces is put back together whole, tool calls and embeddings included', () => {
  const random = generator(9);
  const long = 'x'.repeat(MAX_FRAGMENT_LENGTH * 2 + 7);
  for (const deltas of [
    [{ text: long }],
    [{ tool_call: { index: 0, id: 'call_a', name: 'get_weather', arguments: long } }, { tool_call: { index: 1, id: 'call_b', name: 'f', arguments: '{}' } }],
    ...Array.from({ length: 200 }, () => sampleDeltas(random)),
  ]) {
    const sent = replyOf(deltas);
    const received = replyOverTheWire(deltas);
    assert.deepEqual([received.text, received.calls], [sent.text, sent.calls]);
  }
  assert.deepEqual(replyOverTheWire([{ embedding: { index: 3, vector: [0.5, -1] } }]).embeddings[3], [0.5, -1]);
});

// A byte stream that hands out `text` in pieces of random size, as a network would.
function inPieces(text, random) {
  const bytes = new TextEncoder().encode(text);
  let at = 0;
  return new ReadableStream({
    pull(controller) {
      if (at >= bytes.length) return controller.close();
      controller.enqueue(bytes.slice(at, at += 1 + Math.floor(random() * 12)));
    },
  });
}

test('server-sent events are read the same however the bytes are split', async () => {
  const random = generator(4);
  const events = [{ text: 'Once' }, { text: ' upon — a\ntime 🙂' }, { choices: [], usage: { completion_tokens: 3 } }];
  const stream = [': keep-alive', '', ...events.flatMap(event => [`data: ${JSON.stringify(event)}`, '']), 'data: [DONE]', '', ''];
  for (const newline of ['\n', '\r\n']) {
    for (let i = 0; i < 50; i++) {
      const read = [];
      for await (const event of sseEvents(inPieces(stream.join(newline), random))) read.push(event);
      assert.deepEqual(read, events);
    }
  }
  await assert.rejects(async () => {
    for await (const event of sseEvents(inPieces('data: {"cut', random))) assert.fail(`read ${event}`);
  }, SyntaxError);
});

const CHAT = [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Hello' }];
const CHAT_REQUEST = { kind: 'chat', messages: CHAT, max_tokens: 5 };
const PRICE = { input: 1, output: 4 };
const REQUEST = { type: 'request', job_id: 'j', model_id: 'm', price: PRICE, nonce: 'n', request: CHAT_REQUEST };
// A request that uses every field a chat may carry, each in its own shape.
const FULL_CHAT = {
  kind: 'chat',
  messages: [
    { role: 'system', content: [{ type: 'text', text: 'Be brief.' }] },
    { role: 'user', content: [{ type: 'text', text: 'Weather in this city?' }, { type: 'image_url', image_url: { url: PIXEL, detail: 'low' } }] },
    { role: 'assistant', content: null, tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } }] },
    { role: 'tool', content: '18 C', tool_call_id: 'call_1' },
  ],
  max_tokens: 64,
  temperature: 0.7, top_p: 0.9, frequency_penalty: 0.5, presence_penalty: -0.5, seed: 42, stop: ['\n\n'],
  tools: TOOLS, tool_choice: { type: 'function', function: { name: 'get_weather' } }, parallel_tool_calls: false,
  response_format: { type: 'json_schema', json_schema: { name: 'weather', schema: { type: 'object' }, strict: true } },
};
const FINGERPRINT = { kind: 'sha256', value: 'ab'.repeat(32) };
const CATALOG_ENTRY = {
  model_id: 'f'.repeat(64), name: 'qwen2.5:0.5b', price: { input: 100_000, output: 400_000 }, fingerprint: FINGERPRINT, verified: true,
  parameters: 494_032_768, bits_per_weight: 6.44, quantization: { label: 'Q4_K_M', bits: 4, scheme: 'int' }, format: 'gguf', converted_from: 'Qwen/Qwen2.5-0.5B-Instruct', source_stated: false, repository: null, file_bytes: 397_821_952, active_bytes: 120_000_000, context_length: 32_768,
  declared_name: 'Qwen2.5 0.5B Instruct', license: 'apache-2.0', loaded: true, ollama_tag: 'qwen2.5:0.5b',
  capabilities: ['chat', 'completions', 'tools'], downloadable: false,
};
const WANTED_ENTRY = { model_id: 'f'.repeat(64), name: 'qwen2.5:0.5b', fingerprint: FINGERPRINT, ollama_tag: 'hf.co/org/model:Q4_K_M' };
const VALID_MESSAGES = [
  REQUEST,
  { type: 'announce', nickname: 'ada' },
  { type: 'announce', nickname: '' },
  { type: 'peers', peers: [{ peer_id: 'b'.repeat(32), address: 'endpointabc' }] },
  { type: 'catalog', models: [CATALOG_ENTRY, { ...CATALOG_ENTRY, model_id: 'e'.repeat(64), fingerprint: null, verified: false, parameters: null, bits_per_weight: null, quantization: null, format: null, converted_from: null, source_stated: false, repository: null, file_bytes: null, active_bytes: null, context_length: null, declared_name: null, license: null, loaded: false, ollama_tag: null, capabilities: [] },
    { ...CATALOG_ENTRY, model_id: 'd'.repeat(64), fingerprint: { kind: 'hf-revision', value: `huggingfacetb/smollm2-360m-instruct@${'c'.repeat(40)}` }, converted_from: null, source_stated: false, repository: 'HuggingFaceTB/SmolLM2-360M-Instruct' },
    // A radiance container whose weights are stored at several widths.
    { ...CATALOG_ENTRY, model_id: 'c'.repeat(64), format: 'rad', quantization: { label: 'Mixed 4+8-bit', bits: null, scheme: null }, context_length: 262_144 }] },
  { type: 'wanted', models: [WANTED_ENTRY, { model_id: 'e'.repeat(64), name: null, fingerprint: null, ollama_tag: null }] },
  { type: 'wanted', models: [] },
  { type: 'request', job_id: 'job1', model_id: 'f'.repeat(40), price: { input: 3, output: 12 }, nonce: 'bm9uY2U=', request: FULL_CHAT },
  { type: 'request', job_id: 'job1', model_id: 'f'.repeat(40), price: { input: 3, output: 12 }, nonce: 'bm9uY2U=', request: { kind: 'completion', prompt: 'Once', max_tokens: 16, stop: ['.'] } },
  { type: 'request', job_id: 'job1', model_id: 'f'.repeat(40), price: { input: 3, output: 12 }, nonce: 'bm9uY2U=', request: { kind: 'embedding', input: ['one', 'two'] } },
  { type: 'fragment', job_id: 'job1', text: 'Hi' },
  { type: 'fragment', job_id: 'job1', text: 'x'.repeat(MAX_FRAGMENT_LENGTH) },
  { type: 'fragment', job_id: 'job1', tool_call: { index: 0, id: 'call_1', name: 'get_weather', arguments: '{"ci' } },
  { type: 'fragment', job_id: 'job1', tool_call: { index: 0, arguments: 'ty":"Paris"}' } },
  { type: 'fragment', job_id: 'job1', embedding: { index: 1, vector: [0.25, -1, 3e-8] } },
  { type: 'cancel', job_id: 'job1' },
  { type: 'response', job_id: 'job1', usage: { completion_tokens: 2, prompt_tokens: 1 }, finish_reason: 'stop' },
  { type: 'response', job_id: 'job1', usage: { completion_tokens: 2, prompt_tokens: 1 }, finish_reason: 'tool_calls' },
  { type: 'response', job_id: 'job1', error: 'Model not served here' },
  { type: 'credit', credit: 2048 },
  { type: 'credit', credit: 0 },
  { type: 'receipt_summary', ids: ['a'.repeat(64)] },
  { type: 'receipt_request', ids: [] },
  { type: 'receipt_batch', receipts: [] },
];

test('every well-formed protocol message survives parsing unchanged', () => {
  for (const message of VALID_MESSAGES) {
    assert.deepEqual(parseMessage(JSON.stringify(message)), message);
  }
});

test('receipts cross the wire whole, and a batch keeps only the well-formed ones', async () => {
  const [provider, consumer] = await newIdentities(2);
  const receipt = await signedReceipt(provider, consumer);
  const { consumer_signature, ...offer } = receipt;
  for (const message of [
    { type: 'receipt_offer', job_id: 'job1', offer },
    { type: 'receipt_signed', job_id: 'job1', receipt },
    { type: 'receipt_summary', ids: [await receiptId(receipt)] },
    { type: 'receipt_batch', receipts: [receipt] },
  ]) assert.deepEqual(parseMessage(JSON.stringify(message)), message);
  // An offer carries one signature and a receipt two; neither passes for the other.
  assert.equal(parseMessage(JSON.stringify({ type: 'receipt_signed', job_id: 'job1', receipt: offer })), null);
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'receipt_offer', job_id: 'job1', offer: receipt })).offer, offer);
  // A total that is not what its tokens cost at its prices is not a receipt, wherever it turns up.
  const padded = { ...receipt, credits: receipt.credits + 1 };
  assert.equal(parseMessage(JSON.stringify({ type: 'receipt_offer', job_id: 'job1', offer: padded })), null);
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'receipt_batch', receipts: [padded, receipt, null, 'x'] })).receipts, [receipt]);
});

test('payment messages cross the wire whole, and anything that is not exactly an x402 object is refused', () => {
  const address = fill => `0x${fill.repeat(40)}`;
  const hash = fill => `0x${fill.repeat(64)}`;
  const accepted = { scheme: 'exact', network: 'eip155:8453', asset: address('a'), amount: '3150', payTo: address('b'), maxTimeoutSeconds: 120, extra: { name: 'USD Coin', version: '2' } };
  const resource = { url: `sidecar://${'c'.repeat(32)}/credits/63`, description: '63 Sidecar credits' };
  const required = { x402Version: 2, resource, accepts: [accepted] };
  const authorization = { from: address('d'), to: address('b'), value: '3150', validAfter: '0', validBefore: '1795000000', nonce: hash('e') };
  const payload = { x402Version: 2, resource, accepted, payload: { signature: `0x${'f'.repeat(130)}`, authorization } };
  const binding = { address: address('b'), peer_signature: 'c2lnbmF0dXJl', wallet_signature: `0x${'1'.repeat(130)}` };
  const settled = { success: true, transaction: hash('2'), network: 'eip155:8453', payer: address('d') };
  const refused = { success: false, transaction: '', network: 'eip155:8453', errorReason: 'expired' };
  const messages = {
    payment_required: { type: 'payment_required', job_id: 'job1', required, binding },
    payment: { type: 'payment', payload },
    payment_response: { type: 'payment_response', nonce: hash('e'), settlement: settled },
    payment_query: { type: 'payment_query', payer: address('d'), nonce: hash('e') },
  };
  const parsed = message => parseMessage(JSON.stringify(message));
  for (const message of [...Object.values(messages), { ...messages.payment_response, settlement: refused }]) assert.deepEqual(parsed(message), message);
  // What this node does not use is left behind, and what remains is still the standard's object.
  assert.deepEqual(parsed({ ...messages.payment, payload: { ...payload, extensions: { x: 1 }, accepted: { ...accepted, extra: { ...accepted.extra, more: 'x'.repeat(1e5) } } } }), messages.payment);

  const without = (object, key) => Object.fromEntries(Object.entries(object).filter(([name]) => name !== key));
  const rejected = [
    ...Object.keys(messages.payment_required).filter(key => key !== 'type').map(key => without(messages.payment_required, key)),
    ...Object.keys(accepted).map(key => ({ ...messages.payment_required, required: { ...required, accepts: [without(accepted, key)] } })),
    ...Object.keys(authorization).map(key => ({ type: 'payment', payload: { ...payload, payload: { ...payload.payload, authorization: without(authorization, key) } } })),
    ...Object.keys(binding).map(key => ({ ...messages.payment_required, binding: without(binding, key) })),
    { ...messages.payment_required, required: { ...required, x402Version: 1 } },
    { ...messages.payment_required, required: { ...required, accepts: [] } },
    // More ways to pay than a node will weigh are refused whole, never cut to the first few.
    { ...messages.payment_required, required: { ...required, accepts: Array(MAX_PAYMENT_OPTIONS + 1).fill(accepted) } },
    // An amount is a whole number of base units, as text: never a number that floating point could bend, never negative.
    ...[3150, '-1', '1.5', '0x10', '9'.repeat(79)].map(amount => ({ ...messages.payment_required, required: { ...required, accepts: [{ ...accepted, amount }] } })),
    ...['b'.repeat(40), address('g'), `${address('b')}00`].map(payTo => ({ ...messages.payment_required, required: { ...required, accepts: [{ ...accepted, payTo }] } })),
    { type: 'payment', payload: { ...payload, payload: { authorization } } },
    { type: 'payment', payload: { ...payload, payload: { ...payload.payload, signature: 'signed' } } },
    { type: 'payment' },
    // A settlement that succeeded names its transaction, and one that failed its reason.
    { ...messages.payment_response, settlement: { ...settled, transaction: '' } },
    { ...messages.payment_response, settlement: without(refused, 'errorReason') },
    { ...messages.payment_response, settlement: { ...settled, success: 'yes' } },
    { ...messages.payment_response, nonce: 'e' },
    { ...messages.payment_query, payer: 'me' },
    without(messages.payment_query, 'nonce'),
  ];
  for (const message of rejected) assert.equal(parsed(message), null, JSON.stringify(message).slice(0, 200));
});

test('amounts of a token are written and read back exactly', () => {
  assert.deepEqual([fromBaseUnits(50_000, 6), fromBaseUnits(1_000_000, 6), fromBaseUnits(0, 6), fromBaseUnits(1, 6), fromBaseUnits(12, 0)], ['0.05', '1', '0', '0.000001', '12']);
  assert.deepEqual([toBaseUnits('0.05', 6), toBaseUnits(' 1 ', 6), toBaseUnits('0.000001', 6), toBaseUnits('12', 0)], [50_000, 1_000_000, 1, 12]);
  // Not a number, negative, finer than the token's smallest part, or past what a number holds exactly.
  for (const text of ['', 'abc', '-1', '1e3', '.5', '0.0000001', '1,5', '9'.repeat(17)]) assert.equal(toBaseUnits(text, 6), null, text);
  for (let i = 0; i < 1000; i++) {
    const [units, decimals] = [Math.floor(Math.random() * 1e12), Math.floor(Math.random() * 10)];
    assert.equal(toBaseUnits(fromBaseUnits(units, decimals), decimals), units);
  }
  // An amount is shown exactly, as money is written.
  assert.deepEqual([formatTokenAmount(844), formatTokenAmount(2_000_000), formatTokenAmount(0), formatTokenAmount(1n), formatTokenAmount('1234567890')],
    ['0.000844', '2.00', '0.00', '0.000001', '1,234.56789']);
  for (let i = 0; i < 1000; i++) {
    const units = Math.floor(Math.random() * 1e15);
    assert.equal(toBaseUnits(formatTokenAmount(units).replaceAll(',', ''), TOKEN_DECIMALS), units);
  }
});

// The base units a text written by formatCredits stands for.
function creditsIn(text) {
  const match = /^(-?)(\d{1,3}(?:,\d{3})*)(?:\.(\d{0,3}[1-9]))?$/.exec(text);
  assert.ok(match, `${text} is written as credits, to four decimals at most`);
  const units = BigInt(match[2].replaceAll(',', '') + (match[3] ?? '').padEnd(CREDIT_DECIMALS, '0'));
  return match[1] ? -units : units;
}

// The base units a text written by compactCredits stands for, as near as it says.
function compactIn(text) {
  const match = /^(-?)(\d+(?:\.\d+)?)([kMBT]?)$/.exec(text);
  assert.ok(match, `${text} is written as compact credits`);
  const size = Math.round(Number(match[2]) * 1000 ** ['', 'k', 'M', 'B', 'T'].indexOf(match[3]) * UNITS_PER_CREDIT);
  return match[1] ? -size : size;
}

// Amounts of every size that is kept, in base units.
const amountsFrom = seed => {
  const random = generator(seed);
  return Array.from({ length: 5000 }, () => Math.floor(10 ** (random() * 15)));
};

test('credits are shown exactly, 10,000 base units to a credit, with thousands separators and a debt with its sign', () => {
  const shown = [[0, '0'], [1, '0.0001'], [1971, '0.1971'], [2000, '0.2'], [10_000, '1'], [470_000, '47'], [20_000_000, '2,000'], [12_345_678, '1,234.5678'], [-2000, '-0.2'], [-20_000_000, '-2,000']];
  for (const [units, text] of shown) assert.equal(formatCredits(units), text, String(units));
  assert.deepEqual([formatCredits(844n), formatCredits('20000000')], ['0.0844', '2,000']);
  // The typical price is a median, which can fall between two base units.
  assert.equal(formatCredits(median([2, 3])), '0.0003');
  for (const amount of amountsFrom(31)) {
    const units = BigInt(amount);
    assert.equal(creditsIn(formatCredits(units)), units);
    assert.equal(creditsIn(formatCredits(-units)), -units);
  }
});

test('where space is tight, credits are shown to three significant digits with k, M, B or T, and more is never shown as less', () => {
  const shown = [[0, '0'], [1, '0.0001'], [9_840_000, '984'], [10_000_000, '1k'], [15_000_000, '1.5k'], [1_500_000_000, '150k'], [9_999_990_000, '1M'], [12_345_670_000, '1.23M'], [-15_000_000, '-1.5k']];
  for (const [units, text] of shown) assert.equal(compactCredits(units), text, String(units));
  let previous = -1;
  for (const units of amountsFrom(37).sort((a, b) => a - b)) {
    const back = compactIn(compactCredits(units));
    // Off by at most half the third significant digit.
    assert.ok(Math.abs(back - units) <= units * 0.005, `${units} shown as ${compactCredits(units)}`);
    assert.equal(compactIn(compactCredits(-units)), -back, 'a debt is shown as the same amount with its sign');
    assert.ok(back >= previous, `${units} shown below a smaller amount`);
    previous = back;
  }
});

test('credits are typed as they are shown, with separators or with k, M, B or T, and read as base units; anything finer than a base unit is refused', () => {
  const typed: [string, number][] = [['47', 470_000], ['0.2', 2000], ['2,000', 20_000_000], ['2000', 20_000_000], [' 20 000 ', 200_000_000], ['20_000', 200_000_000], ['2k', 20_000_000], ['2K', 20_000_000],
    ['1.5k', 15_000_000], ['0.47M', 4_700_000_000], ['2.5 B', 25_000_000_000_000], ['0.0001', 1], ['0.0000001k', 1], ['1,234.5678', 12_345_678], ['0', 0]];
  for (const [text, units] of typed) assert.equal(typedCredits(text), units, text);
  for (const text of ['', 'k', '.5', '0.00001', '0.00000001k', '-5', '2,000k5', '1e6', '20 M credits', '9007199254740993', '0x10']) assert.equal(typedCredits(text), null, text);
  // A comma that does not part thousands is not read past: "0,2" is a decimal elsewhere, ten times less than 2.
  for (const text of ['0,2', '0,200', '1,5', '12,34', '1,2345']) assert.equal(typedCredits(text), null, text);
  for (const units of amountsFrom(41)) {
    assert.equal(typedCredits(formatCredits(units)), units, 'what is shown reads back as itself');
    const compact = compactCredits(units);
    assert.equal(typedCredits(compact), compactIn(compact), `${compact} reads back as it says`);
  }
});

test('a count is typed with the same separators and k, M, B or T, as a whole number of what it counts', () => {
  const typed: [string, number][] = [['2000', 2000], ['200k', 200_000], ['1.5k', 1500], ['1,000', 1000]];
  for (const [text, count] of typed) assert.equal(typedCount(text), count, text);
  for (const text of ['', '1.5', '1.2345k', '0,2', '-5']) assert.equal(typedCount(text), null, text);
});

test('malformed or hostile protocol messages are rejected or stripped to safe types', () => {
  const rejected = [
    'not json', 'null', '[]', '42', '{}',
    { type: 'constructor' }, { type: 'toString' }, { type: 'unknown' }, { type: 'hello' },
    { type: 'catalog', models: 'all of them' },
    { ...REQUEST, request: undefined },
    { ...REQUEST, request: { ...CHAT_REQUEST, messages: 'hi' } },
    { ...REQUEST, request: { ...CHAT_REQUEST, kind: 'image' } },
    { ...REQUEST, request: { ...CHAT_REQUEST, max_tokens: -1 } },
    { type: 'fragment', job_id: 'j', tool_call: { index: 0 } },
    { type: 'fragment', job_id: 'j', tool_call: { index: -1, arguments: 'x' } },
    { type: 'fragment', job_id: 'j', tool_call: { index: 0, arguments: 'x'.repeat(MAX_FRAGMENT_LENGTH + 1) } },
    { type: 'fragment', job_id: 'j', embedding: { index: 0, vector: [] } },
    { type: 'fragment', job_id: 'j', embedding: { index: MAX_EMBEDDING_INPUTS, vector: [1] } },
    { type: 'fragment', job_id: 'j', embedding: { index: 0, vector: [1, '2'] } },
    ...[undefined, 0, -1, 1.5, '1', 1e300, 4, {}, [1, 4], { input: 1 }, { output: 4 }, { input: 0, output: 4 }, { input: 1, output: 2.5 }, { input: '1', output: 4 }, { input: 1, output: 1e300 }]
      .map(price => ({ ...REQUEST, price })),
    // A request whose nonce could not stand in a receipt would be one no receipt can be made for.
    ...[undefined, '', 7, 'two\nlines', 'x'.repeat(65)].map(nonce => ({ ...REQUEST, nonce })),
    // Lists of receipts or of their ids are refused whole when malformed or over their limit, never cut to fit.
    ...['receipt_summary', 'receipt_request'].flatMap(type => [
      { type }, { type, ids: 'all' }, { type, ids: ['short'] }, { type, ids: Array.from({ length: MAX_RECEIPT_IDS + 1 }, (_, i) => i.toString(16).padStart(64, '0')) },
    ]),
    { type: 'receipt_batch' }, { type: 'receipt_batch', receipts: Array(MAX_RECEIPTS_PER_MESSAGE + 1).fill({}) },
    { type: 'receipt_offer', job_id: 'j' }, { type: 'receipt_offer', job_id: 'j', offer: {} },
    { type: 'receipt_signed', job_id: 'j', receipt: {} },
    // The unsigned vouches this message carried are gone: only receipts say who served whom.
    { type: 'leaderboard', entries: [], my_total_served: 5 },
    { type: 'response', usage: { completion_tokens: 2, prompt_tokens: 1 } },
    { type: 'response', job_id: 'j', error: 7 },
    ...[undefined, -1, 1.5, '9', 1e300, null].map(credit => ({ type: 'credit', credit })),
    { type: 'fragment', text: 'no job id' },
    { type: 'fragment', job_id: 'j', text: 7 },
    { type: 'fragment', job_id: 'j', text: '' },
    // Cutting a fragment short would leave the two sides billing different text.
    { type: 'fragment', job_id: 'j', text: 'x'.repeat(MAX_FRAGMENT_LENGTH + 1) },
    { type: 'cancel' },
    // A list of wanted models is refused whole when it is not a list or is over its limit.
    { type: 'wanted' }, { type: 'wanted', models: 'all' }, { type: 'wanted', models: Array(MAX_WANTED_MODELS + 1).fill(WANTED_ENTRY) },
  ];
  for (const message of rejected) {
    assert.equal(parseMessage(typeof message === 'string' ? message : JSON.stringify(message)), null);
  }

  const catalog = parseMessage(JSON.stringify({
    type: 'catalog',
    models: [null, 'x', { name: 'no id', price: PRICE },
      {
        model_id: '"><img src=x>', name: 9, price: { ...PRICE, per_request: 5 }, extra: 'dropped', verified: true, fingerprint: { kind: 'sha256', value: 'short' },
        file_bytes: '<b>', active_bytes: 5, context_length: 2 ** 60, parameters: -4, bits_per_weight: 1e300, declared_name: 'x'.repeat(5000), license: ['mit'],
        loaded: 'yes', downloadable: 'yes', ollama_tag: 'x; rm -rf /', format: 'pickle', converted_from: 'https://huggingface.co/Qwen/Qwen3-0.6B', source_stated: true, quantization: { label: '<b>Q4</b>', bits: 4, scheme: 'int' },
      },
      // A model nobody could bill for is not listed at all.
      ...[undefined, 0, -3, 2.5, '2', 1e300, 2, { input: 2 }, { input: 2, output: 0 }, { input: -1, output: 2 }].map(price => ({ model_id: 'm', name: 'unpriced', price }))],
  }));
  // What is left of an entry is of the right type or absent, and an entry is fingerprinted only by a fingerprint that holds up.
  assert.deepEqual(catalog.models, [{
    model_id: '"><img src=x>', name: '', price: PRICE, fingerprint: null, verified: false,
    parameters: null, bits_per_weight: null, quantization: null, format: null, converted_from: null, source_stated: false, repository: null, file_bytes: null, active_bytes: null, context_length: null, declared_name: null, license: null, loaded: null, ollama_tag: null, capabilities: [], downloadable: false,
  }]);
  // The active size is part of the file: a claim of more, or of none, leaves the size of the file.
  const sized = activeBytes => parseMessage(JSON.stringify({ type: 'catalog', models: [{ ...CATALOG_ENTRY, active_bytes: activeBytes }] })).models[0].active_bytes;
  assert.deepEqual([1, CATALOG_ENTRY.file_bytes, CATALOG_ENTRY.file_bytes + 1, undefined, -1, 1.5, '7'].map(sized),
    [1, CATALOG_ENTRY.file_bytes, CATALOG_ENTRY.file_bytes, CATALOG_ENTRY.file_bytes, CATALOG_ENTRY.file_bytes, CATALOG_ENTRY.file_bytes, CATALOG_ENTRY.file_bytes]);
  // Only capabilities this version knows are read from a catalog, each once.
  const claimed = parseMessage(JSON.stringify({ type: 'catalog', models: [{ ...CATALOG_ENTRY, capabilities: ['tools', 'teleport', 'tools', 7, 'chat'] }] }));
  assert.deepEqual(claimed.models[0].capabilities, ['chat', 'tools']);
  // A repository is named, in any case, only beside the revision fingerprint that names it: other words for it are dropped.
  const served = { kind: 'hf-revision', value: `qwen/qwen3-0.6b@${'c'.repeat(40)}` };
  const named = (fingerprint, repository) => parseMessage(JSON.stringify({ type: 'catalog', models: [{ ...CATALOG_ENTRY, fingerprint, repository }] })).models[0].repository;
  assert.deepEqual([named(served, 'Qwen/Qwen3-0.6B'), named(served, 'Qwen/Qwen3-4B'), named(served, 'Qwen/../Qwen3-0.6B'), named(FINGERPRINT, 'Qwen/Qwen3-0.6B'), named(null, 'Qwen/Qwen3-0.6B')],
    ['Qwen/Qwen3-0.6B', null, null, null, null]);

  // A wanted entry keeps only an id of the right shape and what is well formed beside it, once per model.
  const wanted = parseMessage(JSON.stringify({
    type: 'wanted',
    models: [null, 'x', { model_id: 'short' }, { model_id: 'F'.repeat(64) },
      { model_id: 'd'.repeat(64), name: 'x'.repeat(5000), fingerprint: { kind: 'md5', value: 'a' }, ollama_tag: '../../etc:passwd tag', extra: 1 },
      { ...WANTED_ENTRY }, { ...WANTED_ENTRY, name: 'again' }],
  }));
  assert.deepEqual(wanted.models, [{ model_id: 'd'.repeat(64), name: null, fingerprint: null, ollama_tag: null }, { ...WANTED_ENTRY, name: 'again' }]);

  const revision = `org/model@${'c'.repeat(40)}`;
  for (const sound of [FINGERPRINT, { kind: 'sha256-parts', value: FINGERPRINT.value }, { kind: 'hf-revision', value: revision }, { kind: 'hf-revision', value: `gpt2@${'c'.repeat(40)}` }]) {
    assert.deepEqual(normalizeFingerprint({ ...sound, extra: 'dropped' }), sound);
    assert.ok(FINGERPRINT_KINDS.includes(sound.kind));
  }
  for (const unsound of [
    null, 'sha256', [], {}, { kind: 'sha256' }, { kind: 'md5', value: FINGERPRINT.value }, { kind: 'constructor', value: FINGERPRINT.value },
    { kind: 'sha256', value: FINGERPRINT.value.toUpperCase() }, { kind: 'sha256', value: `${FINGERPRINT.value}0` }, { kind: 'sha256', value: 7 },
    // A repository is named in lowercase, so one revision never has two fingerprints.
    { kind: 'hf-revision', value: revision.replace('org', 'Org') }, { kind: 'hf-revision', value: 'org/model' }, { kind: 'hf-revision', value: `org/model@${'c'.repeat(39)}` },
    { kind: 'hf-revision', value: `../model@${'c'.repeat(40)}/x` }, { kind: 'sha256', value: revision },
  ]) assert.equal(normalizeFingerprint(unsound), null, JSON.stringify(unsound));
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'announce', nickname: 'x'.repeat(99) })).nickname, 'x'.repeat(24));

  // However many addresses a peer passes on, only so many are read, and only whole ones.
  const passedOn = Array.from({ length: 1000 }, (_, i) => ({ peer_id: `p${i}`, address: `a${i}` }));
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'peers', peers: passedOn })).peers, passedOn.slice(0, MAX_EXCHANGED_PEERS));
  const partial = [null, 'x', { peer_id: 'p' }, { address: 'a' }, { peer_id: 'p', address: 7 }, { peer_id: 'p', address: '' }, { peer_id: 'p', address: 'a'.repeat(5000) }];
  assert.deepEqual(parseMessage(JSON.stringify({ type: 'peers', peers: partial })).peers, []);
  assert.equal(parseMessage(JSON.stringify({ type: 'peers', peers: 'everyone' })), null);

  // A reply without a usable count is one nobody is billed for, and one that ended for no reason this version knows simply stopped.
  const unknown = parseMessage(JSON.stringify({ type: 'response', job_id: 'j', usage: { completion_tokens: -3 }, finish_reason: 'content_filter' }));
  assert.deepEqual([unknown.usage, unknown.finish_reason], [{ completion_tokens: 0, prompt_tokens: 0 }, 'stop']);
});

test('every request a node takes fits in one frame, whatever characters its text is in', async () => {
  const [identity] = await newIdentities(1);
  const sign = createSigner(identity.privateKey, newNonce());
  const frameBytes = async request => Buffer.byteLength(JSON.stringify({ type: 'signed', ...(await sign(JSON.stringify({ ...REQUEST, request }))) }));
  const asking = text => ({ ...CHAT_REQUEST, messages: [{ role: 'user', content: text }] });
  // Each is written as more than one byte in a frame, by UTF-8 or by escaping in the message and again in the frame.
  for (const character of ['x', '"', '\\', '\u0001', '漢', '\u{1F642}']) {
    // As much of it as the limit would hold if JSON wrote it as it is.
    const text = character.repeat(Math.floor(MAX_REQUEST_BYTES / (JSON.stringify(character).length - 2)));
    const request = (() => {
      try {
        return inferenceRequest(asking(text));
      } catch (e) {
        if (e instanceof InvalidRequestError) return null;
        throw e;
      }
    })();
    if (request) assert.ok(await frameBytes(request) <= MAX_FRAME_BYTES, `a request in ${JSON.stringify(character)} is ${await frameBytes(request)} bytes as a frame`);
  }
  // Plain text close to the limit is still taken.
  assert.ok(await frameBytes(inferenceRequest(asking('x'.repeat(MAX_REQUEST_BYTES - 1024)))) <= MAX_FRAME_BYTES);
});

test('a request keeps the fields it was read for and nothing else, and says what is wrong with one it refuses', () => {
  // Fields nobody reads are left behind at every level, so no blob reaches an engine or a peer unread.
  const extra = {
    ...FULL_CHAT, user: 'someone', logit_bias: { 50256: -100 }, metadata: { x: 1 },
    messages: FULL_CHAT.messages.map(message => ({ ...message, name: 'x', cache_control: { type: 'ephemeral' } })),
    tools: [{ ...TOOLS[0], cache_control: {}, function: { ...TOOLS[0].function, extra: 1 } }],
  };
  assert.deepEqual(inferenceRequest(extra), FULL_CHAT);
  // OpenAI's newer name for the system role reaches engines under the old one, and null stands for a field left out.
  assert.deepEqual(inferenceRequest({ ...CHAT_REQUEST, messages: [{ role: 'developer', content: 'Be brief.' }], temperature: null, stop: null }),
    { ...CHAT_REQUEST, messages: [{ role: 'system', content: 'Be brief.' }] });
  assert.deepEqual(inferenceRequest({ kind: 'completion', prompt: ['Once'], max_tokens: 3, stop: '.' }), { kind: 'completion', prompt: 'Once', max_tokens: 3, stop: ['.'] });
  assert.deepEqual(inferenceRequest({ kind: 'embedding', input: 'one' }), { kind: 'embedding', input: ['one'] });
  // Tools offered as an empty list are no tools at all, and a choice among none is no choice.
  assert.deepEqual(inferenceRequest({ ...CHAT_REQUEST, tools: [], tool_choice: 'auto' }), CHAT_REQUEST);

  assert.deepEqual(capabilitiesNeeded(FULL_CHAT), ['chat', 'tools', 'images']);
  assert.deepEqual(capabilitiesNeeded(CHAT_REQUEST), ['chat']);
  assert.deepEqual(capabilitiesNeeded({ kind: 'completion' }), ['completions']);
  assert.deepEqual(capabilitiesNeeded({ kind: 'embedding' }), ['embeddings']);

  const image = bytes => ({ type: 'image_url', image_url: { url: `data:image/png;base64,${Buffer.alloc(bytes).toString('base64')}` } });
  const userSays = (...parts) => ({ ...CHAT_REQUEST, messages: [{ role: 'user', content: parts }] });
  const refused = {
    'kind must be': { ...CHAT_REQUEST, kind: 'audio' },
    'messages must be a list': { ...CHAT_REQUEST, messages: [] },
    'role must be': { ...CHAT_REQUEST, messages: [{ role: 'root', content: 'hi' }] },
    'content must be a text or a list': { ...CHAT_REQUEST, messages: [{ role: 'user', content: 7 }] },
    'content\\[0\\] must be': { ...CHAT_REQUEST, messages: [{ role: 'user', content: ['hi'] }] },
    'content must be given': { ...CHAT_REQUEST, messages: [{ role: 'assistant', content: null }] },
    'max_tokens must be': { ...CHAT_REQUEST, max_tokens: 1.5 },
    'temperature must be': { ...CHAT_REQUEST, temperature: 3 },
    'seed must be': { ...CHAT_REQUEST, seed: 'x' },
    'stop must be': { ...CHAT_REQUEST, stop: Array(MAX_STOP_SEQUENCES + 1).fill('.') },
    'tool_call_id must be': { ...CHAT_REQUEST, messages: [{ role: 'tool', content: 'x' }] },
    'tool_calls\\[0\\] must be': { ...CHAT_REQUEST, messages: [{ role: 'assistant', content: null, tool_calls: [{ id: 'c', type: 'function', function: { name: 'f', arguments: {} } }] }] },
    'tools must be a list': { ...CHAT_REQUEST, tools: Array(MAX_TOOLS + 1).fill(TOOLS[0]) },
    'name must be 1 to 128': { ...CHAT_REQUEST, tools: [{ type: 'function', function: { name: 'get weather!' } }] },
    'parameters must be a JSON object of at most': { ...CHAT_REQUEST, tools: [{ type: 'function', function: { name: 'f', parameters: { d: 'x'.repeat(MAX_SCHEMA_CHARS) } } }] },
    'nested at most': { ...CHAT_REQUEST, tools: [{ type: 'function', function: { name: 'f', parameters: JSON.parse(`${'{"a":'.repeat(40)}1${'}'.repeat(40)}`) } }] },
    'tool_choice must be': { ...CHAT_REQUEST, tools: TOOLS, tool_choice: { type: 'function', function: { name: 'other' } } },
    'response_format must be': { ...CHAT_REQUEST, response_format: { type: 'xml' } },
    'fetches no URLs': userSays({ type: 'image_url', image_url: { url: 'https://example.com/cat.png' } }),
    'must be one of image/png': userSays({ type: 'image_url', image_url: { url: 'data:image/svg+xml;base64,PHN2Zz4=' } }),
    'not valid base64': userSays({ type: 'image_url', image_url: { url: 'data:image/png;base64,abcde' } }),
    [`at most ${MAX_IMAGE_BYTES} bytes`]: userSays(image(MAX_IMAGE_BYTES + 1)),
    [`at most ${MAX_IMAGES} images`]: userSays(...Array(MAX_IMAGES + 1).fill(image(10))),
    'content\\[0\\] must be \\{ type: "text", text \\}$': { ...CHAT_REQUEST, messages: [{ role: 'system', content: [image(10)] }] },
    'prompt must be': { kind: 'completion', prompt: ['a', 'b'], max_tokens: 1 },
    'input must be': { kind: 'embedding', input: ['one', ''] },
    [`larger than the ${MAX_REQUEST_BYTES}`]: { ...CHAT_REQUEST, messages: [{ role: 'user', content: 'x'.repeat(MAX_REQUEST_BYTES) }] },
  };
  for (const [reason, request] of Object.entries(refused)) assert.throws(() => inferenceRequest(request), { name: 'Error', constructor: InvalidRequestError, message: new RegExp(reason) });
  // Exactly at its limits, a request is taken.
  assert.equal(imageCount(inferenceRequest(userSays(...Array(MAX_IMAGES - 1).fill(image(10)), image(MAX_IMAGE_BYTES)))), MAX_IMAGES);
});

test('a client\'s routing fields are read into what the node can honor, and every field it cannot honor is refused, not ignored', () => {
  const [a, b] = ['a'.repeat(32), 'b'.repeat(32)];
  assert.deepEqual(routePreferences({}), DEFAULT_ROUTE);
  assert.deepEqual(routePreferences({ provider: null, sidecar: null, models: null }), DEFAULT_ROUTE);
  assert.deepEqual(routePreferences({
    models: ['second', 'third', 'second'],
    provider: {
      sort: { by: 'throughput', partition: 'model' }, order: [b, a, b], only: [a, b], ignore: [], allow_fallbacks: false, require_parameters: true, data_collection: 'allow', zdr: false,
      max_price: { completion: 0.5 }, quantizations: ['fp8', 'int4', 'fp8', 'unknown'],
    },
    sidecar: { min_bits_per_weight: 4.5 },
  }), {
    models: ['second', 'third'], sort: 'throughput', order: [b, a], only: [a, b], ignore: [], allow_fallbacks: false, max_price: { input: null, output: 500_000 }, quantizations: ['fp8', 'int4', 'unknown'], min_bits_per_weight: 4.5,
  });
  // Every level OpenRouter names is taken, and an empty list takes no copy at all.
  assert.deepEqual(routePreferences({ provider: { quantizations: QUANTIZATION_LEVELS } }).quantizations, QUANTIZATION_LEVELS);
  assert.deepEqual(routePreferences({ provider: { quantizations: [] } }).quantizations, []);
  for (const sort of ['price', 'latency']) assert.equal(routePreferences({ provider: { sort } }).sort, sort);
  // OpenRouter's limit per million tokens is read at the payment token's peg, a credit for each of its base units, exactly.
  const limits = [[{ prompt: 1, completion: 2 }, { input: 1_000_000, output: 2_000_000 }], [{ prompt: 0.000001 }, { input: 1, output: null }], [{ completion: 0.15 }, { input: null, output: 150_000 }]];
  for (const [given, read] of limits) assert.deepEqual(routePreferences({ provider: { max_price: given } }).max_price, read);

  const refused = {
    'image and request prices': { provider: { max_price: { prompt: 1, image: 0.01 } } },
    'max_price.prompt and .completion must be': { provider: { max_price: { completion: 0.0000001 } } },
    'each 1 is 1,000,000 base units of credit': { provider: { max_price: { prompt: -1 } } },
    'provider.max_price must be': { provider: { max_price: 5 } },
    'provider.sort "throughput"': { provider: { preferred_min_throughput: 50 } },
    'provider.sort "latency"': { provider: { preferred_max_latency: 2 } },
    'data_collection "deny"': { provider: { data_collection: 'deny' } },
    'zdr cannot be honored': { provider: { zdr: true } },
    'provider.surprise is not supported': { provider: { surprise: 1 } },
    'provider.sort must be one of': { provider: { sort: 'cheapest' } },
    'partition must be "model"': { provider: { sort: { by: 'price', partition: 'none' } } },
    'provider.order must be a list of at most': { provider: { order: ['ada'] } },
    'provider.only must be a list': { provider: { only: a } },
    'provider.ignore must be a list': { provider: { ignore: Array.from({ length: MAX_ROUTE_PEERS + 1 }, (_, i) => i.toString(16).padStart(32, '0')) } },
    'allow_fallbacks must be true or false': { provider: { allow_fallbacks: 'no' } },
    'provider must be an object': { provider: ['price'] },
    'models must be a list of at most': { models: Array.from({ length: MAX_FALLBACK_MODELS + 1 }, (_, i) => `m${i}`) },
    'models must be a list': { models: [''] },
    'sidecar.max_price is not supported': { sidecar: { max_price: { input: 5 } } },
    'sidecar.min_bits_per_weight must be': { sidecar: { min_bits_per_weight: 65 } },
    'sidecar.surprise is not supported': { sidecar: { surprise: true } },
  };
  for (const [reason, body] of Object.entries(refused)) assert.throws(() => routePreferences(body), { constructor: InvalidRequestError, message: new RegExp(reason) }, reason);
  // Only OpenRouter's own levels, as it writes them, in a list.
  for (const quantizations of [['int3'], 'int4', ['INT4'], [['int4']], { 0: 'int4' }, ['mixed']]) {
    assert.throws(() => routePreferences({ provider: { quantizations } }), { constructor: InvalidRequestError, message: /provider.quantizations must be a list of/ }, JSON.stringify(quantizations));
  }
});

// JSON.parse reads nesting of any depth, and JSON.stringify and recursive walks overflow on it.
const nested = depth => JSON.parse(`${'{"a":'.repeat(depth)}1${'}'.repeat(depth)}`);

test('a schema nested too deep to walk is refused as invalid, from a client and from a peer', () => {
  const deep = { ...CHAT_REQUEST, tools: [{ type: 'function', function: { name: 'f', parameters: nested(100_000) } }] };
  assert.throws(() => inferenceRequest(deep), InvalidRequestError);
  assert.equal(parseMessage(JSON.stringify({ ...REQUEST, request: CHAT_REQUEST }).replace('"kind":"chat"', `"kind":"chat","response_format":{"type":"json_schema","json_schema":{"name":"f","schema":${'['.repeat(100_000)}${']'.repeat(100_000)}}}`)), null);
});

// A list is looked up by its text, which is written out one level at a time.
const deepList = (value, depth = 100_000) => JSON.parse(`${'['.repeat(depth)}${JSON.stringify(value)}${']'.repeat(depth)}`);

test('a kind or role given as a list nested too deep to write as text is refused as invalid', () => {
  assert.throws(() => inferenceRequest({ ...CHAT_REQUEST, kind: deepList('chat') }), InvalidRequestError);
  assert.throws(() => inferenceRequest({ ...CHAT_REQUEST, messages: [{ role: deepList('developer'), content: 'Hi' }] }), InvalidRequestError);
});

// A list of one name looks up the same handler as the name, and is not equal to it.
test('a message, frame or fingerprint whose type is a list holding a type is not that type', () => {
  assert.equal(parseMessage(JSON.stringify({ type: ['peers'], peers: [] })), null);
  assert.equal(parseFrame(JSON.stringify({ type: ['hello'], public_key: 'QUJD', nonce: 'bm9uY2U=' })), null);
  assert.equal(normalizeFingerprint({ kind: ['sha256'], value: 'ab'.repeat(32) }), null);
});

test('frames are either a hello or a signed envelope, nothing else', () => {
  const hello = { type: 'hello', public_key: `${'A'.repeat(87)}=`, nonce: 'bm9uY2U=' };
  const signed = { type: 'signed', payload: '{"type":"choke"}', seq: 1, signature: 'c2ln' };
  assert.deepEqual(parseFrame(JSON.stringify(hello)), hello);
  assert.deepEqual(parseFrame(JSON.stringify(signed)), signed);
  for (const bad of [
    { type: 'announce' }, { type: 'hello', public_key: hello.public_key }, { type: 'hello', public_key: 'QUJD', nonce: 'bm9uY2U=' },
    { type: 'hello', public_key: 7, nonce: 'n' },
    { ...signed, seq: 0 }, { ...signed, seq: 1.5 }, { ...signed, payload: {} }, { ...signed, signature: '' },
  ]) assert.equal(parseFrame(JSON.stringify(bad)), null);
});

async function connect() {
  const [alice, bob] = await Promise.all([generateKeyPair().then(identityFrom), generateKeyPair().then(identityFrom)]);
  const bobNonce = newNonce();
  const aliceAsSeenByBob = await importPeerKey(alice.publicKey);
  return { alice, bob, bobNonce, aliceAsSeenByBob, sign: createSigner(alice.privateKey, bobNonce) };
}

test('a peer id is bound to its key, and signed frames verify only in order on their own connection', async () => {
  const { alice, bob, bobNonce, aliceAsSeenByBob, sign } = await connect();
  assert.equal(aliceAsSeenByBob.peerId, alice.peerId);
  assert.notEqual(alice.peerId, bob.peerId);
  assert.match(alice.peerId, /^[0-9a-f]{32}$/);

  const verify = createVerifier(aliceAsSeenByBob.key, bobNonce);
  const first = await sign('one');
  const second = await sign('two');
  assert.equal(await verify(first), 'one');
  assert.equal(await verify(first), null, 'replay on the same connection');
  assert.equal(await verify(second), 'two');

  const otherConnection = createVerifier(aliceAsSeenByBob.key, newNonce());
  assert.equal(await otherConnection(first), null, 'replay on another connection');
});

test('tampered or forged frames do not verify', async () => {
  const { bob, bobNonce, aliceAsSeenByBob, sign } = await connect();
  const frame = await sign('{"type":"request"}');
  const fresh = () => createVerifier(aliceAsSeenByBob.key, bobNonce);

  assert.equal(await fresh()({ ...frame, payload: '{"type":"choke"}' }), null);
  assert.equal(await fresh()({ ...frame, seq: frame.seq + 1 }), null);
  assert.equal(await fresh()({ ...frame, signature: 'not base64 !!' }), null);
  const forged = await createSigner(bob.privateKey, bobNonce)('{"type":"request"}');
  assert.equal(await fresh()(forged), null, 'signed by a different key');
  assert.equal(await fresh()(frame), '{"type":"request"}');

  for (const junk of ['', 'AAAA', 'not base64 !!']) assert.equal(await importPeerKey(junk), null);
});

test('decimal amounts add up exactly, however they are grouped', () => {
  const random = generator(9);
  for (let run = 0; run < 300; run++) {
    const units = Array.from({ length: Math.floor(random() * 12) }, () => Math.floor(random() * 1e9));
    const decimals = units.map(() => Math.floor(random() * 7));
    const values = units.map((unit, i) => fromBaseUnits(unit, decimals[i]));
    const exact = units.reduce((sum, unit, i) => sum + BigInt(unit) * 10n ** BigInt(6 - decimals[i]), 0n);
    assert.equal(sumDecimals(values), fromBaseUnits(exact, 6));
    const cut = Math.floor(random() * (values.length + 1));
    assert.equal(sumDecimals([sumDecimals(values.slice(0, cut)), sumDecimals(values.slice(cut))]), sumDecimals(values));
  }
  assert.equal(sumDecimals([]), '0');
});

test('activity adds up the same by day, by model and by peer, and counts only the period, own receipts and settled payments', () => {
  const random = generator(11);
  const self = 's'.repeat(32);
  const peers = ['a', 'b', 'c'].map(letter => letter.repeat(32));
  const models = ['1', '2'].map(digit => digit.repeat(64));
  const now = Date.parse('2026-03-15T12:00:00Z');
  const DAY = 24 * 60 * 60 * 1000;
  for (let run = 0; run < 50; run++) {
    const at = () => now - Math.floor(random() * 100 * DAY);
    const receipts = Array.from({ length: 40 }, () => {
      const peer = peers[Math.floor(random() * peers.length)];
      const provided = random() < 0.5;
      return { provider: provided ? self : peer, consumer: provided ? peer : self, model_id: models[Math.floor(random() * models.length)], credits: 1 + Math.floor(random() * 500), timestamp: at() };
    });
    const payments = Array.from({ length: 10 }, () => ({
      timestamp: new Date(at()).toISOString(), direction: random() < 0.5 ? 'paid' : 'received', peer_id: peers[Math.floor(random() * peers.length)],
      usd: fromBaseUnits(Math.floor(random() * 1e6), 6), transaction: random() < 0.8 ? '0xabc' : '',
    }));
    const rows = activityRows({ selfId: self, receipts, payments, since: 0 });
    for (const days of ACTIVITY_PERIODS) {
      const summary = summarize(rows, days, now);
      const from = now - (days - 1) * DAY;
      const inPeriod = time => dayOf(time) >= dayOf(from);
      const counted = receipts.filter(receipt => inPeriod(receipt.timestamp));
      const settled = payments.filter(entry => entry.transaction && inPeriod(Date.parse(entry.timestamp)));
      const expected = {
        served: counted.filter(r => r.provider === self).reduce((sum, r) => sum + r.credits, 0),
        used: counted.filter(r => r.consumer === self).reduce((sum, r) => sum + r.credits, 0),
        received_usd: sumDecimals(settled.filter(e => e.direction === 'received').map(e => e.usd)),
        paid_usd: sumDecimals(settled.filter(e => e.direction === 'paid').map(e => e.usd)),
      };
      assert.deepEqual(summary.totals, expected);
      assert.equal(summary.by_day.length, days);
      for (const groups of [summary.by_day, summary.by_peer]) {
        const sum = field => (field.endsWith('usd') ? sumDecimals(groups.map(g => g[field])) : groups.reduce((total, g) => total + g[field], 0));
        assert.deepEqual({ served: sum('served'), used: sum('used'), received_usd: sum('received_usd'), paid_usd: sum('paid_usd') }, expected);
      }
      assert.equal(summary.by_model.reduce((sum, g) => sum + g.served + g.used, 0), expected.served + expected.used);
    }
  }
});
