import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  NO_OBSERVATIONS, RECENT_REQUESTS, ROUTE_SORTS, afterFailure, afterSuccess, firstTokenMs, inCooldown, rankProviders, routeProviders, successRate, tokensPerSecond,
} from '../../../src/shared/economy/provider-score.ts';
import { DEFAULT_ROUTE } from '../../../src/shared/protocol/inference-request.ts';
import { generator } from '../../support/receipt-fixtures.ts';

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
