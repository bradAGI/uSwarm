// Spot checks: the rule on its own, what it takes to mark a provider and to clear it again, and the probes it sends.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { FAIL_LEVEL, HONEST_AGREEMENT, MIN_PROBES, NO_PROBES, RECENT_PROBES, afterProbe, binomialAtMost, firstWord, probeMessages, sameAnswer } from '../../../src/shared/economy/spot-check.ts';
import { generator } from '../../support/receipt-fixtures.ts';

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
      assert.ok(Math.abs(last - 1) < 1e-9, `n=${n} p=${p}`);
    }
  }
});

// Exact values, worked out from the binomial sum by hand or with math.comb: a tail of the right
// shape but the wrong formula (p and 1 - p swapped, an off-by-one in k) gets these wrong.
test('the binomial tail has the values the binomial distribution gives', () => {
  const close = (actual, expected, what) => assert.ok(Math.abs(actual - expected) < 1e-12, `${what}: ${actual} != ${expected}`);
  close(binomialAtMost(0, 2, 0.5), 0.25, 'P(X<=0), n=2, p=0.5');
  close(binomialAtMost(1, 2, 0.5), 0.75, 'P(X<=1), n=2, p=0.5');
  close(binomialAtMost(1, 3, 0.8), 0.104, 'P(X<=1), n=3, p=0.8');
  close(binomialAtMost(0, 10, 0.3), 0.0282475249, 'P(X<=0), n=10, p=0.3');
  close(binomialAtMost(5, MIN_PROBES, HONEST_AGREEMENT), 0.003903131648, 'P(X<=5), n=12, p=0.8');
  close(binomialAtMost(39, RECENT_PROBES, HONEST_AGREEMENT), 0.4164405815339336, 'P(X<=39), n=50, p=0.8');
  assert.deepEqual([binomialAtMost(3, 3, 1), binomialAtMost(2, 3, 1)], [1, 0]);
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

// A provider is tested again after every probe, so an honest one is marked over a run more often than
// FAIL_LEVEL; the share of honest providers a run may mark is held within ten times that.
const HONEST_MARKED_AT_MOST = FAIL_LEVEL * 10;
// The share of providers serving other weights that must be caught within the probes given for their agreement.
const CAUGHT_AT_LEAST = 0.95;

test('honest copies are almost never marked, and other weights are marked within a few dozen probes', () => {
  const random = generator(17);
  const runs = 400;
  const probes = 4 * RECENT_PROBES;
  // What the same file reached across engines at the worst and on average, and agreement far below either.
  for (const agreement of [0.86, 0.96, 1]) {
    const marked = Array.from({ length: runs }, () => firstFailure(random, agreement, probes)).filter(at => at !== null).length;
    assert.ok(marked / runs <= HONEST_MARKED_AT_MOST, `${marked} of ${runs} honest providers at ${agreement} marked`);
  }
  for (const [agreement, within] of [[0, MIN_PROBES], [0.3, 2 * MIN_PROBES], [0.5, RECENT_PROBES]]) {
    const caught = Array.from({ length: runs }, () => firstFailure(random, agreement, within)).filter(at => at !== null).length;
    assert.ok(caught / runs >= CAUGHT_AT_LEAST, `${caught} of ${runs} providers at ${agreement} caught within ${within} probes`);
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

test('probes are drawn afresh each time, so a provider cannot learn to recognize a fixed set', () => {
  const drawn = 200;
  // At most one prompt in ten may repeat one drawn before.
  const distinctAtLeast = drawn * 0.9;
  const prompts = Array.from({ length: drawn }, () => probeMessages());
  for (const messages of prompts) assert.deepEqual(messages.map(m => m.role), ['user']);
  assert.ok(new Set(prompts.map(([m]) => m.content)).size >= distinctAtLeast);
});
