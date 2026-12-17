// How a pooled reply's earnings are split among the machines that ran its layers, in basis points
// (10,000 is the whole): by layers run, weighted by each machine's measured speed (the square root
// of its speed against the mean, held between half and double) when every machine has one, rounded
// down with the points left given to the largest remainders. The expected figures were worked out
// separately from that rule.
import assert from 'node:assert/strict';
import test from 'node:test';

import { computePayoutShares } from '../../../../src/server/pipeline/cluster/layer-plan.ts';

const stage = (peer_id: string, layers: number, measured_gbps = 0) => ({ peer_id, start_layer: 0, end_layer: layers, measured_gbps });
const split = stages => computePayoutShares(stages).map(({ peer_id, share_bps }) => [peer_id, share_bps]);

test('with no speeds, earnings follow the layers each machine ran, and the remainder goes to the largest fraction', () => {
  assert.deepEqual(split([stage('a', 10), stage('b', 20)]), [['a', 3333], ['b', 6667]]);
  // Three equal shares cannot each be a third: the point left over goes to one of them.
  assert.deepEqual(split([stage('a', 1), stage('b', 1), stage('c', 1)]), [['a', 3334], ['b', 3333], ['c', 3333]]);
});

test('a machine that runs a head and a tail is one share of both', () => {
  // A shielded pool: the owner's machine runs the first and last layer, a helper the 26 between.
  const shares = computePayoutShares([stage('owner', 1), stage('helper', 26), stage('owner', 1)]);
  assert.deepEqual(shares.map(({ peer_id, layers, share_bps, share_pct }) => [peer_id, layers, share_bps, share_pct]), [['owner', 2, 714, 7.14], ['helper', 26, 9286, 92.86]]);
});

test('measured speed weighs a share, by its square root against the mean, never past half or double', () => {
  // 400 and 100 Gbps against a mean of 250: factors of √1.6 and √0.4, two to one.
  assert.deepEqual(split([stage('a', 10, 400), stage('b', 10, 100)]), [['a', 6667], ['b', 3333]]);
  // 1,000 against 1: the slow one is held at half its layers' weight, the fast one by √(1000/500.5).
  assert.deepEqual(split([stage('a', 10, 1000), stage('b', 10, 1)]), [['a', 7387], ['b', 2613]]);
  // One machine with no measured speed: speed counts for nobody.
  assert.deepEqual(split([stage('a', 10, 1000), stage('b', 10)]), [['a', 5000], ['b', 5000]]);
});

test('every split adds up to the whole, and a stage of no layers or no machine earns nothing', () => {
  for (let run = 0; run < 500; run++) {
    const stages = Array.from({ length: 1 + (run % 6) }, (_, i) => stage(`p${i % 4}`, 1 + ((run * 7 + i * 13) % 40), (run % 3) ? 0 : 10 + ((run + i) % 200)));
    assert.equal(computePayoutShares(stages).reduce((sum, share) => sum + share.share_bps, 0), 10000);
  }
  assert.deepEqual(split([stage('a', 0), { start_layer: 0, end_layer: 5 }, stage('b', 4)]), [['b', 10000]]);
  assert.deepEqual(computePayoutShares([]), []);
});
