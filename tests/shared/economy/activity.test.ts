import { test } from 'node:test';
import assert from 'node:assert/strict';

import { ACTIVITY_PERIODS, activityRows, balanceLine, dayOf, filteredRows, MAX_REQUEST_ROWS, requestLog, rowChoices, summarize } from '../../../src/shared/economy/activity.ts';
import { generator } from '../../support/receipt-fixtures.ts';

// activityRows is given only the receipts this node is a party to (Accounting.ownReceipts picks them).
test('activity adds up the same by day, by model and by peer, and counts only the period', () => {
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
    const rows = activityRows({ selfId: self, receipts, since: 0 });
    for (const days of ACTIVITY_PERIODS) {
      const summary = summarize(rows, days, now);
      const from = now - (days - 1) * DAY;
      const inPeriod = time => dayOf(time) >= dayOf(from);
      const counted = receipts.filter(receipt => inPeriod(receipt.timestamp));
      const expected = {
        served: counted.filter(r => r.provider === self).reduce((sum, r) => sum + r.credits, 0),
        used: counted.filter(r => r.consumer === self).reduce((sum, r) => sum + r.credits, 0),
      };
      assert.deepEqual({ served: summary.totals.served, used: summary.totals.used }, expected);
      assert.equal(summary.by_day.length, days);
      for (const groups of [summary.by_day, summary.by_peer]) {
        const sum = field => groups.reduce((total, g) => total + g[field], 0);
        assert.deepEqual({ served: sum('served'), used: sum('used') }, expected);
      }
      assert.equal(summary.by_model.reduce((sum, g) => sum + g.served + g.used, 0), expected.served + expected.used);
    }
  }
});

const SELF = 's'.repeat(32);
const [PEER_A, PEER_B] = ['a', 'b'].map(letter => letter.repeat(32));
const [MODEL_1, MODEL_2] = ['1', '2'].map(digit => digit.repeat(64));
const NOW = Date.parse('2026-03-15T12:00:00Z');
const DAY = 24 * 60 * 60 * 1000;
const receipt = (peer, model, served, credits, ago, tokens = [10, 20]) => ({
  provider: served ? SELF : peer, consumer: served ? peer : SELF, model_id: model, credits,
  prompt_tokens: tokens[0], completion_tokens: tokens[1], input_price: 5, output_price: 20, timestamp: NOW - ago * DAY,
});
const RECEIPTS = [
  receipt(PEER_A, MODEL_1, true, 100, 0, [3, 7]),
  receipt(PEER_A, MODEL_2, false, 40, 1, [5, 11]),
  receipt(PEER_B, MODEL_1, false, 25, 2, [1, 2]),
  receipt(PEER_B, MODEL_2, true, 60, 2, [4, 4]),
];

test('rows, totals and every grouping carry the tokens read and written, both ways together', () => {
  const summary = summarize(activityRows({ selfId: SELF, receipts: RECEIPTS, since: 0 }), 7, NOW);
  assert.deepEqual(summary.totals, { served: 160, used: 65, prompt_tokens: 13, reply_tokens: 24 });
  assert.deepEqual(summary.by_peer.map(row => [row.peer_id, row.prompt_tokens, row.reply_tokens]), [[PEER_A, 8, 18], [PEER_B, 5, 6]]);
  assert.deepEqual(summary.by_model.map(row => [row.model_id, row.prompt_tokens, row.reply_tokens]), [[MODEL_1, 4, 9], [MODEL_2, 9, 15]]);
  assert.equal(summary.by_day.at(-1).prompt_tokens, 3);
});

test('filtered rows narrow to a peer, a model or both, and an empty choice keeps every row', () => {
  const rows = activityRows({ selfId: SELF, receipts: RECEIPTS, since: 0 });
  assert.equal(filteredRows(rows).length, rows.length);
  assert.equal(filteredRows(rows, { peer: '', model: '' }).length, rows.length);
  assert.deepEqual(summarize(filteredRows(rows, { peer: PEER_A }), 7, NOW).totals, { served: 100, used: 40, prompt_tokens: 8, reply_tokens: 18 });
  assert.deepEqual(summarize(filteredRows(rows, { model: MODEL_1 }), 7, NOW).totals, { served: 100, used: 25, prompt_tokens: 4, reply_tokens: 9 });
  assert.deepEqual(filteredRows(rows, { peer: PEER_B, model: MODEL_2 }).map(row => row.served), [60]);
});

test('row choices name each peer and model of the period once', () => {
  const rows = activityRows({ selfId: SELF, receipts: [...RECEIPTS, receipt(PEER_B, MODEL_1, true, 1, 40)], since: 0 });
  assert.deepEqual(rowChoices(rows, 7, NOW), { peers: [PEER_B, PEER_A], models: [MODEL_1, MODEL_2] });
  assert.deepEqual(rowChoices(rows, 1, NOW), { peers: [PEER_A], models: [MODEL_1] });
});

test('the balance line runs the points shared less those used, day after day', () => {
  const byDay = [{ day: 'd1', served: 10, used: 0 }, { day: 'd2', served: 0, used: 25 }, { day: 'd3', served: 5, used: 5 }, { day: 'd4', served: 30, used: 0 }];
  assert.deepEqual(balanceLine(byDay).map(point => point.balance), [10, -15, -15, 15]);
  assert.deepEqual(balanceLine([]), []);
});

test('the request log lists own receipts newest first, with direction and tokens, within its limit', () => {
  const stranger = { ...receipt(PEER_A, MODEL_1, true, 9, 0), provider: PEER_B, consumer: PEER_A };
  const { requests, total } = requestLog({ selfId: SELF, receipts: [...RECEIPTS, stranger, receipt(PEER_A, MODEL_1, true, 1, 30)], since: NOW - 6 * DAY });
  assert.equal(total, 4);
  assert.deepEqual(requests.map(row => [row.peer_id, row.direction, row.prompt_tokens, row.reply_tokens, row.credits]), [
    [PEER_A, 'served', 3, 7, 100], [PEER_A, 'used', 5, 11, 40], [PEER_B, 'used', 1, 2, 25], [PEER_B, 'served', 4, 4, 60],
  ]);
  assert.deepEqual(requests[0], { time: NOW, peer_id: PEER_A, model_id: MODEL_1, direction: 'served', prompt_tokens: 3, reply_tokens: 7, credits: 100, input_price: 5, output_price: 20 });
  const capped = requestLog({ selfId: SELF, receipts: RECEIPTS, since: 0, limit: 2 });
  assert.deepEqual([capped.requests.length, capped.total], [2, 4]);
  assert.ok(MAX_REQUEST_ROWS >= 100);
});

test('rows leave out receipts from before `since`, and book each to the other party, by day and model', () => {
  const rows = activityRows({ selfId: SELF, receipts: RECEIPTS, since: NOW - 1.5 * DAY });
  // The two receipts of two days ago are before the cut-off; the others are one row each.
  assert.deepEqual(rows, [
    { day: dayOf(NOW - DAY), peer_id: PEER_A, model_id: MODEL_2, served: 0, used: 40, prompt_tokens: 5, reply_tokens: 11 },
    { day: dayOf(NOW), peer_id: PEER_A, model_id: MODEL_1, served: 100, used: 0, prompt_tokens: 3, reply_tokens: 7 },
  ]);
  // Two receipts of one day, peer and model are one row, both ways added.
  const same = activityRows({ selfId: SELF, receipts: [receipt(PEER_A, MODEL_1, true, 10, 0, [1, 1]), receipt(PEER_A, MODEL_1, false, 4, 0, [2, 3])], since: 0 });
  assert.deepEqual(same, [{ day: dayOf(NOW), peer_id: PEER_A, model_id: MODEL_1, served: 10, used: 4, prompt_tokens: 3, reply_tokens: 4 }]);
});
