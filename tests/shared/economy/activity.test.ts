import { test } from 'node:test';
import assert from 'node:assert/strict';

import { ACTIVITY_PERIODS, activityRows, dayOf, summarize } from '../../../src/shared/economy/activity.ts';
import { fromBaseUnits, sumDecimals } from '../../../src/shared/economy/money.ts';
import { generator } from '../../support/receipt-fixtures.ts';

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
