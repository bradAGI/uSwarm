// lib/format.ts: the text the page writes from numbers and names.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

const { plural, newestOfText, fmtRelativeTime, peerName, creditsText, creditsTyped, priceText, paramsText, fmtSize } = await pageModule('lib/format.ts');

test('a size is written in the unit that keeps it under a thousand, never as a thousand of the one below', () => {
  assert.equal(fmtSize(0), '');
  assert.equal(fmtSize(null), '');
  assert.equal(fmtSize(512), '512 B');
  assert.equal(fmtSize(1_500), '1.5 KB');
  assert.equal(fmtSize(2_497_280_256), '2.5 GB');
  assert.equal(fmtSize(1_000_000), '1.0 MB');
  // Just under a boundary rounds up into the next unit.
  assert.equal(fmtSize(999_999_999), '1.0 GB');
  assert.equal(fmtSize(999_960), '1.0 MB');
  assert.equal(fmtSize(999_949), '999.9 KB');
  assert.equal(fmtSize(999), '999 B');
  assert.equal(fmtSize(5e15), '5000.0 TB');
});

test('a parameter count is written as a model card writes it', () => {
  assert.equal(paramsText(0), '');
  assert.equal(paramsText(undefined), '');
  assert.equal(paramsText(260_000), '260K');
  assert.equal(paramsText(7_615_616_512), '7.6B');
  assert.equal(paramsText(70_553_706_496), '70.6B');
  assert.equal(paramsText(405_000_000_000), '405B');
  assert.equal(paramsText(950), '950');
  // Just under a boundary rounds up into the next unit.
  assert.equal(paramsText(999_999), '1M');
  assert.equal(paramsText(999_960_000), '1B');
  assert.equal(paramsText(99_960_000), '100M');
});

test('a time is said as how long ago, rounded to the unit that suits it', t => {
  const now = Date.parse('2026-12-17T12:00:00Z');
  t.mock.timers.enable({ apis: ['Date'], now });
  assert.equal(fmtRelativeTime(null), '—');
  assert.equal(fmtRelativeTime(now - 30_000), 'just now');
  assert.equal(fmtRelativeTime(now + 60_000), 'just now', 'a clock a little ahead is not the future');
  assert.equal(fmtRelativeTime(now - 5 * 60_000), '5m ago');
  assert.equal(fmtRelativeTime(now - 3 * 3_600_000), '3h ago');
  assert.equal(fmtRelativeTime(now - 47 * 3_600_000), '47h ago');
  assert.equal(fmtRelativeTime(now - 3 * 86_400_000), '3d ago');
});

test('names, counts, credits and prices', () => {
  assert.equal(plural(1, 'peer'), '1 peer');
  assert.equal(plural(0, 'peer'), '0 peers');
  assert.equal(newestOfText(50, 300, 'event'), 'The newest 50 of 300 events');
  assert.equal(newestOfText(3, 3, 'event'), '3 events');
  assert.equal(newestOfText(0, 0, 'event'), 'No events yet');
  const id = 'a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6';
  assert.equal(peerName({ nickname: 'ada', peer_id: id }), 'ada (a1b2c3d4)');
  assert.equal(peerName({ nickname: '', peer_id: id }), 'a1b2c3d4e5f6a7b8');
  assert.equal(creditsText(10_000), '1 point');
  assert.equal(creditsText(2_000), '0.2 points');
  assert.equal(creditsText(20_000_000), '2,000 points');
  assert.equal(creditsTyped('1.5k'), 15_000_000);
  assert.equal(creditsTyped('not credits'), 'not credits', 'sent as typed for the node to refuse');
  assert.equal(priceText({ input: 5_000, output: 20_000 }), '0.5 in · 2 out');
});
