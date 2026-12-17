// A download's progress and time left (src/shared/ui/download-eta.ts).
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { downloadEta, durationText } from '../../../src/shared/ui/download-eta.ts';

test('the time left is what remains at the present speed, and unknown without a size or a speed', () => {
  assert.deepEqual(downloadEta({ downloaded_bytes: 250, total_bytes: 1000, bytes_per_second: 50 }), { pct: 25, secondsLeft: 15 });
  assert.deepEqual(downloadEta({ downloaded_bytes: 250, total_bytes: 1000, bytes_per_second: 0 }), { pct: 25, secondsLeft: null });
  assert.deepEqual(downloadEta({ downloaded_bytes: 250, total_bytes: 0, bytes_per_second: 50 }), { pct: 0, secondsLeft: null });
  assert.deepEqual(downloadEta({ downloaded_bytes: 2000, total_bytes: 1000, bytes_per_second: 50 }), { pct: 100, secondsLeft: 0 });
});

test('a time left reads in seconds, minutes, or hours and minutes', () => {
  assert.equal(durationText(45), '45 s');
  assert.equal(durationText(61), '2 min');
  assert.equal(durationText(3600), '1 h');
  assert.equal(durationText(7500), '2 h 5 min');
  assert.equal(durationText(null), '');
});
