import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/state-chip.ts: a status as a word with a dot.
const { stateChip } = await pageModule('components/state-chip.ts');

test('the word carries the status; a live chip is announced', () => {
  assert.equal(stateChip('Ready', 'ok'), '<span class="state" data-tone="ok">Ready</span>');
  assert.match(stateChip('Saving', '', { live: true }), /role="status"/);
  assert.doesNotMatch(stateChip('"><img src=x onerror=alert(1)>'), /<img/);
});
