import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';
import { HOSTILE, assertEscaped } from '../../support/escaping.ts';

// components/empty-state.ts: what a list shows when it has nothing.
const { emptyState } = await pageModule('components/empty-state.ts');

test('an empty state is an escaped paragraph, compact or as a block', () => {
  assert.equal(emptyState('Nothing yet.'), '<p class="empty">Nothing yet.</p>');
  assert.equal(emptyState('x', { compact: true, block: true }), '<div class="empty empty--compact"><p>x</p></div>');
  assertEscaped(emptyState(HOSTILE));
});
