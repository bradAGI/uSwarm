import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/splitter.ts: the Window splitter pattern.
const { clampPaneHeight, MIN_PANE_HEIGHT } = await pageModule('components/splitter.ts');

test('a pane keeps between its smallest height and room for the list above it', () => {
  assert.equal(clampPaneHeight(10, 800), MIN_PANE_HEIGHT);
  assert.equal(clampPaneHeight(300, 800), 300);
  assert.equal(clampPaneHeight(1000, 800), 640);
  assert.equal(clampPaneHeight(1000, 200), 160);
});
