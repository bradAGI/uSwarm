import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/tabs.ts: the Tabs pattern, horizontal and vertical.
const { nextTabIndex, nextVerticalTabIndex, tab, tabList } = await pageModule('components/tabs.ts');

test('arrow keys, Home and End move between tabs and wrap around', () => {
  assert.equal(nextTabIndex(0, 3, 'ArrowRight'), 1);
  assert.equal(nextTabIndex(2, 3, 'ArrowRight'), 0);
  assert.equal(nextTabIndex(0, 3, 'ArrowLeft'), 2);
  assert.equal(nextTabIndex(1, 3, 'Home'), 0);
  assert.equal(nextTabIndex(1, 3, 'End'), 2);
  assert.equal(nextTabIndex(1, 3, 'Enter'), null);
  assert.equal(nextTabIndex(0, 0, 'ArrowRight'), null);
});

test('a vertical tab list moves with Up and Down', () => {
  assert.equal(nextVerticalTabIndex(0, 8, 'ArrowDown'), 1);
  assert.equal(nextVerticalTabIndex(0, 8, 'ArrowUp'), 7);
  assert.equal(nextVerticalTabIndex(3, 8, 'End'), 7);
});

test('only the selected tab is in the Tab order, and each names its panel', () => {
  assert.match(tab({ label: 'A', selected: true, controls: 'p' }), /aria-selected="true" aria-controls="p">A</);
  assert.match(tab({ label: 'B', selected: false }), /tabindex="-1"/);
  const list = tabList([{ key: 'a', label: 'A' }, { key: 'b', label: 'B' }], 'b', 'section', 'panel');
  assert.equal((list.match(/role="tab"/g) ?? []).length, 2);
  assert.match(list, /data-section="b"/);
});
