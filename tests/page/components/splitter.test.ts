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

const { clampPaneWidth, keptPane, MIN_PANE_WIDTH, MIN_LIST_WIDTH, paneAxisOf, paneRecord } = await pageModule('components/splitter.ts');

test('a pane beside its list keeps between its smallest width and room for the list', () => {
  assert.equal(clampPaneWidth(10, 1200), MIN_PANE_WIDTH);
  assert.equal(clampPaneWidth(360, 1200), 360);
  assert.equal(clampPaneWidth(2000, 1200), 1200 - MIN_LIST_WIDTH);
  assert.equal(clampPaneWidth(400, 300), MIN_PANE_WIDTH);
});

test('the axis is what --pane-axis says, block unless it says inline', () => {
  assert.equal(paneAxisOf(' inline'), 'inline');
  assert.equal(paneAxisOf('block'), 'block');
  assert.equal(paneAxisOf(''), 'block');
  assert.equal(paneAxisOf(undefined), 'block');
  assert.equal(paneAxisOf('sideways'), 'block');
});

test('a pane keeps its height and its width apart, and drops a size it may not have', () => {
  assert.deepEqual(keptPane({ height: 300, collapsed: true }), { height: 300, width: null, collapsed: true });
  assert.deepEqual(keptPane({ height: 300, width: 400 }), { height: 300, width: 400, collapsed: false });
  assert.deepEqual(keptPane({ height: 20, width: 100 }), { height: null, width: null, collapsed: false });
  assert.deepEqual(keptPane('garbage'), { height: null, width: null, collapsed: false });
  assert.deepEqual(keptPane(null), { height: null, width: null, collapsed: false });
  assert.deepEqual(paneRecord(300, null, false), { height: 300, collapsed: false });
  assert.deepEqual(paneRecord(300, 360, true), { height: 300, width: 360, collapsed: true });
  assert.deepEqual(keptPane(paneRecord(null, 360, false)), { height: null, width: 360, collapsed: false });
});

const { clampPanelWidth, keptPanelWidth } = await pageModule('components/splitter.ts');

test('a side panel keeps between its narrowest and the widest the window leaves it', () => {
  assert.equal(clampPanelWidth(100, 184, 360), 184);
  assert.equal(clampPanelWidth(250.4, 184, 360), 250);
  assert.equal(clampPanelWidth(500, 184, 360), 360);
  assert.equal(clampPanelWidth(300, 184, 150), 184, 'never under its narrowest, however little room is left');
});

test('a kept panel width is read back within its bounds, and anything else is the default', () => {
  assert.equal(keptPanelWidth(300, 184, 360), 300);
  assert.equal(keptPanelWidth(900, 184, 360), 360);
  assert.equal(keptPanelWidth(10, 184, 360), 184);
  assert.equal(keptPanelWidth(null, 184, 360), null);
  assert.equal(keptPanelWidth('wide', 184, 360), null);
  assert.equal(keptPanelWidth(Number.NaN, 184, 360), null);
});
