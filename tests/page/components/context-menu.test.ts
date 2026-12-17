import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';
import { HOSTILE, assertEscaped } from '../../support/escaping.ts';

// components/context-menu.ts: menus that float over the page.
const { menuItem, menuSeparator, menuCheckbox, menuPosition, nextMenuIndex } = await pageModule('components/context-menu.ts');

test('a menu item is a menuitem button, its label escaped, with an optional icon and key', () => {
  const html = menuItem({ label: HOSTILE, html: '<svg></svg>', shortcut: 'Enter', tone: 'danger', data: { rowAct: 'x' } });
  assert.match(html, /^<button type="button" class="ctx-item danger" role="menuitem" data-row-act="x">/);
  assert.match(html, /<svg><\/svg> /);
  assert.match(html, /<span class="ctx-kbd">Enter<\/span>/);
  assertEscaped(html);
  assert.match(menuItem({ label: 'Docs', href: 'https://x' }), /^<a [^>]*rel="noopener noreferrer"/);
  assert.match(menuSeparator(), /role="separator"/);
  assert.match(menuCheckbox({ label: 'Size', checked: true, data: { col: 'size' } }), /data-col="size" checked/);
});

test('a menu stays inside the window and the arrow keys wrap', () => {
  assert.deepEqual(menuPosition({ x: 980, y: 700 }, { width: 200, height: 150 }, { width: 1000, height: 800 }), { left: 796, top: 646 });
  assert.deepEqual(menuPosition({ x: -10, y: -10 }, { width: 50, height: 50 }, { width: 1000, height: 800 }), { left: 4, top: 4 });
  assert.equal(nextMenuIndex(-1, 3, 'ArrowDown'), 0);
  assert.equal(nextMenuIndex(0, 3, 'ArrowUp'), 2);
  assert.equal(nextMenuIndex(1, 3, 'Tab'), null);
});
