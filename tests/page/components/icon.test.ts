import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/icon.ts: one line-icon set, decoration only.
const { ICONS, icon, isIconName } = await pageModule('components/icon.ts');

test('an icon is an inline SVG hidden from assistive technology, in the text color', () => {
  const svg = icon('play');
  assert.match(svg, /^<svg[^>]* aria-hidden="true"/);
  assert.match(svg, /focusable="false"/);
  assert.match(svg, /stroke="currentColor"/);
  assert.match(svg, /viewBox="0 0 16 16"/);
  assert.ok(svg.includes(ICONS.play));
});

test('an icon takes extra classes, escaped', () => {
  assert.match(icon('chat', { className: 'nav-ico' }), /class="icon nav-ico"/);
  assert.doesNotMatch(icon('chat', { className: '"><b>' }), /<b>/);
});

test('every icon is drawn with paths, circles or rectangles only, and names are checked', () => {
  for (const [name, paths] of Object.entries(ICONS)) {
    assert.match(paths as string, /^(<(path|circle|rect) [^<>]*\/>)+$/, name);
  }
  assert.equal(isIconName('play'), true);
  assert.equal(isIconName('toString'), false);
  assert.equal(isIconName('no-such-icon'), false);
});
