// The page draws its icons from one line-icon set (src/page/components/icon.ts) and writes HTML
// only through the one Trusted Types policy (components/dom.ts): no emoji or text glyph stands
// in for an icon, and no module but dom.ts touches innerHTML.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { join, relative } from 'node:path';

import { ROOT } from '../support/helpers.ts';

const PAGE = join(ROOT, 'src/page');

function pageFiles(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap(entry =>
    entry.isDirectory() ? pageFiles(join(dir, entry.name)) : /\.(ts|html)$/.test(entry.name) ? [join(dir, entry.name)] : []);
}
const FILES = pageFiles(PAGE).map(file => ({ path: relative(ROOT, file).replaceAll('\\', '/'), text: readFileSync(file, 'utf8') }));

// Glyphs that once stood in for icons on buttons, menus and chips.
const ICON_GLYPHS = /[▶■＋✕⏸◐☰⚙▾▸▴🔒💬🧲↻✎↗⚠⚡🌐⧉]/u;

test('no emoji or text glyph stands in for an icon in the page', () => {
  const offenders = [];
  for (const { path, text } of FILES) {
    text.split('\n').forEach((line, index) => {
      if (line.trim().startsWith('//')) return;
      if (ICON_GLYPHS.test(line)) offenders.push(`${path}:${index + 1}`);
    });
  }
  assert.deepEqual(offenders, []);
});

test('only components/dom.ts writes innerHTML, outerHTML or insertAdjacentHTML', () => {
  const offenders = FILES
    .filter(({ path }) => path !== 'src/page/components/dom.ts')
    .filter(({ text }) => /\.(innerHTML|outerHTML)\s*=|insertAdjacentHTML\(|createContextualFragment\(|document\.write\(/.test(text))
    .map(({ path }) => path);
  assert.deepEqual(offenders, []);
});
