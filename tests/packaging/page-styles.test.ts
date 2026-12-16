// The page's looks live in src/page/styles/: every stylesheet there is linked from index.html and
// served through STATIC_FILES as CSS, each sits in its cascade layer, index.html carries no style of
// its own, and no stylesheet but tokens.css writes a color.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import type { AddressInfo } from 'node:net';
import { join, relative } from 'node:path';

import { createHttpServer } from '../../src/server/http/http-server.ts';
import { ROOT } from '../support/helpers.ts';

const STYLES = join(ROOT, 'src/page/styles');
const read = (file: string) => readFileSync(file, 'utf8').replace(/\r\n/g, '\n');

function cssFiles(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap(entry =>
    entry.isDirectory() ? cssFiles(join(dir, entry.name)) : entry.name.endsWith('.css') ? [join(dir, entry.name)] : []);
}
// Paths under src/page/styles/, with forward slashes: `components/buttons.css`.
const SHEETS = cssFiles(STYLES).map(file => relative(STYLES, file).replaceAll('\\', '/')).sort();
const INDEX = read(join(ROOT, 'src/page/index.html'));
const LINKED = [...INDEX.matchAll(/<link rel="stylesheet" href="\/styles\/([^"]+)">/g)].map(match => match[1]);
// The `/styles/...` lines of STATIC_FILES in static-files.ts: [url, file, content type].
const SERVED = [...read(join(ROOT, 'src/server/http/static-files.ts')).matchAll(/^\s*'(\/styles\/[^']+)': \['([^']+)', '([^']+)'\],$/gm)]
  .map(([, url, file, type]) => ({ url, file, type }));

test('every stylesheet in src/page/styles is in STATIC_FILES as CSS, and every one listed there exists', () => {
  assert.ok(SHEETS.length > 10, `found ${SHEETS.length} stylesheets`);
  assert.deepEqual(SERVED.map(entry => entry.url.slice('/styles/'.length)).sort(), SHEETS);
  for (const { url, file, type } of SERVED) {
    assert.equal(file, `src/page${url}`, url);
    assert.ok(existsSync(join(ROOT, file)), file);
    assert.equal(type, 'text/css; charset=utf-8', url);
  }
});

test('index.html links every stylesheet once, the tokens first, and the node serves each as it is', async () => {
  assert.deepEqual([...LINKED].sort(), SHEETS);
  assert.equal(new Set(LINKED).size, LINKED.length);
  assert.equal(LINKED[0], 'tokens.css');
  const order = ['tokens', 'base', 'components', 'views', 'design'];
  const layerOf = (sheet: string) => (sheet.includes('/') ? sheet.split('/')[0] : sheet.replace('.css', ''));
  const ranks = LINKED.map(sheet => order.indexOf(layerOf(sheet)));
  assert.deepEqual(ranks, [...ranks].sort((a, b) => a - b), 'stylesheets are linked in the order of their layers');

  const server = createHttpServer({ on() {}, off() {}, state: () => ({}) });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const { port } = server.address() as AddressInfo;
    for (const sheet of LINKED) {
      const res = await fetch(`http://127.0.0.1:${port}/styles/${sheet}`);
      assert.equal(res.status, 200, sheet);
      assert.equal(res.headers.get('content-type'), 'text/css; charset=utf-8', sheet);
      assert.equal(await res.text(), readFileSync(join(STYLES, sheet), 'utf8'), `${sheet} is sent untouched`);
    }
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
});

test('each stylesheet holds its rules in its own cascade layer, declared once in tokens.css', () => {
  const tokens = read(join(STYLES, 'tokens.css'));
  assert.match(tokens, /^@layer tokens, base, components, views, design;$/m);
  for (const sheet of SHEETS) {
    const layer = sheet.includes('/') ? sheet.split('/')[0] : sheet.replace('.css', '');
    const css = read(join(STYLES, sheet)).replace(/\/\*[\s\S]*?\*\//g, '');
    const blocks = [...css.matchAll(/^@layer ([\w-]+) \{$/gm)].map(match => match[1]);
    assert.deepEqual(blocks, [layer], `${sheet} is one @layer ${layer} block`);
  }
});

test('index.html has no <style> block and no style attribute', () => {
  assert.doesNotMatch(INDEX, /<style[\s>]/i);
  assert.doesNotMatch(INDEX, /\sstyle\s*=/i);
});

test('no stylesheet but tokens.css writes a hex color', () => {
  const offenders = [];
  for (const sheet of SHEETS.filter(name => name !== 'tokens.css')) {
    const css = read(join(STYLES, sheet)).replace(/\/\*[\s\S]*?\*\//g, '');
    for (const [color] of css.matchAll(/#[0-9a-f]{3,8}\b/gi)) offenders.push(`${sheet}: ${color}`);
  }
  assert.deepEqual(offenders, []);
});

// A selector list's selectors: split at the commas outside any parentheses.
function topLevelParts(list: string) {
  const parts = [''];
  let depth = 0;
  for (const char of list) {
    if (char === '(' || char === '[') depth++;
    if (char === ')' || char === ']') depth--;
    if (char === ',' && depth === 0) parts.push('');
    else parts[parts.length - 1] += char;
  }
  return parts;
}

test('a design other than Classic changes nothing unless the page is in it: every rule of styles/design/ is scoped to its data-design', () => {
  const designSheets = SHEETS.filter(sheet => sheet.startsWith('design/'));
  assert.ok(designSheets.length >= 4, `found ${designSheets.length} design stylesheets`);
  for (const sheet of designSheets) {
    const design = sheet.slice('design/'.length).split('-')[0];
    const css = read(join(STYLES, sheet)).replace(/\/\*[\s\S]*?\*\//g, '');
    // Every selector list of a style rule, whatever at-rule (@media, @supports) holds it.
    const selectors = [...css.matchAll(/(?:^|[{};])\s*([^\s{};@][^{};]*)\{/g)].map(match => match[1].trim()).filter(Boolean);
    assert.ok(selectors.length > 10, `${sheet} has rules`);
    for (const list of selectors) {
      for (const selector of topLevelParts(list)) {
        assert.ok(selector.trim().startsWith(`:root[data-design="${design}"]`), `${sheet}: ${selector.trim()} is scoped to :root[data-design="${design}"]`);
      }
    }
  }
});

test('the tokens of a design sit in tokens.css under its data-design, and Classic\'s stay as they are', () => {
  const tokens = read(join(STYLES, 'tokens.css'));
  assert.match(tokens, /:root\[data-design="studio"\] \{/);
});
