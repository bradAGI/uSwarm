// Every element the page's code looks up by id or class exists somewhere the page can draw it:
// in index.html, or in markup the page's or the shared UI's code writes, so a renamed id or class
// is caught before the screen that looks it up breaks. Whether an element still sits inside the
// wrapper a selector expects is for the browser tests (tests/desktop/updates.test.ts runs the page
// with a desktop shell).
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';

import { ROOT } from '../support/helpers.ts';

const tracked = (pattern: string) => execFileSync('git', ['ls-files', pattern], { cwd: ROOT, encoding: 'utf8' }).trim().split('\n').filter(Boolean);
const read = (file: string) => readFileSync(join(ROOT, file), 'utf8');

const pageCode = tracked('src/page/**/*.ts');
const markup = [read('src/page/index.html'), ...pageCode.map(read), ...tracked('src/shared/ui/*.ts').map(read)].join('\n');

// An id or class exists when the markup names it as a whole word in an attribute or a string.
const named = (name: string) => new RegExp(`[\\s"'\`=.#(]${name.replace(/[$-]/g, '\\$&')}(?=[\\s"'\`>):.,\\[])`).test(markup);

test('every id the page looks up with $() is in the page or written by its code', () => {
  const missing = new Set<string>();
  for (const file of pageCode) {
    for (const [, id] of read(file).matchAll(/\$(?:<[^>]*>)?\('([a-z][\w-]*)'\)/g)) {
      if (!markup.includes(`id="${id}"`) && !new RegExp(`id: *['\`]${id}['\`]|id="\\$\\{[^}]*\\}"|['\`]${id}['\`]`).test(markup.replace(`$('${id}')`, ''))) missing.add(`${file}: #${id}`);
    }
  }
  assert.deepEqual([...missing], []);
});

test('every class a selector in the page looks up is in the page or written by its code', () => {
  const missing = new Set<string>();
  for (const file of pageCode) {
    for (const [, selector] of read(file).matchAll(/(?:closest|querySelector(?:All)?)(?:<[^>]*>)?\('([^']+)'\)/g)) {
      for (const [, cls] of selector.matchAll(/\.([a-zA-Z][\w-]*)/g)) {
        const elsewhere = markup.split(selector).join('');
        if (!new RegExp(`[\\s"'\`]${cls}(?=[\\s"'\`])`).test(elsewhere) && !named(cls)) missing.add(`${file}: ${selector}`);
      }
    }
  }
  assert.deepEqual([...missing], []);
});
