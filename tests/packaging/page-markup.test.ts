// index.html's elements close where they should. A browser repairs a missing end tag without a
// word, by nesting everything after it inside the open element: one lost `</div>` in Settings once
// put every section after Privacy inside it, so choosing Limits & rates showed an empty page. A
// view, a Settings section or a dialog must therefore never sit inside another of its kind, and
// every element that is opened is closed.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';

import { ROOT } from '../support/helpers.ts';

const HTML = readFileSync(join(ROOT, 'src/page/index.html'), 'utf8');

// Elements HTML never closes, and those whose content is not markup.
const VOID = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr']);
const RAW = new Set(['script', 'style', 'textarea', 'title']);

interface Open { tag: string; classes: string[]; id: string; line: number }

// Walks the page's tags, calling `onOpen` with each element and the elements it sits inside.
// Throws where an end tag does not close the element open at that point.
function walk(html: string, onOpen: (element: Open, ancestors: Open[]) => void) {
  const stack: Open[] = [];
  const lineAt = (index: number) => html.slice(0, index).split('\n').length;
  const tags = /<!--[\s\S]*?-->|<(\/?)([a-zA-Z][\w-]*)((?:\s+[^\s=>/]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+))?)*)\s*(\/?)>/g;
  for (let match = tags.exec(html); match; match = tags.exec(html)) {
    const [whole, closing, rawTag, attributes = '', selfClosing] = match;
    if (whole.startsWith('<!--')) continue;
    const tag = rawTag.toLowerCase();
    if (closing) {
      const open = stack.pop();
      assert.equal(open?.tag, tag, `line ${lineAt(match.index)}: </${tag}> closes <${open?.tag}${open?.id ? `#${open.id}` : ''}> opened on line ${open?.line}`);
      continue;
    }
    const element = {
      tag,
      classes: (/\sclass="([^"]*)"/.exec(attributes)?.[1] ?? '').split(/\s+/).filter(Boolean),
      id: /\sid="([^"]*)"/.exec(attributes)?.[1] ?? '',
      line: lineAt(match.index),
    };
    onOpen(element, stack);
    if (VOID.has(tag) || selfClosing) continue;
    if (RAW.has(tag)) {
      const end = html.indexOf(`</${tag}`, tags.lastIndex);
      assert.ok(end >= 0, `line ${element.line}: <${tag}> is never closed`);
      tags.lastIndex = end;
    }
    stack.push(element);
  }
  assert.deepEqual(stack.map(open => `<${open.tag}${open.id ? `#${open.id}` : ''}> line ${open.line}`), [], 'every element opened is closed');
}

test('every element of the page is closed by its own end tag', () => {
  let elements = 0;
  walk(HTML, () => elements++);
  assert.ok(elements > 1000, `the walk read the page: ${elements} elements`);
});

test('no view, Settings section or dialog sits inside another of its kind', () => {
  const kinds = { view: (e: Open) => e.classes.includes('view'), 'Settings section': (e: Open) => e.classes.includes('settings__section'), dialog: (e: Open) => e.tag === 'dialog' };
  const seen: Record<string, string[]> = { view: [], 'Settings section': [], dialog: [] };
  walk(HTML, (element, ancestors) => {
    for (const [kind, is] of Object.entries(kinds)) {
      if (!is(element)) continue;
      seen[kind].push(element.id);
      const outer = ancestors.find(is);
      assert.equal(outer, undefined, `${kind} #${element.id} (line ${element.line}) sits inside #${outer?.id} (line ${outer?.line})`);
    }
  });
  // Every Settings tab names a section that was found, so a section lost to bad markup is missed here too.
  const tabs = [...HTML.matchAll(/role="tab" data-section="([^"]+)"/g)].map(([, section]) => `settings-panel-${section}`);
  assert.ok(tabs.length >= 6, `Settings tabs found: ${tabs.length}`);
  for (const panel of tabs) assert.ok(seen['Settings section'].includes(panel), `#${panel} is a Settings section`);
});
