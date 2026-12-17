import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';
import { HOSTILE, assertEscaped } from '../../support/escaping.ts';

// components/button.ts: the Button pattern.
const { button, buttonClass } = await pageModule('components/button.ts');

test('a button is a native button of type button, its label escaped', () => {
  const html = button({ label: HOSTILE });
  assert.match(html, /^<button type="button" class="btn">/);
  assertEscaped(html);
});

test('kinds, sizes, states and data attributes', () => {
  assert.equal(buttonClass({ kind: 'primary', small: true }), 'btn btn-sm btn-primary');
  const html = button({ label: 'Go', kind: 'danger', disabled: true, pressed: false, expanded: true, controls: 'p', data: { rowAct: 'x' } });
  assert.match(html, /class="btn btn-danger"/);
  assert.match(html, / disabled/);
  assert.match(html, /aria-pressed="false"/);
  assert.match(html, /aria-expanded="true"/);
  assert.match(html, /aria-controls="p"/);
  assert.match(html, /data-row-act="x"/);
});

test('a button carries its tooltip in data-tip, escaped, and no native title', () => {
  const html = button({ label: 'Go', tip: 'Do "it" <now>' });
  assert.match(html, / data-tip="Do &quot;it&quot; &lt;now&gt;"/);
  assert.doesNotMatch(html, / title=/);
});

test('a link drawn as a button opens a new tab safely', () => {
  const html = button({ label: 'Docs', href: 'https://example.org', newTab: true });
  assert.match(html, /^<a /);
  assert.match(html, /rel="noopener noreferrer"/);
});

test('markup before and after the label, such as icons', () => {
  const html = button({ label: 'Hugging Face', html: '<svg class="before"></svg>', after: '<svg class="after"></svg>' });
  assert.match(html, />\s*<svg class="before"><\/svg> Hugging Face<svg class="after"><\/svg><\/button>$/);
});

test('a bare button carries only the class it is given', () => {
  assert.equal(button({ label: '7 days', kind: 'bare', pressed: true, data: { days: 7 } }), '<button type="button" data-days="7" aria-pressed="true">7 days</button>');
  assert.match(button({ label: 'Open', kind: 'bare', className: 'conversation-open' }), /^<button type="button" class="conversation-open">/);
});
