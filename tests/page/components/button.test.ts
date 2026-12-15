import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/button.ts: the Button pattern.
const { button, buttonClass } = await pageModule('components/button.ts');

test('a button is a native button of type button, its label escaped', () => {
  const html = button({ label: '"><img src=x onerror=alert(1)>' });
  assert.match(html, /^<button type="button" class="btn">/);
  assert.doesNotMatch(html, /<img/);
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

test('a link drawn as a button opens a new tab safely', () => {
  const html = button({ label: 'Docs', href: 'https://example.org', newTab: true });
  assert.match(html, /^<a /);
  assert.match(html, /rel="noopener noreferrer"/);
});
