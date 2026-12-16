import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/copy-button.ts: a button that copies a text.
const { copyButton, COPIED_NOTICE_MS } = await pageModule('components/copy-button.ts');

test('a copy button carries its text in data-copy, escaped', () => {
  const html = copyButton('"><img src=x onerror=alert(1)>');
  assert.match(html, /class="btn btn-sm"/);
  assert.match(html, /data-copy="/);
  assert.doesNotMatch(html, /<img/);
  assert.match(copyButton('x', { label: 'Copy key' }), />Copy key</);
  assert.ok(COPIED_NOTICE_MS >= 1000);
});
