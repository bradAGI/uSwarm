import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';
import { HOSTILE, assertEscaped } from '../../support/escaping.ts';

// components/copy-button.ts: a button that copies a text.
const { copyButton, copyIconButton } = await pageModule('components/copy-button.ts');

test('a copy button carries exactly its text in data-copy, escaped, and says Copy', () => {
  const html = copyButton(HOSTILE);
  assert.match(html, /class="btn btn-sm"/);
  assert.ok(html.includes('data-copy="&quot;&gt;&lt;img src=x onerror=alert(1)&gt;"'), html);
  assertEscaped(html);
  assert.match(html, />Copy</);
  assert.match(copyButton('sk-123', { label: 'Copy key' }), /data-copy="sk-123"[^>]*>Copy key</);
});

test('a copy button drawn as its icon is named by its label and marked to show its icon again', () => {
  const html = copyIconButton('peer-id', 'Copy peer ID');
  assert.match(html, /aria-label="Copy peer ID"/);
  assert.match(html, /data-copy="peer-id"/);
  assert.match(html, /data-copy-icon/);
  assert.match(html, /<svg[^>]*aria-hidden="true"/);
});
