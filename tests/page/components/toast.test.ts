import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';
import { HOSTILE, assertEscaped } from '../../support/escaping.ts';

// components/toast.ts: status lines.
const { statusLine, showStatus } = await pageModule('components/toast.ts');

test('a status line is hidden until it has something to say; a failure is an alert', () => {
  assert.match(statusLine({ id: 's' }), /^<p class="status-msg err" id="s" role="alert" hidden><\/p>$/);
  assert.match(statusLine({ tone: 'ok', message: 'Saved' }), /role="status">Saved</);
  assertEscaped(statusLine({ message: HOSTILE }));
});

test('showStatus writes text, never markup, and its tone', () => {
  const element = { textContent: '', className: '', hidden: true };
  showStatus(element, '<b>Saved</b>', 'ok');
  assert.equal(element.textContent, '<b>Saved</b>');
  assert.equal(element.className, 'status-msg ok');
  assert.equal(element.hidden, false);
  // A status line that is not on the page is skipped, not an error.
  assert.doesNotThrow(() => showStatus(null, 'nothing happens'));
});
