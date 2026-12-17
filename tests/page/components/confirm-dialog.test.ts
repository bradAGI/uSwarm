import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';
import { HOSTILE, assertEscaped } from '../../support/escaping.ts';

// components/confirm-dialog.ts: the Alert dialog that replaces confirm().
const { confirmBody } = await pageModule('components/confirm-dialog.ts');

test('the question is paragraphs of escaped text, then Cancel and the answer', () => {
  const html = confirmBody({ message: `First.\n\n${HOSTILE}`, confirmLabel: 'Clear chat', danger: true });
  assert.equal((html.match(/<p>/g) ?? []).length, 2);
  assertEscaped(html);
  assert.ok(html.indexOf('data-confirm="no"') < html.indexOf('data-confirm="yes"'), 'the safe answer comes first');
  assert.match(html, /class="btn btn-danger" data-tip="[^"]+" data-action="confirm" data-confirm="yes">Clear chat</);
  assert.match(html, /id="modal-description"/);
});
