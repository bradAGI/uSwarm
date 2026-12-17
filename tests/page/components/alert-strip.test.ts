import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';
import { HOSTILE, assertEscaped } from '../../support/escaping.ts';

// components/alert-strip.ts: the Alert pattern above a list.
const { alertRole, alertMessage, alertContent } = await pageModule('components/alert-strip.ts');

test('a failure is read out at once, a notice when the reader is idle', () => {
  assert.equal(alertRole('err'), 'alert');
  assert.equal(alertRole('info'), 'status');
});

test('messages are state chips, escaped, before the actions', () => {
  const html = alertContent([alertMessage(HOSTILE)], '<button>Retry</button>');
  assert.match(html, /^<span class="state" data-tone="err">/);
  assertEscaped(html);
  assert.match(html, /<span class="spacer"><\/span><button>Retry<\/button>$/);
  assert.equal(alertContent([]), '');
});
