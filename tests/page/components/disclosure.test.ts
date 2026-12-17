import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';
import { HOSTILE, assertEscaped } from '../../support/escaping.ts';

// components/disclosure.ts: the Disclosure pattern.
const { disclosure, disclosureButton } = await pageModule('components/disclosure.ts');

test('a disclosure is a details block whose summary is escaped', () => {
  const html = disclosure({ summary: HOSTILE, body: '<p>x</p>', open: true });
  assert.match(html, /^<details class="form-disclosure" open>/);
  assertEscaped(html);
});

test('a toggle says what it shows or hides and whether it is open', () => {
  assert.match(disclosureButton({ expanded: false, what: 'the copies' }), /aria-expanded="false" aria-label="Show the copies"/);
  assert.match(disclosureButton({ expanded: true, what: 'the copies', controls: 'c' }), /aria-controls="c" aria-label="Hide the copies"/);
});
