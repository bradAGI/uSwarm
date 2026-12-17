import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';
import { HOSTILE, assertEscaped } from '../../support/escaping.ts';

// components/form-field.ts: labelled inputs.
const { textInput, formField, hintId } = await pageModule('components/form-field.ts');

test('a field is named by its label and described by its hint', () => {
  const html = formField({ id: 'engine-address', label: 'Engine address', control: textInput({ id: 'engine-address', type: 'url', code: true, describedBy: hintId('engine-address') }), hint: 'Any OpenAI-compatible server' });
  assert.match(html, /^<label for="engine-address">Engine address<\/label>/);
  assert.match(html, /<input type="url" id="engine-address" spellcheck="false" autocomplete="off" aria-describedby="engine-address-hint">/);
  assert.match(html, /<p class="hint" id="engine-address-hint">/);
});

test('labels, values and hints are escaped', () => {
  assertEscaped(formField({ id: 'x', label: HOSTILE, control: textInput({ id: 'x', value: HOSTILE }), hint: HOSTILE }), 3);
});
