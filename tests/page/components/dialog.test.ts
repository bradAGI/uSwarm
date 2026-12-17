import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';
import { HOSTILE, assertEscaped } from '../../support/escaping.ts';

// components/dialog.ts: the modal Dialog pattern.
const { dialogActionFor, dialogHtml, trappedFocus, DIALOG_TITLE_ID } = await pageModule('components/dialog.ts');

test('a dialog is titled by its heading, escaped', () => {
  const html = dialogHtml({ title: HOSTILE, body: '<p>x</p>' });
  assert.match(html, new RegExp(`^<h2 id="${DIALOG_TITLE_ID}">`));
  assertEscaped(html.slice(0, html.indexOf('</h2>')));
  assert.match(dialogHtml({ title: 'T', titleTag: 'h3', body: '' }), /^<h3/);
});

test('Tab stays inside the dialog', () => {
  const [a, b, c] = ['a', 'b', 'c'];
  assert.equal(trappedFocus([a, b, c], c, false, 'dialog'), a);
  assert.equal(trappedFocus([a, b, c], a, true, 'dialog'), c);
  assert.equal(trappedFocus([a, b, c], 'dialog', true, 'dialog'), c);
  assert.equal(trappedFocus([a, b, c], b, false, 'dialog'), null);
  assert.equal(trappedFocus([], null, false, 'dialog'), null);
});

test('a click runs the action its control names, and only one the dialog has', () => {
  const control = { dataset: { action: 'save' } };
  const target = { closest: (selector: string) => (selector === '[data-action]' ? control : null) };
  const save = () => {};
  assert.deepEqual(dialogActionFor(target, { save }), { control, run: save });
  assert.equal(dialogActionFor(target, { other: save }), null);
  assert.equal(dialogActionFor({ closest: () => null }, { save }), null);
  assert.equal(dialogActionFor(null, { save }), null);
});
