import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';
import { HOSTILE, assertEscaped } from '../../support/escaping.ts';

// components/switch.ts: on/off settings as switches, choices as checkboxes.
const { switchControl, checkboxChoice, trailingSwitch } = await pageModule('components/switch.ts');

test('a switch is a checkbox with role switch inside the row that labels it', () => {
  const html = switchControl({ label: 'Share', description: 'Offer it to peers', checked: true, id: 's' });
  assert.match(html, /^<label class="choice"><input type="checkbox" role="switch" class="switch" id="s" checked>/);
  assert.match(html, /<strong>Share<\/strong><span>Offer it to peers<\/span>/);
  assert.match(switchControl({ label: 'x', checked: false, mixed: true }), /aria-checked="mixed"/);
});

test('labels are escaped, and a choice among several is a plain checkbox', () => {
  assertEscaped(switchControl({ label: HOSTILE, checked: false }));
  assert.doesNotMatch(checkboxChoice({ label: 'a', checked: false }), /role="switch"/);
});

test('a trailing switch is described by its hint', () => {
  assert.equal(
    trailingSwitch({ label: 'Share', description: 'With peers', id: 'w-share', className: 'welcome-toggle' }),
    '<label class="welcome-toggle" for="w-share"><span><strong>Share</strong><small id="w-share-hint">With peers</small></span><input type="checkbox" role="switch" id="w-share" aria-describedby="w-share-hint"></label>',
  );
});
