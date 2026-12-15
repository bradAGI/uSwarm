import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/tooltip.ts: the Tooltip pattern.
const { tooltip, titleAttr } = await pageModule('components/tooltip.ts');

test('a tooltip is a role=tooltip bubble the trigger names, its text escaped', () => {
  const html = tooltip({ trigger: '<button aria-describedby="t">x</button>', text: '"><img src=x onerror=alert(1)>', id: 't' });
  assert.match(html, /<span class="tooltip__bubble" role="tooltip" id="t">/);
  assert.doesNotMatch(html.slice(html.indexOf('role="tooltip"')), /<img/);
  assert.equal(titleAttr(''), '');
  assert.equal(titleAttr(null), '');
  assert.equal(titleAttr(3), ' title="3"');
});
