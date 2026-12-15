import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/computed-styles.ts: sizes from data, set through the CSSOM.
const { percentValue } = await pageModule('components/computed-styles.ts');

test('only a percentage from 0 to 100 is set', () => {
  assert.equal(percentValue('42'), '42%');
  assert.equal(percentValue('99.5'), '99.5%');
  assert.equal(percentValue('100'), '100%');
  for (const bad of [undefined, '', '101', '-1', '50%', '1e2', 'calc(1px)', '50;color:red']) assert.equal(percentValue(bad), null, String(bad));
});
