import { test } from 'node:test';
import assert from 'node:assert/strict';
import { columns, terminalStyle } from '../../../src/server/cli/terminal-style.ts';

test('colour is used only on a terminal, and never with NO_COLOR or a dumb terminal', () => {
  assert.equal(terminalStyle({ isTTY: false, env: {} }).enabled, false);
  assert.equal(terminalStyle({ isTTY: true, env: {} }).enabled, true);
  assert.equal(terminalStyle({ isTTY: true, env: { NO_COLOR: '1' } }).enabled, false);
  assert.equal(terminalStyle({ isTTY: true, env: { TERM: 'dumb' } }).enabled, false);
  assert.equal(terminalStyle({ isTTY: false, env: {} }).bold('x'), 'x', 'without colour, text passes through unchanged');
});

test('columns line up by what is visible, ignoring colour codes', () => {
  const { bold } = terminalStyle({ isTTY: true, env: {} });
  const table = columns([[bold('a'), 'one', 'last'], ['longer', bold('2'), 'x']], '  ');
  const visible = table.replace(/\u001b\[\d+m/g, '').split('\n');
  assert.deepEqual(visible, ['  a       one  last', '  longer  2    x']);
});
