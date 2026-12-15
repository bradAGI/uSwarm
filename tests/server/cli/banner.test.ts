import { test } from 'node:test';
import assert from 'node:assert/strict';
import { BANNER_ART, banner } from '../../../src/server/cli/banner.ts';
import { terminalStyle } from '../../../src/server/cli/terminal-style.ts';

test('the art is plain ASCII and fits an 80-column terminal', () => {
  assert.equal(BANNER_ART.length, 6);
  for (const row of BANNER_ART) {
    assert.match(row, /^[\x20-\x7e]*$/, `printable ASCII only, so any terminal font draws it: ${JSON.stringify(row)}`);
    assert.ok(row.length <= 80, `${row.length} columns`);
    assert.equal(row, row.trimEnd(), 'no trailing spaces');
  }
});

test('the µ hangs its descender below the line, and nothing else does', () => {
  assert.equal(BANNER_ART.at(-1), '|_|');
  assert.ok(BANNER_ART.at(-2).length > 40, 'the baseline row runs the whole word');
});

test('the banner is the art, a blank line and the tagline with the version', () => {
  const lines = banner(terminalStyle(), '9.8.7').split('\n');
  assert.deepEqual(lines.slice(0, 6), [...BANNER_ART]);
  assert.equal(lines[6], '');
  assert.match(lines[7], /^µSwarm · .+ {2}v9\.8\.7$/);
  assert.equal(lines.length, 8);
});

test('colour wraps the art and the tagline only when the style has colour', () => {
  assert.doesNotMatch(banner(terminalStyle({ isTTY: false }), '1.0.0'), /\u001b\[/);
  const coloured = banner(terminalStyle({ isTTY: true, env: {} }), '1.0.0').split('\n');
  for (const line of coloured.slice(0, 6)) assert.match(line, /^\u001b\[36m.*\u001b\[39m$/);
  assert.match(coloured[7], /^\u001b\[1mµSwarm/);
});
