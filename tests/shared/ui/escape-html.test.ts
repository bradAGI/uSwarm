import { test } from 'node:test';
import assert from 'node:assert/strict';

import { esc } from '../../../src/shared/ui/escape-html.ts';

test('esc writes each character that can break out of text or a quoted attribute as its entity, and leaves the rest', () => {
  assert.equal(esc('"><img src=x onerror=alert(1)>'), '&quot;&gt;&lt;img src=x onerror=alert(1)&gt;');
  assert.equal(esc("' onmouseover='x"), '&#39; onmouseover=&#39;x');
  // An entity already written is escaped again, so it shows as typed rather than as the character.
  assert.equal(esc('&lt;'), '&amp;lt;');
  assert.equal(esc('a & b <c> "d" \'e\''), 'a &amp; b &lt;c&gt; &quot;d&quot; &#39;e&#39;');
  assert.equal(esc('µSwarm — 2,000 credits'), 'µSwarm — 2,000 credits');
});

test('esc writes nothing for no value, and a number or other value as its text', () => {
  assert.equal(esc(null), '');
  assert.equal(esc(undefined), '');
  assert.equal(esc(42), '42');
  assert.equal(esc(0), '0');
  assert.equal(esc(false), 'false');
});
