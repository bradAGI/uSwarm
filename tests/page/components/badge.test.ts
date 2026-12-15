import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/badge.ts: badges, tags and chips are text, never color alone.
const { badge, tag, chip } = await pageModule('components/badge.ts');

test('badges, tags and chips escape their text and carry their tone as data', () => {
  assert.equal(badge('3', { ok: true }), '<span class="badge badge-ok">3</span>');
  assert.match(tag('you', { tone: 'ok' }), /data-tone="ok">you</);
  assert.match(chip('GGUF'), /^<span class="chip">GGUF<\/span>$/);
  assert.doesNotMatch(badge('"><img src=x onerror=alert(1)>') + tag('"><img src=x onerror=alert(1)>') + chip('"><img src=x onerror=alert(1)>'), /<img/);
});

test('a tag can lead with an icon, and a chip carries its variant', () => {
  assert.equal(tag('BT + HF', { tone: 'ok', html: '<svg></svg>' }), '<span class="tag" data-tone="ok"><svg></svg> BT + HF</span>');
  assert.equal(chip('GGUF', { modifier: 'format' }), '<span class="chip chip--format">GGUF</span>');
});

test('a badge may be an icon alone, named by its title', () => {
  assert.equal(badge('', { ok: true, html: '<svg></svg>', title: 'Magnet' }), '<span class="badge badge-ok" title="Magnet"><svg></svg></span>');
});
