import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';
import { HOSTILE, assertEscaped } from '../../support/escaping.ts';

// components/state-chip.ts: a status as a word with a dot.
const { stateChip } = await pageModule('components/state-chip.ts');

test('the word carries the status; a live chip is announced', () => {
  assert.equal(stateChip('Ready', 'ok'), '<span class="state" data-tone="ok">Ready</span>');
  assert.match(stateChip('Saving', '', { live: true }), /role="status"/);
  assertEscaped(stateChip(HOSTILE));
});

test('a chip with no tone carries none; one may stand as its own hidden paragraph', () => {
  assert.equal(stateChip('Not installed'), '<span class="state">Not installed</span>');
  assert.equal(stateChip('', 'err', { id: 'e', paragraph: true, hidden: true }), '<p id="e" class="state" data-tone="err" hidden></p>');
});

test('markup another component drew may follow the words', () => {
  assert.equal(stateChip('Ann', 'ok', { after: ' <span class="tag">Owner</span>' }), '<span class="state" data-tone="ok">Ann <span class="tag">Owner</span></span>');
});

test('an icon may lead the words', () => {
  assert.equal(stateChip('BitTorrent', 'ok', { html: '<svg></svg>' }), '<span class="state" data-tone="ok"><svg></svg> BitTorrent</span>');
});

test('a view may add its own class', () => {
  assert.equal(stateChip('Stopped', 'err', { className: 'chat-note', title: 'Why' }), '<span class="state chat-note" data-tone="err" title="Why">Stopped</span>');
});
