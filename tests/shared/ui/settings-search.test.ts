import { test } from 'node:test';
import assert from 'node:assert/strict';

import { matchesSearch, searchTerms } from '../../../src/shared/ui/settings-search.ts';

test('a query is its words in lowercase, each once', () => {
  assert.deepEqual(searchTerms('  Peer  IMAGES peer '), ['peer', 'images']);
  assert.deepEqual(searchTerms('   '), []);
});

test('a setting matches when every word is in its label or help, in any case and order', () => {
  const text = 'Answer peers\' requests that carry images\n  The built-in content check reads text only';
  assert.ok(matchesSearch(text, searchTerms('images peers')));
  assert.ok(matchesSearch(text, searchTerms('CONTENT check')));
  assert.ok(matchesSearch(text, searchTerms('requests that carry')));
  assert.ok(!matchesSearch(text, searchTerms('images relay')));
  assert.ok(matchesSearch(text, []));
});
