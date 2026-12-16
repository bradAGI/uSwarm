// store/storage.ts: what the page keeps in localStorage, and the one-time move of the keys it kept
// under the earlier name.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// A browser's localStorage, in memory: its items are its own enumerable keys, as in a browser.
function memoryStorage(items: Record<string, string> = {}) {
  const store = Object.create(null);
  Object.defineProperties(store, {
    getItem: { configurable: true, value: (key: string) => (Object.hasOwn(store, key) ? store[key] : null) },
    setItem: { configurable: true, value: (key: string, value: string) => { store[key] = String(value); } },
    removeItem: { configurable: true, value: (key: string) => { delete store[key]; } },
  });
  Object.assign(store, items);
  return store;
}

// The module moves the browser's own keys as it loads, so a storage is in place first.
const browser = memoryStorage({ sidecar_theme: '"dark"', sidecar_welcome_v3_2: '1' });
Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: browser });
const { moveEarlierKeys, CONVERSATIONS_KEY, THEME_KEY, DISCLAIMER_KEY, MODEL_VIEW_KEY } = await pageModule('store/storage.ts');

test('every key the page keeps is named uswarm_', () => {
  for (const key of [CONVERSATIONS_KEY, THEME_KEY, DISCLAIMER_KEY, MODEL_VIEW_KEY]) assert.match(key, /^uswarm_/);
});

test('the keys of the earlier name are moved once, as the module loads, before any is read', () => {
  assert.deepEqual({ ...browser }, { uswarm_theme: '"dark"', uswarm_welcome_v3_2: '1' });
  assert.equal(browser.getItem(THEME_KEY), '"dark"');
  assert.equal(browser.getItem(DISCLAIMER_KEY), '1');
});

test('conversations, their closed-tab copies and the views move; a key already under the new name wins', () => {
  const saved = memoryStorage({
    sidecar_conversations: '{"current":"a"}',
    'sidecar_conversations:closing:1234': '{"after":{}}',
    sidecar_models_view_v2: '{"sort":"size"}',
    sidecar_theme: '"light"',
    uswarm_theme: '"dark"',
    unrelated: 'kept',
  });
  moveEarlierKeys(saved);
  assert.deepEqual({ ...saved }, {
    uswarm_conversations: '{"current":"a"}',
    'uswarm_conversations:closing:1234': '{"after":{}}',
    uswarm_models_view_v2: '{"sort":"size"}',
    uswarm_theme: '"dark"',
    unrelated: 'kept',
  });
  // Moved once, there is nothing left to move.
  moveEarlierKeys(saved);
  assert.equal(Object.keys(saved).length, 5);
});

test('a key that cannot be written under its new name stays under its old one', () => {
  const full = memoryStorage({ sidecar_conversations: 'the chats', sidecar_theme: '"dark"' });
  Object.defineProperty(full, 'setItem', {
    value: (key: string, value: string) => {
      if (key === 'uswarm_conversations') throw new Error('QuotaExceededError');
      full[key] = String(value);
    },
  });
  moveEarlierKeys(full);
  assert.equal(full.getItem('sidecar_conversations'), 'the chats');
  assert.equal(full.getItem('uswarm_theme'), '"dark"');
});

test('conflicting sidecar_conversations is preserved rather than deleted when uswarm_conversations already exists', () => {
  const saved = memoryStorage({
    sidecar_conversations: '{"current":"old","conversations":[{"id":"old"}]}',
    uswarm_conversations: '{"current":"new","conversations":[{"id":"new"}]}',
    'sidecar_conversations:closing:abc': '{"before":{},"after":{}}',
    'uswarm_conversations:closing:abc': '{"before":{},"after":{"different":true}}',
    sidecar_theme: '"light"',
    uswarm_theme: '"dark"',
  });
  moveEarlierKeys(saved);
  assert.equal(saved.getItem('sidecar_conversations'), '{"current":"old","conversations":[{"id":"old"}]}');
  assert.equal(saved.getItem('uswarm_conversations'), '{"current":"new","conversations":[{"id":"new"}]}');
  assert.equal(saved.getItem('sidecar_conversations:closing:abc'), '{"before":{},"after":{}}');
  // Non-conversation keys still let the new name win and drop the legacy key.
  assert.equal(saved.getItem('sidecar_theme'), null);
  assert.equal(saved.getItem('uswarm_theme'), '"dark"');
});
