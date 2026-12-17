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
const storageModule = await pageModule('store/storage.ts');
const { moveEarlierKeys, storage, CONVERSATIONS_KEY, THEME_KEY, DISCLAIMER_KEY } = storageModule;

// Every key the module exports, except those it keeps only to move them from the earlier name.
const EARLIER = new Set(['EARLIER_CONVERSATIONS_KEY', 'EARLIER_RECOVERY_PREFIX', 'LEGACY_HISTORY_KEY']);
const keysKept = Object.entries(storageModule).filter(([name, value]) => /_(KEY|PREFIX)$/.test(name) && !EARLIER.has(name) && typeof value === 'string');

test('every key the page keeps is named uswarm_, and no two settings share one', () => {
  assert.ok(keysKept.length >= 20, `keys found: ${keysKept.map(([name]) => name).join(', ')}`);
  for (const [name, key] of keysKept) assert.match(key as string, /^uswarm_/, name);
  const values = keysKept.map(([, key]) => key);
  assert.equal(new Set(values).size, values.length, 'each key is one setting\'s');
});

test('a value that cannot be read gives the fallback, and one that cannot be written is left unwritten', () => {
  const warned = [];
  const warn = console.warn;
  console.warn = (...args) => warned.push(args.join(' '));
  try {
    browser.setItem('uswarm_test_json', '{not json');
    assert.equal(storage.read('uswarm_test_json', 'fallback'), 'fallback');
    assert.equal(storage.read('uswarm_test_json', 'fallback', 'unreadable'), 'unreadable');
    assert.equal(storage.read('uswarm_absent', 7), 7);
    assert.equal(storage.write('uswarm_test_ok', { a: 1 }), true);
    assert.deepEqual(storage.read('uswarm_test_ok', null), { a: 1 });
    // A full store refuses the write: write says so instead of throwing into the view.
    const setItem = browser.setItem;
    Object.defineProperty(browser, 'setItem', { configurable: true, value: () => { throw new DOMException('full', 'QuotaExceededError'); } });
    try {
      assert.equal(storage.write('uswarm_test_full', 'x'), false);
    } finally {
      Object.defineProperty(browser, 'setItem', { configurable: true, value: setItem });
    }
    assert.equal(browser.getItem('uswarm_test_full'), null);
    storage.remove('uswarm_test_ok');
    assert.equal(browser.getItem('uswarm_test_ok'), null);
    assert.deepEqual(storage.keysStartingWith('uswarm_test_'), ['uswarm_test_json']);
    assert.equal(warned.length, 3, warned.join('\n'));
  } finally {
    console.warn = warn;
    browser.removeItem('uswarm_test_json');
  }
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
