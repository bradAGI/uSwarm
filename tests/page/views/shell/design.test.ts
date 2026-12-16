// views/shell/design.ts and boot.ts: the page's design, Classic or Studio, kept per browser and
// shown before the first paint.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { stripTypeScriptTypes } from 'node:module';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runInNewContext } from 'node:vm';

import { pageModule } from '../../../support/page-imports.ts';

// A localStorage that keeps what is written, or one that refuses everything.
function memoryStorage(initial: Record<string, string> = {}, refuse = false) {
  const items = new Map(Object.entries(initial));
  const check = () => { if (refuse) throw new Error('storage is off'); };
  return {
    items,
    getItem: (key: string) => { check(); return items.get(key) ?? null; },
    setItem: (key: string, value: string) => { check(); items.set(key, String(value)); },
    removeItem: (key: string) => { check(); items.delete(key); },
  };
}
// The repository's root (not taken from helpers.ts, which loads the whole node).
const ROOT = fileURLToPath(new URL('../../../..', import.meta.url));
// Puts a page's localStorage and document in place for one test, and back after it (t.mock.property
// hangs the runner on Node's own localStorage getter).
function withPage(t: { after(fn: () => void): void }, storage: unknown, root: { dataset: Record<string, string> }) {
  const before = ['localStorage', 'document'].map(name => [name, Object.getOwnPropertyDescriptor(globalThis, name)] as const);
  Object.defineProperty(globalThis, 'localStorage', { value: storage, configurable: true, writable: true });
  Object.defineProperty(globalThis, 'document', { value: { documentElement: root, getElementById: () => null }, configurable: true, writable: true });
  t.after(() => {
    for (const [name, descriptor] of before) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor);
      else delete (globalThis as Record<string, unknown>)[name];
    }
  });
}
const fakeRoot = () => ({ dataset: {} as Record<string, string> });

const { DESIGNS, applyDesign, currentDesign, designOf, onDesignChange } = await pageModule('views/shell/design.ts');
const { DESIGN_KEY } = await pageModule('store/storage.ts');

test('Classic and Studio are the designs, and anything else is Classic', () => {
  assert.deepEqual([...DESIGNS], ['classic', 'studio']);
  assert.equal(designOf('studio'), 'studio');
  assert.equal(designOf('classic'), 'classic');
  for (const odd of ['Studio', 'dark', '', null, undefined, 3, {}, 'toString']) assert.equal(designOf(odd), 'classic', String(odd));
  assert.equal(DESIGN_KEY, 'sidecar_design');
});

test('a design applied is shown on the root, kept, read back, and told to listeners; Classic has no attribute', t => {
  const storage = memoryStorage();
  const root = fakeRoot();
  withPage(t, storage, root);
  const heard: string[] = [];
  const stop = onDesignChange((design: string) => heard.push(design));
  applyDesign('studio');
  assert.equal(root.dataset.design, 'studio');
  assert.equal(storage.items.get(DESIGN_KEY), '"studio"');
  assert.equal(currentDesign(), 'studio');
  applyDesign('nonsense');
  assert.equal('design' in root.dataset, false);
  assert.equal(storage.items.get(DESIGN_KEY), '"classic"', 'a bad value is put right on the next change');
  assert.equal(currentDesign(), 'classic');
  stop();
  applyDesign('studio');
  assert.deepEqual(heard, ['studio', 'classic']);
});

test('without localStorage the design still switches for the session', t => {
  const root = fakeRoot();
  withPage(t, memoryStorage({}, true), root);
  t.mock.method(console, 'warn', () => {});
  applyDesign('studio');
  assert.equal(root.dataset.design, 'studio');
});

// boot.ts is a classic script run before the first paint: run it as the browser would.
function boot(stored: Record<string, string>, refuse = false, wide = true) {
  const root = fakeRoot();
  const source = stripTypeScriptTypes(readFileSync(join(ROOT, 'src/page/boot.ts'), 'utf8'));
  runInNewContext(source, {
    localStorage: memoryStorage(stored, refuse),
    document: { documentElement: root, getElementById: () => null },
    console: { warn() {} },
    addEventListener() {},
    matchMedia: () => ({ matches: wide }),
    JSON,
  });
  return root.dataset;
}

test('boot.ts shows the stored design before the first paint, and Classic for anything else', () => {
  assert.equal(boot({ sidecar_design: '"studio"' }).design, 'studio');
  assert.equal(boot({ sidecar_design: '"studio"', sidecar_theme: '"dark"' }).theme, 'dark');
  assert.equal('design' in boot({ sidecar_design: '"classic"' }), false);
  assert.equal('design' in boot({ sidecar_design: '"purple"' }), false);
  assert.equal('design' in boot({ sidecar_design: 'not json' }), false);
  assert.equal('design' in boot({}), false);
  assert.equal('design' in boot({}, true), false);
});

test('boot.ts shows Studio\'s stored sidebar before the first paint, else labelled from 1280 px', () => {
  assert.equal(boot({ sidecar_sidebar: '"collapsed"' }).sidebar, 'collapsed');
  assert.equal(boot({ sidecar_sidebar: '"expanded"' }, false, false).sidebar, 'expanded');
  assert.equal(boot({}).sidebar, 'expanded');
  assert.equal(boot({}, false, false).sidebar, 'collapsed');
  assert.equal(boot({ sidecar_sidebar: '"sideways"' }, false, false).sidebar, 'collapsed');
});
