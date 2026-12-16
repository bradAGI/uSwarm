// views/shell/theme.ts: a theme change cross-fades in, or applies at once; `system` shows the device's.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../../support/page-imports.ts';

// theme.ts reads the page's DOM when loaded; only its pure part is tested here.
globalThis.matchMedia ??= (() => ({ matches: false, addEventListener() {} })) as unknown as typeof matchMedia;
globalThis.localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} } as unknown as Storage;
const { shownTheme, themeChange } = await pageModule('views/shell/theme.ts');

test('a picked theme goes through a view transition where there is one', () => {
  const calls: string[] = [];
  themeChange(() => calls.push('apply'), { startViewTransition: update => { calls.push('transition'); update(); }, lessMotion: false });
  assert.deepEqual(calls, ['transition', 'apply']);
});

test('a picked theme applies at once without view transitions or under reduced motion', () => {
  const calls: string[] = [];
  themeChange(() => calls.push('none'), { lessMotion: false });
  themeChange(() => calls.push('less'), { startViewTransition: () => calls.push('transition'), lessMotion: true });
  assert.deepEqual(calls, ['none', 'less']);
});

test('the system theme shows the device\'s theme, and a chosen one shows itself', () => {
  assert.equal(shownTheme('system', true), 'dark');
  assert.equal(shownTheme('system', false), 'light');
  assert.equal(shownTheme('light', true), 'light');
  assert.equal(shownTheme('dark', false), 'dark');
});
