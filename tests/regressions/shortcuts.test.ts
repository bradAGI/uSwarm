// The page's keyboard shortcuts (src/page/views/shell/shortcuts.ts) and its address fragment
// (src/page/views/shell/hash-route.ts), on a real node's page in a headless Chromium: Ctrl+1 to 9
// (Cmd on a Mac) switch to the sidebar's views from anywhere, a plain digit is only typed, `?`
// opens the list of shortcuts unless it is typed into a field, and an address with a fragment
// opens what it names and is then taken back off the address.
import assert from 'node:assert/strict';
import test from 'node:test';

import { chromium, type Page } from 'playwright';

import { ALONE, startNode } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

const SKIP = { skip: await absent('chromium'), timeout: 120_000 };

// The node's page at `path`, past the welcome, the engines scan answered with nothing.
async function openPage(t, node, path = '/'): Promise<Page> {
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  t.after(() => assert.deepEqual(errors, []));
  await page.addInitScript(() => localStorage.setItem('uswarm_welcome_v3_2', '1'));
  await page.route('**/api/engines', route => route.fulfill({ json: [] }));
  await page.goto(node.url + path);
  await page.locator('#nav button').first().waitFor();
  return page;
}

// Takes the focus out of any field, onto the page itself.
const leaveFields = (page: Page) => page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());

// Which view is drawn, by the id of its section, and the toolbar's title.
const viewShown = (page: Page) => page.evaluate(() => ({
  views: [...document.querySelectorAll<HTMLElement>('section.view')].filter(view => !view.hidden).map(view => view.id),
  title: document.getElementById('view-title').textContent,
}));

test('Ctrl+2 (Cmd+2 on a Mac) goes to the second view from anywhere; a plain digit is only typed; the address keeps no fragment', SKIP, async t => {
  const node = await startNode(t, { ...ALONE });
  const page = await openPage(t, node);
  const address = page.url();
  assert.deepEqual(await viewShown(page), { views: ['view-chat'], title: 'Chat' });

  // A plain digit typed into the message is text, and leaves the view where it is.
  const prompt = page.locator('#chat-prompt');
  await prompt.click();
  await page.keyboard.press('Digit2');
  await page.keyboard.press('Digit3');
  assert.equal(await prompt.inputValue(), '23');
  assert.deepEqual(await viewShown(page), { views: ['view-chat'], title: 'Chat' });

  // With the modifier the shortcut works there too, as the list of shortcuts says ("Anywhere"),
  // and types nothing.
  await page.keyboard.press('ControlOrMeta+Digit2');
  assert.deepEqual(await viewShown(page), { views: ['view-models'], title: 'Library' });
  assert.equal(await prompt.inputValue(), '23');
  assert.equal(await page.locator('#sidebar [data-nav][aria-current="page"]').textContent().then(text => text.trim().startsWith('Library')), true);

  // From the page itself, the eighth is Settings and the first Chat; there is no ninth view.
  await leaveFields(page);
  await page.keyboard.press('ControlOrMeta+Digit8');
  assert.deepEqual(await viewShown(page), { views: ['view-settings'], title: 'Settings' });
  await page.keyboard.press('ControlOrMeta+Digit9');
  assert.deepEqual(await viewShown(page), { views: ['view-settings'], title: 'Settings' });
  await page.keyboard.press('ControlOrMeta+Digit1');
  assert.deepEqual(await viewShown(page), { views: ['view-chat'], title: 'Chat' });
  // The shortcuts change the view, never the address.
  assert.equal(page.url(), address);
  assert.equal(new URL(page.url()).hash, '');
});

test('? opens the list of every shortcut, but typed into a field it is only text', SKIP, async t => {
  const node = await startNode(t, { ...ALONE });
  const page = await openPage(t, node);
  const prompt = page.locator('#chat-prompt');
  await prompt.click();
  await page.keyboard.type('why?');
  assert.equal(await prompt.inputValue(), 'why?');
  assert.equal(await page.locator('#modal-backdrop.open').count(), 0);

  await leaveFields(page);
  await page.keyboard.press('?');
  await page.locator('#modal-backdrop.open').waitFor();
  assert.equal(await page.locator('#modal-title').textContent(), 'Keyboard shortcuts');
  const rows = await page.locator('#modal .shortcuts__group').first().locator('.shortcuts__row').evaluateAll(found => found.map(row => [
    [...row.querySelectorAll('kbd')].map(key => key.textContent).join('+'),
    row.querySelector('dd').textContent,
  ]));
  const mod = await page.evaluate(() => (/Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent) ? '⌘' : 'Ctrl'));
  assert.deepEqual(rows, [
    ['?', 'Show this list'],
    ...['Chat', 'Library', 'Get Models', 'GPU Pool', 'Friends & Devices', 'Peers', 'Activity', 'Settings'].map((label, i) => [`${mod}+${i + 1}`, `Go to ${label}`]),
    ['Esc', 'Close a menu, a dialog or the sidebar drawer'],
  ]);
  // While the list is open the view shortcuts do nothing; Escape closes it.
  await page.keyboard.press('ControlOrMeta+Digit2');
  assert.deepEqual(await viewShown(page), { views: ['view-chat'], title: 'Chat' });
  await page.keyboard.press('Escape');
  await page.locator('#modal-backdrop.open').waitFor({ state: 'detached' });
});

test('an address ending #settings/keys opens Settings on its API section, and the fragment is then taken off', SKIP, async t => {
  const node = await startNode(t, { ...ALONE });
  const page = await openPage(t, node, '/#settings/keys');
  await page.locator('#view-settings:not([hidden])').waitFor();
  assert.deepEqual(await viewShown(page), { views: ['view-settings'], title: 'Settings' });
  const sections = await page.$$eval('#view-settings .settings__section', found => found.filter(section => !(section as HTMLElement).hidden).map(section => (section as HTMLElement).dataset.section));
  assert.deepEqual(sections, ['keys']);
  assert.equal(await page.locator('#settings-tab-keys').getAttribute('aria-selected'), 'true');
  assert.equal(await page.locator('#settings-tabs [aria-selected="true"]').count(), 1);
  assert.equal(new URL(page.url()).hash, '');
  assert.equal(new URL(page.url()).pathname, '/');

  // A fragment given to the page already open is followed too.
  await page.evaluate(() => { location.hash = '#activity'; });
  await page.locator('#view-credits:not([hidden])').waitFor();
  assert.deepEqual(await viewShown(page), { views: ['view-credits'], title: 'Activity' });
  assert.equal(new URL(page.url()).hash, '');
});
