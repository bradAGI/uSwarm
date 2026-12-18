import assert from 'node:assert/strict';
import test from 'node:test';

import { chromium } from 'playwright';

import { ALONE, startNode } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

// Every view the sidebar opens, read from the sidebar itself, so a view added or moved is covered.
const viewsOf = page => page.$$eval('#nav [data-nav][data-view]', items => [...new Set(items.map(item => (item as HTMLElement).dataset.view))]);
// Opens `view` from the sidebar and waits until it is the view shown.
async function open(page, view) {
  await page.locator(`#nav [data-nav][data-view="${view}"]`).first().click();
  await page.locator(`#view-${view}`).waitFor({ state: 'visible' });
}

// How light the page's background is drawn, 0 (black) to 255 (white).
const backgroundLightness = () => {
  const [r, g, b] = getComputedStyle(document.body).backgroundColor.match(/\d+/g).map(Number);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};

test('the theme toggle says the theme the page draws, on every view and under both system schemes', { skip: await absent('chromium') }, async t => {
  const node = await startNode(t, { ...ALONE, nickname: 'Tester' });
  const browser = await chromium.launch();
  t.after(() => browser.close());
  for (const scheme of ['light', 'dark'] as const) {
    // Reduced motion: the switch is instant, so the label and the page are read after the same change.
    const page = await browser.newPage({ viewport: { width: 1248, height: 800 }, colorScheme: scheme, reducedMotion: 'reduce' });
    await page.addInitScript(() => localStorage.setItem('uswarm_welcome_v3_2', '1'));
    await page.goto(node.url);
    await page.locator('#statusbar-theme').waitFor({ state: 'visible' });
    const views = await viewsOf(page);
    assert.ok(views.length >= 5, `views the sidebar opens: ${views.join(', ')}`);
    for (const view of views) {
      await open(page, view);
      for (let press = 0; press < 3; press++) {
        await page.locator('#statusbar-theme').click();
        const label = await page.locator('#theme-name').textContent();
        const lightness = await page.evaluate(backgroundLightness);
        const drawn = lightness > 128 ? 'Light' : 'Dark';
        const said = label.replace('Theme: ', '');
        const expected = said === 'System' ? (scheme === 'light' ? 'Light' : 'Dark') : said;
        assert.equal(drawn, expected, `view ${view}, system ${scheme}: the toggle says ${label}, the page is ${drawn.toLowerCase()}`);
      }
    }
    await page.close();
  }
});

test('the toolbar is its own row: every control inside it, clear of the view under it, at every width', { skip: await absent('chromium') }, async t => {
  const node = await startNode(t, { ...ALONE, nickname: 'Tester' });
  const browser = await chromium.launch();
  t.after(() => browser.close());
  for (const width of [390, 768, 1248, 1440, 2560]) {
    const page = await browser.newPage({ viewport: { width, height: 800 } });
    await page.addInitScript(() => localStorage.setItem('uswarm_welcome_v3_2', '1'));
    await page.goto(node.url);
    await page.locator('#toolbar').waitFor({ state: 'visible' });
    for (const view of await viewsOf(page)) {
      // In a narrow window the sections are a drawer the menu button opens.
      const drawer = await page.locator('#nav-toggle').isVisible();
      if (drawer && await page.locator('#nav-toggle').getAttribute('aria-expanded') !== 'true') await page.locator('#nav-toggle').click();
      await open(page, view);
      if (drawer) await page.waitForFunction(() => document.getElementById('nav-toggle').getAttribute('aria-expanded') === 'false' && getComputedStyle(document.getElementById('sidebar')).visibility === 'hidden');
      const problems = await page.evaluate(() => {
        const bar = document.getElementById('toolbar').getBoundingClientRect();
        const out: string[] = [];
        for (const control of document.querySelectorAll<HTMLElement>('#toolbar :is(button, input, select)')) {
          const box = control.getBoundingClientRect();
          if (!box.width || !box.height) continue;
          if (box.top < bar.top + 4 || box.bottom > bar.bottom - 4) out.push(`${control.id || control.textContent.trim()} touches the toolbar's edge`);
          if (box.right > innerWidth) out.push(`${control.id || control.textContent.trim()} runs past the window`);
        }
        const next = document.querySelector('#main > .view:not([hidden])')?.getBoundingClientRect();
        if (next && next.top < bar.bottom - 0.5) out.push('the view starts under the toolbar');
        return out;
      });
      assert.deepEqual(problems, [], `view ${view} at ${width}px`);
    }
    await page.close();
  }
});
