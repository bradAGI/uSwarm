// Each of the welcome's four steps fits the window it is shown in, in both of the page's designs:
// nothing runs past its height or its width, and its call to action is in view. The steps are
// walked as an owner walks them, terms opened too, at a phone, a short laptop and a desktop size.
import assert from 'node:assert/strict';
import test from 'node:test';

import { chromium, type Page } from 'playwright';

import { ALONE, startNode } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

const SIZES = [[390, 844], [1280, 640], [1440, 900]];
const DESIGNS = ['classic', 'studio'];

// How far step `step` runs past the window, both ways, and whether its call to action shows.
const fitOf = (page: Page, step: number) => page.evaluate(n => {
  const screen = document.getElementById('welcome-screen');
  const shown = document.querySelector<HTMLElement>(`[data-welcome-step="${n}"]`);
  const cta = shown.querySelector('.welcome-cta').getBoundingClientRect();
  return {
    down: Math.max(screen.scrollHeight - screen.clientHeight, shown.scrollHeight - shown.clientHeight, document.documentElement.scrollHeight - innerHeight),
    across: Math.max(screen.scrollWidth - screen.clientWidth, shown.scrollWidth - shown.clientWidth, document.documentElement.scrollWidth - innerWidth),
    ctaInView: cta.top >= 0 && cta.bottom <= innerHeight + 0.5 && cta.left >= 0 && cta.right <= innerWidth + 0.5,
  };
}, step);

test('each welcome step fits the window, in both designs, from a phone to a desktop', { skip: await absent('chromium'), timeout: 300_000 }, async t => {
  const node = await startNode(t, { ...ALONE, nickname: 'Tester' });
  const browser = await chromium.launch();
  t.after(() => browser.close());
  for (const design of DESIGNS) for (const [width, height] of SIZES) {
    const page = await browser.newPage({ viewport: { width, height }, reducedMotion: 'reduce' });
    await page.addInitScript(chosen => {
      localStorage.removeItem('uswarm_welcome_v3_2');
      if (chosen === 'studio') localStorage.setItem('uswarm_design', JSON.stringify(chosen));
    }, design);
    const errors: string[] = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(node.url);
    await page.locator('#disclaimer-accept-btn').waitFor({ state: 'visible' });
    const where = (step: number | string) => `${design} at ${width}x${height}, step ${step}`;
    const check = async (step: number, label: number | string = step) => {
      const fit = await fitOf(page, step);
      assert.ok(fit.down <= 1, `${where(label)} runs ${fit.down} px past the window's height`);
      assert.ok(fit.across <= 1, `${where(label)} runs ${fit.across} px past the window's width`);
      assert.ok(fit.ctaInView, `${where(label)} keeps its call to action in view`);
    };
    await check(1);
    await page.click('#welcome-terms-toggle');
    await page.locator('#welcome-details[data-open="true"]').waitFor({ state: 'attached' });
    await check(1, '1 with the terms open');
    await page.click('#welcome-terms-toggle');
    await page.click('#disclaimer-accept-btn');
    await check(2);
    await page.click('#welcome-how-next-btn');
    await check(3);
    // The way on without downloading; where this machine already has the first model, the
    // download button itself says Continue and goes on without downloading anything.
    await page.click(await page.locator('#welcome-next-btn').isVisible() ? '#welcome-next-btn' : '#welcome-download-btn');
    await page.locator('[data-welcome-step="4"]').waitFor({ state: 'visible' });
    await check(4);
    assert.deepEqual(errors, [], `no page error in ${design} at ${width}x${height}`);
    await page.close();
  }
});
