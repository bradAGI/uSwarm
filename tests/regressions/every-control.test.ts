// Every control on every view and every one of its tabs, at a phone, a tablet and a desktop width:
// inside the window, not covered by anything once it is scrolled into view, at least 24 px across,
// and explained by a tooltip (or an accessible description) unless it is a field or a checkbox
// whose label says what it is. Controls inside a closed fold are judged when the fold opens.
import assert from 'node:assert/strict';
import test from 'node:test';

import { chromium } from 'playwright';

import { ALONE, startNode } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

// What is wrong with the controls on the page as it is drawn now, one line each.
function controlProblems() {
  const out: string[] = [];
  const fields = 'input[type=text], input[type=search], input[type=number], input[type=url], input[type=password], input:not([type]), textarea, select';
  for (const el of document.querySelectorAll<HTMLElement>('button, a[href], [role=tab], [role=switch], input:not([type=hidden]), select, textarea, [role=menuitem]')) {
    const box = el.getBoundingClientRect();
    if (!box.width || !box.height || el.closest('[hidden], [inert]')) continue;
    if (el.closest('details:not([open])') && !el.closest('summary')) continue;
    const style = getComputedStyle(el);
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    const name = (el.getAttribute('aria-label') || el.textContent || el.id || el.tagName).trim().replace(/\s+/g, ' ').slice(0, 40);
    el.scrollIntoView({ block: 'center', inline: 'nearest' });
    const seen = el.getBoundingClientRect();
    if (seen.left < -0.5 || seen.right > innerWidth + 0.5) out.push(`outside the window: ${name}`);
    const hit = document.elementFromPoint(Math.min(innerWidth - 1, Math.max(0, seen.left + seen.width / 2)), Math.min(innerHeight - 1, Math.max(0, seen.top + seen.height / 2)));
    const labelled = 'labels' in el && [...(el as HTMLInputElement).labels ?? []].some(label => label.contains(hit));
    if (hit && !el.contains(hit) && !hit.contains(el) && !labelled && !hit.closest('[role=tooltip]')) out.push(`covered by ${hit.tagName.toLowerCase()}${hit.id ? `#${hit.id}` : ''}: ${name}`);
    const control = !el.matches(fields) && !el.matches('input[type=checkbox], input[type=radio]');
    if (control && (seen.height < 23.5 || seen.width < 23.5)) out.push(`smaller than 24 px (${Math.round(seen.width)}x${Math.round(seen.height)}): ${name}`);
    if (control && !el.dataset.tip && !el.getAttribute('aria-describedby') && !el.closest('[data-tip]')) out.push(`no tooltip: ${name}`);
  }
  return out;
}

// The sizes judged, from a phone to a wide desktop, in each of the page's designs (views/shell/design.ts).
const SIZES = [[390, 844], [768, 1024], [1024, 768], [1440, 900]];
const DESIGNS = ['classic', 'studio'];

test('every control on every view and tab fits, shows, is big enough and says what it does, from a phone to a desktop, in each design', { skip: await absent('chromium'), timeout: 1_200_000 }, async t => {
  const node = await startNode(t, { ...ALONE, nickname: 'Tester' });
  const browser = await chromium.launch();
  t.after(() => browser.close());
  for (const design of DESIGNS) for (const [width, height] of SIZES) {
    const page = await browser.newPage({ viewport: { width, height } });
    await page.addInitScript(chosen => {
      localStorage.setItem('sidecar_welcome_v3_2', '1');
      if (chosen === 'studio') localStorage.setItem('sidecar_design', JSON.stringify(chosen));
    }, design);
    const errors: string[] = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(node.url);
    await page.locator('#toolbar').waitFor({ state: 'visible' });
    const problems = new Set<string>();
    for (const view of await page.$$eval('[data-nav]', items => items.map(item => (item as HTMLElement).dataset.nav))) {
      await page.evaluate(nav => (document.querySelector(`[data-nav="${nav}"]`) as HTMLElement).click(), view);
      await page.waitForTimeout(300);
      for (const problem of await page.evaluate(controlProblems)) problems.add(`view ${view}: ${problem}`);
      // On a phone a list's details are a sheet its row opens: judge that sheet too.
      if (width < 600 && await page.evaluate(() => { const row = document.querySelector<HTMLElement>('#main > .view:not([hidden]) table tbody tr'); row?.click(); return Boolean(row); })) {
        await page.waitForTimeout(300);
        for (const problem of await page.evaluate(controlProblems)) problems.add(`view ${view} sheet: ${problem}`);
      }
      const tabs = await page.$$eval('#main > .view:not([hidden]) [role=tab]', found => found.filter(tab => (tab as HTMLElement).offsetParent).length);
      for (let index = 0; index < tabs; index++) {
        await page.evaluate(i => ([...document.querySelectorAll('#main > .view:not([hidden]) [role=tab]')].filter(tab => (tab as HTMLElement).offsetParent)[i] as HTMLElement)?.click(), index);
        for (const problem of await page.evaluate(controlProblems)) problems.add(`view ${view} tab ${index}: ${problem}`);
      }
    }
    assert.deepEqual([...problems], [], `${design} at ${width}x${height}`);
    assert.deepEqual(errors, [], `no page error in ${design} at ${width}x${height}`);
    await page.close();
  }
});

// What in Studio's view panel runs past its right edge, one line each (styles/design/studio-shell.css).
function panelProblems() {
  const rail = document.querySelector('#nav').getBoundingClientRect().right;
  const edge = rail + parseFloat(getComputedStyle(document.body).gridTemplateColumns.split(' ')[1]);
  const inPanel = '#statusbar, .view:not([hidden]) > :is(.model-filters, .chat-list, .filter-bar), .view:not([hidden]) .settings__sections, #toolbar > :is(#peers-top-tabs, .pool-lend-wrap, .toolbar-item[data-views="swarms"]):not([hidden]), .view:not([hidden]) :is(#activity-tabs, #activity-periods)';
  const out: string[] = [];
  for (const root of document.querySelectorAll<HTMLElement>(inPanel)) {
    for (const el of [root, ...root.querySelectorAll<HTMLElement>('*')]) {
      const box = el.getBoundingClientRect();
      if (!box.width || !box.height || el.closest('[hidden]') || getComputedStyle(el).visibility === 'hidden') continue;
      if (box.left < rail - 1 || box.left >= edge) continue;
      if (box.right > edge + 0.5) out.push(`${Math.round(box.right - edge)} px past the panel's edge: ${(el.id || el.className || el.tagName).toString().slice(0, 30)} "${(el.textContent ?? '').trim().slice(0, 24)}"`);
    }
  }
  return out;
}

test('Studio\'s view panel fits every view at its narrowest, default and widest', { skip: await absent('chromium'), timeout: 300_000 }, async t => {
  const node = await startNode(t, { ...ALONE, nickname: 'Tester' });
  const browser = await chromium.launch();
  t.after(() => browser.close());
  for (const [label, width, height, panel] of [['narrowest', 1100, 800, 184], ['default', 1440, 900, null], ['widest', 1920, 1080, 360]] as const) {
    const page = await browser.newPage({ viewport: { width, height } });
    await page.addInitScript(kept => {
      localStorage.setItem('sidecar_welcome_v3_2', '1');
      localStorage.setItem('sidecar_design', JSON.stringify('studio'));
      localStorage.setItem('sidecar_sidebar', JSON.stringify('expanded'));
      if (kept) localStorage.setItem('sidecar_panel_width', String(kept));
    }, panel);
    await page.goto(node.url);
    await page.locator('#toolbar').waitFor({ state: 'visible' });
    const problems = new Set<string>();
    for (const view of await page.$$eval('[data-nav]', items => items.map(item => (item as HTMLElement).dataset.view))) {
      await page.evaluate(name => (document.querySelector(`[data-nav][data-view="${name}"]`) as HTMLElement).click(), view);
      await page.waitForTimeout(300);
      for (const problem of await page.evaluate(panelProblems)) problems.add(`${view}: ${problem}`);
    }
    assert.deepEqual([...problems], [], `the panel at its ${label} width (${width}x${height})`);
    await page.close();
  }
});
