// Every grid in the page sorts the same way (src/page/components/data-table.ts): a press on a data
// column's header sorts ascending, a second descending, a third back to the table's natural
// order, with aria-sort on the header that sorts. A real node with two engines, two groups and
// two models in the GPU pool, its page in a headless Chromium.
import assert from 'node:assert/strict';
import test from 'node:test';

import { chromium, type Page } from 'playwright';

import { ALONE, startKeyedEngine, startNode } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

// The views with grids, by the sidebar's label, and the controls that reach each grid in them.
const VIEWS = [
  { name: 'Library', nav: 'Library' },
  { name: 'GPU Pool', nav: 'GPU Pool' },
  { name: 'GPU Pool, GPUs & layers', nav: 'GPU Pool', then: ['[data-pool-tab="details"]'] },
  { name: 'GPU Pool, Logger', nav: 'GPU Pool', then: ['[data-pool-tab="logger"]'] },
  { name: 'Friends & Devices', nav: 'Friends & Devices' },
  { name: 'Friends & Devices, a group', nav: 'Friends & Devices', then: ['#swarms-tbody tr:has-text("alpha lab")'] },
  { name: 'Peers', nav: 'Peers' },
  { name: 'Peers, Leaderboard', nav: 'Peers', then: ['#peers-tab-leaderboard'] },
  { name: 'Activity', nav: 'Activity' },
  { name: 'Settings, Engines', nav: 'Settings', then: ['[data-section="engines"]'] },
];
const open = (page: Page, label: string) => page.locator('#sidebar [data-nav]').filter({ hasText: label }).first().click();

// Each row of a table as its text, in the order drawn.
const rowsOf = (page: Page, table: string) => page.$$eval(`#${table} > tbody > tr`, rows => rows.map(row => row.textContent.replace(/\s+/g, ' ').trim()));
// The text of one column's cells, by the header's place among its row.
const cellsOf = (page: Page, table: string, column: number) =>
  page.$$eval(`#${table} > tbody > tr`, (rows, at) => rows.map(row => (row.children[at] as HTMLElement)?.innerText.trim() ?? ''), column);

test('every data column of every grid sorts ascending, descending, then back to its natural order', { skip: await absent('chromium') }, async t => {
  const first = await startKeyedEngine(t, '', 'alpha-2,Beta-10');
  const second = await startKeyedEngine(t, '', 'gamma');
  const node = await startNode(t, { ...ALONE, nickname: 'Tester', engines: [first.url, second.url] });
  for (const name of ['Zeta friends', 'alpha lab']) {
    const answer = await fetch(`${node.url}/api/groups`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ name }) });
    assert.equal(answer.status, 200, await answer.text());
  }
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors: string[] = [];
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  page.on('pageerror', error => errors.push(error.message));
  await page.addInitScript(() => {
    localStorage.setItem('sidecar_welcome_v3_2', '1');
    localStorage.setItem('sidecar_pool_models_v2', JSON.stringify([{ repo: 'org/Small-7B', swarm: 'auto' }, { repo: 'org/large-70B', swarm: 'private' }]));
  });
  await page.goto(node.url);
  await open(page, 'Library');
  await page.locator('#models-tbody tr').nth(2).waitFor();

  const tried = new Set<string>();
  let ordered = 0;
  for (const view of VIEWS) {
    await open(page, view.nav);
    for (const selector of view.then ?? []) {
      const control = page.locator(selector).first();
      if (await control.count() && await control.isVisible()) await control.click();
    }
    const tables = await page.$$eval('#main > .view:not([hidden]) table[id]', found => found
      .filter(table => (table as HTMLElement).offsetParent !== null && table.querySelector('thead button.sort'))
      .map(table => table.id));
    for (const table of tables) {
      if (tried.has(table)) continue;
      tried.add(table);
      const keys = await page.$$eval(`#${table} > thead button.sort`, buttons => buttons.map(button => {
        const data = (button as HTMLElement).dataset;
        return data.tableSort ?? data.sort ?? data.peerSort ?? data.discoverSort;
      }));
      for (const key of keys) {
        const header = () => page.locator(`#${table} > thead button.sort[data-table-sort="${key}"], #${table} > thead button.sort[data-sort="${key}"], #${table} > thead button.sort[data-peer-sort="${key}"]`).first();
        const cell = () => header().locator('xpath=ancestor::th[1]');
        const where = `${view.name}: #${table}, column ${key}`;
        assert.equal(await cell().getAttribute('aria-sort'), 'none', `${where} starts unsorted`);
        assert.match(await header().getAttribute('data-tip'), /^Sort by /, `${where} says what a press does`);
        const natural = await rowsOf(page, table);
        const column = await cell().evaluate(th => [...th.parentElement.children].indexOf(th));
        const distinct = new Set((await cellsOf(page, table, column)).filter(text => text && text !== '—')).size;

        await header().click();
        assert.equal(await cell().getAttribute('aria-sort'), 'ascending', `${where}: the first press sorts ascending`);
        assert.ok(await cell().locator('.sort__arrow svg.icon').isVisible(), `${where}: the arrow shows`);
        const ascending = await rowsOf(page, table);
        await header().click();
        assert.equal(await cell().getAttribute('aria-sort'), 'descending', `${where}: the second press sorts descending`);
        const descending = await rowsOf(page, table);
        assert.deepEqual([...descending].sort(), [...ascending].sort(), `${where}: sorting keeps every row`);
        if (distinct >= 2) {
          assert.notDeepEqual(descending, ascending, `${where}: ${distinct} distinct values change places between the two directions`);
          ordered++;
        }
        await header().click();
        assert.equal(await cell().getAttribute('aria-sort'), 'none', `${where}: the third press goes back to the natural order`);
        assert.deepEqual(await rowsOf(page, table), natural, `${where}: the natural order is back`);
      }
    }
  }
  for (const table of ['models-table', 'swarms-table', 'pool-table', 'pool-gpus-table', 'pool-logger-table', 'group-members-table', 'leaderboard-table', 'engine-choices-table']) {
    assert.ok(tried.has(table), `#${table} was found and tried; tried ${[...tried].join(', ')}`);
  }
  t.diagnostic(`grids tried: ${[...tried].join(', ')}; columns seen to reorder: ${ordered}`);
  assert.ok(ordered >= 10, `columns whose order was seen to change: ${ordered}`);

  // A sort is kept for the viewer, and survives the page drawing the node's state again.
  await open(page, 'Friends & Devices');
  const name = page.locator('#swarms-table button.sort[data-table-sort="name"]');
  await name.click();
  await name.click();
  const sorted = await rowsOf(page, 'swarms-table');
  await page.reload();
  await open(page, 'Friends & Devices');
  await page.locator('#swarms-tbody tr').first().waitFor();
  assert.equal(await page.locator('#swarms-table th[aria-sort="descending"] button[data-table-sort="name"]').count(), 1, 'the sort is remembered');
  assert.deepEqual(await rowsOf(page, 'swarms-table'), sorted);
  assert.deepEqual(JSON.parse(await page.evaluate(() => localStorage.getItem('sidecar_tables_view')))['swarms-table'], { sort: 'name', descending: true });

  assert.deepEqual(errors, [], 'no console errors');
});
