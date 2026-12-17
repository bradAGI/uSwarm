// Every grid in the page sorts the same way (src/page/components/data-table.ts): a press on a data
// column's header sorts ascending, a second descending, a third back to the table's natural
// order, with aria-sort on the header that sorts; in a phone-sized window, where those headers are
// hidden, the sort control above each table does the same. A real node with two engines, two groups and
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

// Every grid sorts the same way in each of the page's designs (views/shell/design.ts).
for (const design of ['classic', 'studio']) test(`in ${design}, every data column of every grid sorts ascending, descending, then back to its natural order`, { skip: await absent('chromium') }, async t => {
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
  await page.addInitScript(chosen => {
    localStorage.setItem('uswarm_welcome_v3_2', '1');
    if (chosen === 'studio') localStorage.setItem('uswarm_design', JSON.stringify(chosen));
    localStorage.setItem('uswarm_pool_models_v2', JSON.stringify([{ repo: 'org/Small-7B', swarm: 'auto' }, { repo: 'org/large-70B', swarm: 'private' }]));
  }, design);
  // The engines list adds whatever answers on this machine's well-known ports, and that answer can
  // arrive between two reads of a table. The test is about sorting, so the scan finds nothing.
  await page.route('**/api/engines', route => route.fulfill({ json: [] }));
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
  assert.deepEqual(JSON.parse(await page.evaluate(() => localStorage.getItem('uswarm_tables_view')))['swarms-table'], { sort: 'name', descending: true });

  // A phone-sized window hides the header row of the main lists and the stacked tables, so the
  // control above each sorts it instead, through the same stored sort as the header.
  await page.evaluate(() => localStorage.removeItem('uswarm_tables_view'));
  await page.setViewportSize({ width: 390, height: 844 });
  await page.reload();
  await page.locator('#sidebar [data-nav]').first().waitFor({ state: 'attached' });
  const openNarrow = (label: string) => page.locator('#sidebar [data-nav]').filter({ hasText: label }).first().evaluate(nav => (nav as HTMLElement).click());
  const narrowTried = new Set<string>();
  let narrowOrdered = 0;
  for (const view of VIEWS) {
    await openNarrow(view.nav);
    for (const selector of view.then ?? []) {
      const control = page.locator(selector).first();
      if (await control.count() && await control.isVisible()) await control.click();
    }
    const tables = await page.$$eval('#main > .view:not([hidden]) table[id]', found => found
      .filter(table => (table as HTMLElement).offsetParent !== null && table.querySelector('thead button.sort'))
      .map(table => ({ id: table.id, headless: getComputedStyle((table as HTMLTableElement).tHead).display === 'none', rows: [...(table as HTMLTableElement).tBodies].reduce((n, body) => n + body.rows.length, 0) })));
    for (const { id: table, headless, rows } of tables) {
      const control = page.locator(`.table-sort[data-sort-control="${table}"]`);
      if (!rows) {
        assert.equal(await control.isVisible(), false, `#${table} is empty, so it offers nothing to sort`);
        continue;
      }
      if (!headless) {
        assert.equal(await control.isVisible(), false, `#${table} shows its header, so no sort control`);
        continue;
      }
      if (narrowTried.has(table)) continue;
      narrowTried.add(table);
      const select = control.locator('select[data-sort-choice]');
      const toggle = control.locator('button[data-sort-direction]');
      assert.ok(await select.isVisible(), `#${table}: the sort control shows above the table`);
      assert.match(await select.getAttribute('data-tip'), /column this list sorts by/);
      assert.match(await toggle.getAttribute('data-tip'), /sort/i);
      for (const part of [select, toggle]) {
        const box = await part.boundingBox();
        assert.ok(box.x >= 0 && box.x + box.width <= 390 && box.height >= 24 && box.width >= 24, `#${table}: a whole target of 24 px or more, inside the window`);
      }
      const keys = await page.$$eval(`#${table} > thead button.sort`, buttons => buttons.map(button => {
        const data = (button as HTMLElement).dataset;
        return data.tableSort ?? data.sort ?? data.peerSort ?? data.discoverSort;
      }));
      assert.deepEqual(await select.locator('option').evaluateAll(options => options.map(option => (option as HTMLOptionElement).value)), ['', ...keys], `#${table}: Default order, then every column that sorts`);
      const natural = await rowsOf(page, table);
      const cellOf = (key: string) => page.locator(`#${table} > thead th:has(> button.sort[data-table-sort="${key}"], > button.sort[data-sort="${key}"], > button.sort[data-peer-sort="${key}"])`);
      for (const key of keys) {
        const where = `narrow #${table}, column ${key}`;
        await select.selectOption(key);
        assert.equal(await cellOf(key).getAttribute('aria-sort'), 'ascending', `${where}: choosing a column sorts it ascending`);
        assert.equal(await toggle.getAttribute('aria-pressed'), 'false');
        const ascending = await rowsOf(page, table);
        await toggle.click();
        assert.equal(await cellOf(key).getAttribute('aria-sort'), 'descending', `${where}: the direction button turns it descending`);
        assert.equal(await toggle.getAttribute('aria-pressed'), 'true');
        assert.equal(await select.inputValue(), key, `${where}: the select still names the column`);
        const descending = await rowsOf(page, table);
        assert.deepEqual([...descending].sort(), [...ascending].sort(), `${where}: sorting keeps every row`);
        const column = await cellOf(key).evaluate(th => [...th.parentElement.children].indexOf(th));
        const distinct = new Set((await cellsOf(page, table, column)).filter(text => text && text !== '—')).size;
        if (distinct >= 2) {
          assert.notDeepEqual(descending, ascending, `${where}: ${distinct} distinct values change places`);
          narrowOrdered++;
        }
        await toggle.click();
        assert.equal(await cellOf(key).getAttribute('aria-sort'), 'ascending', `${where}: and back to ascending`);
        assert.deepEqual(await rowsOf(page, table), ascending);
      }
      // From the keyboard: an arrow key in the select chooses, Space on the button turns the
      // direction, and the keyboard stays on the control the redraw replaced. On macOS, ArrowDown
      // on a focused <select> opens its native popup without firing change, so select the option.
      await select.selectOption('');
      await select.focus();
      if (process.platform === 'darwin') await select.selectOption(keys[0]);
      else await page.keyboard.press('ArrowDown');
      assert.equal(await cellOf(keys[0]).getAttribute('aria-sort'), 'ascending', `narrow #${table}: an arrow key chooses the first column`);
      assert.ok(await select.evaluate(element => element === document.activeElement), `narrow #${table}: the select keeps the keyboard`);
      await page.keyboard.press('Tab');
      assert.ok(await toggle.evaluate(element => element === document.activeElement), `narrow #${table}: Tab reaches the direction button`);
      await page.keyboard.press('Space');
      assert.equal(await cellOf(keys[0]).getAttribute('aria-sort'), 'descending', `narrow #${table}: Space turns the direction`);
      assert.ok(await toggle.evaluate(element => element === document.activeElement), `narrow #${table}: the button keeps the keyboard`);
      await select.selectOption('');
      assert.equal(await page.locator(`#${table} > thead th[aria-sort="ascending"], #${table} > thead th[aria-sort="descending"]`).count(), 0, `narrow #${table}: Default order sorts by no column`);
      assert.ok(await toggle.isDisabled(), `narrow #${table}: no direction to turn in the natural order`);
      assert.deepEqual(await rowsOf(page, table), natural, `narrow #${table}: the natural order is back`);

      // The control and the header are one sort: what the narrow window chose, the wide one shows.
      const last = keys.at(-1);
      await select.selectOption(last);
      await toggle.click();
      await page.setViewportSize({ width: 1440, height: 900 });
      assert.ok(await page.locator(`#${table} > thead`).isVisible(), `#${table}: the header is back in a wide window`);
      assert.equal(await control.isVisible(), false, `#${table}: the control makes way for the header`);
      assert.equal(await cellOf(last).getAttribute('aria-sort'), 'descending', `#${table}: the header shows the sort chosen in the control`);
      await cellOf(last).locator('button.sort').click();
      await page.setViewportSize({ width: 390, height: 844 });
      // Back on a phone a details sheet closes (components/splitter.ts) on the next frame, hiding
      // a control inside it, so wait for panes to close and read the control whether shown or not.
      await page.waitForFunction(() => [...document.querySelectorAll<HTMLElement>('.pane')].every(pane => pane.dataset.collapsed === 'true'));
      await control.waitFor({ state: 'attached' });
      assert.equal(await select.inputValue(), '', `#${table}: a press on the header shows in the control`);
      assert.deepEqual(await rowsOf(page, table), natural);
    }
  }
  // The node runs alone, so its Peers list is empty and offers nothing to sort on a phone.
  for (const table of ['models-table', 'swarms-table', 'pool-table', 'pool-gpus-table', 'leaderboard-table']) {
    assert.ok(narrowTried.has(table), `narrow #${table} was found and tried; tried ${[...narrowTried].join(', ')}`);
  }
  t.diagnostic(`narrow grids tried: ${[...narrowTried].join(', ')}; columns seen to reorder: ${narrowOrdered}`);
  assert.ok(narrowOrdered >= 5, `narrow columns whose order was seen to change: ${narrowOrdered}`);

  assert.deepEqual(errors, [], 'no console errors');
});
