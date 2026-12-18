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
  { name: 'Library', nav: 'Library', classicNav: 'Models' },
  { name: 'Library, split GPUs & layers', nav: 'Library', classicNav: 'Models', then: ['#models-tbody tr[data-pool-repo]', '#model-tabs [data-tab="layers"]'] },
  { name: 'GPU Pool', nav: 'GPU Pool' },
  { name: 'GPU Pool, Logger', nav: 'GPU Pool', then: ['[data-pool-tab="logger"]'] },
  { name: 'Friends & Devices', nav: 'Friends & Devices', classicNav: 'Network', classicTab: '#classic-network-tabs [data-net-view="swarms"]' },
  { name: 'Friends & Devices, a group', nav: 'Friends & Devices', classicNav: 'Network', classicTab: '#classic-network-tabs [data-net-view="swarms"]', then: ['#swarms-tbody tr:has-text("alpha lab")'] },
  { name: 'Peers', nav: 'Peers', classicNav: 'Network', classicTab: '#classic-network-tabs [data-net-view="peers"]' },
  { name: 'Peers, Leaderboard', nav: 'Peers', classicNav: 'Network', classicTab: '#classic-network-tabs [data-net-view="peers"]', then: ['#peers-tab-leaderboard'] },
  { name: 'Activity', nav: 'Activity', classicNav: 'Network', classicTab: '#classic-network-tabs [data-net-view="credits"]' },
  { name: 'Settings, Engines', nav: 'Settings', then: ['[data-section="engines"]'] },
];
const open = (page: Page, label: string) => page.locator('#sidebar [data-nav]').filter({ hasText: label }).first().click();
async function openDesignView(page: Page, design: string, view: { nav: string; classicNav?: string; classicTab?: string }, narrow = false) {
  const navLabel = design === 'classic' ? (view.classicNav ?? view.nav) : view.nav;
  const loc = page.locator('#sidebar [data-nav]').filter({ hasText: navLabel }).first();
  if (narrow) await loc.evaluate(el => (el as HTMLElement).click());
  else await loc.click();
  if (design === 'classic' && view.classicTab) {
    const tab = page.locator(view.classicTab).first();
    if (await tab.count() && await tab.isVisible()) await tab.click();
  }
}

// Each row of a table as its text, in the order drawn.
const rowsOf = (page: Page, table: string) => page.$$eval(`#${table} > tbody > tr`, rows => rows.map(row => row.textContent.replace(/\s+/g, ' ').trim()));
// The text of one column's cells, by the header's place among its row.
const cellsOf = (page: Page, table: string, column: number) =>
  page.$$eval(`#${table} > tbody > tr`, (rows, at) => rows.map(row => (row.children[at] as HTMLElement)?.innerText.trim() ?? ''), column);

// What the order of a column must be. The page sorts each column by a raw value behind its cells
// (src/shared/ui/table-sort.ts), which the DOM does not carry, so each column's raw value is read
// back from what its cell shows, by the rule its column's `sort` states in the view that draws it.
// Each reader is written from that rule, not from the page's code: a number as a number, a state
// by its place in the order the view names, a text as text. A reader gives UNREADABLE for a cell
// whose raw value its text does not show.
interface Cell { text: string; checked: boolean | null }
const UNREADABLE = Symbol('unreadable');
type Reader = (cell: Cell) => unknown;
const EMPTY_TEXT = new Set(['', '—']);
const asText: Reader = ({ text }) => (EMPTY_TEXT.has(text) ? null : text);
const firstNumber = (text: string) => {
  const match = /-?\d[\d,]*(?:\.\d+)?/.exec(text);
  return match ? Number(match[0].replace(/,/g, '')) : null;
};
const asNumber: Reader = ({ text }) => (EMPTY_TEXT.has(text) ? null : firstNumber(text) ?? UNREADABLE);
// A state by the first of `order` its text matches; one it does not know is unreadable.
const asRank = (order: RegExp[]): Reader => ({ text }) => {
  if (EMPTY_TEXT.has(text)) return null;
  const place = order.findIndex(pattern => pattern.test(text));
  return place === -1 ? UNREADABLE : place;
};
// A duration as the pool writes it ("45s", "2m 5s", "1h 3m", "~30s"); "Starting…" and the like are empty.
const asSeconds: Reader = ({ text }) => {
  const parts = /^~?(?:(\d+)h\s*)?(?:(\d+)m\s*)?(?:(\d+)s)?$/.exec(text);
  if (!parts || !text.match(/\d/)) return EMPTY_TEXT.has(text) || /…$/.test(text) ? null : UNREADABLE;
  return Number(parts[1] ?? 0) * 3600 + Number(parts[2] ?? 0) * 60 + Number(parts[3] ?? 0);
};
const SIZES = { B: 1, KB: 1e3, MB: 1e6, GB: 1e9, TB: 1e12 };
const asBytes: Reader = ({ text }) => {
  if (EMPTY_TEXT.has(text)) return null;
  const match = /^([\d.]+) (B|KB|MB|GB|TB)$/.exec(text);
  return match ? Number(match[1]) * SIZES[match[2]] : UNREADABLE;
};
const unreadable: Reader = () => UNREADABLE;
const READERS: Record<string, Record<string, Reader>> = {
  // src/page/views/models/model-table.ts, MODEL_COLUMNS.
  'models-table': {
    name: asText, runs: asText, size: asBytes, output: asNumber, input: asNumber,
    loaded: ({ text }) => (EMPTY_TEXT.has(text) ? null : text),
    // Drawn as the sharing control, not as the state it sorts by.
    sharing: unreadable,
  },
  // src/page/views/gpu-pool/pool-table.ts: Available GPUs hardware monitor.
  'pool-table': {
    machine: ({ text }) => text.replace(/\s+(Local|My Devices|Public)$/, '').trim() || null,
    runtime: asText,
    vram: asNumber,
    lending: asRank([/^Public$/, /^Friends$/, /^My Devices$/, /^(Off|Serving only)$/, /^Offline$/]),
    activity: asRank([/^Serving/, /^Layers/, /^Helping/, /^Idle/, /^Offline$/]),
  },
  // src/page/views/gpu-pool/pool-gpus.ts: Role in the order head, local, helper, public; Layers by
  // the first layer held (none: after every layer), then the text; Share by its percentage (none: -1), then the text.
  'pool-gpus-table': {
    gpu: ({ text }) => text.split(' · ')[0] || null,
    role: asRank([/^head$/i, /^local$/i, /^helper$/i, /^public$/i]),
    layers: ({ text }) => [firstNumber(/(\d+)\s*–/.exec(text)?.[1] ?? '') ?? Number.MAX_SAFE_INTEGER, text],
    share: ({ text }) => [firstNumber(/(\d+)% share/.exec(text)?.[1] ?? '') ?? -1, text],
  },
  // src/page/views/gpu-pool/pool-logger.ts.
  'pool-logger-table': { time: unreadable, event: asText },
  // src/page/views/groups/groups-view.ts: Joined on before off, none empty; Online by the count
  // online; Models with "All" above any number; Status in the order connected, ready, paused.
  'swarms-table': {
    name: asText, access: asText,
    joined: ({ text }) => (text === 'On' ? 0 : text === 'Off' ? 1 : EMPTY_TEXT.has(text) ? null : UNREADABLE),
    online: asNumber,
    models: ({ text }) => (text === 'All' ? Number.POSITIVE_INFINITY : asNumber({ text, checked: null })),
    status: asRank([/^(Connected|\d+ online)$/, /^Ready$/, /^Paused$/]),
  },
  'group-members-table': {
    member: ({ text }) => (/^You\b/.test(text) ? [0, ''] : [1, text]),
    peer_id: ({ text }) => text.replace(/…$/, '') || null,
    online: asRank([/^(You|Online)$/, /^Offline$/]),
  },
  // src/shared/ui/table-sort.ts, LEADERBOARD_COLUMNS.
  'leaderboard-table': { rank: asNumber, peer: ({ text }) => text.replace(/you$/, ''), reached: asNumber, served: asNumber, used: asNumber },
  // src/page/views/settings/engines.ts: Use on before off; Status reachable, then found or
  // unticked, then not reachable, then by its text.
  'engine-choices-table': {
    use: ({ checked }) => (checked === null ? UNREADABLE : checked ? 0 : 1),
    engine: asText, address: asText,
    status: ({ text }) => [/^Not reachable/.test(text) ? 2 : /^(Found|Not in use)/.test(text) ? 1 : 0, text],
  },
  // src/page/views/peers/peers-view.ts, PEER_COLUMNS (empty here: the node runs alone).
  'peers-table': { peer: asText },
};

// The comparator src/shared/ui/table-sort.ts documents: numbers as numbers, lists item by item,
// text case-insensitively and naturally ("file2" before "file10").
function compared(a: unknown, b: unknown): number {
  if (Array.isArray(a) && Array.isArray(b)) {
    for (let i = 0; i < Math.min(a.length, b.length); i++) {
      const diff = compared(a[i], b[i]);
      if (diff) return diff;
    }
    return a.length - b.length;
  }
  if (typeof a === 'number' && typeof b === 'number') return a === b ? 0 : a < b ? -1 : 1;
  return String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: 'base' });
}
const isEmpty = (value: unknown) => value === null || value === undefined || (typeof value === 'number' && Number.isNaN(value)) || (typeof value === 'string' && !value.trim());

// Each body row's cell in `column`: its text (all of it, also where a narrow window hides some), and whether a box in it is ticked.
const cellValuesOf = (page: Page, table: string, column: number): Promise<Cell[]> =>
  page.$$eval(`#${table} > tbody > tr`, (rows, at) => rows.map(row => {
    const cell = row.children[at] as HTMLElement | undefined;
    const box = cell?.querySelector<HTMLInputElement>('input[type="checkbox"]');
    return { text: (cell?.textContent ?? '').replace(/\s+/g, ' ').trim(), checked: box ? box.checked : null };
  }), column);

// Reads the table as it is drawn now: its rows' text and the raw value of each row's cell in `column`.
async function drawnOrder(page: Page, table: string, column: number, key: string) {
  const [rows, cells] = await Promise.all([rowsOf(page, table), cellValuesOf(page, table, column)]);
  const reader = READERS[table]?.[key];
  return { rows, texts: cells.map(cell => cell.text), values: reader ? cells.map(reader) : null };
}

// Holds the order drawn to the column's rule: the values `ascending` (or descending) with every
// empty one last in the order the rows came in, and rows of equal value in that order too (the
// sort is stable). With `other`, the same column's order the other way: its values that are not
// empty in reverse, when they all differ, and its empties in the same place.
// Returns whether the order could be checked: false when the column cannot be read and its cells
// show fewer than two different values, so that there is no order to check.
function assertOrder(where: string, natural: string[], drawn: Awaited<ReturnType<typeof drawnOrder>>, descending: boolean, other?: Awaited<ReturnType<typeof drawnOrder>>) {
  const distinct = new Set(drawn.texts.filter(text => !EMPTY_TEXT.has(text))).size;
  if (!drawn.values || drawn.values.includes(UNREADABLE)) {
    assert.ok(distinct < 2, `${where}: the test reads no raw value from ${JSON.stringify(drawn.texts)}; teach READERS this column`);
    return false;
  }
  const { rows, values } = drawn;
  const placeOf = (row: string) => (natural.indexOf(row) === natural.lastIndexOf(row) ? natural.indexOf(row) : null);
  const firstEmpty = values.findIndex(isEmpty);
  if (firstEmpty !== -1) assert.ok(values.slice(firstEmpty).every(isEmpty), `${where}: empty values come last, ${JSON.stringify(drawn.texts)}`);
  for (let i = 1; i < values.length; i++) {
    const [before, after] = [values[i - 1], values[i]];
    // A value before an empty one is in place whatever it is (empties last is held above).
    if (isEmpty(after) && !isEmpty(before)) continue;
    const diff = isEmpty(after) ? 0 : compared(before, after);
    assert.ok(descending ? diff >= 0 : diff <= 0, `${where}: ${JSON.stringify(drawn.texts[i - 1])} comes before ${JSON.stringify(drawn.texts[i])} sorting ${descending ? 'descending' : 'ascending'} (raw ${JSON.stringify(before)}, ${JSON.stringify(after)})`);
    if (diff === 0 && placeOf(rows[i - 1]) !== null && placeOf(rows[i]) !== null) {
      assert.ok(placeOf(rows[i - 1]) < placeOf(rows[i]), `${where}: rows of equal value keep the order they came in: ${JSON.stringify(rows[i - 1])}, ${JSON.stringify(rows[i])}`);
    }
  }
  if (other?.values) {
    const filled = (order: typeof drawn) => order.rows.filter((_, i) => !isEmpty(order.values[i]));
    const empties = (order: typeof drawn) => order.rows.filter((_, i) => isEmpty(order.values[i]));
    const kept = values.filter(value => !isEmpty(value));
    if (kept.every((value, i) => kept.findIndex(another => compared(value, another) === 0) === i)) {
      assert.deepEqual(filled(drawn), [...filled(other)].reverse(), `${where}: one direction is the other reversed`);
    }
    assert.deepEqual(empties(drawn), empties(other), `${where}: empty values stay last, in the order they came in, either way`);
  }
  return true;
}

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
  await open(page, design === 'classic' ? 'Models' : 'Library');
  await page.locator('#models-tbody tr').nth(2).waitFor();

  const tried = new Set<string>();
  let ordered = 0;
  let checked = 0;
  for (const view of VIEWS) {
    await openDesignView(page, design, view);
    for (const selector of view.then ?? []) {
      const control = page.locator(selector).first();
      if (await control.count() && await control.isVisible()) {
        await control.click();
        await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      }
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
        const up = await drawnOrder(page, table, column, key);
        const ascending = up.rows;
        await header().click();
        assert.equal(await cell().getAttribute('aria-sort'), 'descending', `${where}: the second press sorts descending`);
        const down = await drawnOrder(page, table, column, key);
        const descending = down.rows;
        assert.deepEqual([...descending].sort(), [...ascending].sort(), `${where}: sorting keeps every row`);
        if (assertOrder(`${where}, ascending`, natural, up, false) && distinct >= 2) checked++;
        assertOrder(`${where}, descending`, natural, down, true, up);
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
  t.diagnostic(`grids tried: ${[...tried].join(', ')}; columns seen to reorder: ${ordered}; columns whose order was checked against raw values: ${checked}`);
  assert.ok(ordered >= 10, `columns whose order was seen to change: ${ordered}`);
  assert.equal(checked, ordered, 'every column that reorders had its order checked against its raw values');

  // A sort is kept for the viewer, and survives the page drawing the node's state again.
  await openDesignView(page, design, { nav: 'Friends & Devices', classicNav: 'Network', classicTab: '#classic-network-tabs [data-net-view="swarms"]' });
  const name = page.locator('#swarms-table button.sort[data-table-sort="name"]');
  await name.click();
  await name.click();
  const sorted = await rowsOf(page, 'swarms-table');
  await page.reload();
  await openDesignView(page, design, { nav: 'Friends & Devices', classicNav: 'Network', classicTab: '#classic-network-tabs [data-net-view="swarms"]' });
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
  const narrowTried = new Set<string>();
  let narrowOrdered = 0;
  for (const view of VIEWS) {
    await openDesignView(page, design, view, true);
    for (const selector of view.then ?? []) {
      const control = page.locator(selector).first();
      if (await control.count() && await control.isVisible()) {
        await control.click();
        await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      }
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
        const column = await cellOf(key).evaluate(th => [...th.parentElement.children].indexOf(th));
        const up = await drawnOrder(page, table, column, key);
        const ascending = up.rows;
        await toggle.click();
        assert.equal(await cellOf(key).getAttribute('aria-sort'), 'descending', `${where}: the direction button turns it descending`);
        assert.equal(await toggle.getAttribute('aria-pressed'), 'true');
        assert.equal(await select.inputValue(), key, `${where}: the select still names the column`);
        const down = await drawnOrder(page, table, column, key);
        const descending = down.rows;
        assert.deepEqual([...descending].sort(), [...ascending].sort(), `${where}: sorting keeps every row`);
        assertOrder(`${where}, ascending`, natural, up, false);
        assertOrder(`${where}, descending`, natural, down, true, up);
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
