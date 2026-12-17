// Get Models' file list in detail: a repository of several GGUF files lists each with the
// quantization its name states (a guess, marked so; none where the name states none), and a file
// that arrives slowly shows how fast it comes and how long it has left, worked out from what the
// node reports, until it is saved. A real node and its page in a headless Chromium, a local HTTP
// server in Hugging Face's place answering the routes the node asks (search, revision, tree,
// resolve) and sending one file a few bytes at a time until the test lets the rest go.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { setTimeout as pause } from 'node:timers/promises';
import test from 'node:test';

import { chromium, type Page } from 'playwright';

import { ALONE, MODEL, scratchDir, startNode, stateWhen } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

const FIXTURE = await readFile(MODEL);
const SHA256 = createHash('sha256').update(FIXTURE).digest('hex');
const COMMIT = 'd'.repeat(40);
const REPO = 'tiny-org/stories-quants-GGUF';
// The repository's files: two whose names state a quantization, one whose name states none.
const SLOW = 'stories260K-Q4_K_M.gguf';
const FILES = [SLOW, 'stories260K-Q8_0.gguf', 'stories260K.gguf'];
// The slow file: this many bytes a step, a step every STEP_MS (more than the 150 ms the node waits
// between two reports of progress, so that each step is reported), STEPS steps, then nothing until released.
const STEP_BYTES = 4096;
const STEP_MS = 250;
const STEPS = 8;

// A hub of one repository of FILES, each the fixture's bytes. SLOW trickles as above until
// `release()`; the others are sent at once.
async function startHub(t) {
  let release: () => void;
  const released = new Promise<void>(resolve => { release = resolve; });
  const hub = createServer(async (req, res) => {
    const url = new URL(req.url, 'http://hub');
    const json = (body: unknown) => res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(body));
    if (url.pathname === '/api/models' && url.searchParams.get('search') === 'stories') {
      return json([{ id: REPO, tags: ['gguf', 'license:mit'], downloads: 10, likes: 1, pipeline_tag: 'text-generation', lastModified: '2026-11-02T10:00:00.000Z' }]);
    }
    if (url.pathname === '/api/models') return json([]);
    if (url.pathname === `/api/models/${REPO}/revision/main`) return json({ sha: COMMIT });
    if (url.pathname === `/api/models/${REPO}/tree/${COMMIT}`) {
      return json(FILES.map(path => ({ type: 'file', path, size: FIXTURE.length, oid: 'a'.repeat(40), lfs: { oid: SHA256, size: FIXTURE.length } })));
    }
    const file = FILES.find(name => url.pathname === `/${REPO}/resolve/${COMMIT}/${name}`);
    if (!file) return res.writeHead(404).end();
    res.writeHead(200, { 'Content-Length': String(FIXTURE.length) });
    if (file !== SLOW) return res.end(FIXTURE);
    let sent = 0;
    for (let step = 0; step < STEPS; step++) {
      res.write(FIXTURE.subarray(sent, sent + STEP_BYTES));
      sent += STEP_BYTES;
      await pause(STEP_MS);
    }
    await released;
    res.end(FIXTURE.subarray(sent));
  });
  await new Promise<void>(resolve => hub.listen(0, '127.0.0.1', resolve));
  t.after(() => {
    release();
    hub.closeAllConnections();
    return new Promise(resolve => hub.close(resolve));
  });
  return { url: `http://127.0.0.1:${(hub.address() as AddressInfo).port}`, release: () => release() };
}

// A size as the page writes one: whole bytes, else one decimal of the largest unit of a thousand under it.
function size(bytes: number) {
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let unit = Math.min(units.length - 1, Math.floor(Math.log10(bytes) / 3));
  if (unit && Number((bytes / 1000 ** unit).toFixed(1)) >= 1000) unit++;
  return `${(bytes / 1000 ** unit).toFixed(unit ? 1 : 0)} ${units[unit]}`;
}

const openView = (page: Page, label: string) => page.locator('#sidebar [data-nav]').filter({ hasText: label }).first().click();

// A time left as the page is to write it: under a minute in whole seconds ("45 s"), under an hour
// in minutes rounded up ("12 min"), else hours and minutes ("2 h 5 min").
function timeLeft(seconds: number) {
  if (seconds < 60) return `${seconds} s`;
  const minutes = Math.ceil(seconds / 60);
  if (minutes < 60) return `${minutes} min`;
  return minutes % 60 ? `${Math.floor(minutes / 60)} h ${minutes % 60} min` : `${minutes / 60} h`;
}

test('each GGUF file shows the quantization its name states, and a slow download its time left until it is saved', { skip: await absent('chromium') }, async t => {
  const hub = await startHub(t);
  const modelsDir = await scratchDir();
  const node = await startNode(t, { ...ALONE, engines: [], models_dir: modelsDir }, undefined, { hubUrl: hub.url });
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.addInitScript(() => localStorage.setItem('uswarm_welcome_v3_2', '1'));
  await page.route('**/api/engines', route => route.fulfill({ json: [] }));
  // Download & Run asks the node to run the file when done, which installs llama-server from
  // GitHub where none is found; no test reaches a public server, so the request goes on without that.
  await page.route('**/api/models/pull-hf', route => route.continue({ postData: JSON.stringify({ ...route.request().postDataJSON(), auto_start: false }) }));
  await page.goto(node.url);
  await openView(page, 'Library');
  await page.locator('#models-get-btn').click();
  await page.locator('#view-discover').waitFor();
  await page.locator('#discover-search').fill('stories');
  await page.locator('#discover-go').click();
  await page.locator(`#discover-tbody tr[data-dkey="${REPO.toLowerCase()}"] td.name`).click();

  // Every file is listed, with the quantization its name states, marked as a guess, or none.
  const table = page.locator('#discover-files-table');
  await table.locator('tbody tr').nth(FILES.length - 1).waitFor();
  assert.equal(await table.locator('tbody tr').count(), FILES.length);
  const headers = await table.locator('thead th').evaluateAll(cells => cells.map(cell => (cell as HTMLElement).innerText.trim()));
  const quantAt = headers.indexOf('Quant');
  assert.ok(quantAt > 0, `a Quant column: ${headers.join(', ')}`);
  const quantOf = (file: string) => table.locator('tbody tr').filter({ hasText: file }).locator('td').nth(quantAt);
  const expected = { [SLOW]: 'Q4_K_M guess', 'stories260K-Q8_0.gguf': 'Q8_0 guess', 'stories260K.gguf': '—' };
  for (const file of FILES) {
    const cell = quantOf(file);
    assert.equal((await cell.innerText()).replace(/\s+/g, ' ').trim(), expected[file], file);
    assert.equal(await cell.getAttribute('title'), expected[file] === '—' ? null : 'Read from the file name, not from the file: a guess', file);
  }

  // The slow file's download: once its first steps are in and the hub holds the rest, the page
  // says how fast it came and how long the rest takes at that speed, from the node's own figures.
  await table.locator('tbody tr').filter({ hasText: SLOW }).locator('[data-discover-pull-file]').click();
  const id = `hf:${REPO.toLowerCase()}@${COMMIT}/${SLOW}`;
  const held = (await stateWhen(node, s => s.downloads.some(d => d.model_id === id && d.downloaded_bytes === STEPS * STEP_BYTES && d.bytes_per_second > 0)))
    .downloads.find(d => d.model_id === id);
  assert.equal(held.status, 'downloading');
  assert.equal(held.total_bytes, FIXTURE.length);
  const seconds = Math.ceil((held.total_bytes - held.downloaded_bytes) / held.bytes_per_second);
  // A sensible time: within a factor of two of the rest at the pace the hub sent the steps (the
  // node measures its speed over a window of its own, so it is near that pace, not exactly it).
  const atSentPace = (FIXTURE.length - STEPS * STEP_BYTES) / (STEP_BYTES * 1000 / STEP_MS);
  assert.ok(seconds >= atSentPace / 2 && seconds <= atSentPace * 2, `${seconds} s left, against ${Math.round(atSentPace)} s at the pace sent`);
  const pct = Math.round(100 * held.downloaded_bytes / held.total_bytes);
  // The whole line, as the page writes it once it has the node's last report: share done, bytes
  // done of the whole, speed, time left, source. The figures are the node's; the wording is the rule.
  const line = `${pct}% · ${size(held.downloaded_bytes)} / ${size(held.total_bytes)} · ${size(held.bytes_per_second)}/s · ${timeLeft(seconds)} left · Hugging Face`;
  assert.equal(size(held.downloaded_bytes), '32.8 KB');
  await page.locator('#discover-detail .strip .mono').filter({ hasText: line }).waitFor();
  // The file's own row shows how far it has come.
  assert.match(await table.locator('tbody tr').filter({ hasText: SLOW }).innerText(), new RegExp(`\\b${pct}%`));

  // Let go, the rest arrives, the file is the hub's byte for byte, and the time left is gone.
  hub.release();
  const done = (await stateWhen(node, s => s.downloads.some(d => d.model_id === id && ['completed', 'failed'].includes(d.status)))).downloads.find(d => d.model_id === id);
  assert.equal(done.status, 'completed', done.error);
  assert.ok((await readFile(done.path)).equals(FIXTURE));
  await page.locator('#discover-detail').filter({ hasText: 'Saved' }).waitFor();
  assert.doesNotMatch(await page.locator('#discover-detail').innerText(), / left · /);
  assert.deepEqual(errors, []);
});
