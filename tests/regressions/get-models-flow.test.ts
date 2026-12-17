// Get Models' main action, end to end: the owner searches, the list shows what the hub found,
// the model's files are listed with their SHA-256, Download pulls the file into the models folder
// and the Library lists it; a file whose bytes do not match the hub's SHA-256 fails and is not
// listed. A real node and its page in a headless Chromium, a local HTTP server in Hugging Face's
// place answering the routes the node asks (search, revision, tree, resolve), the fixture GGUF as
// the file.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readdir, readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { basename } from 'node:path';
import type { AddressInfo } from 'node:net';
import test from 'node:test';

import { chromium, type Page } from 'playwright';

import { ALONE, MODEL, scratchDir, startNode, stateWhen } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

const FIXTURE = await readFile(MODEL);
const FILE = 'stories260K.gguf';
const COMMIT = 'c'.repeat(40);

// A hub of one GGUF repository. `served` is what its resolve route sends, `listed` the bytes whose
// SHA-256 its tree states (the same unless a test serves something else). Every path asked is kept.
async function startHub(t, repo: string, { served = FIXTURE, listed = FIXTURE } = {}) {
  const sha256 = createHash('sha256').update(listed).digest('hex');
  const asked: string[] = [];
  const hub = createServer((req, res) => {
    const url = new URL(req.url, 'http://hub');
    asked.push(url.pathname + url.search);
    const json = (body: unknown) => res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(body));
    if (url.pathname === '/api/models' && url.searchParams.get('search') === 'stories') {
      return json([{ id: repo, tags: ['gguf', 'license:mit'], downloads: 1234, likes: 56, pipeline_tag: 'text-generation', lastModified: '2026-11-02T10:00:00.000Z' }]);
    }
    if (url.pathname === '/api/models') return json([]);
    if (url.pathname === `/api/models/${repo}/revision/main`) return json({ sha: COMMIT });
    if (url.pathname === `/api/models/${repo}/tree/${COMMIT}`) return json([{ type: 'file', path: FILE, size: listed.length, oid: 'a'.repeat(40), lfs: { oid: sha256, size: listed.length } }]);
    if (url.pathname === `/${repo}/resolve/${COMMIT}/${FILE}`) return res.writeHead(200, { 'Content-Length': String(served.length) }).end(served);
    res.writeHead(404).end();
  });
  await new Promise<void>(resolve => hub.listen(0, '127.0.0.1', resolve));
  t.after(() => {
    hub.closeAllConnections();
    return new Promise(resolve => hub.close(resolve));
  });
  return { url: `http://127.0.0.1:${(hub.address() as AddressInfo).port}`, asked, sha256 };
}

const openView = (page: Page, label: string) => page.locator('#sidebar [data-nav]').filter({ hasText: label }).first().click();

// A node with no engine and an empty models folder, its page open at Get Models with the search
// for "stories" done and the hub's one result drawn.
async function searched(t, hub: { url: string }) {
  const modelsDir = await scratchDir();
  const node = await startNode(t, { ...ALONE, engines: [], models_dir: modelsDir }, undefined, { hubUrl: hub.url });
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.addInitScript(() => localStorage.setItem('uswarm_welcome_v3_2', '1'));
  // This machine's own engines stay out of the Library.
  await page.route('**/api/engines', route => route.fulfill({ json: [] }));
  // Every download the page starts asks the node to run the model when done, which installs
  // llama-server from GitHub where none is found. No test reaches a public server, so the request
  // goes on as the page sent it but without that.
  const pulls: Record<string, unknown>[] = [];
  await page.route('**/api/models/pull-hf', route => {
    const body = route.request().postDataJSON();
    pulls.push(body);
    return route.continue({ postData: JSON.stringify({ ...body, auto_start: false }) });
  });
  await page.goto(node.url);
  await openView(page, 'Library');
  await page.locator('#models-get-btn').click();
  await page.locator('#view-discover').waitFor();
  await page.locator('#discover-search').fill('stories');
  await page.locator('#discover-go').click();
  return { node, page, pulls, errors, modelsDir };
}

test('the owner finds a model in Get Models, downloads it verified, and the Library lists it', { skip: await absent('chromium') }, async t => {
  const repo = 'tiny-org/stories-260K-GGUF';
  const hub = await startHub(t, repo);
  const { node, page, pulls, errors, modelsDir } = await searched(t, hub);

  // The list shows the hub's one result, by its exact repository, with what the hub said of it.
  const row = page.locator(`#discover-tbody tr[data-dkey="${repo.toLowerCase()}"]`);
  await row.waitFor();
  assert.equal(await page.locator('#discover-tbody tr').count(), 1);
  assert.equal((await row.locator('td.name').innerText()).trim(), repo);
  assert.match(await row.innerText(), /GGUF[\s\S]*mit[\s\S]*1\.2K[\s\S]*56/);
  assert.equal(await page.locator('#discover-count').innerText(), '1 result');

  // Opening it lists its file, its size and the SHA-256 the hub states.
  await row.locator('td.name').click();
  const fileRow = page.locator('#discover-files-table tbody tr').filter({ hasText: FILE });
  await fileRow.waitFor();
  assert.equal((await page.locator('#discover-detail .strip strong').first().innerText()).trim(), repo);
  assert.equal(await page.locator('#discover-files-table tbody tr').count(), 1);
  assert.equal(await fileRow.locator('[title^="' + hub.sha256.slice(0, 12) + '"]').getAttribute('title'), hub.sha256);

  // Download asks for that repository at the commit the hub named, and shows the download going.
  const download = page.locator('#discover-detail [data-discover-pull]');
  assert.match(await download.innerText(), /Download/);
  await download.click();
  await page.locator('#discover-alert').filter({ hasText: `Pulling ${repo} over verified HTTPS` }).waitFor();
  assert.equal(pulls.length, 1);
  assert.equal(pulls[0].repo, repo);
  assert.equal(pulls[0].revision, COMMIT);

  // The node finishes it, and the file in the models folder is the hub's, byte for byte.
  const id = `hf:${repo.toLowerCase()}@${COMMIT}`;
  const done = (await stateWhen(node, s => s.downloads.some(d => d.model_id === id && ['completed', 'failed'].includes(d.status)))).downloads.find(d => d.model_id === id);
  assert.equal(done.status, 'completed', done.error);
  assert.equal(done.downloaded_bytes, FIXTURE.length);
  assert.ok((await readFile(done.path)).equals(FIXTURE));
  assert.ok(done.path.startsWith(modelsDir));
  assert.ok(hub.asked.includes(`/${repo}/resolve/${COMMIT}/${FILE}`));

  // The page says it is saved, the row offers it in the Library, and the Library lists it.
  await page.locator('#discover-detail').filter({ hasText: 'Saved' }).locator('code').filter({ hasText: FILE }).waitFor();
  const openInLibrary = row.locator('[data-discover-library]');
  await openInLibrary.waitFor();
  await openInLibrary.click();
  const listed = page.locator('#models-tbody tr').filter({ hasText: basename(done.path) });
  await listed.waitFor();
  assert.equal(await page.locator('#models-tbody tr').count(), 1);
  assert.match(await listed.innerText(), /On disk[\s\S]*1\.2 MB/);
  assert.deepEqual(errors, []);
});

test('a download whose bytes do not match the hub\'s SHA-256 fails, and nothing reaches the Library', { skip: await absent('chromium') }, async t => {
  const repo = 'tiny-org/stories-tampered-GGUF';
  const tampered = Buffer.from(FIXTURE);
  tampered[tampered.length - 1] ^= 0xff;
  const hub = await startHub(t, repo, { served: tampered });
  const { node, page, errors, modelsDir } = await searched(t, hub);

  const row = page.locator(`#discover-tbody tr[data-dkey="${repo.toLowerCase()}"]`);
  await row.waitFor();
  await page.locator('#discover-files-table tbody tr').filter({ hasText: FILE }).waitFor();
  await page.locator('#discover-detail [data-discover-pull]').click();

  const id = `hf:${repo.toLowerCase()}@${COMMIT}`;
  const done = (await stateWhen(node, s => s.downloads.some(d => d.model_id === id && ['completed', 'failed'].includes(d.status)))).downloads.find(d => d.model_id === id);
  assert.equal(done.status, 'failed');
  assert.match(done.error, new RegExp(`SHA-256 verification failed \\(expected ${hub.sha256.slice(0, 12)}`));
  // Nothing of it is left in the models folder, not even a partial file.
  assert.deepEqual(await readdir(modelsDir, { recursive: true }), []);

  // The page's Downloads tab shows it failed, with the reason.
  await page.locator('#discover-transfers-tab').click();
  const failed = page.locator('#discover-detail tr').filter({ hasText: repo });
  await failed.filter({ hasText: 'SHA-256 verification failed' }).waitFor();
  assert.equal(await failed.locator('[data-download-dismiss]').count(), 1);

  // The page holds the state with the failure, and its Library lists no model.
  await openView(page, 'Library');
  await page.locator('#view-models:not([hidden])').waitFor();
  assert.equal(await page.locator('#models-tbody tr').count(), 0);
  assert.deepEqual(errors, []);
});
