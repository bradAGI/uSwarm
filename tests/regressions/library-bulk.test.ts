// The Library's bar for several models at once (src/page/views/models/model-bulk.ts): rows are
// chosen by their boxes or by Ctrl and Shift clicks as file managers do
// (src/shared/ui/row-selection.ts); Delete files asks once, naming how many and how much, and
// deletes exactly the chosen files and nothing else; Public, Off and Set price change exactly the
// chosen models' settings. A real node with a scratch models folder of three GGUF files (the
// fixture's tensors under three names, so three files with three fingerprints), its page in a
// headless Chromium.
import assert from 'node:assert/strict';
import { readdir, stat, writeFile, mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import test from 'node:test';

import { chromium, type Page } from 'playwright';

import { ALONE, MODEL, llamaServerOrStandIn, rewrittenGguf, scratchDir, startNode, stateWhen } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

const NAMES = ['alpha', 'beta', 'gamma'];

// A models folder holding alpha.gguf, beta.gguf and gamma.gguf, each the fixture under its own
// `general.name` and an MIT license, beside a GGUF file outside it. Resolves to the folder, the
// files' paths by name and the outside file's path.
async function modelsFolder() {
  const root = await scratchDir();
  const dir = join(root, 'models');
  await mkdir(dir);
  const paths: Record<string, string> = {};
  for (const name of NAMES) {
    paths[name] = await rewrittenGguf(MODEL, join(dir, `${name}.gguf`), { 'general.name': name, 'general.license': 'mit' });
  }
  const outside = await rewrittenGguf(MODEL, join(root, 'outside.gguf'), { 'general.name': 'outside' });
  await writeFile(join(root, 'note.txt'), 'not a model');
  return { dir, paths, outside, root };
}

const openView = (page: Page, label: string) => page.locator('#sidebar [data-nav]').filter({ hasText: label }).first().click();

// The node's page in a browser, at the Library with `rows` rows drawn.
async function openLibrary(t, node, rows: number) {
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors: string[] = [];
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  page.on('pageerror', error => errors.push(error.message));
  await page.addInitScript(() => localStorage.setItem('uswarm_welcome_v3_2', '1'));
  // Whatever answers on this machine's well-known engine ports stays out of the Library.
  await page.route('**/api/engines', route => route.fulfill({ json: [] }));
  await page.goto(node.url);
  await openView(page, 'Library');
  await page.locator('#models-tbody tr[data-key]').nth(rows - 1).waitFor();
  assert.equal(await page.locator('#models-tbody tr[data-key]').count(), rows);
  return { page, errors };
}

const rowOf = (page: Page, key: string) => page.locator(`#models-tbody tr[data-key="${key}"]`);
const boxOf = (page: Page, key: string) => page.locator(`#models-tbody input[data-select-row="${key}"]`);
// The keys of the rows whose box is ticked, in the order drawn.
const chosenKeys = (page: Page) => page.$$eval('#models-tbody input[data-select-row]', boxes => boxes.filter(box => (box as HTMLInputElement).checked).map(box => (box as HTMLElement).dataset.selectRow));
const shownKeys = (page: Page) => page.$$eval('#models-tbody tr[data-key]', rows => rows.map(row => (row as HTMLElement).dataset.key));
const bulkCount = (page: Page) => page.locator('#models-bulk .bulk-bar__count').innerText();

// A size as the page writes one in megabytes (src/page/lib/format.ts: one decimal).
const megabytes = (bytes: number) => `${(bytes / 1e6).toFixed(1)} MB`;

test('Delete files deletes exactly the chosen models\' files, after one question that Cancel answers with nothing deleted', { skip: await absent('chromium') }, async t => {
  const { dir, paths, outside, root } = await modelsFolder();
  const node = await startNode(t, { ...ALONE, engines: [], models_dir: dir });
  // Each file is in the Library once it was read and hashed.
  const state = await stateWhen(node, s => s.seeded_models.length === 3 && s.seeded_models.every(m => m.verified && !m.hashing));
  const byName = Object.fromEntries(state.seeded_models.map(m => [m.name.replace(/\.gguf$/, ''), m]));
  assert.deepEqual(Object.keys(byName).sort(), NAMES);
  for (const name of NAMES) assert.equal(byName[name].deletable, true, `${name} is in the models folder, so it can be deleted`);

  const { page, errors } = await openLibrary(t, node, 3);
  const deletes: unknown[] = [];
  page.on('request', request => { if (request.url().endsWith('/api/models/delete')) deletes.push(request.postDataJSON()); });

  // Two chosen by their boxes: the bar says so and offers to delete both files' bytes.
  const [alpha, gamma, beta] = [byName.alpha, byName.gamma, byName.beta];
  await boxOf(page, alpha.model_id).click();
  await boxOf(page, gamma.model_id).click();
  assert.deepEqual((await chosenKeys(page)).sort(), [alpha.model_id, gamma.model_id].sort());
  assert.equal(await bulkCount(page), '2 models chosen');
  const betaBytes = (await stat(paths.beta)).size;
  const chosenBytes = (await stat(paths.alpha)).size + (await stat(paths.gamma)).size;
  const deleteButton = page.locator('#models-bulk [data-bulk-delete]');
  assert.equal((await deleteButton.innerText()).trim(), `Delete files… (${megabytes(chosenBytes)})`);

  // The question names how many and how much, and the keyboard starts on Cancel.
  await deleteButton.click();
  const dialog = page.locator('#modal[role="alertdialog"]');
  await dialog.waitFor();
  assert.equal((await dialog.locator('h3').innerText()).trim(), 'Delete 2 models?');
  assert.match(await dialog.innerText(), new RegExp(`Permanently delete the files of 2 models \\(${megabytes(chosenBytes).replace('.', '\\.')}\\) from this device\\?`));
  assert.doesNotMatch(await dialog.innerText(), /not in your models folder/, 'both chosen models are in the folder');
  assert.equal((await dialog.locator('[data-confirm="yes"]').innerText()).trim(), 'Delete 2 models');
  assert.ok(await dialog.locator('[data-confirm="no"]').evaluate(button => button === document.activeElement), 'Cancel has the keyboard');

  // Cancel deletes nothing and keeps the choice.
  await dialog.locator('[data-confirm="no"]').click();
  await page.waitForFunction(() => !document.getElementById('modal-backdrop').classList.contains('open'));
  assert.deepEqual(deletes, [], 'Cancel sends no delete');
  assert.deepEqual((await readdir(dir)).sort(), ['alpha.gguf', 'beta.gguf', 'gamma.gguf']);
  assert.deepEqual((await chosenKeys(page)).sort(), [alpha.model_id, gamma.model_id].sort());

  // Confirmed, it asks the node to delete those two, and only those.
  await deleteButton.click();
  await dialog.locator('[data-confirm="yes"]').click();
  await page.locator('#models-alert').filter({ hasText: 'Deleted 2 of 2 models from disk.' }).first().waitFor();
  assert.deepEqual(deletes.map(body => (body as { model_id: string }).model_id).sort(), [alpha.model_id, gamma.model_id].sort());
  assert.equal(deletes.length, 2);

  // On disk: the third file is where it was, byte for byte as large, and nothing outside the folder moved.
  assert.deepEqual(await readdir(dir), ['beta.gguf']);
  assert.equal((await stat(paths.beta)).size, betaBytes);
  assert.deepEqual((await readdir(root)).sort(), ['models', 'note.txt', 'outside.gguf']);
  assert.ok((await stat(outside)).isFile());

  // The node and the Library list only it, and nothing stays chosen.
  await stateWhen(node, s => s.seeded_models.length === 1);
  assert.deepEqual(node.facade.state().seeded_models.map(m => m.model_id), [beta.model_id]);
  await page.waitForFunction(key => {
    const rows = [...document.querySelectorAll<HTMLElement>('#models-tbody tr[data-key]')];
    return rows.length === 1 && rows[0].dataset.key === key;
  }, beta.model_id);
  assert.deepEqual(await chosenKeys(page), []);
  assert.equal(await page.locator('#models-bulk').isHidden(), true, 'the bar goes once nothing is chosen');
  assert.deepEqual(errors, []);
});

test('Ctrl and Shift clicks on rows choose as a file manager does', { skip: await absent('chromium') }, async t => {
  const { dir } = await modelsFolder();
  const node = await startNode(t, { ...ALONE, engines: [], models_dir: dir });
  await stateWhen(node, s => s.seeded_models.length === 3 && s.seeded_models.every(m => m.verified && !m.hashing));
  const { page, errors } = await openLibrary(t, node, 3);
  const [first, second, third] = await shownKeys(page);
  // A click on a row's name cell, which holds no control, with the modifiers given.
  // On macOS, Control+Click opens the context menu; Cmd+Click toggles row selection.
  const toggleKey: 'Meta' | 'Control' = process.platform === 'darwin' ? 'Meta' : 'Control';
  const clickRow = (key: string, modifiers: ('Meta' | 'Control' | 'Shift')[]) => rowOf(page, key).locator('td.name').click({ modifiers });

  // A plain click on a row only opens it; it chooses nothing.
  await clickRow(first, []);
  assert.deepEqual(await chosenKeys(page), []);
  assert.equal(await page.locator('#models-bulk').isHidden(), true);

  // Ctrl/Cmd chooses one row, and is where a Shift click counts from.
  await clickRow(first, [toggleKey]);
  assert.deepEqual(await chosenKeys(page), [first]);
  assert.equal(await bulkCount(page), '1 model chosen');
  // Shift chooses every row from there to here.
  await clickRow(third, ['Shift']);
  assert.deepEqual(await chosenKeys(page), [first, second, third]);
  assert.equal(await bulkCount(page), '3 models chosen');
  const all = page.locator('#models-head input[data-select-all]');
  assert.equal(await all.isChecked(), true, 'the header box is ticked when every row is chosen');
  // Ctrl/Cmd takes one away again, and that row becomes the anchor.
  await clickRow(second, [toggleKey]);
  assert.deepEqual(await chosenKeys(page), [first, third]);
  assert.equal(await all.isChecked(), false);
  assert.notEqual(await all.getAttribute('data-mixed'), null, 'the header box shows some are chosen');
  // Shift from the anchor (the second row) back to the first replaces the choice with that run.
  await clickRow(first, ['Shift']);
  assert.deepEqual(await chosenKeys(page), [first, second]);
  assert.equal(await bulkCount(page), '2 models chosen');
  // Ctrl/Cmd and Shift together add the run to what is chosen: from the anchor (still the second row) to the third.
  await clickRow(third, [toggleKey, 'Shift']);
  assert.deepEqual(await chosenKeys(page), [first, second, third]);
  // Clear chooses none.
  await page.locator('#models-bulk [data-bulk-clear]').click();
  assert.deepEqual(await chosenKeys(page), []);
  assert.equal(await page.locator('#models-bulk').isHidden(), true);
  assert.deepEqual(errors, []);
});

test('Public, Off and Set price change exactly the chosen models\' settings', { skip: await absent('chromium') }, async t => {
  const { dir, paths } = await modelsFolder();
  const engines = [];
  for (const name of NAMES) engines.push(await llamaServerOrStandIn(t, paths[name], { alias: name }));
  const node = await startNode(t, { ...ALONE, engines: engines.map(engine => engine.url), models_dir: dir, shared_models: [], model_base_prices: {} });
  const served = s => s.engines.flatMap(engine => engine.models);
  const state = await stateWhen(node, s => served(s).length === 3 && served(s).every(m => m.verified && !m.hashing));
  const idOf = Object.fromEntries(served(state).map(m => [m.name, m.model_id]));
  assert.deepEqual(Object.keys(idOf).sort(), NAMES);
  for (const model of served(state)) assert.equal(model.license.sharing, 'allowed', `${model.name} declares MIT, which allows sharing`);

  const { page, errors } = await openLibrary(t, node, 3);
  const settings = () => node.facade.state().settings;

  // Public on alpha and beta: both are offered, gamma stays private.
  await boxOf(page, idOf.alpha).click();
  await boxOf(page, idOf.beta).click();
  await page.locator('#models-bulk [data-bulk-share="public"]').click();
  await stateWhen(node, s => s.settings.shared_models.length === 2);
  assert.deepEqual([...settings().shared_models].sort(), ['alpha', 'beta']);
  assert.deepEqual(settings().public_override, [], 'a license that allows sharing needs no override');
  assert.deepEqual(settings().model_base_prices, {}, 'sharing sets no price');

  // Off on beta alone: beta is kept back, alpha stays shared.
  await page.locator('#models-bulk [data-bulk-clear]').click();
  await boxOf(page, idOf.beta).click();
  await page.locator('#models-bulk [data-bulk-share="off"]').click();
  await stateWhen(node, s => s.settings.shared_models.length === 1);
  assert.deepEqual(settings().shared_models, ['alpha']);

  // Set price on beta and gamma: 1 Swarm Point a million read and 3 written, in base units.
  await page.locator('#models-bulk [data-bulk-clear]').click();
  await boxOf(page, idOf.beta).click();
  await boxOf(page, idOf.gamma).click();
  await page.locator('#models-bulk [data-bulk-price]').click();
  const form = page.locator('#bulk-price-form');
  await form.waitFor();
  assert.equal((await page.locator('#modal h3').innerText()).trim(), 'Set the price of 2 models');
  await page.locator('#bulk-price-input').fill('1');
  await page.locator('#bulk-price-output').fill('3');
  await form.locator('button[type="submit"]').click();
  await stateWhen(node, s => Object.keys(s.settings.model_base_prices).length === 2);
  assert.deepEqual(settings().model_base_prices, { beta: { input: 10_000, output: 30_000 }, gamma: { input: 10_000, output: 30_000 } });
  assert.deepEqual(settings().shared_models, ['alpha'], 'pricing changes no sharing');
  // What a peer is asked follows: alpha keeps the price its size suggests.
  const priced = Object.fromEntries(served(node.facade.state()).map(m => [m.name, m]));
  assert.deepEqual(priced.alpha.price, priced.alpha.suggested_price);
  await page.locator('#models-alert').filter({ hasText: 'Price set on 2 models: 1 to read, 3 to write per million tokens.' }).first().waitFor();

  // Emptied, the same dialog takes both back to the suggested price, and alpha is untouched.
  await page.locator('#models-bulk [data-bulk-price]').click();
  await form.waitFor();
  await form.locator('button[type="submit"]').click();
  await stateWhen(node, s => Object.keys(s.settings.model_base_prices).length === 0);
  assert.deepEqual(settings().model_base_prices, {});
  assert.deepEqual(settings().shared_models, ['alpha']);
  assert.deepEqual(errors, []);
});
