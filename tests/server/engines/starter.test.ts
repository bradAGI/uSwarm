// The starter on a machine where no Ollama answers: what it finds, what it refuses, and
// what the page offers. The paths that need a running Ollama are in tests/docker/starter/.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { chmod, mkdir, readFile, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { delimiter, join } from 'node:path';
import { promisify } from 'node:util';

import { _electron as electron } from 'playwright';

import { termsOf } from '../../../src/server/models/license-terms.ts';
import { OLLAMA, PERMISSIVE_LICENSES, STARTER_MODELS } from '../../../src/server/engines/starter-data.ts';
import { findBinary, offeredModels } from '../../../src/server/engines/starter.ts';
import { startApp } from '../../../src/server/app.ts';
import { ROOT, freePort, request, scratchDir } from '../../support/helpers.ts';

const TIMEOUT_MS = 120_000;
const ALONE = { nostr_relays: [], iroh_relays: [] };
const HERE = { platform: process.platform, env: process.env, homeDir: homedir() };
// Whether this machine has Ollama decides which of the two offers it can show.
const ollamaPath = await findBinary(OLLAMA, HERE);

// A node whose starter looks for Ollama at an address where nothing listens.
async function startNodeWithoutOllama(t) {
  const dataDir = await scratchDir();
  const ollamaUrl = `http://127.0.0.1:${await freePort()}/v1`;
  const node = await startApp({ dataDir, port: 0, settings: ALONE, ollamaUrl });
  t.after(() => node.close());
  return { node, dataDir, ollamaUrl };
}

async function program(directory, name, mode = 0o755) {
  await mkdir(directory, { recursive: true });
  await writeFile(join(directory, name), '#!/bin/sh\n');
  await chmod(join(directory, name), mode);
  return join(directory, name);
}

test('an engine\'s program is found on PATH first, then where its installer puts it, and only if it can be run', async () => {
  const root = await scratchDir();
  const engine = { binary: 'engine', locations: { linux: ['~/apps/bin'], win32: ['%APPS%/Engine'] } };
  const where = { platform: 'linux', env: { PATH: [join(root, 'empty'), join(root, 'path')].join(delimiter), APPS: join(root, 'apps') }, homeDir: join(root, 'home') };
  assert.equal(await findBinary(engine, where), null);

  // A file that cannot be run and a directory of that name are not the program.
  await program(join(root, 'path'), 'engine', 0o644);
  await mkdir(join(root, 'home/apps/bin/engine'), { recursive: true });
  assert.equal(await findBinary(engine, where), null);

  const windows = await program(join(root, 'apps/Engine'), 'engine.exe');
  assert.equal(await findBinary(engine, { ...where, platform: 'win32' }), windows);
  assert.equal(await findBinary(engine, { ...where, platform: 'darwin' }), null);

  await chmod(join(root, 'path/engine'), 0o755);
  assert.equal(await findBinary(engine, where), join(root, 'path/engine'));
});

test('every starter model is under a license that lets anyone serve it, and nothing else is ever offered', () => {
  assert.deepEqual(offeredModels().map(model => model.name), STARTER_MODELS.map(model => model.name));
  for (const model of offeredModels()) {
    const terms = termsOf({ id: STARTER_MODELS.find(listed => listed.name === model.name).license });
    assert.deepEqual([terms.paid_serving, terms.sharing, terms.license], ['allowed', 'allowed', model.license], model.name);
    assert.ok(PERMISSIVE_LICENSES.includes(model.license), model.name);
    assert.ok(Number.isInteger(model.size_bytes) && model.size_bytes > 0, model.name);
    assert.ok(URL.canParse(model.source_url) && !Number.isNaN(Date.parse(model.verified_on)), model.name);
  }
  // Licenses with use restrictions, a research-only license, one nobody has read, and none at all: the name decides nothing.
  const restricted = ['gemma', 'llama3.2', 'qwen-research', 'no-such-license', undefined].map(license => ({ name: 'smollm2:135m', license }));
  assert.deepEqual(offeredModels(restricted as any), []);
});

test('with no Ollama answering, the node says what is installed and refuses what it cannot do', { timeout: TIMEOUT_MS }, async t => {
  const { node, dataDir, ollamaUrl } = await startNodeWithoutOllama(t);

  const { status, body } = await request(node, 'GET', '/api/starter');
  assert.equal(status, 200);
  // The command is offered only where the program it begins with exists.
  const install = OLLAMA.install_command[process.platform];
  const installCommand = install && await findBinary(install.needs, HERE) ? install.command : null;
  assert.deepEqual(body.ollama, {
    engine_url: ollamaUrl, running: false, version: null, path: ollamaPath, started_here: false,
    download_url: OLLAMA.download_url[process.platform], install_command: installCommand,
  });
  assert.equal(body.pull, null);
  assert.deepEqual(body.models.map(model => [model.name, model.size_bytes, model.pulled]), STARTER_MODELS.map(model => [model.name, model.size_bytes, false]));
  // The test suite itself needs llama-server on PATH, so the starter must have seen it.
  const { stdout } = await promisify(execFile)('sh', ['-c', 'command -v llama-server']);
  assert.equal(body.other_engines.find(engine => engine.name === 'llama-server').path, stdout.trim());

  const refused = async (path, payload, headers?) => {
    const reply = await request(node, 'POST', path, payload, headers);
    return reply.status;
  };
  assert.equal(await refused('/api/starter/pull', { model: 'not-a-starter-model' }), 400);
  assert.equal(await refused('/api/starter/pull', {}), 400);
  assert.equal(await refused('/api/starter/pull', { model: STARTER_MODELS[0].name, share: 'yes' }), 400);
  // Ollama cannot be reached: an ordinary error, not a stream that never says so.
  assert.equal(await refused('/api/starter/pull', { model: STARTER_MODELS[0].name }), 502);
  assert.equal(await refused('/api/starter/cancel', {}), 409);
  // Another website can post a form, but not JSON.
  assert.equal(await refused('/api/starter/start', {}, { 'Content-Type': 'text/plain' }), 415);
  assert.equal(await refused('/api/starter/cancel', {}, { 'Content-Type': 'text/plain' }), 415);

  assert.equal((await request(node, 'GET', '/api/starter')).body.pull, null);
  assert.deepEqual(JSON.parse(await readFile(join(dataDir, 'settings.json'), 'utf8')).engines, []);
});

test('starting Ollama is refused where it is not installed', { timeout: TIMEOUT_MS, skip: ollamaPath !== null && `Ollama is installed at ${ollamaPath}` }, async t => {
  const { node } = await startNodeWithoutOllama(t);
  const reply = await request(node, 'POST', '/api/starter/start', {});
  assert.equal(reply.status, 409);
  assert.equal((await request(node, 'GET', '/api/starter')).body.ollama.started_here, false);
});

test('the page of a node with no model offers P2P/HF pull and open engines without encouraging Ollama', { timeout: TIMEOUT_MS }, async t => {
  const { node } = await startNodeWithoutOllama(t);
  const app = await electron.launch({ args: [join(ROOT, 'tests/support/page-window.ts'), node.url] });
  t.after(() => app.close());
  const page = await app.firstWindow();
  await page.locator('#disclaimer-accept-btn').click();
  const skip = page.locator('#welcome-skip-btn');
  if (await skip.isVisible()) await skip.click();
  await page.locator('#nav [data-filter="local"]').click();

  await page.locator('#starter-pull-hf').waitFor();
  await page.locator('#models-empty', { hasText: 'llama-server' }).waitFor();
  assert.equal(await page.locator('#starter-download').count(), 0);
  assert.equal(await page.locator('#starter-start').count(), 0);
  assert.equal(await page.locator('[data-starter-pull]').count(), 0);
  const text = await page.locator('#models-empty').innerText();
  assert.doesNotMatch(text, /ollama/i);
  assert.match(text, /llama-server/i);
});
