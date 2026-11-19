// Drives the real desktop app: Electron, the real page, a real (tiny) model.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { _electron as electron } from 'playwright';

import { PUBLIC_DIRS, PUBLIC_FILES, resolvePublicFile } from '../../desktop/public-files.js';

const ROOT = fileURLToPath(new URL('../..', import.meta.url));
const MODEL = join(ROOT, 'tests/fixtures/stories260K.gguf');
const LOAD_TIMEOUT_MS = 180_000;

test('only the app\'s own files resolve, however the path is dressed up', () => {
  const resolve = pathname => resolvePublicFile('/app', `sidecar://app${pathname}`);
  assert.equal(resolve('/'), '/app/index.html');
  assert.equal(resolve('/lib/sha1.js'), '/app/lib/sha1.js');
  for (const hidden of ['/serve.py', '/package.json', '/tests/fixtures/stories260K.gguf', '/lib/', '/lib/../serve.py',
    '/vendor/../../etc/passwd', '/lib/%2e%2e/serve.py', '/../index.html/../serve.py', '/.git/config']) {
    assert.equal(resolve(hidden), null, `${hidden} must not be served`);
  }
});

test('the desktop app and the local server expose the same files', async () => {
  const server = await readFile(join(ROOT, 'serve.py'), 'utf8');
  const served = [...server.match(/^PUBLIC_FILES = \{(.*?)\}/ms)[1].matchAll(/: "\/(.+?)"/g)].map(m => m[1]);
  const dirs = [...server.match(/^PUBLIC_DIRS = \((.*?)\)/m)[1].matchAll(/"\/(.+?)"/g)].map(m => m[1]);
  assert.deepEqual([...new Set(served)].sort(), [...PUBLIC_FILES].sort());
  assert.deepEqual(dirs.sort(), [...PUBLIC_DIRS].sort());
});

test('the desktop app runs a model and answers a chat message', { timeout: 2 * LOAD_TIMEOUT_MS }, async () => {
  const profile = await mkdtemp(join(tmpdir(), 'sidecar-desktop-'));
  const app = await electron.launch({ args: [ROOT, `--user-data-dir=${profile}`] });
  try {
    const page = await app.firstWindow();
    await page.locator('#disclaimer-accept-btn').click();
    // Without cross-origin isolation the engine silently drops to one thread.
    assert.equal(await page.evaluate(() => crossOriginIsolated), true);
    assert.equal(await page.evaluate(() => fetch('/serve.py').then(r => r.status)), 404);

    await page.locator('#nav button[data-view="models"]').click();
    await page.locator('#gguf-file').setInputFiles(MODEL);
    await page.locator('#models-list [data-action="load"]').click();
    await page.locator('#dl-status.ok').waitFor({ timeout: LOAD_TIMEOUT_MS });

    await page.locator('#nav button[data-view="chat"]').click();
    await page.locator('#chat-max-tokens').fill('12');
    await page.locator('#chat-prompt').fill('Once upon a time');
    await page.locator('#chat-prompt').press('Enter');
    await page.waitForFunction(
      () => JSON.parse(localStorage.getItem('mt_chat_history') ?? '[]').some(m => m.role === 'assistant'),
      null, { timeout: LOAD_TIMEOUT_MS });
    const history = await page.evaluate(() => JSON.parse(localStorage.getItem('mt_chat_history')));
    assert.deepEqual(history.map(m => m.role), ['user', 'assistant']);
    assert.ok(history[1].content.length > 0);
  } finally {
    await app.close();
    await rm(profile, { recursive: true, force: true });
  }
});
