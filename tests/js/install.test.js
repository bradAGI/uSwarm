// What can be said of the installer without running it. Running it for real, in containers
// and in a scratch home, is `npm run test:install`.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { promisify } from 'node:util';

import { ROOT } from './helpers.js';

const INSTALLER = join(ROOT, 'scripts/install.sh');

test('the installer parses as POSIX shell', async () => {
  await promisify(execFile)('sh', ['-n', INSTALLER]);
});

test('the installer copies everything the packaged desktop app ships of the node', async () => {
  const script = await readFile(INSTALLER, 'utf8');
  const installed = script.match(/^APP_FILES="(.*)"$/m)[1].split(' ');
  const { build } = JSON.parse(await readFile(join(ROOT, 'package.json'), 'utf8'));
  // The desktop shell and its icons are the only parts a headless node does without.
  const shipped = build.files.map(pattern => pattern.replace(/\/\*\*$/, '')).filter(file => file !== 'desktop' && !file.startsWith('build/'));
  assert.deepEqual(shipped.filter(file => !installed.includes(file)), []);
  assert.ok(installed.includes('package.json') && installed.includes('package-lock.json'));
});
