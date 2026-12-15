// What can be said of the installer without running it. Running it for real, in containers
// and in a scratch home, is `npm run test:install`.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { readdirSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { promisify } from 'node:util';

import { ROOT } from '../support/helpers.ts';

const INSTALLER = join(ROOT, 'scripts/install.sh');

test('the installer parses as POSIX shell', async () => {
  await promisify(execFile)('sh', ['-n', INSTALLER]);
});

test('the installer copies everything the packaged desktop app ships of the node', async () => {
  const script = await readFile(INSTALLER, 'utf8');
  // What app_files says for a tree laid out under src/ (its first answer; the second is for
  // releases from before src/).
  const installed = script.match(/^app_files\(\) \{\n[^\n]*\n {4}say "(.*)"$/m)[1].split(' ');
  const { build } = JSON.parse(await readFile(join(ROOT, 'package.json'), 'utf8'));
  // The desktop shell and its icons are the only parts a headless node does without; src/ ships
  // whole in the app, so each of its folders but src/desktop must be installed.
  const shipped = build.files.map(pattern => pattern.replace(/\/\*\*$/, '')).filter(file => !file.startsWith('build/'))
    .flatMap(file => (file === 'src' ? readdirSync(join(ROOT, 'src')).filter(dir => dir !== 'desktop').map(dir => `src/${dir}`) : [file]));
  assert.deepEqual(shipped.filter(file => !installed.includes(file)), []);
  assert.ok(installed.includes('package.json') && installed.includes('package-lock.json'));
  assert.ok(!installed.includes('src/desktop'), 'the desktop shell stays behind');
});
