import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chmod, mkdir, writeFile } from 'node:fs/promises';
import { delimiter, join } from 'node:path';

import { findBinary } from '../../../src/server/system/find-binary.ts';
import { scratchDir } from '../../support/helpers.ts';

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
