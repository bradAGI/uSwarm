import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chmod, mkdir, writeFile } from 'node:fs/promises';
import { delimiter, join } from 'node:path';

import { findBinary } from '../../../src/server/system/find-binary.ts';
import { scratchDir } from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';

async function program(directory, name, mode = 0o755) {
  await mkdir(directory, { recursive: true });
  await writeFile(join(directory, name), '#!/bin/sh\n');
  await chmod(join(directory, name), mode);
  return join(directory, name);
}

const engine = { binary: 'engine', locations: { linux: ['~/apps/bin'], win32: ['%APPS%/Engine'] } };
async function scene() {
  const root = await scratchDir();
  const where = { platform: 'linux', env: { PATH: [join(root, 'empty'), join(root, 'path')].join(delimiter), APPS: join(root, 'apps') }, homeDir: join(root, 'home') };
  return { root, where };
}

// File modes decide what can be run only where there are any; the Windows test below covers Windows.
test('an engine\'s program is found on PATH first, then where its installer puts it, and only if it can be run', { skip: await absent('posix') }, async () => {
  const { root, where } = await scene();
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

// On Windows a file can always be run, so what makes one a program is its name: `<binary>.exe`.
test('on Windows an engine\'s program is its .exe, found on PATH first, then where its installer puts it', async () => {
  const { root, where } = await scene();
  const onWindows = { ...where, platform: 'win32' };
  assert.equal(await findBinary(engine, onWindows), null);

  // A file without the extension, and a directory with it, are not the program.
  await program(join(root, 'path'), 'engine');
  await mkdir(join(root, 'path/engine.exe/inside'), { recursive: true });
  assert.equal(await findBinary(engine, onWindows), null);

  const installed = await program(join(root, 'apps/Engine'), 'engine.exe');
  assert.equal(await findBinary(engine, onWindows), installed);
  const onPath = await program(join(root, 'empty'), 'engine.exe');
  assert.equal(await findBinary(engine, onWindows), onPath);
});
