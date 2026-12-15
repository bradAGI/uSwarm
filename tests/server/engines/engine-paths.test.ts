// Where on this machine a file an engine names lies (src/server/engines/engine-paths.ts): an engine in a
// container names its files by paths inside it, which the owner maps to folders here. Real
// folders, files and links; nothing outside a mapped folder is ever handed out.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdir, realpath, symlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { hostFileAllowed, hostPathOf, isEngineFolders } from '../../../src/server/engines/engine-paths.ts';
import { scratchDir } from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';

// A host folder of models, a file beside it that no mapping covers, and a link inside it to that file.
async function folders() {
  const root = await realpath(await scratchDir());
  const models = join(root, 'data', 'models', 'rad');
  await mkdir(join(models, 'flash'), { recursive: true });
  await mkdir(join(root, 'other'), { recursive: true });
  await writeFile(join(models, 'flash', 'flash.rad'), 'weights');
  await writeFile(join(models, 'top.rad'), 'weights');
  await writeFile(join(root, 'other', 'secret.rad'), 'not the engine\'s');
  await symlink(join(root, 'other', 'secret.rad'), join(models, 'escape.rad'));
  await symlink(join(models, 'flash', 'flash.rad'), join(models, 'inside.rad'));
  return { root, models };
}

test('a path under a mapped folder is that file in the folder the owner named, through its links', { skip: await absent('symlinks') }, async () => {
  const { root, models } = await folders();
  const mapping = { '/models': models };
  assert.equal(await hostPathOf('/models/flash/flash.rad', mapping, false), join(models, 'flash', 'flash.rad'));
  assert.equal(await hostPathOf('/models/top.rad', mapping, true), join(models, 'top.rad'));
  // A link that stays in the folder is followed to the file it names.
  assert.equal(await hostPathOf('/models/inside.rad', mapping, false), join(models, 'flash', 'flash.rad'));
  // The longest mapped folder that holds the path decides.
  assert.equal(await hostPathOf('/models/flash/flash.rad', { '/models': join(root, 'other'), '/models/flash': join(models, 'flash') }, false), join(models, 'flash', 'flash.rad'));
  // A folder mapped from the engine's root takes every path.
  assert.equal(await hostPathOf('/flash/flash.rad', { '/': models }, false), join(models, 'flash', 'flash.rad'));
  // A file that is not there is nothing to read.
  assert.equal(await hostPathOf('/models/gone.rad', mapping, true), null);
});

test('nothing outside a mapped folder is handed out, however the path or a link inside it tries to leave', { skip: await absent('symlinks') }, async () => {
  const { root, models } = await folders();
  const mapping = { '/models': models };
  for (const path of ['/models/../other/secret.rad', '/models/flash/../../../other/secret.rad', '/models/escape.rad', '/models/./../other/secret.rad']) {
    assert.equal(await hostPathOf(path, mapping, true), null, path);
  }
  // A mapped folder that is itself a link is where it leads, and its files are still inside it.
  await symlink(models, join(root, 'linked'));
  assert.equal(await hostPathOf('/models/top.rad', { '/models': join(root, 'linked') }, false), join(models, 'top.rad'));
});

test('a path no mapping covers is refused once folders are mapped, and read as it is only from an unmapped local engine', { skip: await absent('symlinks') }, async () => {
  const { root, models } = await folders();
  const here = join(root, 'other', 'secret.rad');
  // Once an engine has mapped folders (e.g. a container on loopback), paths outside them are refused.
  assert.equal(await hostPathOf(here, { '/models': models }, true), null);
  assert.equal(await hostPathOf(here, { '/models': models }, false), null);
  assert.equal(await hostPathOf('/models2/top.rad', { '/models': models }, true), null);
  assert.equal(await hostPathOf('/models2/top.rad', { '/models': models }, false), null);
  // An unmapped engine on this machine reads its host paths as named.
  assert.equal(await hostPathOf(here, {}, true), here);
  assert.equal(await hostPathOf(here, {}, false), null);
  // Sibling-file containment follows symlinks against mapped folders.
  assert.equal(await hostFileAllowed(join(models, 'inside.rad'), { '/models': models }, true), true);
  assert.equal(await hostFileAllowed(join(models, 'escape.rad'), { '/models': models }, true), false);
  assert.equal(await hostFileAllowed(here, { '/models': models }, true), false);
  assert.equal(await hostFileAllowed(here, {}, true), true);
  assert.equal(await hostFileAllowed(here, {}, false), false);
  // What is no absolute path is nothing to read, wherever the engine is.
  for (const path of ['models/top.rad', '', null, 42, ['/models/top.rad'], '/models/top.rad\0x']) {
    assert.equal(await hostPathOf(path, { '/models': models }, true), null, JSON.stringify(path));
  }
});

// A folder on this machine, written as this platform writes one: `/data` here is `C:\data` on Windows.
const here = (path: string) => (process.platform === 'win32' && path.startsWith('/') ? `C:${path.replaceAll('/', '\\')}` : path);

test('an engine\'s folders are at most a few, each absolute and written plainly on both sides', () => {
  for (const good of [{}, { '/models': here('/data/models/rad'), '/': here('/srv') }]) assert.equal(isEngineFolders(good), true, JSON.stringify(good));
  const many = Object.fromEntries(Array.from({ length: 9 }, (_, i) => [`/m${i}`, here(`/data/${i}`)]));
  for (const bad of [
    null, [], 'x', { models: here('/data') }, { '/models': 'data' }, { '/models/': here('/data') }, { '/models': here('/data/') }, { '/models//rad': here('/data') },
    { '/models/../etc': here('/data') }, { '/models': here('/data/./rad') }, { '/models': 7 }, { '/models': here(`/${'x'.repeat(4096)}`) }, many, { '/a\0': here('/b') },
  ]) assert.equal(isEngineFolders(bad), false, JSON.stringify(bad));
});
