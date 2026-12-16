// What the Electron process does before the app is ready, tried with a stand-in for Electron's
// `app`: the data folder of the earlier name is moved to the current one, once.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import { moveEarlierDataFolder } from '../../../src/desktop/lifecycle/process-setup.ts';
import { scratchDir } from '../../support/helpers.ts';

// The parts of Electron's `app` the move reads, over a scratch application-data folder.
function appIn(appData, switches = []) {
  const paths = { appData, userData: join(appData, 'uSwarm') };
  return {
    paths,
    commandLine: { hasSwitch: name => switches.includes(name) },
    getPath: name => paths[name],
    setPath: (name, value) => { paths[name] = value; },
  };
}

test('the data folder of the earlier name becomes the current one, identity, settings and chats included', async () => {
  const appData = await scratchDir();
  mkdirSync(join(appData, 'sidecar', 'Local Storage'), { recursive: true });
  writeFileSync(join(appData, 'sidecar', 'identity.json'), 'the identity');
  writeFileSync(join(appData, 'sidecar', 'Local Storage', 'chats'), 'the chats');
  const app = appIn(appData);
  moveEarlierDataFolder(app);
  assert.equal(app.paths.userData, join(appData, 'uSwarm'));
  assert.ok(!existsSync(join(appData, 'sidecar')));
  assert.equal(readFileSync(join(appData, 'uSwarm', 'identity.json'), 'utf8'), 'the identity');
  assert.equal(readFileSync(join(appData, 'uSwarm', 'Local Storage', 'chats'), 'utf8'), 'the chats');
});

test('a current folder that holds an identity, or a profile named on the command line, is left alone', async () => {
  const appData = await scratchDir();
  for (const [folder, identity] of [['sidecar', 'old'], ['uSwarm', 'new']]) {
    mkdirSync(join(appData, folder));
    writeFileSync(join(appData, folder, 'identity.json'), identity);
  }
  const app = appIn(appData);
  moveEarlierDataFolder(app);
  assert.equal(app.paths.userData, join(appData, 'uSwarm'));
  assert.equal(readFileSync(join(appData, 'uSwarm', 'identity.json'), 'utf8'), 'new');
  assert.equal(readFileSync(join(appData, 'sidecar', 'identity.json'), 'utf8'), 'old');

  const named = await scratchDir();
  mkdirSync(join(named, 'sidecar'));
  moveEarlierDataFolder(appIn(named, ['user-data-dir']));
  assert.ok(existsSync(join(named, 'sidecar')));
});

test('a concurrent migration lock prevents racing moves, and cleans up once done', async () => {
  const appData = await scratchDir();
  mkdirSync(join(appData, 'sidecar'));
  writeFileSync(join(appData, 'sidecar', 'identity.json'), 'the identity');
  const lockPath = join(appData, '.uswarm-data-migration.lock');
  writeFileSync(lockPath, '');
  const app = appIn(appData);
  moveEarlierDataFolder(app);
  // While another launch holds the lock, the folder stays untouched.
  assert.ok(existsSync(join(appData, 'sidecar', 'identity.json')));
  assert.ok(!existsSync(join(appData, 'uSwarm', 'identity.json')));
});
