// The desktop app's icons: every file the app and electron-builder use is there, the right
// size, packaged, and named as each platform expects.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { APP_ROOT, APP_USER_MODEL_ID, ICON } from '../../src/desktop/lifecycle/environment.ts';

const pkg = JSON.parse(readFileSync(join(APP_ROOT, 'package.json'), 'utf8'));
const pngSize = file => {
  const bytes = readFileSync(join(APP_ROOT, file));
  assert.equal(bytes.subarray(1, 4).toString(), 'PNG', `${file} is a PNG`);
  return [bytes.readUInt32BE(16), bytes.readUInt32BE(20)];
};
// The sizes an .ico holds, from its directory (0 stands for 256).
const icoSizes = file => {
  const bytes = readFileSync(join(APP_ROOT, file));
  assert.deepEqual([bytes.readUInt16LE(0), bytes.readUInt16LE(2)], [0, 1], `${file} is an icon file`);
  return Array.from({ length: bytes.readUInt16LE(4) }, (_, i) => bytes[6 + 16 * i] || 256);
};
// Whether electron-builder's `files` take `file`, for the patterns package.json uses.
const packaged = file => pkg.build.files.some(pattern => new RegExp(`^${pattern.replace(/\*\*/g, '.+').replace(/(?<!\.)\*/g, '[^/]*')}$`).test(file));

test('the app icon is a 1024 px square that electron-builder makes every platform\'s icon from', () => {
  assert.equal(ICON, join(APP_ROOT, 'build/icon.png'));
  assert.deepEqual(pngSize('build/icon.png'), [1024, 1024]);
  for (const platform of ['mac', 'win', 'linux']) assert.equal(pkg.build[platform].icon, 'build/icon.png', platform);
  assert.ok(packaged('build/icon.png'), 'the window and notifications load it from the package');
});

test('each platform\'s tray icon is there, at the sizes it takes, and packaged', () => {
  assert.deepEqual([pngSize('build/trayTemplate.png'), pngSize('build/trayTemplate@2x.png')], [[18, 18], [36, 36]], 'macOS: one template at 1x and 2x');
  assert.deepEqual([pngSize('build/tray.png'), pngSize('build/tray@2x.png')], [[32, 32], [64, 64]], 'Linux: 1x and 2x');
  assert.deepEqual(icoSizes('build/tray.ico'), [16, 20, 24, 32, 40, 48, 64, 256], 'Windows: a size for each display scale');
  for (const file of ['build/trayTemplate.png', 'build/trayTemplate@2x.png', 'build/tray.png', 'build/tray@2x.png', 'build/tray.ico']) assert.ok(packaged(file), file);
});

test('Windows knows the app by the id electron-builder gives it', () => {
  assert.equal(APP_USER_MODEL_ID, pkg.build.appId);
});
