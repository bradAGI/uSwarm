import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { readdir, readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';
import test from 'node:test';

import { chromium } from 'playwright';

import {
  bundlePathOf,
  checkAndDownloadMacUpdate,
  compareVersions,
  isAllowedReleaseUrl,
  parseMacFeed,
} from '../../src/desktop/updates/mac-updater.ts';
import { ALONE, scratchDir, startNode } from '../support/helpers.ts';
import { absent } from '../support/requirements.ts';

const sha512Base64 = buf => createHash('sha512').update(buf).digest('base64');

async function startMockReleaseServer(t, handlers) {
  const server = createServer((req, res) => {
    const fn = handlers[req.url];
    if (!fn) {
      res.writeHead(404).end('not found');
      return;
    }
    fn(req, res);
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => new Promise(resolve => server.close(resolve)));
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
}

test('compareVersions compares semver, v-prefixes, and prereleases', () => {
  assert.equal(compareVersions('3.1.0', '3.1.0'), 0);
  assert.equal(compareVersions('v3.1.0', '3.1.0'), 0);
  assert.ok(compareVersions('3.2.0', '3.1.0') > 0);
  assert.ok(compareVersions('3.1.1', '3.1.0') > 0);
  assert.ok(compareVersions('4.0.0', '3.9.9') > 0);
  assert.ok(compareVersions('3.1.0', '3.2.0') < 0);
  assert.ok(compareVersions('3.2.0', '3.2.0-rc.1') > 0);
  assert.ok(compareVersions('3.2.0-rc.2', '3.2.0-rc.1') > 0);
  assert.equal(compareVersions('not-a-version', '3.1.0'), 0);
});

test('isAllowedReleaseUrl enforces HTTPS and trusted GitHub hosts', () => {
  const base = 'https://github.com';
  assert.equal(isAllowedReleaseUrl('https://github.com/bradAGI/uswarm/releases/latest/download/latest-mac.yml', base), true);
  assert.equal(isAllowedReleaseUrl('https://objects.githubusercontent.com/github-production-release-asset-2e65be/asset.zip', base), true);
  assert.equal(isAllowedReleaseUrl('https://release-assets.githubusercontent.com/sidecar.zip', base), true);
  assert.equal(isAllowedReleaseUrl('http://github.com/bradAGI/uswarm/releases/latest/download/latest-mac.yml', base), false);
  assert.equal(isAllowedReleaseUrl('https://evil.example/Sidecar.zip', base), false);
  assert.equal(isAllowedReleaseUrl('file:///etc/passwd', base), false);
  assert.equal(isAllowedReleaseUrl('http://127.0.0.1:4567/latest-mac.yml', 'http://127.0.0.1:4567', false), false);
  assert.equal(isAllowedReleaseUrl('http://127.0.0.1:4567/latest-mac.yml', 'http://127.0.0.1:4567', true), true);
});

test('bundlePathOf extracts .app bundle path safely', () => {
  assert.equal(bundlePathOf('/Applications/Sidecar.app/Contents/MacOS/Sidecar'), '/Applications/Sidecar.app');
  assert.equal(bundlePathOf('/Users/alice/Apps/Sidecar.app/Contents/MacOS/Sidecar'), '/Users/alice/Apps/Sidecar.app');
  assert.equal(bundlePathOf('/usr/local/bin/node'), null);
  assert.equal(bundlePathOf(null), null);
});

test('parseMacFeed picks matching architecture zip and rejects unsafe entries', () => {
  const armSha = sha512Base64(Buffer.from('arm64-zip'));
  const x64Sha = sha512Base64(Buffer.from('x64-zip'));
  const feed = [
    'version: 3.2.0',
    'files:',
    '  - url: Sidecar-3.2.0-arm64-mac.zip',
    `    sha512: ${armSha}`,
    '    size: 9',
    '  - url: Sidecar-3.2.0-x64-mac.zip',
    `    sha512: ${x64Sha}`,
    '    size: 7',
    '  - url: Sidecar-3.2.0-arm64.dmg',
    `    sha512: ${armSha}`,
    '    size: 9',
  ].join('\n');

  assert.deepEqual(parseMacFeed(feed, 'arm64'), {
    version: '3.2.0',
    file: 'Sidecar-3.2.0-arm64-mac.zip',
    sha512: armSha,
    size: 9,
  });
  assert.deepEqual(parseMacFeed(feed, 'x64'), {
    version: '3.2.0',
    file: 'Sidecar-3.2.0-x64-mac.zip',
    sha512: x64Sha,
    size: 7,
  });

  const traversalFeed = [
    'version: 3.2.0',
    'files:',
    '  - url: ../evil-arm64.zip',
    `    sha512: ${armSha}`,
  ].join('\n');
  assert.throws(() => parseMacFeed(traversalFeed, 'arm64'), /No matching macOS arm64 zip asset/);

  const badShaFeed = [
    'version: 3.2.0',
    'files:',
    '  - url: Sidecar-3.2.0-arm64-mac.zip',
    '    sha512: not-a-sha512',
  ].join('\n');
  assert.throws(() => parseMacFeed(badShaFeed, 'arm64'), /No matching macOS arm64 zip asset/);
});

test('checkAndDownloadMacUpdate downloads, verifies SHA-512, caches, and rejects tampered assets', async t => {
  const payload = Buffer.from('PK\x03\x04fake-sidecar-release-zip-payload-1234567890');
  const digest = sha512Base64(payload);
  let assetHits = 0;
  let tamper = false;
  let redirectEvil = false;

  const feedYaml = [
    'version: 3.2.0',
    'files:',
    '  - url: Sidecar-3.2.0-arm64-mac.zip',
    `    sha512: ${digest}`,
    `    size: ${payload.length}`,
  ].join('\n');

  const feedBase = await startMockReleaseServer(t, {
    '/latest-mac.yml': (_req, res) => {
      res.writeHead(200, { 'Content-Type': 'text/yaml' }).end(feedYaml);
    },
    '/Sidecar-3.2.0-arm64-mac.zip': (_req, res) => {
      assetHits++;
      if (redirectEvil) {
        res.writeHead(302, { Location: 'https://evil.example/Sidecar.zip' }).end();
        return;
      }
      const body = tamper ? Buffer.from('X'.repeat(payload.length)) : payload;
      res.writeHead(200, { 'Content-Length': String(body.length) }).end(body);
    },
  });

  const cacheDir = join(await scratchDir(), 'updates');

  // Already up to date: does not download.
  const same = await checkAndDownloadMacUpdate({ currentVersion: '3.2.0', arch: 'arm64', feedBase, cacheDir });
  assert.deepEqual(same, { available: false, version: '3.2.0' });
  assert.equal(assetHits, 0);

  // Newer release: downloads, emits lifecycle callbacks, verifies SHA-512.
  const events = [];
  const downloaded = await checkAndDownloadMacUpdate({
    currentVersion: '3.1.0',
    arch: 'arm64',
    feedBase,
    cacheDir,
    onChecking: () => events.push('checking'),
    onDownloading: version => events.push(`downloading:${version}`),
    onProgress: pct => events.push(`progress:${pct}`),
  });
  assert.equal(downloaded.available, true);
  assert.equal(downloaded.version, '3.2.0');
  assert.equal(downloaded.sha512, digest);
  assert.deepEqual(await readFile(downloaded.zipPath), payload);
  assert.equal(assetHits, 1);
  assert.ok(events.includes('checking'));
  assert.ok(events.includes('downloading:3.2.0'));
  assert.ok(events.includes('progress:100'));

  // Second check reuses verified cached zip without re-downloading.
  const cached = await checkAndDownloadMacUpdate({ currentVersion: '3.1.0', arch: 'arm64', feedBase, cacheDir });
  assert.equal(cached.available, true);
  assert.equal(cached.zipPath, downloaded.zipPath);
  assert.equal(assetHits, 1);

  // Tampered payload in a fresh cache directory fails SHA-512 check and leaves no partial/corrupt files.
  tamper = true;
  const freshCache = join(await scratchDir(), 'updates-tamper');
  await assert.rejects(
    checkAndDownloadMacUpdate({ currentVersion: '3.1.0', arch: 'arm64', feedBase, cacheDir: freshCache }),
    /SHA-512 verification failed/,
  );
  assert.deepEqual(await readdir(freshCache), []);

  // Redirect to untrusted host is refused.
  tamper = false;
  redirectEvil = true;
  await assert.rejects(
    checkAndDownloadMacUpdate({ currentVersion: '3.1.0', arch: 'arm64', feedBase, cacheDir: freshCache }),
    /Refused update redirect to untrusted host/,
  );
});

test('POST /api/updates/check and /api/updates/install validate shell state and invoke callbacks', async t => {
  const post = (url, path) => fetch(`${url}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: '{}',
  });

  // Standalone CLI node (no desktop shell): both routes return 409.
  const standalone = await startNode(t, ALONE);
  assert.equal((await post(standalone.url, '/api/updates/check')).status, 409);
  assert.equal((await post(standalone.url, '/api/updates/install')).status, 409);

  // Desktop node with mock shell.
  let updateState = { status: 'disabled', version: null };
  let checked = 0;
  let installed = 0;
  const shell = {
    version: '3.1.0',
    idleSeconds: () => 0,
    onBattery: () => false,
    updates: () => updateState,
    checkForUpdates: () => {
      checked++;
      updateState = { status: 'checking', version: null };
    },
    installUpdate: () => {
      installed++;
    },
  };
  const desktop = await startNode(t, ALONE, undefined, { shell });

  // Disabled (source run) refuses check.
  assert.equal((await post(desktop.url, '/api/updates/check')).status, 409);
  assert.equal(checked, 0);

  // Idle allows check, refuses install until ready.
  updateState = { status: 'idle', version: null };
  const checkRes = await post(desktop.url, '/api/updates/check');
  assert.equal(checkRes.status, 200);
  const checkState = await checkRes.json();
  assert.equal(checked, 1);
  assert.deepEqual(checkState.shell.updates, { status: 'checking', version: null });
  assert.equal((await post(desktop.url, '/api/updates/install')).status, 409);
  assert.equal(installed, 0);

  // Ready allows install.
  updateState = { status: 'ready', version: '3.2.0' };
  const installRes = await post(desktop.url, '/api/updates/install');
  assert.equal(installRes.status, 200);
  assert.deepEqual(await installRes.json(), { ok: true });
  assert.equal(installed, 1);

  // Turning auto_update on triggers an immediate update check.
  const disableRes = await fetch(`${desktop.url}/api/settings`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ auto_update: false }),
  });
  assert.equal(disableRes.status, 200);
  const before = checked;
  const enableRes = await fetch(`${desktop.url}/api/settings`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ auto_update: true }),
  });
  assert.equal(enableRes.status, 200);
  assert.equal(checked, before + 1);
});

test('UI prominently surfaces ready updates via top banner, toolbar CTA, and status bar', { skip: await absent('chromium') }, async t => {
  let installed = 0;
  const shell = {
    version: '3.1.0',
    idleSeconds: () => 0,
    onBattery: () => false,
    updates: () => ({ status: 'ready', version: '3.2.0' }),
    checkForUpdates: () => {},
    installUpdate: () => { installed++; },
  };
  const node = await startNode(t, { ...ALONE, nickname: 'Tester' }, undefined, { shell });
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1240, height: 860 } });
  await page.goto(node.url);
  await page.locator('#update-banner').waitFor({ state: 'visible' });
  const ack = page.locator('#disclaimer-accept-btn');
  if (await ack.isVisible()) await ack.click();
  const skip = page.locator('#welcome-skip-btn');
  if (await skip.isVisible()) await skip.click();

  assert.equal(await page.locator('#update-banner-title').textContent(), 'µSwarm v3.2.0 is ready to install');
  assert.equal(await page.locator('#update-banner-notes').getAttribute('href'), 'https://github.com/bradAGI/uswarm/releases/tag/v3.2.0');
  assert.equal(await page.locator('#toolbar-update').isVisible(), true);
  assert.equal(await page.locator('#toolbar-update').textContent(), '↻ Update to v3.2.0');
  assert.equal(await page.locator('#update-status').isVisible(), true);
  assert.equal(await page.locator('#update-status').textContent(), '↻ Update ready: v3.2.0');

  // Dismissing the banner keeps the toolbar CTA and status-bar pill visible.
  await page.locator('#update-banner-later').click();
  await page.locator('#update-banner').waitFor({ state: 'hidden' });
  assert.equal(await page.locator('#toolbar-update').isVisible(), true);
  assert.equal(await page.locator('#update-status').isVisible(), true);

  // Clicking the toolbar CTA triggers installation.
  await Promise.all([
    page.waitForResponse(res => res.url().endsWith('/api/updates/install') && res.status() === 200),
    page.locator('#toolbar-update').click(),
  ]);
  assert.equal(installed, 1);
});

test('4-screen onboarding steps through Welcome, How Sidecar Works, Engine & First Model, and Preferences & Privacy', { skip: await absent('chromium') }, async t => {
  const shell = {
    version: '3.1.0',
    canStartAtLogin: true,
    idleSeconds: () => 0,
    onBattery: () => false,
    updates: () => ({ status: 'idle', version: null }),
    checkForUpdates: () => {},
    installUpdate: () => {},
  };
  const node = await startNode(t, { ...ALONE, iroh_relays: ['https://relay.example.com'], nickname: 'Onboarder' }, undefined, { shell });
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1240, height: 860 } });
  await page.goto(node.url);
  await page.locator('#nav button').first().waitFor();

  // Step 1: Welcome
  await page.locator('#disclaimer-accept-btn').waitFor({ state: 'visible' });
  await page.locator('#disclaimer-accept-btn').click();

  // Step 2: How µSwarm works (swarm ratio, verified open-weight seeding, shielded GPU pooling)
  await page.locator('#welcome-how-pillars').waitFor({ state: 'visible' });
  const howText = await page.locator('#welcome-how-pillars').textContent();
  assert.match(howText, /Free swarm ratio/);
  assert.match(howText, /Verified open-weight seeding/);
  assert.match(howText, /Shielded GPU pooling/);
  await page.locator('#welcome-how-next-btn').click();

  // Step 3: Engine & first model
  await page.locator('#welcome-engine').waitFor({ state: 'visible' });
  assert.match(await page.locator('#welcome-engine').textContent(), /llama-server/);
  assert.equal(await page.locator('#welcome-model-name').textContent(), 'Qwen3-4B');
  await page.locator('#welcome-next-btn').click();

  // Step 4: Preferences & privacy (desktop shell exposes login + auto-update + seeding toggles)
  await page.locator('#welcome-toggles').waitFor({ state: 'visible' });
  await page.locator('label[for="w-seed-files"]').waitFor({ state: 'visible' });
  await page.locator('label[for="w-privacy-relay"]').click();
  await page.locator('label[for="w-share-new"]').click();
  await page.locator('label[for="w-auto-update"]').click();
  await Promise.all([
    page.waitForResponse(res => res.url().endsWith('/api/settings') && res.request().method() === 'PUT' && res.status() === 200),
    page.locator('#welcome-finish-btn').click(),
  ]);
  await page.locator('#welcome-screen').waitFor({ state: 'hidden' });

  const saved = (await (await fetch(`${node.url}/api/state`)).json()).settings;
  assert.equal(saved.privacy_relay_only, true);
  assert.equal(saved.share_new_models, true);
  assert.equal(saved.auto_update, true);
});
