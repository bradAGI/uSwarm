import assert from 'node:assert/strict';
import { execFile as execFileCb } from 'node:child_process';
import { createHash, generateKeyPairSync } from 'node:crypto';
import { once } from 'node:events';
import { chmod, mkdir, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';
import test from 'node:test';
import { promisify } from 'node:util';

import { EndpointAddr, EndpointId } from '@number0/iroh';

import { ManagedEngine, pickLlamaCppAsset, pickLlamaCppRelease } from '../../../src/server/engines/managed-engine.ts';
import { InvalidSettingsError, SettingsStore } from '../../../src/server/config/settings-store.ts';
import { stripDirectFromAddr } from '../../../src/server/network/swarm.ts';
import { ALONE, scratchDir, startNode } from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';

const execFile = promisify(execFileCb);

test('pickLlamaCppAsset matches official llama.cpp release assets per platform/arch', () => {
  const assets = [
    { name: 'llama-b5000-bin-macos-arm64.tar.gz', browser_download_url: 'https://github.com/ggml-org/llama.cpp/releases/download/b5000/llama-b5000-bin-macos-arm64.tar.gz' },
    { name: 'llama-b5000-bin-macos-x64.tar.gz', browser_download_url: 'https://github.com/ggml-org/llama.cpp/releases/download/b5000/llama-b5000-bin-macos-x64.tar.gz' },
    { name: 'llama-b5000-bin-ubuntu-x64.tar.gz', browser_download_url: 'https://github.com/ggml-org/llama.cpp/releases/download/b5000/llama-b5000-bin-ubuntu-x64.tar.gz' },
    { name: 'llama-b5000-bin-win-vulkan-x64.zip', browser_download_url: 'https://github.com/ggml-org/llama.cpp/releases/download/b5000/llama-b5000-bin-win-vulkan-x64.zip' },
    { name: 'llama-b5000-bin-win-cpu-arm64.zip', browser_download_url: 'https://github.com/ggml-org/llama.cpp/releases/download/b5000/llama-b5000-bin-win-cpu-arm64.zip' },
  ];
  assert.equal(pickLlamaCppAsset(assets, 'darwin', 'arm64')?.name, 'llama-b5000-bin-macos-arm64.tar.gz');
  assert.equal(pickLlamaCppAsset(assets, 'darwin', 'x64')?.name, 'llama-b5000-bin-macos-x64.tar.gz');
  assert.equal(pickLlamaCppAsset(assets, 'linux', 'x64')?.name, 'llama-b5000-bin-ubuntu-x64.tar.gz');
  assert.equal(pickLlamaCppAsset(assets, 'win32', 'x64')?.name, 'llama-b5000-bin-win-vulkan-x64.zip');
  assert.equal(pickLlamaCppAsset(assets, 'win32', 'arm64')?.name, 'llama-b5000-bin-win-cpu-arm64.zip');
});

test('pickLlamaCppRelease takes the newest release with a build for the machine, skipping ones without binaries', () => {
  const asset = (tag, name) => ({ name: `llama-${tag}-bin-${name}`, browser_download_url: `https://github.com/ggml-org/llama.cpp/releases/download/${tag}/llama-${tag}-bin-${name}` });
  const releases = [
    { tag_name: 'v1.1.1', assets: [{ name: 'nightly-tag.txt', browser_download_url: 'https://github.com/x' }] },
    { tag_name: 'b13304', assets: [asset('b13304', 'macos-arm64.tar.gz'), asset('b13304', 'win-cpu-x64.zip')] },
    { tag_name: 'b13171', assets: [asset('b13171', 'macos-x64.tar.gz'), asset('b13171', 'ubuntu-x64.tar.gz')] },
  ];
  assert.equal(pickLlamaCppRelease(releases, 'darwin', 'arm64')?.release.tag_name, 'b13304');
  assert.equal(pickLlamaCppRelease(releases, 'darwin', 'x64')?.release.tag_name, 'b13171');
  assert.equal(pickLlamaCppRelease(releases, 'linux', 'x64')?.asset.name, 'llama-b13171-bin-ubuntu-x64.tar.gz');
  assert.equal(pickLlamaCppRelease(releases, 'linux', 'arm64'), null);
  assert.equal(pickLlamaCppRelease('not a list', 'linux', 'x64'), null);
});

test('ManagedEngine installs verified archive, validates models_dir containment, and runs/stops llama-server', { skip: await absent('posix') }, async t => {
  const work = await scratchDir();
  const stage = join(work, 'stage');
  await mkdir(stage, { recursive: true });

  // Build a tiny mock `llama-server` executable script that serves `/health` and `/v1/models`.
  const mockBin = join(stage, 'llama-server');
  const script = `#!${process.execPath}
const http = require('node:http');
const args = process.argv.slice(2);
const port = Number(args[args.indexOf('--port') + 1] || 0);
const srv = http.createServer((req, res) => {
  if (req.url === '/health') return res.writeHead(200, { 'Content-Type': 'application/json' }).end('{"status":"ok"}');
  if (req.url === '/v1/models') return res.writeHead(200, { 'Content-Type': 'application/json' }).end('{"data":[{"id":"mock-gguf"}]}');
  res.writeHead(404).end();
});
srv.listen(port, '127.0.0.1');
process.on('SIGTERM', () => srv.close(() => process.exit(0)));
`;
  await writeFile(mockBin, script, 'utf8');
  await chmod(mockBin, 0o755);

  const archiveFile = join(work, 'llama-b9999-bin-macos-arm64.tar.gz');
  await execFile('/usr/bin/tar', ['-czf', archiveFile, '-C', stage, 'llama-server']);
  const archiveBytes = await (await import('node:fs/promises')).readFile(archiveFile);
  const sha256 = createHash('sha256').update(archiveBytes).digest('hex');

  let tamper = false;
  let omitDigest = false;
  const server = createServer((req, res) => {
    if (req.url === '/releases/latest') {
      res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({
        tag_name: 'b9999',
        assets: [{
          name: 'llama-b9999-bin-macos-arm64.tar.gz',
          size: archiveBytes.length,
          ...(omitDigest ? {} : { digest: `sha256:${sha256}` }),
          browser_download_url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/download/llama.tar.gz`,
        }],
      }));
      return;
    }
    if (req.url === '/download/llama.tar.gz') {
      const body = tamper ? Buffer.from('corrupted-archive-data') : archiveBytes;
      res.writeHead(200, { 'Content-Length': String(body.length) }).end(body);
      return;
    }
    res.writeHead(404).end();
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => new Promise(resolve => server.close(resolve)));

  const dataDir = join(work, 'data');
  const modelsDir = join(dataDir, 'models');
  await mkdir(modelsDir, { recursive: true });
  const fakeGguf = join(modelsDir, 'tiny-q4.gguf');
  await writeFile(fakeGguf, Buffer.from('GGUF\x03\x00\x00\x00'));
  const outsideGguf = join(work, 'outside.gguf');
  await writeFile(outsideGguf, Buffer.from('GGUF\x03\x00\x00\x00'));

  const makeEngine = dir => new ManagedEngine({
    dataDir: dir,
    modelsDir,
    releaseApiUrl: `http://127.0.0.1:${(server.address() as AddressInfo).port}/releases/latest`,
    platform: 'darwin',
    arch: 'arm64',
    env: { PATH: '' },
    homeDir: join(work, 'empty-home'),
    detectSystem: false,
  });

  // Missing checksum is refused.
  omitDigest = true;
  await assert.rejects(makeEngine(join(work, 'nodigest-data')).install(), /did not publish a SHA-256 checksum/);
  omitDigest = false;

  // Tampered archive fails SHA-256 verification.
  tamper = true;
  const badEngine = makeEngine(join(work, 'bad-data'));
  await assert.rejects(badEngine.install(), /did not match its published checksum/);
  tamper = false;

  // Clean install, start, and stop lifecycle.
  const engine = makeEngine(dataDir);
  t.after(() => engine.stop());
  await engine.refresh();
  assert.equal(engine.state().installed, false);
  assert.equal(engine.state().available_models.length, 1);

  const installed = await engine.install();
  assert.equal(installed.installed, true);
  assert.equal(installed.source, 'managed');
  assert.equal(installed.version, 'b9999');

  // Refuses files outside modelsDir.
  await assert.rejects(engine.start(outsideGguf), /inside your downloaded models folder/);

  // Starts cleanly on fakeGguf and exposes loopback /v1 URL.
  const running = await engine.start(fakeGguf);
  assert.equal(running.status, 'running');
  assert.match(running.url, /^http:\/\/127\.0\.0\.1:\d+\/v1$/);
  assert.equal(running.model_name, 'tiny-q4.gguf');
  assert.deepEqual(engine.engineUrls(), [running.url]);

  const stopped = await engine.stop();
  assert.equal(stopped.status, 'ready');
  assert.deepEqual(engine.engineUrls(), []);

  // Uninstall removes µSwarm-managed binary cleanly.
  const removed = await engine.uninstall();
  assert.equal(removed.installed, false);
  assert.equal(removed.status, 'not_installed');
});

test('privacy_relay_only strips direct addresses and requires an iroh relay', async t => {
  const rawPub = generateKeyPairSync('ed25519').publicKey.export({ format: 'der', type: 'spki' }).subarray(-32);
  const id = EndpointId.fromBytes(Array.from(rawPub));
  const full = new EndpointAddr(id, 'https://relay.example/', ['192.168.1.5:51234', '203.0.113.9:51234']);
  const stripped = stripDirectFromAddr(full);
  assert.equal(stripped.relayUrl(), 'https://relay.example/');
  assert.deepEqual(stripped.directAddresses(), []);
  assert.equal(stripDirectFromAddr(new EndpointAddr(id, null, ['192.168.1.5:51234'])), null);

  // Settings validation refuses privacy_relay_only without an iroh relay.
  const dir = await scratchDir();
  const store = await SettingsStore.open(join(dir, 'settings.json'));
  await assert.rejects(
    store.update({ iroh_relays: [], privacy_relay_only: true }),
    e => e instanceof InvalidSettingsError && /iroh relay/i.test(e.errors.privacy_relay_only),
  );
  await store.update({ iroh_relays: ['https://relay.example/'], privacy_relay_only: true });
  assert.equal(store.get('privacy_relay_only'), true);

  // Node exposes managed_engine and privacy_relay_only in HTTP state.
  const node = await startNode(t, { ...ALONE, iroh_relays: ['https://relay.example/'], privacy_relay_only: true });
  const state = await (await fetch(`${node.url}/api/state`)).json();
  assert.equal(state.settings.privacy_relay_only, true);
  // A fresh node starts no engine of its own: the built-in llama-server is installed or not,
  // depending on this machine, and either way ready or absent, never running unasked.
  assert.equal(typeof state.managed_engine.installed, 'boolean');
  assert.equal(state.managed_engine.status, state.managed_engine.installed ? 'ready' : 'not_installed');
});
