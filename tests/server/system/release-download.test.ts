import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { access, readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';

import {
  downloadReleaseAsset, fetchRelease, fetchReleases, isAllowedReleaseUrl, ReleaseDownloadError,
} from '../../../src/server/system/release-download.ts';
import { scratchDir } from '../../support/helpers.ts';

const BODY = Buffer.from('a release asset, standing in for an archive\n'.repeat(1000));
const DIGEST = `sha256:${createHash('sha256').update(BODY).digest('hex')}`;

// A loopback server standing in for GitHub: the release API, an asset, a redirect to it, a
// redirect away to another host, and an asset whose bytes differ from its digest.
async function githubStandIn(t) {
  const server = createServer((req, res) => {
    const origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    if (req.url === '/releases/latest') {
      res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ tag_name: 'v1', assets: [] }));
    } else if (req.url === '/releases?per_page=10') {
      res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify([{ tag_name: 'v2', assets: [] }, 'not a release', { tag_name: 'v1', assets: [] }]));
    } else if (req.url === '/releases/huge') {
      res.writeHead(200).end(`{"pad":"${'x'.repeat(3 * 1024 * 1024)}"}`);
    } else if (req.url === '/asset') {
      res.writeHead(200, { 'Content-Length': String(BODY.length) }).end(BODY);
    } else if (req.url === '/moved') {
      res.writeHead(302, { Location: `${origin}/asset` }).end();
    } else if (req.url === '/away') {
      res.writeHead(302, { Location: 'https://evil.example/asset' }).end();
    } else {
      res.writeHead(404).end();
    }
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => new Promise(resolve => server.close(resolve)));
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
}

const exists = path => access(path).then(() => true, () => false);

test('isAllowedReleaseUrl takes GitHub release hosts over HTTPS, and a loopback API its own origin only', () => {
  const api = 'https://api.github.com/repos/ggml-org/llama.cpp/releases/latest';
  for (const url of [
    api,
    'https://github.com/ggml-org/llama.cpp/releases/download/b5000/bin.tar.gz',
    'https://objects.githubusercontent.com/bin.tar.gz',
    'https://release-assets.githubusercontent.com/bin.tar.gz',
  ]) assert.equal(isAllowedReleaseUrl(url, api), true, url);
  for (const url of [
    'http://github.com/ggml-org/llama.cpp/bin.tar.gz',
    'https://evil.example/bin.tar.gz',
    'https://raw.githubusercontent.com/someone/repo/main/bin.tar.gz',
    'https://github.com.evil.example/bin.tar.gz',
    'http://127.0.0.1:9/asset',
    'not a url',
  ]) assert.equal(isAllowedReleaseUrl(url, api), false, url);
  assert.equal(isAllowedReleaseUrl('http://127.0.0.1:9/asset', 'http://127.0.0.1:9/releases/latest'), true);
  assert.equal(isAllowedReleaseUrl('http://127.0.0.1:10/asset', 'http://127.0.0.1:9/releases/latest'), false);
  assert.equal(isAllowedReleaseUrl('https://github.com/x', 'http://127.0.0.1:9/releases/latest'), false);
});

test('fetchRelease reads the release, and refuses one past its size limit', async t => {
  const origin = await githubStandIn(t);
  assert.deepEqual(await fetchRelease(`${origin}/releases/latest`), { tag_name: 'v1', assets: [] });
  await assert.rejects(fetchRelease(`${origin}/releases/huge`), /exceeded its size limit/);
  await assert.rejects(fetchRelease(`${origin}/releases/missing`), /HTTP 404/);
});

test('downloadReleaseAsset keeps a file only when its SHA-256 matches', async t => {
  const origin = await githubStandIn(t);
  const releaseApiUrl = `${origin}/releases/latest`;
  const dir = await scratchDir();

  const good = join(dir, 'good');
  const seen: number[] = [];
  await downloadReleaseAsset({ name: 'a', browser_download_url: `${origin}/moved`, size: BODY.length, digest: DIGEST }, good, {
    releaseApiUrl, maxBytes: 1024 * 1024, onProgress: fraction => seen.push(fraction),
  });
  assert.deepEqual(await readFile(good), BODY);
  assert.equal(seen.at(-1), 1);

  const tampered = join(dir, 'tampered');
  await assert.rejects(
    downloadReleaseAsset({ name: 'a', browser_download_url: `${origin}/asset`, digest: `sha256:${'0'.repeat(64)}` }, tampered, { releaseApiUrl, maxBytes: 1024 * 1024 }),
    /did not match its published checksum/,
  );
  assert.equal(await exists(tampered), false);

  const unsigned = join(dir, 'unsigned');
  await assert.rejects(
    downloadReleaseAsset({ name: 'a', browser_download_url: `${origin}/asset` }, unsigned, { releaseApiUrl, maxBytes: 1024 * 1024 }),
    /did not publish a SHA-256 checksum/,
  );
  assert.equal(await exists(unsigned), false);

  const tooBig = join(dir, 'too-big');
  await assert.rejects(
    downloadReleaseAsset({ name: 'a', browser_download_url: `${origin}/asset`, digest: DIGEST }, tooBig, { releaseApiUrl, maxBytes: 100 }),
    /exceeded its size limit/,
  );
  assert.equal(await exists(tooBig), false);

  const away = join(dir, 'away');
  await assert.rejects(
    downloadReleaseAsset({ name: 'a', browser_download_url: `${origin}/away`, digest: DIGEST }, away, { releaseApiUrl, maxBytes: 1024 * 1024 }),
    (e: Error) => e instanceof ReleaseDownloadError && e.status === 502 && /not GitHub/.test(e.message),
  );
  assert.equal(await exists(away), false);

  const canceled = join(dir, 'canceled');
  await assert.rejects(
    downloadReleaseAsset({ name: 'a', browser_download_url: `${origin}/asset`, digest: DIGEST }, canceled, { releaseApiUrl, maxBytes: 1024 * 1024, signal: AbortSignal.abort() }),
  );
  assert.equal(await exists(canceled), false);
});

test('fetchReleases reads a list of releases, newest first, and a single release as a list of one', async t => {
  const origin = await githubStandIn(t);
  assert.deepEqual((await fetchReleases(`${origin}/releases?per_page=10`)).map(r => r.tag_name), ['v2', 'v1']);
  assert.deepEqual((await fetchReleases(`${origin}/releases/latest`)).map(r => r.tag_name), ['v1']);
  await assert.rejects(fetchRelease(`${origin}/releases?per_page=10`), ReleaseDownloadError);
});
