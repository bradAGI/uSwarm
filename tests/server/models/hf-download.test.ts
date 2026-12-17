// Downloads from a Hugging Face hub: the owner's token goes to the hub only, and a paused
// download keeps its partial file and goes on from it with an HTTP Range request.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash, randomBytes } from 'node:crypto';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { readFile, readdir, stat } from 'node:fs/promises';

import { PAUSED, executeHfDownload, hubAuthorization, listHfRepoFiles } from '../../../src/server/models/hf-download.ts';
import { scratchDir } from '../../support/helpers.ts';

const COMMIT = 'e'.repeat(40);
const REPO = 'org/paused-model';
const FILE = 'model-Q4_K_M.gguf';

// A hub that serves one GGUF file, honours Range requests, holds the first answer open after
// `holdAfter` bytes until `release()`, and notes every request's Range and Authorization.
async function startHub(t, body: Buffer, { holdAfter = Infinity, gated = false } = {}) {
  const requests: { path: string; range: string | null; auth: string | null }[] = [];
  let release = () => {};
  const held = new Promise<void>(resolve => {
    release = resolve;
  });
  let first = true;
  const server = createServer(async (req, res) => {
    const url = new URL(req.url, 'http://x');
    requests.push({ path: url.pathname, range: req.headers.range ?? null, auth: req.headers.authorization ?? null });
    if (gated && req.headers.authorization !== 'Bearer hf_secret') return res.writeHead(401).end('gated');
    if (url.pathname === `/api/models/${REPO}/revision/main`) return res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ sha: COMMIT }));
    if (url.pathname === `/api/models/${REPO}/tree/${COMMIT}`) {
      const sha = createHash('sha256').update(body).digest('hex');
      return res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify([{ type: 'file', path: FILE, size: body.length, lfs: { oid: sha, size: body.length } }]));
    }
    if (url.pathname === `/${REPO}/resolve/${COMMIT}/${FILE}`) {
      const from = Number(/^bytes=(\d+)-$/.exec(req.headers.range ?? '')?.[1] ?? 0);
      const part = body.subarray(from);
      res.writeHead(from ? 206 : 200, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(part.length),
        ...(from && { 'Content-Range': `bytes ${from}-${body.length - 1}/${body.length}` }),
      });
      if (first && holdAfter < part.length) {
        first = false;
        res.write(part.subarray(0, holdAfter));
        await held;
        res.destroy();
        return;
      }
      first = false;
      return res.end(part);
    }
    res.writeHead(404).end('not found');
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => {
    release();
    server.closeAllConnections();
    return new Promise(resolve => server.close(resolve));
  });
  return { url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, requests, release: () => release() };
}

// A file that starts like a GGUF, as the download checks.
const ggufBody = (size: number) => Buffer.concat([Buffer.from('GGUF'), randomBytes(size - 4)]);

test('the token is sent to the hub itself and to no other host', () => {
  const hub = 'https://huggingface.co';
  assert.deepEqual(hubAuthorization('https://huggingface.co/api/models/a/b', hub, 'hf_x'), { Authorization: 'Bearer hf_x' });
  assert.deepEqual(hubAuthorization('https://cdn-lfs.hf.co/repos/a/b', hub, 'hf_x'), {});
  assert.deepEqual(hubAuthorization('https://huggingface.co.evil.example/x', hub, 'hf_x'), {});
  assert.deepEqual(hubAuthorization('https://huggingface.co/api/models/a/b', hub, null), {});
});

test('a gated repository is listed and downloaded with the token, and refused without it', async t => {
  const body = ggufBody(4096);
  const hub = await startHub(t, body, { gated: true });
  await assert.rejects(listHfRepoFiles(REPO, { hubUrl: hub.url }), { status: 403 });
  const listing = await listHfRepoFiles(REPO, { hubUrl: hub.url, token: 'hf_secret' });
  assert.deepEqual(listing.files.map(f => f.name), [FILE]);
  const modelsDir = await scratchDir();
  const dest = await executeHfDownload({
    repo: REPO, revision: 'main', selectedFile: FILE, modelsDir, hubUrl: hub.url, token: 'hf_secret',
    signal: new AbortController().signal, onMeta: () => {}, onProgress: () => {}, onStage: () => {},
  });
  assert.ok((await readFile(dest)).equals(body));
  assert.ok(hub.requests.filter(r => r.path.includes('/resolve/')).every(r => r.auth === 'Bearer hf_secret'));
});

test('a paused download keeps its partial file and goes on from it with a Range request', async t => {
  const body = ggufBody(256 * 1024);
  const hub = await startHub(t, body, { holdAfter: 64 * 1024 });
  const modelsDir = await scratchDir();
  const controller = new AbortController();
  let partPath = null;
  let arrived = 0;
  const run = executeHfDownload({
    repo: REPO, revision: 'main', selectedFile: FILE, modelsDir, hubUrl: hub.url, signal: controller.signal,
    onMeta: meta => {
      partPath = meta.partPath;
    },
    onProgress: bytes => {
      arrived += bytes;
      if (arrived >= 64 * 1024 && !controller.signal.aborted) controller.abort(PAUSED);
    },
    onStage: () => {},
  });
  await assert.rejects(run);
  hub.release();
  const kept = (await stat(partPath)).size;
  assert.ok(kept >= 64 * 1024 && kept < body.length, `the partial file holds what arrived (${kept} bytes)`);

  let resumed = 0;
  let fetched = 0;
  const dest = await executeHfDownload({
    repo: REPO, revision: 'main', selectedFile: FILE, modelsDir, hubUrl: hub.url, signal: new AbortController().signal,
    onMeta: () => {},
    onProgress: bytes => {
      fetched += bytes;
    },
    onResumed: bytes => {
      resumed += bytes;
    },
    onStage: () => {},
  });
  assert.ok((await readFile(dest)).equals(body), 'the whole file, checked against its SHA-256');
  assert.equal(resumed, kept);
  assert.equal(fetched, body.length - kept);
  assert.equal(hub.requests.filter(r => r.path.includes('/resolve/')).at(-1).range, `bytes=${kept}-`);
  assert.deepEqual((await readdir(modelsDir)).filter(name => name.endsWith('.part')), []);
});

test('a canceled download leaves no partial file', async t => {
  const body = ggufBody(256 * 1024);
  const hub = await startHub(t, body, { holdAfter: 64 * 1024 });
  const modelsDir = await scratchDir();
  const controller = new AbortController();
  let arrived = 0;
  await assert.rejects(executeHfDownload({
    repo: REPO, revision: 'main', selectedFile: FILE, modelsDir, hubUrl: hub.url, signal: controller.signal,
    onMeta: () => {},
    onProgress: bytes => {
      arrived += bytes;
      if (arrived >= 64 * 1024 && !controller.signal.aborted) controller.abort();
    },
    onStage: () => {},
  }));
  hub.release();
  assert.deepEqual(await readdir(modelsDir), []);
});
