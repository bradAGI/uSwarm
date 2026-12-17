// The Library's routes over a node's own models folder: a model's card, showing its files in the
// desktop app's file manager, and the Hugging Face token that never leaves the node, and pausing
// and resuming a download.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash, randomBytes } from 'node:crypto';
import { copyFile, mkdir, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';

import { ALONE, MODEL, request, scratchDir, startNode, stateWhen } from '../../../support/helpers.ts';
import { absent } from '../../../support/requirements.ts';

const CARD = '---\nlicense: mit\n---\n# Story model\n\nA tiny model for tests.\n';

// A node whose models folder holds the fixture in a folder of its own, beside its card.
async function nodeWithCardedModel(t, timeouts = {}) {
  const modelsDir = await scratchDir();
  const folder = join(modelsDir, 'story');
  await mkdir(folder);
  await copyFile(MODEL, join(folder, 'story-00001-of-00001.gguf'));
  await writeFile(join(folder, 'README.md'), CARD);
  const node = await startNode(t, { ...ALONE, engines: [], models_dir: modelsDir }, undefined, timeouts);
  const state = await stateWhen(node, s => s.seeded_models.some(m => m.local_path && !m.hashing));
  return { node, folder, model: state.seeded_models.find(m => m.local_path) };
}

test('a model\'s card is read from its own folder, and only for a model the node holds', async t => {
  const { node, model } = await nodeWithCardedModel(t);
  const card = await request(node, 'GET', `/api/models/card?model_id=${model.model_id}`);
  assert.equal(card.status, 200);
  assert.deepEqual(card.body, { model_id: model.model_id, source: 'local-card', text: CARD, truncated: false });
  assert.equal((await request(node, 'GET', `/api/models/card?model_id=${'0'.repeat(64)}`)).status, 404);
  assert.equal((await request(node, 'GET', '/api/models/card?model_id=../../etc/passwd')).status, 400);
});

test('a model card symlink pointing outside its model folder is refused', { skip: await absent('symlinks') }, async t => {
  const { node, folder, model } = await nodeWithCardedModel(t);
  const secretDir = await scratchDir();
  const secretFile = join(secretDir, 'secret.txt');
  await writeFile(secretFile, 'do not read');
  await rm(join(folder, 'README.md'));
  await symlink(secretFile, join(folder, 'README.md'));
  const card = await request(node, 'GET', `/api/models/card?model_id=${model.model_id}`);
  assert.equal(card.status, 404);
});

test('a model\'s folder is shown only by the desktop app, and only the folder the node found', async t => {
  const revealed = [];
  const shell = {
    version: 'test',
    updates: () => ({ status: 'disabled', version: null }),
    idleSeconds: () => 0,
    onBattery: () => false,
    revealPath: path => revealed.push(path),
  };
  const { node, folder, model } = await nodeWithCardedModel(t, { shell });
  assert.equal((await stateWhen(node, s => s.shell)).shell.can_reveal_path, true);
  const res = await request(node, 'POST', '/api/models/reveal', { model_id: model.model_id });
  assert.equal(res.status, 200);
  assert.deepEqual(revealed, [folder]);
  assert.equal((await request(node, 'POST', '/api/models/reveal', { model_id: '0'.repeat(64) })).status, 404);
  assert.equal((await request(node, 'POST', '/api/models/reveal', { model_id: folder })).status, 400);
  assert.deepEqual(revealed, [folder]);

  const cli = await startNode(t, { ...ALONE, engines: [] });
  assert.equal((await request(cli, 'POST', '/api/models/reveal', { model_id: model.model_id })).status, 409);
});

test('the Hugging Face token is kept but never shown back, and is checked like a key', async t => {
  const node = await startNode(t, { ...ALONE, engines: [] });
  const before = (await request(node, 'GET', '/api/state')).body;
  assert.equal(before.has_hf_token, false);
  assert.equal((await request(node, 'PUT', '/api/settings', { hf_token: 'has space' })).status, 400);
  const saved = await request(node, 'PUT', '/api/settings', { hf_token: 'hf_secretvalue' });
  assert.equal(saved.status, 200);
  const state = (await request(node, 'GET', '/api/state')).body;
  assert.equal(state.has_hf_token, true);
  assert.equal(Object.hasOwn(state.settings, 'hf_token'), false);
  assert.ok(!JSON.stringify(state).includes('hf_secretvalue'));
  await request(node, 'PUT', '/api/settings', { hf_token: '' });
  assert.equal((await request(node, 'GET', '/api/state')).body.has_hf_token, false);
});

test('the disk that holds the models folder is reported with its free space', async t => {
  const node = await startNode(t, { ...ALONE, engines: [] });
  const state = await stateWhen(node, s => s.models_disk);
  assert.equal(state.models_disk.path, state.models_dir);
  assert.ok(state.models_disk.total_bytes > 0 && state.models_disk.free_bytes >= 0);
  assert.ok(state.models_disk.free_bytes <= state.models_disk.total_bytes);
});

test('a Hugging Face download is paused and resumed from its partial file', async t => {
  const body = Buffer.concat([Buffer.from('GGUF'), randomBytes(512 * 1024)]);
  const sha = createHash('sha256').update(body).digest('hex');
  const commit = 'f'.repeat(40);
  let release = () => {};
  const ranges = [];
  let first = true;
  const hub = createServer(async (req, res) => {
    const url = new URL(req.url, 'http://x');
    if (url.pathname === '/api/models/org/model/revision/main') return res.writeHead(200).end(JSON.stringify({ sha: commit }));
    if (url.pathname === `/api/models/org/model/tree/${commit}`) return res.writeHead(200).end(JSON.stringify([{ type: 'file', path: 'model.gguf', size: body.length, lfs: { oid: sha, size: body.length } }]));
    if (url.pathname !== `/org/model/resolve/${commit}/model.gguf`) return res.writeHead(404).end();
    ranges.push(req.headers.range ?? null);
    const from = Number(/^bytes=(\d+)-$/.exec(req.headers.range ?? '')?.[1] ?? 0);
    res.writeHead(from ? 206 : 200, { 'Content-Length': String(body.length - from), ...(from && { 'Content-Range': `bytes ${from}-${body.length - 1}/${body.length}` }) });
    if (!first) return res.end(body.subarray(from));
    first = false;
    res.write(body.subarray(0, 128 * 1024));
    await new Promise<void>(resolve => {
      release = resolve;
    });
    res.destroy();
  });
  await new Promise<void>(resolve => hub.listen(0, '127.0.0.1', resolve));
  t.after(() => {
    release();
    hub.closeAllConnections();
    return new Promise(resolve => hub.close(resolve));
  });
  const node = await startNode(t, { ...ALONE, engines: [], models_dir: await scratchDir() }, undefined, { hubUrl: `http://127.0.0.1:${(hub.address() as AddressInfo).port}` });
  const pull = await request(node, 'POST', '/api/models/pull-hf', { repo: 'org/model', file: 'model.gguf' });
  assert.equal(pull.status, 200);
  const id = pull.body.model_id;
  await stateWhen(node, s => s.downloads.some(d => d.model_id === id && d.downloaded_bytes >= 128 * 1024));
  assert.equal((await request(node, 'POST', '/api/models/download/pause', { model_id: id })).status, 200);
  release();
  const paused = (await stateWhen(node, s => s.downloads.some(d => d.model_id === id && d.status === 'paused'))).downloads.find(d => d.model_id === id);
  assert.equal(paused.downloaded_bytes, 128 * 1024);
  assert.equal((await request(node, 'POST', '/api/models/download/pause', { model_id: id })).status, 404);

  assert.equal((await request(node, 'POST', '/api/models/download/resume', { model_id: id })).status, 200);
  const done = (await stateWhen(node, s => s.downloads.some(d => d.model_id === id && ['completed', 'failed'].includes(d.status)))).downloads.find(d => d.model_id === id);
  assert.equal(done.status, 'completed', done.error);
  assert.ok((await readFile(done.path)).equals(body));
  assert.deepEqual(ranges, [null, `bytes=${128 * 1024}-`]);
  assert.equal((await request(node, 'POST', '/api/models/download/resume', { model_id: id })).status, 404);
});
