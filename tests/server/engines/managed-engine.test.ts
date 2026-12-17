// How the built-in llama-server is started: the context window and GPU layers the owner set, or
// llama-server's own choice when they are left at 0 and -1.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { llamaServerArgs } from '../../../src/server/engines/managed-engine.ts';
import { DEFAULT_SETTINGS, InvalidSettingsError, MAX_MANAGED_CTX_SIZE, MAX_MANAGED_GPU_LAYERS, SettingsStore } from '../../../src/server/config/settings-store.ts';
import { ALONE, CHAT, MODEL, request, scratchDir, settled, startNode, stateWhen } from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';
import { copyFile, mkdir } from 'node:fs/promises';
import { join, resolve } from 'node:path';

const BASE = ['-m', '/models/a.gguf', '--host', '127.0.0.1', '--port', '9000', '--jinja', '--metrics'];

test('llama-server is started as before unless a context window or GPU layers are given', () => {
  assert.deepEqual(llamaServerArgs('/models/a.gguf', 9000), BASE);
  assert.deepEqual(llamaServerArgs('/models/a.gguf', 9000, { ctxSize: DEFAULT_SETTINGS.managed_ctx_size, gpuLayers: DEFAULT_SETTINGS.managed_gpu_layers }), BASE);
  assert.deepEqual(llamaServerArgs('/models/a.gguf', 9000, { ctxSize: 8192, gpuLayers: 0 }), [...BASE, '-c', '8192', '-ngl', '0']);
  assert.deepEqual(llamaServerArgs('/models/a.gguf', 9000, { gpuLayers: 99 }), [...BASE, '-ngl', '99']);
});

test('the built-in engine\'s settings take whole numbers in range only', async () => {
  const store = await SettingsStore.open(join(await scratchDir(), 'settings.json'));
  await store.update({ managed_ctx_size: 32768, managed_gpu_layers: 40 });
  assert.equal(store.get('managed_ctx_size'), 32768);
  for (const patch of [{ managed_ctx_size: -1 }, { managed_ctx_size: 1.5 }, { managed_gpu_layers: -2 }, { managed_gpu_layers: 1000 }]) {
    await assert.rejects(store.update(patch), InvalidSettingsError);
  }
});

// Through a node's API: the built-in engine is started on a GGUF in the models folder with the
// options a request names, which the running llama-server itself reports; options out of range
// and a file outside the folder are refused before anything starts; a stop takes it off the
// engines. The llama-server is the one on PATH (tests/support/test-engines.ts puts the pinned build
// there), which the node finds before it would ever download one from GitHub.
test('a node starts its built-in llama-server with the context window and GPU layers a request names, and stops it', { skip: await absent('llama-server') }, async t => {
  const root = await scratchDir();
  const modelsDir = join(root, 'models');
  await mkdir(modelsDir);
  const modelPath = join(modelsDir, 'stories260K.gguf');
  await copyFile(MODEL, modelPath);
  const outside = join(root, 'outside.gguf');
  await copyFile(MODEL, outside);
  const node = await startNode(t, { ...ALONE, engines: [], models_dir: modelsDir });

  // Every value out of range, or of the wrong kind, is refused with the route's own reason, and nothing starts.
  const refused = [
    [{ ctx_size: -1 }, /^ctx_size must be a whole number of tokens up to 4194304, or 0 for the model's own$/],
    [{ ctx_size: 1.5 }, /^ctx_size must be/],
    [{ ctx_size: MAX_MANAGED_CTX_SIZE + 1 }, /^ctx_size must be/],
    [{ ctx_size: '2048' }, /^ctx_size must be/],
    [{ gpu_layers: -2 }, /^gpu_layers must be a whole number from -1 to 999$/],
    [{ gpu_layers: MAX_MANAGED_GPU_LAYERS + 1 }, /^gpu_layers must be/],
    [{ gpu_layers: 0.5 }, /^gpu_layers must be/],
  ] as const;
  for (const [options, reason] of refused) {
    const { status, body } = await request(node, 'POST', '/api/managed-engine/start', { model_path: modelPath, ...options });
    assert.equal(status, 400, JSON.stringify(options));
    assert.equal(body.code, 'invalid_request', JSON.stringify(options));
    assert.match(body.message ?? body.error?.message ?? body.error, reason, JSON.stringify(options));
  }
  const elsewhere = await request(node, 'POST', '/api/managed-engine/start', { model_path: outside, ctx_size: 2048, gpu_layers: 0 });
  assert.equal(elsewhere.status, 400);
  assert.equal(elsewhere.body.code, 'managed_engine_refused');
  assert.equal(node.facade.state().managed_engine.status, 'ready', 'nothing was started by a refused request');
  assert.equal(node.facade.state().managed_engine.url, null);
  assert.deepEqual(node.facade.state().engines, []);

  // In range, it starts on that file with those options, and lists it among the engines.
  const started = await request(node, 'POST', '/api/managed-engine/start', { model_path: modelPath, ctx_size: 2048, gpu_layers: 0 });
  assert.equal(started.status, 200, JSON.stringify(started.body));
  const managed = started.body.managed_engine;
  assert.equal(managed.status, 'running');
  assert.equal(managed.source, 'system', 'the llama-server on PATH, not a download');
  assert.equal(managed.model_path, modelPath);
  assert.equal(managed.model_name, 'stories260K.gguf');
  assert.equal(managed.ctx_size, 2048);
  assert.equal(managed.gpu_layers, 0);
  assert.match(managed.url, /^http:\/\/127\.0\.0\.1:\d+\/v1$/);
  assert.deepEqual(started.body.engines.map(engine => engine.url), [managed.url]);

  // The running llama-server says the same of itself: a context of 2048 tokens, on that file.
  const props = await (await fetch(`${managed.url.replace(/\/v1$/, '')}/props`)).json();
  assert.equal(props.default_generation_settings.n_ctx, 2048);
  assert.equal(resolve(props.model_path), resolve(modelPath));
  // And it answers: a chat through the node reaches it.
  const [model] = (await stateWhen(node, s => s.engines[0]?.models.length === 1 && settled(s))).engines[0].models;
  const chat = await request(node, 'POST', '/v1/chat/completions', { model: model.model_id, ...CHAT });
  assert.equal(chat.status, 200, JSON.stringify(chat.body));
  assert.ok(chat.body.usage.completion_tokens > 0);

  // Stopped, it leaves the engines, forgets the options, and its port no longer answers.
  const stopped = await request(node, 'POST', '/api/managed-engine/stop', {});
  assert.equal(stopped.status, 200);
  assert.equal(stopped.body.managed_engine.status, 'ready');
  assert.equal(stopped.body.managed_engine.url, null);
  assert.equal(stopped.body.managed_engine.ctx_size, null);
  assert.equal(stopped.body.managed_engine.gpu_layers, null);
  assert.deepEqual(stopped.body.engines, []);
  await assert.rejects(fetch(`${managed.url.replace(/\/v1$/, '')}/health`));
});
