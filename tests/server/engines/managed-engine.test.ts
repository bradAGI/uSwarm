// How the built-in llama-server is started: the context window and GPU layers the owner set, or
// llama-server's own choice when they are left at 0 and -1.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { llamaServerArgs } from '../../../src/server/engines/managed-engine.ts';
import { DEFAULT_SETTINGS, InvalidSettingsError, SettingsStore } from '../../../src/server/config/settings-store.ts';
import { scratchDir } from '../../support/helpers.ts';
import { join } from 'node:path';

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
