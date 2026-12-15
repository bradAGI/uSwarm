import assert from 'node:assert/strict';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import { _electron as electron } from 'playwright-core';

import { discoverLocalModels, pickNativePath } from '../../../src/server/system/path-picker.ts';
import { ALONE, ROOT, request, startNode, stateWhen } from '../../support/helpers.ts';

type PickExec = Parameters<typeof pickNativePath>[0]['exec'];

test('pickNativePath prefers Electron shell.pickPath when present and falls back cleanly on macOS, Windows, and Linux', async () => {
  // 1. Electron desktop shell
  const electronCalls = [];
  const electronRes = await pickNativePath({
    shell: {
      pickPath: async opts => {
        electronCalls.push(opts);
        return { path: '/Users/test/models/Qwen3', canceled: false };
      },
    },
    kind: 'directory',
    title: 'Choose model snapshot folder',
  });
  assert.deepEqual(electronRes, { path: '/Users/test/models/Qwen3', canceled: false });
  assert.equal(electronCalls[0].kind, 'directory');

  // 2. macOS Finder via osascript (and -128 cancel)
  const macRes = await pickNativePath({
    platform: 'darwin',
    kind: 'directory',
    title: 'Pick folder',
    exec: (async (bin, args) => {
      assert.equal(bin, 'osascript');
      assert.ok(args.includes('Pick folder'));
      return { stdout: '/Users/test/Models/\n' };
    }) as PickExec,
  });
  assert.deepEqual(macRes, { path: '/Users/test/Models', canceled: false });

  const macCanceled = await pickNativePath({
    platform: 'darwin',
    kind: 'file',
    exec: (async () => {
      const err: Error & { stderr?: string } = new Error('User canceled (-128)');
      err.stderr = 'execution error: User canceled. (-128)';
      throw err;
    }) as unknown as PickExec,
  });
  assert.deepEqual(macCanceled, { path: null, canceled: true });

  // 3. Windows Explorer via PowerShell
  const winRes = await pickNativePath({
    platform: 'win32',
    kind: 'file',
    title: 'Choose GGUF',
    extensions: ['gguf'],
    exec: (async (bin, args, opts) => {
      assert.equal(bin, 'powershell.exe');
      assert.ok(args.includes('-STA'));
      assert.equal(opts.env.SIDECAR_PICK_TITLE, 'Choose GGUF');
      assert.match(opts.env.SIDECAR_PICK_FILTER, /\*\.gguf/);
      return { stdout: 'C:\\Models\\qwen3-4b.gguf\r\n' };
    }) as PickExec,
  });
  assert.deepEqual(winRes, { path: 'C:\\Models\\qwen3-4b.gguf', canceled: false });

  // 4. Linux zenity fallback to kdialog
  const linuxRes = await pickNativePath({
    platform: 'linux',
    kind: 'directory',
    title: 'Pick folder',
    exec: (async bin => {
      if (bin === 'zenity') {
        const err: NodeJS.ErrnoException = new Error('not found');
        err.code = 'ENOENT';
        throw err;
      }
      assert.equal(bin, 'kdialog');
      return { stdout: '/home/user/models\n' };
    }) as PickExec,
  });
  assert.deepEqual(linuxRes, { path: '/home/user/models', canceled: false });
});

test('discoverLocalModels finds HF .safetensors snapshots (including VLM text_config) and .gguf files', async t => {
  const root = await mkdtemp(join(tmpdir(), 'sidecar-discover-'));
  t.after(() => rm(root, { recursive: true, force: true }));

  const hfCache = join(root, 'hf-hub');
  const qwenSnap = join(hfCache, 'models--Qwen--Qwen3-32B', 'snapshots', '11223344');
  await mkdir(qwenSnap, { recursive: true });
  await writeFile(join(qwenSnap, 'config.json'), JSON.stringify({ num_hidden_layers: 64, hidden_size: 5120 }));
  await writeFile(join(qwenSnap, 'model.safetensors.index.json'), JSON.stringify({ metadata: { total_size: 18_400_000_000 }, weight_map: {} }));

  const kimiSnap = join(hfCache, 'models--moonshotai--Kimi-K2.5', 'snapshots', 'aabbccdd');
  await mkdir(kimiSnap, { recursive: true });
  await writeFile(join(kimiSnap, 'config.json'), JSON.stringify({ model_type: 'kimi_k25', text_config: { num_hidden_layers: 61, hidden_size: 7168 } }));
  await writeFile(join(kimiSnap, 'model-00001.safetensors'), Buffer.alloc(64));

  const modelsDir = join(root, 'models');
  await mkdir(modelsDir, { recursive: true });
  await writeFile(join(modelsDir, 'Qwen3-4B-Q4_K_M.gguf'), Buffer.alloc(128));

  const found = await discoverLocalModels({ modelsDir, hfCacheDir: hfCache });
  assert.equal(found.snapshots.length, 2);
  assert.equal(found.snapshots[0].repo, 'Qwen/Qwen3-32B');
  assert.equal(found.snapshots[0].layers, 64);
  assert.equal(found.snapshots[0].size_bytes, 18_400_000_000);
  assert.equal(found.snapshots[1].repo, 'moonshotai/Kimi-K2.5');
  assert.equal(found.snapshots[1].layers, 61);
  assert.equal(found.ggufs.length, 1);
  assert.equal(found.ggufs[0].label, 'Qwen3-4B-Q4_K_M.gguf');
});

test('HTTP /api/dialog/pick returns the path the shell picked, and /api/local-models lists snapshots and GGUF files', async t => {
  const pickedDir = await mkdtemp(join(tmpdir(), 'sidecar-picked-'));
  t.after(() => rm(pickedDir, { recursive: true, force: true }));

  const node = await startNode(t, ALONE, undefined, {
    shell: {
      version: '3.1.0-test',
      idleSeconds: () => 0,
      onBattery: () => false,
      updates: () => ({ status: 'disabled' }),
      pickPath: async ({ kind }) => ({ path: kind === 'directory' ? pickedDir : join(pickedDir, 'test.gguf'), canceled: false }),
    },
  });

  const pickRes = await request(node, 'POST', '/api/dialog/pick', { kind: 'directory', title: 'Choose folder' });
  assert.equal(pickRes.status, 200);
  assert.deepEqual(pickRes.body, { path: pickedDir, canceled: false });

  const localRes = await request(node, 'GET', '/api/local-models');
  assert.equal(localRes.status, 200);
  assert.ok(Array.isArray(localRes.body.snapshots));
  assert.ok(Array.isArray(localRes.body.ggufs));
});

test('UI Choose folder buttons pick and save Swarms model folder and Settings models_dir with zero typing', async t => {
  const pickedModel = await mkdtemp(join(tmpdir(), 'sidecar-ui-model-'));
  const pickedModelsDir = await mkdtemp(join(tmpdir(), 'sidecar-ui-mdir-'));
  t.after(() => Promise.all([
    rm(pickedModel, { recursive: true, force: true }),
    rm(pickedModelsDir, { recursive: true, force: true }),
  ]));

  const node = await startNode(t, ALONE, undefined, {
    shell: {
      version: '3.1.0-test',
      idleSeconds: () => 0,
      onBattery: () => false,
      updates: () => ({ status: 'disabled' }),
      pickPath: async ({ title }) => ({
        path: /downloaded/i.test(title) ? pickedModelsDir : pickedModel,
        canceled: false,
      }),
    },
  });

  const app = await electron.launch({ args: [join(ROOT, 'tests/support/page-window.ts'), node.url] });
  t.after(() => app.close());
  const page = await app.firstWindow();
  await page.locator('#disclaimer-accept-btn').click();
  const skip = page.locator('#welcome-skip-btn');
  if (await skip.isVisible()) await skip.click();

  // GPU Pool -> + Add model -> Choose folder for GPU Pool model snapshot (zero typed path!)
  await page.locator('#nav button[data-view="pool"]').click();
  await page.locator('#pool-add-btn').click();
  await page.locator('[data-pick-target="c-pipeline_model_dir"]').click();
  await stateWhen(node, s => s.settings.pipeline_model_dir === pickedModel);
  await page.waitForFunction(expected => (document.getElementById('c-pipeline_model_dir') as HTMLInputElement)?.value === expected, pickedModel);

  // Settings -> General -> Choose folder for Downloaded models folder (zero typed path!)
  await page.locator('#nav button[data-view="settings"]').click();
  await page.locator('[data-pick-target="s-models_dir"]').click();
  await stateWhen(node, s => s.settings.models_dir === pickedModelsDir);
  await page.waitForFunction(() => document.getElementById('s-models_dir-display').dataset.empty === 'false');
});
