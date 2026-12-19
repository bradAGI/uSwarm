// PUT /api/settings as anything on this machine can send it: the control API has no token on
// loopback, so a change asked there may not grant trust or name a program for the node to run.
// A machine joins `own_machines` only by pairing, and `pipeline_python` is set only to a program
// the owner chose in the native picker; the node keeps every other setting as before.
import assert from 'node:assert/strict';
import { join } from 'node:path';
import test from 'node:test';

import { ALONE, request, scratchDir, startNode } from '../../../support/helpers.ts';

const PAIRED = 'a'.repeat(32);
const INTRUDER = 'b'.repeat(32);

// A desktop shell whose file picker answers `picked`, as if the owner chose it.
const shellPicking = picked => ({
  version: '0.0.0-test',
  idleSeconds: () => 0,
  onBattery: () => false,
  updates: () => ({ status: 'idle' }),
  pickPath: async () => ({ path: picked, canceled: false }),
});

test('own_machines only shortens over the API: a machine joins it by pairing alone', async t => {
  const node = await startNode(t, { ...ALONE, own_machines: [PAIRED] });

  const added = await request(node, 'PUT', '/api/settings', { own_machines: [PAIRED, INTRUDER] });
  assert.equal(added.status, 400);
  assert.match(added.body.errors.own_machines, /only by pairing/);
  assert.deepEqual(node.facade.state().settings.own_machines, [PAIRED]);

  const kept = await request(node, 'PUT', '/api/settings', { own_machines: [PAIRED], nickname: 'kept' });
  assert.equal(kept.status, 200);
  const removed = await request(node, 'PUT', '/api/settings', { own_machines: [] });
  assert.equal(removed.status, 200);
  assert.deepEqual(node.facade.state().settings.own_machines, []);
});

test('pipeline_python is set over the API only to a program the owner chose in the picker', async t => {
  const chosen = join(await scratchDir(), 'python.exe');
  const node = await startNode(t, { ...ALONE }, undefined, { shell: shellPicking(chosen) });

  const named = await request(node, 'PUT', '/api/settings', { pipeline_python: join(await scratchDir(), 'anything.exe') });
  assert.equal(named.status, 400);
  assert.match(named.body.errors.pipeline_python, /file picker/);
  assert.equal(node.facade.state().settings.pipeline_python, '');

  const picked = await request(node, 'POST', '/api/dialog/pick', { kind: 'file', title: 'Choose Python executable' });
  assert.equal(picked.body.path, chosen);
  assert.equal((await request(node, 'PUT', '/api/settings', { pipeline_python: chosen })).status, 200);
  assert.equal(node.facade.state().settings.pipeline_python, chosen);
  // Clearing it, or sending the value it has, is always allowed.
  assert.equal((await request(node, 'PUT', '/api/settings', { pipeline_python: chosen, nickname: 'same' })).status, 200);
  assert.equal((await request(node, 'PUT', '/api/settings', { pipeline_python: '' })).status, 200);
});
