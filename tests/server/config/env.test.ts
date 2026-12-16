// µSwarm's environment variables, and the deprecated spelling read for one release.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { deleteEnv, envName, envOf, withCurrentNames } from '../../../src/server/config/env.ts';
import { sanitizedWorkerEnv } from '../../../src/server/pipeline/cluster/stage-worker.ts';

test('a variable is read as USWARM_<NAME>, and the deprecated spelling only where that is not set', () => {
  assert.equal(envName('PORT'), 'USWARM_PORT');
  assert.equal(envOf('PORT', { USWARM_PORT: '9000' }), '9000');
  assert.equal(envOf('PORT', { SIDECAR_PORT: '9001' }), '9001');
  assert.equal(envOf('PORT', { SIDECAR_PORT: '9001', USWARM_PORT: '9000' }), '9000');
  // Set but empty is set: an empty new spelling still wins.
  assert.equal(envOf('PORT', { SIDECAR_PORT: '9001', USWARM_PORT: '' }), '');
  assert.equal(envOf('PORT', {}), undefined);
});

test('a secret is removed in both spellings, and children are given only the new names', () => {
  const env = { USWARM_ENGINE_KEYS: 'a', SIDECAR_ENGINE_KEYS: 'b', PATH: '/bin' };
  deleteEnv('ENGINE_KEYS', env);
  assert.deepEqual(env, { PATH: '/bin' });
  assert.deepEqual(withCurrentNames({ SIDECAR_MLX_COMPILE: '0', SIDECAR_PORT: '1', USWARM_PORT: '2', PATH: '/bin' }),
    { USWARM_MLX_COMPILE: '0', USWARM_PORT: '2', PATH: '/bin' });
});

test('sanitizedWorkerEnv forwards only allowlisted worker tuning vars and strips app-level secrets', () => {
  const out = sanitizedWorkerEnv({ USWARM_IPC_TOKEN: 'injected-token' }, {
    PATH: '/bin',
    USWARM_CUDA_GRAPHS: '0',
    SIDECAR_TORCH_KV_BITS: '8',
    USWARM_CONTROL_TOKEN: 'secret-control',
    SIDECAR_CONTROL_TOKEN: 'secret-old-control',
    USWARM_ENGINE_KEYS: 'secret-keys',
    USWARM_IPC_TOKEN: 'ambient-token',
    USWARM_TLS_KEY_PEM: 'ambient-key',
    OPENAI_API_KEY: 'sk-secret',
  });
  assert.equal(out.USWARM_CUDA_GRAPHS, '0');
  assert.equal(out.USWARM_TORCH_KV_BITS, '8');
  assert.equal(out.USWARM_IPC_TOKEN, 'injected-token');
  assert.equal(out.USWARM_CONTROL_TOKEN, undefined);
  assert.equal(out.SIDECAR_CONTROL_TOKEN, undefined);
  assert.equal(out.USWARM_ENGINE_KEYS, undefined);
  assert.equal(out.USWARM_TLS_KEY_PEM, undefined);
  assert.equal(out.OPENAI_API_KEY, undefined);
});
