// µSwarm's environment variables, and the deprecated spelling read for one release.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { deleteEnv, envName, envOf, withCurrentNames } from '../../../src/server/config/env.ts';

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
