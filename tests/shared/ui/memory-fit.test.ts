// The "fits in memory" hint Get Models shows beside each file (src/shared/ui/memory-fit.ts).
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { memoryFit, memoryRoom } from '../../../src/shared/ui/memory-fit.ts';

const GIB = 1024 ** 3;

test('the memory a model can run from is the larger of the GPU\'s and the system\'s, or three quarters of unified memory', () => {
  assert.equal(memoryRoom({ system_memory_gb: 32, env: { vram_mb: 24 * 1024 } }), 32 * GIB);
  assert.equal(memoryRoom({ system_memory_gb: 16, env: { vram_mb: 24 * 1024 } }), 24 * GIB);
  assert.equal(memoryRoom({ system_memory_gb: 64, unified_memory: true }), 48 * GIB);
  assert.equal(memoryRoom({ system_memory_gb: 0 }), null);
  assert.equal(memoryRoom(null), null);
});

test('a file fits with a fifth more within 80% of the memory, is tight within all of it, and is otherwise too large', () => {
  const room = 10 * GIB;
  assert.equal(memoryFit(6 * GIB, room), 'fits');
  assert.equal(memoryFit((8 * GIB) / 1.2, room), 'fits');
  assert.equal(memoryFit(7 * GIB, room), 'tight');
  assert.equal(memoryFit((10 * GIB) / 1.2, room), 'tight');
  assert.equal(memoryFit(9 * GIB, room), 'too-large');
  assert.equal(memoryFit(null, room), null);
  assert.equal(memoryFit(GIB, null), null);
});
