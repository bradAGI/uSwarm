// What the models on this device take on disk (src/shared/ui/disk-usage.ts).
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { diskUsage } from '../../../src/shared/ui/disk-usage.ts';

test('each model is counted once, by its file or folder, else by its id', () => {
  assert.deepEqual(diskUsage([
    { model_id: 'a', local_path: '/m/a.gguf', file_bytes: 100 },
    { model_id: 'a', local_path: '/m/a.gguf', file_bytes: 100 },
    { model_id: 'b', local_path: null, file_bytes: 50 },
    { model_id: 'b', file_bytes: 50 },
    { model_id: 'c', file_bytes: null },
  ]), { bytes: 150, count: 2, unsized: 1 });
  assert.deepEqual(diskUsage([]), { bytes: 0, count: 0, unsized: 0 });
});
