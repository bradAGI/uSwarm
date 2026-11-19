// The GGUF header reader, against real files and against damaged copies of them.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { readFile, readdir, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { promisify } from 'node:util';

import { GgufError, readGguf } from '../../server/gguf-header.js';
import { BIG_ENDIAN_MODEL, MODEL, MODEL_PARAMETERS, scratchDir } from './helpers.js';

const run = promisify(execFile);

// Where the fixture's header keeps its counts and the length of its first key.
const TENSOR_COUNT_AT = 8;
const PAIR_COUNT_AT = 16;
const FIRST_KEY_LENGTH_AT = 24;
const ABSURD = 2n ** 60n;
const MEBIBYTE = 2 ** 20;

async function damagedCopy(change) {
  const bytes = await readFile(MODEL);
  const path = join(await scratchDir(), 'damaged.gguf');
  await writeFile(path, change(bytes));
  return path;
}

test('the header of a real file gives its version, its general metadata and its true size', async () => {
  const header = await readGguf(MODEL);
  const { size } = await stat(MODEL);

  assert.equal(header.version, 3);
  assert.equal(header.little_endian, true);
  assert.equal(header.parameters, MODEL_PARAMETERS);
  assert.equal(header.file_bytes, size);
  // Every weight of this file is a 32-bit float.
  assert.equal(header.tensor_bytes, MODEL_PARAMETERS * 4);
  assert.equal(header.metadata['general.architecture'], 'llama');
  assert.equal(header.metadata['general.name'], 'llama');
  assert.deepEqual(header.files, [MODEL]);
});

test('a big-endian file reads the same as its little-endian twin', async () => {
  const [big, little] = await Promise.all([readGguf(BIG_ENDIAN_MODEL), readGguf(MODEL)]);

  assert.equal(big.little_endian, false);
  assert.deepEqual({ ...big, little_endian: true, files: little.files }, little);
});

test('a model split into shards is counted whole, from whichever shard is named', async () => {
  const dir = await scratchDir();
  await run('llama-gguf-split', ['--split', '--split-max-tensors', '20', MODEL, join(dir, 'split')]);
  const shards = (await readdir(dir)).sort().map(name => join(dir, name));
  const sizes = await Promise.all(shards.map(async shard => (await stat(shard)).size));
  assert.equal(shards.length, 3);

  for (const shard of shards) {
    const header = await readGguf(shard);
    assert.equal(header.parameters, MODEL_PARAMETERS);
    assert.equal(header.tensor_bytes, MODEL_PARAMETERS * 4);
    assert.equal(header.file_bytes, sizes.reduce((sum, size) => sum + size));
    assert.equal(header.metadata['general.architecture'], 'llama');
    assert.deepEqual(header.files, shards);
  }
});

test('a split model with a shard missing is rejected', async () => {
  const dir = await scratchDir();
  await run('llama-gguf-split', ['--split', '--split-max-tensors', '20', MODEL, join(dir, 'split')]);
  const [first] = (await readdir(dir)).sort();
  const alone = join(await scratchDir(), first);
  await writeFile(alone, await readFile(join(dir, first)));

  await assert.rejects(readGguf(alone), GgufError);
});

test('a file cut short anywhere in its header is rejected', async () => {
  const { file_bytes, tensor_bytes } = await readGguf(MODEL);
  const headerBytes = file_bytes - tensor_bytes;

  for (const length of [0, 3, 4, 12, 24, 100, Math.floor(headerBytes / 2), headerBytes - 40]) {
    const path = await damagedCopy(bytes => bytes.subarray(0, length));
    await assert.rejects(readGguf(path), GgufError, `cut at ${length} bytes`);
  }
});

test('a file that is not GGUF is rejected', async () => {
  await assert.rejects(readGguf(join(import.meta.dirname, 'helpers.js')), GgufError);
  await assert.rejects(readGguf(await damagedCopy(bytes => (bytes.writeUInt32LE(1, 4), bytes))), GgufError, 'version 1');
  await assert.rejects(readGguf(await damagedCopy(bytes => (bytes.writeUInt32LE(99, 4), bytes))), GgufError, 'a version nobody defined');
});

test('a length no file could hold is rejected without setting memory aside for it', async () => {
  for (const offset of [TENSOR_COUNT_AT, PAIR_COUNT_AT, FIRST_KEY_LENGTH_AT]) {
    const path = await damagedCopy(bytes => (bytes.writeBigUInt64LE(ABSURD, offset), bytes));
    const before = process.memoryUsage().arrayBuffers;
    await assert.rejects(readGguf(path), GgufError, `absurd length at byte ${offset}`);
    assert.ok(process.memoryUsage().arrayBuffers - before < 16 * MEBIBYTE);
  }
});

test('a file that is missing is reported as such, not as a bad file', async () => {
  await assert.rejects(readGguf(join(await scratchDir(), 'absent.gguf')), { code: 'ENOENT' });
});
