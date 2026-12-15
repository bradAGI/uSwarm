// The GGUF header reader, against real files and against damaged copies of them.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { readFile, readdir, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { promisify } from 'node:util';

import { GgufError, readGguf } from '../../../src/server/models/gguf-header.ts';
import { countWeights } from '../../../src/server/models/hf-snapshot.ts';
import { BIG_ENDIAN_MODEL, MODEL, MODEL_PARAMETERS, scratchDir, writtenGguf } from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';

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
  // It has no experts: every weight is read for every token.
  assert.equal(header.active_bytes, size);
});

test('the tensor type most tensors of a file have is the one llama-quantize chose for it, across all the shards of a split file', { skip: await absent('llama-quantize', 'llama-gguf-split') }, async () => {
  // GGML_TYPE_F32, _Q8_0 and _BF16 in llama.cpp's ggml/include/ggml.h; LLAMA_FTYPE_MOSTLY_Q8_0 and _BF16 in include/llama.h.
  const [F32, Q8_0, BF16] = [0, 8, 30];
  const dir = await scratchDir();
  assert.equal((await readGguf(MODEL)).common_tensor_type, F32);
  for (const [type, tensorType, fileType] of [['Q8_0', Q8_0, 7], ['BF16', BF16, 32]] as [string, number, number][]) {
    const path = join(dir, `${type}.gguf`);
    await run('llama-quantize', [MODEL, path, type]);
    const header = await readGguf(path);
    assert.deepEqual([header.common_tensor_type, header.metadata['general.file_type']], [tensorType, fileType], type);
    // One shard of a few tensors may hold mostly others: the count is over every shard.
    await run('llama-gguf-split', ['--split-max-tensors', '5', path, join(dir, `${type}-split`)]);
    const shards = (await readdir(dir)).filter(name => name.startsWith(`${type}-split`)).sort();
    assert.ok(shards.length > 2, type);
    for (const shard of shards) assert.equal((await readGguf(join(dir, shard))).common_tensor_type, tensorType, `${type} ${shard}`);
  }
  // A file without tensors has no commonest type.
  const empty = join(dir, 'empty.gguf');
  await writtenGguf(empty, { metadata: { 'general.architecture': 'llama' }, tensors: [] });
  assert.equal((await readGguf(empty)).common_tensor_type, null);
});

// A mixture-of-experts model in the shape llama.cpp writes one: each layer's experts stacked
// in one tensor per projection, beside a router and weights every token goes through.
const EXPERTS = 8;
const MOE_TENSORS: [string, number][] = [
  ['token_embd.weight', 4096],
  ['blk.0.attn_q.weight', 1024],
  ['blk.0.ffn_gate_inp.weight', 64],
  ['blk.0.ffn_gate_exps.weight', 8192],
  ['blk.0.ffn_up_exps.weight', 8192],
  ['blk.0.ffn_down_exps.weight', 8192],
  ['blk.0.ffn_gate_shexp.weight', 1024],
  ['blk.1.ffn_gate_inp.weight', 64],
  ['blk.1.ffn_gate_up_exps.weight', 16384],
  ['blk.1.ffn_down_exps.weight', 8192],
  ['output.weight', 4096],
];
const isExpertTensor = name => /_exps\.weight$/.test(name);
const layerOf = name => Number(name.split('.')[1]);

async function moeModel(metadata, tensors = MOE_TENSORS) {
  const path = join(await scratchDir(), 'moe.gguf');
  const sizes = await writtenGguf(path, { metadata: { 'general.architecture': 'moe-test', 'general.name': 'MoE', ...metadata }, tensors });
  // The bytes of expert weights, in all and by layer.
  const expertBytes = (layer => [...sizes as Map<string, number>].filter(([name]) => isExpertTensor(name) && (layer === undefined || layerOf(name) === layer)).reduce((sum, [, bytes]) => sum + bytes, 0)) as (layer?: number) => number;
  return { path, expertBytes };
}

test('the active size of a mixture-of-experts model leaves out the experts a token does not go through', { skip: await absent('llama-gguf') }, async () => {
  const { path, expertBytes } = await moeModel({ 'moe-test.expert_count': EXPERTS, 'moe-test.expert_used_count': 2 });
  const header = await readGguf(path);
  const { size } = await stat(path);

  assert.equal(header.file_bytes, size);
  assert.equal(header.parameters, MOE_TENSORS.reduce((sum, [, elements]) => sum + elements, 0));
  // Two experts of eight are read: three quarters of the expert weights are not. The router, the shared expert and the rest all are.
  assert.equal(expertBytes(), (3 * 8192 + 16384 + 8192) * 4);
  assert.equal(header.active_bytes, size - expertBytes() * 6 / 8);

  // llama.cpp's own reader takes the file for GGUF, so the layout this was read from is the real one.
  const { stdout } = await run('llama-gguf', [path, 'r', 'n']);
  assert.match(stdout, new RegExp(`n_tensors:\\s+${MOE_TENSORS.length}`));
});

test('the experts used may be stated layer by layer', async () => {
  const { path, expertBytes } = await moeModel({ 'moe-test.expert_count': EXPERTS, 'moe-test.expert_used_count': [2, 4] });
  const header = await readGguf(path);
  assert.equal(header.active_bytes, header.file_bytes - expertBytes(0) * 6 / 8 - expertBytes(1) * 4 / 8);
});

test('experts kept one tensor each, as older files keep them, count the same', async () => {
  // Those files have a gate and an up projection per expert, never the two in one tensor.
  const stacked = MOE_TENSORS.filter(([name]) => !name.includes('gate_up'));
  const split = stacked.flatMap(([name, elements]) => (isExpertTensor(name)
    ? Array.from({ length: EXPERTS }, (_, expert) => [name.replace('_exps.weight', `.${expert}.weight`), elements / EXPERTS])
    : [[name, elements]])) as [string, number][];
  const merged = await readGguf((await moeModel({ 'moe-test.expert_count': EXPERTS, 'moe-test.expert_used_count': 2 }, stacked)).path);
  const legacy = await readGguf((await moeModel({ 'moe-test.expert_count': EXPERTS, 'moe-test.expert_used_count': 2 }, split)).path);
  assert.equal(legacy.file_bytes - legacy.active_bytes, merged.file_bytes - merged.active_bytes);
  assert.ok(legacy.active_bytes < legacy.file_bytes);
});

test('a model is taken as dense unless its own architecture states how many experts it has and uses', async () => {
  const dense = [
    {},
    { 'moe-test.expert_count': EXPERTS },
    { 'moe-test.expert_used_count': 2 },
    // More used than there are, none used, or none at all: not a statement to work from.
    { 'moe-test.expert_count': EXPERTS, 'moe-test.expert_used_count': EXPERTS + 1 },
    { 'moe-test.expert_count': EXPERTS, 'moe-test.expert_used_count': 0 },
    { 'moe-test.expert_count': 0, 'moe-test.expert_used_count': 0 },
    { 'moe-test.expert_count': 'eight', 'moe-test.expert_used_count': 'two' },
    // Counts under another architecture's name say nothing of this model.
    { 'other.expert_count': EXPERTS, 'other.expert_used_count': 2 },
  ];
  for (const metadata of dense) {
    const header = await readGguf((await moeModel(metadata)).path);
    assert.equal(header.active_bytes, header.file_bytes, JSON.stringify(metadata));
  }
  // A layer whose count is missing or impossible is read whole; the others are not.
  const { path } = await moeModel({ 'moe-test.expert_count': EXPERTS, 'moe-test.expert_used_count': [EXPERTS + 1] });
  const partly = await readGguf(path);
  assert.equal(partly.active_bytes, partly.file_bytes);
  const stated = await moeModel({ 'moe-test.expert_count': EXPERTS, 'moe-test.expert_used_count': [0, 1] });
  const header = await readGguf(stated.path);
  assert.equal(header.active_bytes, header.file_bytes - stated.expertBytes(1) * 7 / 8);
});

test('a split mixture-of-experts model has the same active size from whichever shard is named', { skip: await absent('llama-gguf-split') }, async () => {
  const { path, expertBytes } = await moeModel({ 'moe-test.expert_count': EXPERTS, 'moe-test.expert_used_count': 2 });
  const dir = await scratchDir();
  await run('llama-gguf-split', ['--split', '--split-max-tensors', '4', path, join(dir, 'split')]);
  const shards = (await readdir(dir)).sort().map(name => join(dir, name));
  assert.equal(shards.length, 3);
  for (const shard of shards) {
    const header = await readGguf(shard);
    assert.equal(header.file_bytes - header.active_bytes, expertBytes() * 6 / 8);
  }
});

test('a tensor table that places its data outside the file never makes the active size more than the file or less than nothing', async () => {
  const { path } = await moeModel({ 'moe-test.expert_count': EXPERTS, 'moe-test.expert_used_count': 1 });
  const bytes = await readFile(path);
  // Where the first expert tensor's data is said to start: the eight bytes that end its entry in the table.
  const name = Buffer.from('blk.0.ffn_gate_exps.weight');
  const offsetAt = bytes.indexOf(name) + name.length + 4 + 8 + 4;
  for (const offset of [0n, 2n ** 40n, 2n ** 63n]) {
    bytes.writeBigUInt64LE(offset, offsetAt);
    const moved = join(await scratchDir(), 'moved.gguf');
    await writeFile(moved, bytes);
    const header = await readGguf(moved);
    assert.ok(header.active_bytes > 0 && header.active_bytes <= header.file_bytes, `offset ${offset}`);
  }
});

test('a big-endian file reads the same as its little-endian twin', async () => {
  const [big, little] = await Promise.all([readGguf(BIG_ENDIAN_MODEL), readGguf(MODEL)]);

  assert.equal(big.little_endian, false);
  assert.deepEqual({ ...big, little_endian: true, files: little.files }, little);
});

test('a model split into shards is counted whole, from whichever shard is named', { skip: await absent('llama-gguf-split') }, async () => {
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

test('a split model with a shard missing is rejected', { skip: await absent('llama-gguf-split') }, async () => {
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
  await assert.rejects(readGguf(join(import.meta.dirname, '../../support/helpers.ts')), GgufError);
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

test('a split GGUF sibling shard outside allowFile is rejected', { skip: await absent('llama-gguf-split') }, async () => {
  const dir = await scratchDir();
  await run('llama-gguf-split', ['--split', '--split-max-tensors', '20', MODEL, join(dir, 'split')]);
  const [first, second] = (await readdir(dir)).sort().map(name => join(dir, name));
  await assert.rejects(readGguf(first, { allowFile: async file => file !== second }), GgufError);
});

test('a safetensors file whose JSON header is null yields null instead of throwing', async () => {
  const dir = await scratchDir();
  const payload = Buffer.from('null');
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(payload.length));
  await writeFile(join(dir, 'model.safetensors'), Buffer.concat([len, payload]));
  assert.equal(await (countWeights as (dir: string, quantization?: unknown) => Promise<unknown>)(dir), null);
});
