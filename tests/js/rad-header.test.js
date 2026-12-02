// What a .rad container, the radiance engine's model file, says about itself (server/rad-header.js).
// The files are written here as radiance lays them out (tests/js/rad-file.js); damaged and hostile
// ones are those files with a field changed.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { open, truncate } from 'node:fs/promises';
import { join } from 'node:path';

import { RadError, convertedFrom, readRad } from '../../server/rad-header.js';
import { RAD_ENTRY, RAD_ENTRY_BYTES, RAD_HEADER, writtenRad } from './rad-file.js';
import { scratchDir } from './helpers.js';

const CREATED_BY = 'rad-convert Nov 12 2026 from Qwen/Qwen3.8-Flash-Next';
const EXPERTS = 4;
const EXPERTS_USED = 1;
const LAYERS = 2;
const CONTEXT = 262_144;

// As rad-convert writes them: an int8 trunk, 4-bit codes into a sixteen-value table for the
// experts (two adjacent entries per expert, each layer's experts together), bf16 norms.
const ENCODINGS = [
  { scheme: 'affine', planes: [{ role: 'codes', dtype: 'i8', block: [1, 1] }, { role: 'scale', dtype: 'bf16', block: [1, 128] }] },
  { scheme: 'affine', transform: 'fwht128', planes: [{ role: 'codes', dtype: 'u4', block: [1, 1] }, { role: 'scale', dtype: 'fp8_e4m3', block: [1, 64] }, { role: 'table', dtype: 'bf16', table: [1, 16] }] },
  { scheme: 'plain', planes: [{ role: 'codes', dtype: 'bf16', block: [1, 1] }] },
];
const [INT8, CODEBOOK4, BF16] = [0, 1, 2];
const TRUNK = [
  { name: 'token_embd.weight', encoding: INT8, shape: [512, 256] },
  ...Array.from({ length: LAYERS }, (_, layer) => [
    { name: `blk.${layer}.attn_norm.weight`, encoding: BF16, shape: [256] },
    { name: `blk.${layer}.attn_qkv.weight`, encoding: INT8, shape: [768, 256] },
  ]).flat(),
];
const EXPERT_ENTRIES = Array.from({ length: LAYERS }, (_, layer) => Array.from({ length: EXPERTS }, (_, expert) => [
  { name: `blk.${layer}.ffn_gate_up_exps.${expert}.weight`, encoding: CODEBOOK4, shape: [256, 256], layer, expert, slot: 0, quantizer: 'gptq', options: 'group=64' },
  { name: `blk.${layer}.ffn_down_exps.${expert}.weight`, encoding: CODEBOOK4, shape: [256, 128], layer, expert, slot: 1, quantizer: 'gptq', options: 'group=64' },
]).flat()).flat();
const MOE = {
  architecture: 'qwen4exp',
  name: 'Flash-Next test',
  createdBy: CREATED_BY,
  recipe: 'blk.*.ffn_*_exps.*.weight gptq table=w4nl group=64\n',
  metadata: { n_ctx_train: CONTEXT, n_expert: EXPERTS, n_expert_used: EXPERTS_USED, rope_theta: { f64: 1e7 }, model_type: 'qwen4_exp' },
  encodings: ENCODINGS,
  entries: [...TRUNK, ...EXPERT_ENTRIES],
};
const elementsOf = shape => shape.reduce((product, n) => product * n, 1);
const parametersOf = entries => entries.reduce((sum, entry) => sum + elementsOf(entry.shape), 0);

async function written(spec = MOE) {
  const path = join(await scratchDir(), 'model.rad');
  return { path, ...(await writtenRad(path, spec)) };
}

// Writes `value` over the bytes at `at` of the file at `path`.
async function patched(path, at, value) {
  const file = await open(path, 'r+');
  try {
    const bytes = Buffer.alloc(typeof value === 'bigint' ? 8 : 4);
    if (typeof value === 'bigint') bytes.writeBigUInt64LE(value);
    else bytes.writeUInt32LE(value);
    await file.write(bytes, 0, bytes.length, at);
  } finally {
    await file.close();
  }
}

test('a container gives its architecture, its name, its source, its context and its size, counted from its own directory', async () => {
  const { path, size, layout } = await written();
  const header = await readRad(path);
  assert.deepEqual(
    [header.version, header.architecture, header.model_name, header.created_by, header.converted_from, header.file_bytes, header.metadata],
    [2, 'qwen4exp', 'Flash-Next test', CREATED_BY, 'Qwen/Qwen3.8-Flash-Next', size, { n_ctx_train: CONTEXT, n_expert: EXPERTS, n_expert_used: EXPERTS_USED }]);
  assert.equal(header.parameters, parametersOf(MOE.entries));
  const entryBytes = layout.entryBytes.reduce((sum, bytes) => sum + bytes, 0);
  assert.equal(header.weight_bytes, entryBytes);
  // A token goes through one expert of four in each layer: the other three quarters of the experts' bytes are not read for it.
  const expertBytes = layout.entryBytes.slice(TRUNK.length).reduce((sum, bytes) => sum + bytes, 0);
  assert.equal(header.active_bytes, size - Math.floor(expertBytes * (1 - EXPERTS_USED / EXPERTS)));
  // How its weights are stored, by kind and width, each with the weights stored so.
  const parts = Object.fromEntries(header.stored_as.map(({ scheme, bits, parameters }) => [`${scheme} ${bits}`, parameters]));
  assert.deepEqual(parts, {
    'int 8': parametersOf(TRUNK.filter(entry => entry.encoding === INT8)),
    'null 4': parametersOf(EXPERT_ENTRIES),
    'bf 16': parametersOf(TRUNK.filter(entry => entry.encoding === BF16)),
  });
});

test('a dense container, or one whose expert counts cannot be true, is read whole for every token', async () => {
  const dense = await written({ ...MOE, metadata: { n_ctx_train: CONTEXT }, entries: TRUNK });
  assert.equal((await readRad(dense.path)).active_bytes, dense.size);
  for (const metadata of [{ n_expert: EXPERTS }, { n_expert: EXPERTS, n_expert_used: 0 }, { n_expert: EXPERTS, n_expert_used: EXPERTS + 1 }, { n_expert: 'four', n_expert_used: 1 }]) {
    const { path, size } = await written({ ...MOE, metadata });
    assert.equal((await readRad(path)).active_bytes, size, JSON.stringify(metadata));
  }
});

test('how each weight is stored is read from its encoding: its codes\' dtype, a table or grid they index, and the scale beside them', async () => {
  const kindOf = async encoding => {
    const { path } = await written({ ...MOE, encodings: [encoding], entries: [{ name: 'w', encoding: 0, shape: [64, 64] }] });
    return (await readRad(path)).stored_as.map(({ scheme, bits }) => ({ scheme, bits }));
  };
  const affine = (codes, scale, more = []) => ({ scheme: 'affine', planes: [{ role: 'codes', dtype: codes, block: [1, 1] }, { role: 'scale', dtype: scale, block: [1, 32] }, ...more] });
  assert.deepEqual(await kindOf({ scheme: 'plain', planes: [{ role: 'codes', dtype: 'f16', block: [1, 1] }] }), [{ scheme: 'fp', bits: 16 }]);
  assert.deepEqual(await kindOf({ scheme: 'plain', planes: [{ role: 'codes', dtype: 'f32', block: [1, 1] }] }), [{ scheme: 'fp', bits: 32 }]);
  assert.deepEqual(await kindOf(affine('fp8_e4m3', 'f32')), [{ scheme: 'fp', bits: 8 }]);
  assert.deepEqual(await kindOf(affine('u4', 'f16')), [{ scheme: 'int', bits: 4 }]);
  // OCP's microscaling floats share a power-of-two scale per block; NVIDIA's 4-bit float an E4M3 one.
  assert.deepEqual(await kindOf(affine('fp4_e2m1', 'e8m0')), [{ scheme: 'mxfp', bits: 4 }]);
  assert.deepEqual(await kindOf(affine('fp4_e2m1', 'fp8_e4m3')), [{ scheme: 'nvfp', bits: 4 }]);
  // Codes into a table of values are no grid of integers.
  assert.deepEqual(await kindOf(affine('u4', 'f16', [{ role: 'table', dtype: 'bf16', table: [1, 16] }])), [{ scheme: null, bits: 4 }]);
  // One code for a vector of eight values, as llama.cpp's IQ2 lattices store them, has no one width per weight.
  assert.deepEqual(await kindOf({ scheme: 'affine', planes: [{ role: 'codes', dtype: 'u8', block: [1, 8] }, { role: 'grid', dtype: 'i8', table: [256, 8] }, { role: 'scale', dtype: 'f16', block: [1, 256] }] }), [{ scheme: null, bits: null }]);
  // A quantizer's own scheme is read for the width of its codes only.
  assert.deepEqual(await kindOf({ scheme: 'trellis', transform: 'fwht128', planes: [{ role: 'codes', dtype: 'u4', block: [1, 1] }, { role: 'scale', dtype: 'f32', block: [1, 0] }, { role: 'trellis', dtype: 'i8', table: [256, 1] }] }), [{ scheme: null, bits: 4 }]);
});

test('a name rad-convert gives a container without one is its architecture, which is no name', async () => {
  const { path } = await written({ ...MOE, name: MOE.architecture });
  assert.equal((await readRad(path)).model_name, null);
});

test('the source is the checkpoint rad-convert says it converted, and only a Hugging Face repository it names as such', () => {
  // The wording of src/tools/rad_convert.cpp: "rad-convert " __DATE__ " from " and the checkpoint's last two path components.
  assert.equal(convertedFrom(CREATED_BY), 'Qwen/Qwen3.8-Flash-Next');
  // __DATE__ pads a day before the tenth with a space.
  assert.equal(convertedFrom('rad-convert Nov  2 2026 from Qwen/Qwen3.8-Flash-Next'), 'Qwen/Qwen3.8-Flash-Next');
  // A container extended in place names each checkpoint it took weights from: one source only when they are one.
  assert.equal(convertedFrom(`${CREATED_BY}; extended in place by rad-convert Nov 20 2026 from Qwen/Qwen3.8-Flash-Next`), 'Qwen/Qwen3.8-Flash-Next');
  assert.equal(convertedFrom(`${CREATED_BY}; extended in place by rad-convert Nov 20 2026 from someone/a-vision-tower`), null);
  for (const unsure of [
    '', 'format_test', 'rad-convert from Qwen/Qwen3-0.6B', 'rad-convert Nov 12 2026 from ',
    // A checkpoint in the Hugging Face cache ends in its snapshot's commit, which is no repository.
    `rad-convert Nov 12 2026 from snapshots/${'a'.repeat(40)}`,
    'rad-convert Nov 12 2026 from ../etc', 'rad-convert Nov 12 2026 from Qwen/Qwen3-0.6B trailing words', 'rad-convert Nov 12 2026 from a/b/c',
    'made by hand; rad-convert Nov 12 2026 from Qwen/Qwen3-0.6B', null, 42,
  ]) assert.equal(convertedFrom(unsure), null, JSON.stringify(unsure));
});

test('a file that is not a container radiance reads is refused without reading on', async () => {
  const refused = async (change, label) => {
    const { path, size, layout } = await written();
    await change({ path, size, layout });
    await assert.rejects(readRad(path), RadError, label);
  };
  await refused(({ path }) => patched(path, RAD_HEADER.magic, 0x46554747), 'a GGUF magic');
  await refused(({ path }) => patched(path, RAD_HEADER.version, 1), 'an earlier version');
  await refused(({ path }) => patched(path, RAD_HEADER.version, 3), 'a later version');
  await refused(({ path, size }) => truncate(path, size - 4096), 'a file cut short of what its header says');
  await refused(({ path }) => truncate(path, 100), 'a file shorter than a header');
  await refused(({ path }) => patched(path, RAD_HEADER.created_by, 2n ** 40n), 'a string outside the string blob');
  // Its second byte is the first letter of the architecture.
  await refused(({ path }) => patched(path, RAD_HEADER.str_bytes, 2n), 'a string blob that does not end in NUL');
  const entry = (layout, i, field) => layout.dirOff + i * RAD_ENTRY_BYTES + RAD_ENTRY[field];
  await refused(({ path, layout }) => patched(path, entry(layout, 0, 'rank'), 0), 'a weight of no rank');
  await refused(({ path, layout }) => patched(path, entry(layout, 0, 'rank'), 7), 'a weight of more than six dimensions');
  await refused(({ path, layout }) => patched(path, entry(layout, 0, 'shape'), 0xffff_ffff_ffff_fff0n), 'a negative extent');
  await refused(({ path, layout }) => patched(path, entry(layout, 0, 'enc'), ENCODINGS.length), 'an encoding past the table');
  await refused(({ path, size, layout }) => patched(path, entry(layout, 1, 'offset'), BigInt(size)), 'a weight placed past the end');
  await refused(({ path, layout }) => patched(path, entry(layout, 1, 'name'), 2n ** 40n), 'a weight named outside the string blob');
});

test('counts a hostile file declares are checked against the file before anything is set aside for them', async () => {
  for (const field of ['meta_count', 'dir_count', 'enc_count']) {
    for (const count of [2n ** 63n, 2n ** 40n, 0x0AAA_AAAA_AAAA_AAABn]) {
      const { path } = await written();
      await patched(path, RAD_HEADER[field], count);
      await assert.rejects(readRad(path), RadError, `${field} of ${count}`);
    }
  }
  // A table placed past the end of the file, or a string blob longer than the file.
  for (const [field, value] of [['dir_off', 2n ** 62n], ['str_bytes', 2n ** 62n], ['enc_off', 2n ** 64n - 8n]]) {
    const { path } = await written();
    await patched(path, RAD_HEADER[field], value);
    await assert.rejects(readRad(path), RadError, field);
  }
});

test('a file the system will not open is the system\'s error, not a judgment of the file', async () => {
  await assert.rejects(readRad(join(await scratchDir(), 'missing.rad')), { code: 'ENOENT' });
});
