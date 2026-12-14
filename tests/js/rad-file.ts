// Writes real .rad containers, the model files of the radiance engine, laid out as its own
// reader takes them: radiance's src/abi/rad_format.h for the structures, src/abi/rad_types.h for
// the dtypes, src/abi/rad_encoding.h for the sizes of the planes, and the offsets its
// src/tests/abi_layout_table.h pins. Every weight is zero: no engine could run one, but each is
// laid out as rad-convert writes it, aligned as radiance's reader requires.
import { writeFile } from 'node:fs/promises';

const HEADER_BYTES = 248;
const KV_BYTES = 24;
const ENTRY_BYTES = 136;
const PLANE_ROW_BYTES = 16;
const ENCODING_BYTES = 568;
const ENC_PLANE_BYTES = 64;
const ENC_STR = 24;
const MAX_RANK = 6;
const ALIGN_TABLE = 8;
const ALIGN_POOL = 2 * 1024 * 1024;
const ALIGN_UNIT = 4096;
const ALIGN_SUB = 256;
const MAGIC = 0x31444152;
const FORMAT_VERSION = 2;
const KV_INT = 1;
const KV_STR = 2;
const KV_F64 = 100;
const PLANE_TILED = 0;
const PLANE_TABLE = 1;

export interface RadPlane { role: string; dtype: string; block?: number[]; table?: number[]; [key: string]: any }
export interface RadEncoding { scheme: string; transform?: string; planes: RadPlane[]; [key: string]: any }
export interface RadEntrySpec { name: string; encoding: number; shape: number[]; layer?: number; expert?: number; slot?: number; quantizer?: string; options?: string; [key: string]: any }
export interface RadSpec { architecture: string; name?: string; quant?: string; recipe?: string; createdBy?: string; metadata?: Record<string, any>; encodings: RadEncoding[]; entries: RadEntrySpec[] }

// Header fields by their byte offset (abi_layout_table.h), for tests that damage one.
export const RAD_HEADER = Object.freeze({
  magic: 0, version: 4, file_bytes: 8, arch_id: 16, model_name: 24, quant: 32, recipe: 40, created_by: 48,
  str_off: 56, str_bytes: 64, meta_off: 72, meta_count: 80, dir_off: 88, dir_count: 96, plane_off: 104, plane_count: 112,
  enc_off: 120, enc_count: 128, vocab_off: 136, vocab_bytes: 144, prof_off: 152, prof_count: 160, data_off: 168, data_bytes: 176,
});
// A directory entry's fields by their offset within it.
export const RAD_ENTRY = Object.freeze({ name: 0, quantizer: 8, options: 16, enc: 24, rank: 28, shape: 32, layer: 80, expert: 84, slot: 88, n_planes: 92, plane_first: 96, offset: 104, bytes: 112 });
export const RAD_ENTRY_BYTES = ENTRY_BYTES;

// The core dtypes as rad_types.h numbers them, with the bits of one element.
export const RAD_DTYPES = Object.freeze({
  f32: [1, 32], f16: [2, 16], bf16: [3, 16], fp8_e4m3: [4, 8], fp8_e5m2: [5, 8], i8: [8, 8], u8: [9, 8], i32: [11, 32], i64: [12, 64],
  i4: [16, 4], i2: [17, 2], fp4_e2m1: [18, 4], u4: [19, 4], u2: [20, 2], e8m0: [21, 8], u1: [22, 1], u3: [24, 3], u5: [26, 5], fp6_e2m3: [35, 6],
});

const LAYERS = 2;
const EXPERTS = 4;
// A mixture-of-experts container as rad-convert writes one: an int8 trunk, the experts as 4-bit
// codes into a sixteen-value table (two adjacent entries per expert, each layer's experts
// together), bf16 norms, and what the converter states of the checkpoint. Its encodings, in
// order: int8, the 4-bit codebook, bf16.
export const MOE_RAD: Readonly<RadSpec> = Object.freeze({
  architecture: 'qwen4exp',
  name: 'Flash-Next test',
  createdBy: 'rad-convert Nov 12 2026 from Qwen/Qwen3.8-Flash-Next',
  recipe: 'blk.*.ffn_*_exps.*.weight gptq table=w4nl group=64\n',
  metadata: { n_ctx_train: 262_144, n_expert: EXPERTS, n_expert_used: 1, rope_theta: { f64: 1e7 }, model_type: 'qwen4_exp' },
  encodings: [
    { scheme: 'affine', planes: [{ role: 'codes', dtype: 'i8', block: [1, 1] }, { role: 'scale', dtype: 'bf16', block: [1, 128] }] },
    { scheme: 'affine', transform: 'fwht128', planes: [{ role: 'codes', dtype: 'u4', block: [1, 1] }, { role: 'scale', dtype: 'fp8_e4m3', block: [1, 64] }, { role: 'table', dtype: 'bf16', table: [1, 16] }] },
    { scheme: 'plain', planes: [{ role: 'codes', dtype: 'bf16', block: [1, 1] }] },
  ],
  entries: [
    { name: 'token_embd.weight', encoding: 0, shape: [512, 256] },
    ...Array.from({ length: LAYERS }, (_, layer) => [
      { name: `blk.${layer}.attn_norm.weight`, encoding: 2, shape: [256] },
      { name: `blk.${layer}.attn_qkv.weight`, encoding: 0, shape: [768, 256] },
    ]).flat(),
    ...Array.from({ length: LAYERS }, (_, layer) => Array.from({ length: EXPERTS }, (_, expert) => [
      { name: `blk.${layer}.ffn_gate_up_exps.${expert}.weight`, encoding: 1, shape: [256, 256], layer, expert, slot: 0, quantizer: 'gptq', options: 'group=64' },
      { name: `blk.${layer}.ffn_down_exps.${expert}.weight`, encoding: 1, shape: [256, 128], layer, expert, slot: 1, quantizer: 'gptq', options: 'group=64' },
    ]).flat()).flat(),
  ],
});

const aligned = (value, to) => Math.ceil(value / to) * to;
const elementsOf = shape => shape.reduce((product, n) => product * n, 1);

// rad_enc_view: a weight of shape [d0, ..., dn] is [d0 * ... * d(n-1), dn].
const viewOf = (shape: number[]): [number, number] => [elementsOf(shape.slice(0, -1)), shape.at(-1)];

// rad_enc_plane_bytes: a TABLE plane is its own extents, a TILED one an element a block; every row starts on a byte.
function planeBytes(plane, [rows, cols]) {
  const [planeRows, planeCols] = plane.table ?? plane.block.map((block, i) => (block > 0 ? Math.ceil([rows, cols][i] / block) : 1));
  return planeRows * Math.ceil(planeCols * RAD_DTYPES[plane.dtype][1] / 8);
}

function encodingBytes({ scheme, transform = '', planes }) {
  const bytes = Buffer.alloc(ENCODING_BYTES);
  bytes.write(scheme, 0, ENC_STR - 1);
  bytes.write(transform, ENC_STR, ENC_STR - 1);
  bytes.writeInt32LE(planes.length, 48);
  planes.forEach((plane, i) => {
    const at = 56 + i * ENC_PLANE_BYTES;
    bytes.write(plane.role, at, ENC_STR - 1);
    bytes.writeUInt32LE(RAD_DTYPES[plane.dtype][0], at + 24);
    bytes.writeUInt32LE(plane.table ? PLANE_TABLE : PLANE_TILED, at + 28);
    [...(plane.block ?? [0, 0]), ...(plane.table ?? [0, 0])].forEach((extent, j) => bytes.writeBigInt64LE(BigInt(extent), at + 32 + j * 8));
  });
  return bytes;
}

// Writes at `target` a .rad file and resolves to { size, layout }: its bytes, and where its tables are.
//   architecture, name, quant, recipe, createdBy   the header's strings (`name` defaults to the architecture)
//   metadata    { key: value }: a whole number, a string, or { f64 } for a real one
//   encodings   [{ scheme, transform, planes: [{ role, dtype, block: [rows, cols] } | { role, dtype, table: [rows, cols] }] }]
//   entries     [{ name, encoding, shape, layer, expert, slot, quantizer, options }]: an index into
//               `encodings`, a logical shape, and the movement unit (-1 outside any layer or expert)
export async function writtenRad(target, { architecture, name = architecture, quant = '', recipe = '', createdBy = '', metadata = {}, encodings, entries }: RadSpec) {
  const strings = new Map([['', 0]]);
  let stringBytes = 1;
  const intern = text => {
    if (!strings.has(text)) {
      strings.set(text, stringBytes);
      stringBytes += Buffer.byteLength(text) + 1;
    }
    return strings.get(text);
  };
  const headerStrings = [architecture, name, quant, recipe, createdBy].map(intern);
  const entryStrings = entries.map(entry => [entry.name, entry.quantizer ?? '', entry.options ?? ''].map(intern));
  const kvs = Object.entries(metadata).map(([key, value]) => {
    const kv = Buffer.alloc(KV_BYTES);
    kv.writeBigUInt64LE(BigInt(intern(key)), 0);
    if (typeof value === 'string') {
      kv.writeUInt32LE(KV_STR, 8);
      kv.writeBigUInt64LE(BigInt(intern(value)), 16);
    } else if (typeof value === 'object') {
      kv.writeUInt32LE(KV_F64, 8);
      kv.writeDoubleLE(value.f64, 16);
    } else {
      kv.writeUInt32LE(KV_INT, 8);
      kv.writeBigInt64LE(BigInt(value), 16);
    }
    return kv;
  });

  // Each entry's planes follow one another inside it, each on its own 256 bytes; each entry on its own 4096.
  let dataUsed = 0;
  const placed = entries.map(entry => {
    const { planes } = encodings[entry.encoding];
    const offset = aligned(dataUsed, ALIGN_UNIT);
    let end = offset;
    const planeRows = planes.map(plane => {
      const at = aligned(end, ALIGN_SUB);
      const bytes = planeBytes(plane, viewOf(entry.shape));
      end = at + bytes;
      return { at, bytes };
    });
    dataUsed = end;
    return { ...entry, offset, bytes: end - offset, planeRows };
  });

  const strOff = HEADER_BYTES;
  const metaOff = aligned(strOff + stringBytes, ALIGN_TABLE);
  const dirOff = aligned(metaOff + kvs.length * KV_BYTES, ALIGN_TABLE);
  const planeCount = placed.reduce((sum, entry) => sum + entry.planeRows.length, 0);
  const planeOff = aligned(dirOff + placed.length * ENTRY_BYTES, ALIGN_TABLE);
  const encOff = aligned(planeOff + planeCount * PLANE_ROW_BYTES, ALIGN_TABLE);
  const dataOff = aligned(encOff + encodings.length * ENCODING_BYTES, ALIGN_POOL);
  const dataBytes = aligned(dataUsed, ALIGN_UNIT);
  const size = dataOff + dataBytes;
  const file = Buffer.alloc(size);

  file.writeUInt32LE(MAGIC, RAD_HEADER.magic);
  file.writeUInt32LE(FORMAT_VERSION, RAD_HEADER.version);
  file.writeBigUInt64LE(BigInt(size), RAD_HEADER.file_bytes);
  headerStrings.forEach((offset, i) => file.writeBigUInt64LE(BigInt(offset), RAD_HEADER.arch_id + i * 8));
  const tables = [[strOff, stringBytes], [metaOff, kvs.length], [dirOff, placed.length], [planeOff, planeCount], [encOff, encodings.length], [0, 0], [0, 0], [dataOff, dataBytes]];
  tables.forEach(([offset, extent], i) => {
    file.writeBigUInt64LE(BigInt(offset), RAD_HEADER.str_off + i * 16);
    file.writeBigUInt64LE(BigInt(extent), RAD_HEADER.str_off + i * 16 + 8);
  });
  for (const [text, offset] of strings) file.write(text, strOff + offset);
  kvs.forEach((kv, i) => kv.copy(file, metaOff + i * KV_BYTES));

  let planeIndex = 0;
  placed.forEach((entry, i) => {
    const at = dirOff + i * ENTRY_BYTES;
    if (entry.shape.length < 1 || entry.shape.length > MAX_RANK) throw new RangeError(`A weight has rank 1 to ${MAX_RANK}`);
    entryStrings[i].forEach((offset, j) => file.writeBigUInt64LE(BigInt(offset), at + RAD_ENTRY.name + j * 8));
    file.writeUInt32LE(entry.encoding, at + RAD_ENTRY.enc);
    file.writeUInt32LE(entry.shape.length, at + RAD_ENTRY.rank);
    entry.shape.forEach((n, d) => file.writeBigInt64LE(BigInt(n), at + RAD_ENTRY.shape + d * 8));
    file.writeInt32LE(entry.layer ?? -1, at + RAD_ENTRY.layer);
    file.writeInt32LE(entry.expert ?? -1, at + RAD_ENTRY.expert);
    file.writeInt32LE(entry.slot ?? 0, at + RAD_ENTRY.slot);
    file.writeUInt32LE(entry.planeRows.length, at + RAD_ENTRY.n_planes);
    file.writeBigUInt64LE(BigInt(planeIndex), at + RAD_ENTRY.plane_first);
    file.writeBigUInt64LE(BigInt(dataOff + entry.offset), at + RAD_ENTRY.offset);
    file.writeBigUInt64LE(BigInt(entry.bytes), at + RAD_ENTRY.bytes);
    for (const plane of entry.planeRows) {
      file.writeBigUInt64LE(BigInt(dataOff + plane.at), planeOff + planeIndex * PLANE_ROW_BYTES);
      file.writeBigUInt64LE(BigInt(plane.bytes), planeOff + planeIndex * PLANE_ROW_BYTES + 8);
      planeIndex++;
    }
  });
  encodings.forEach((encoding, i) => encodingBytes(encoding).copy(file, encOff + i * ENCODING_BYTES));
  await writeFile(target, file);
  return { size, layout: { strOff, metaOff, dirOff, planeOff, encOff, dataOff, entryBytes: placed.map(entry => entry.bytes) } };
}
