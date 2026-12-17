// Reads what a model in the local Hugging Face cache says about itself: the front
// matter of its model card, its config.json, and the tensor shapes in the headers of
// its safetensors files. The weights are never read, and nothing is fetched here.
import { constants as fsConstants } from 'node:fs';
import { open, readFile, readdir, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

import { JSON_SCHEMA, YAMLException, load } from 'js-yaml';

import { isKeyOf } from '../../shared/protocol/inference-request.ts';
import { normalizeQuantization } from '../../shared/models/quantization.ts';

// `org/name`, or a bare name for the hub's oldest repositories: each part starts and ends
// with a letter or digit, as the hub requires, so that no part is `.` or `..` in a URL.
const REPO_ID = /^\w(?:[\w.-]*\w)?(?:\/\w(?:[\w.-]*\w)?)?$/;
// A card may name its base by the address of its page instead of by its id.
const HUB_PAGE = /^https:\/\/huggingface\.co\//i;
const COMMIT = /^[0-9a-f]{40}$/;
const FRONT_MATTER = /^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/;
// A card's front matter is a few dozen lines; the prose after it can be long.
const MAX_CARD_BYTES = 2 ** 18;
const MAX_CONFIG_BYTES = 4 * 1024 * 1024;
const MAX_YAML_ALIASES = 16;
// A merge names a handful of models; more than this is not a list anyone reads, and each
// may be looked up on the hub.
export const MAX_BASE_MODELS = 8;
const SAFETENSORS = /\.safetensors$/;
const HEADER_LENGTH_BYTES = 8;
// Headers of the largest models stay well under a megabyte.
const MAX_HEADER_BYTES = 2 ** 24;
// MLX packs quantized weights into 32-bit words and keeps a scale and a bias per group beside them.
const PACKED_DTYPE = 'U32';
const PACKED_WORD_BITS = 32;
// The one packing whose layout was checked against real files.
const VERIFIED_PACKINGS = [undefined, 'affine'];

const isObject = value => typeof value === 'object' && value !== null && !Array.isArray(value);
const isAbsent = e => e.code === 'ENOENT' || e.code === 'ENOTDIR';

// Where huggingface_hub keeps downloaded repositories, by the rules it applies to its environment.
export function hubCacheDir(env = process.env) {
  return env.HF_HUB_CACHE ?? join(env.HF_HOME ?? join(env.XDG_CACHE_HOME ?? join(homedir(), '.cache'), 'huggingface'), 'hub');
}

// Non-blocking read-only flags so opening a FIFO never deadlocks model inspection.
const OPEN_FLAGS = fsConstants.O_RDONLY | (fsConstants.O_NONBLOCK ?? 0);

async function openOrNull(path) {
  try {
    return await open(path, OPEN_FLAGS);
  } catch (e) {
    if (isAbsent(e)) return null;
    throw e;
  }
}

async function readOrNull(path: string, encoding: BufferEncoding): Promise<string | null> {
  try {
    return await readFile(path, encoding);
  } catch (e) {
    if (isAbsent(e)) return null;
    throw e;
  }
}

// The downloaded revision of `repoId` that `main` points to, as { dir, commit }, or null
// when the cache does not hold it. It names the revision; it does not vouch that the
// cached files are whole, and a model an engine was started on at another revision is
// not noticed.
export async function findSnapshot(cacheDir, repoId) {
  if (!REPO_ID.test(repoId)) return null;
  const repo = join(cacheDir, `models--${repoId.replaceAll('/', '--')}`);
  const commit = (await readOrNull(join(repo, 'refs', 'main'), 'utf8'))?.trim();
  if (!COMMIT.test(commit ?? '')) return null;
  const dir = join(repo, 'snapshots', commit);
  try {
    return (await stat(dir)).isDirectory() ? { dir, commit } : null;
  } catch (e) {
    if (isAbsent(e)) return null;
    throw e;
  }
}

// The name a model card has in its folder, on the hub and beside a model file alike.
export const CARD_FILE = 'README.md';

// The card's front matter in the folder `dir` as an object, or null when there is no card or it declares nothing readable.
export const readCard = dir => readCardFile(join(dir, CARD_FILE));

// The front matter of the card at `path`, as readCard reads it.
export async function readCardFile(path) {
  const file = await openOrNull(path);
  if (!file) return null;
  let text;
  try {
    if (!(await file.stat()).isFile()) return null;
    const { bytesRead, buffer } = await file.read(Buffer.alloc(MAX_CARD_BYTES), 0, MAX_CARD_BYTES, 0);
    text = buffer.toString('utf8', 0, bytesRead);
  } finally {
    await file.close();
  }
  const [, frontMatter] = FRONT_MATTER.exec(text) ?? [];
  if (frontMatter === undefined) return null;
  // Guard against YAML alias-expansion ("billion laughs") bombs, including non-alphanumeric anchor names.
  if ((frontMatter.match(/(?:^|[\s,\[{])\*[^\s,\[\]{}]+/gm)?.length ?? 0) > MAX_YAML_ALIASES) return null;
  try {
    const card = load(frontMatter, { schema: JSON_SCHEMA });
    return isObject(card) ? card : null;
  } catch (e) {
    // Cards are written by hand, and one that is not YAML declares nothing.
    if (e instanceof YAMLException) return null;
    throw e;
  }
}

// The repositories the card of `repoId` says it was made from, each once and never the
// repository itself, or null when it names none. `card` is front matter from this device
// or from the hub, or null; its `base_model` is one id or a list of them.
export function baseModelsOf(card, repoId) {
  const named = new Map();
  for (const value of [card?.base_model].flat()) {
    const id = typeof value === 'string' ? value.trim().replace(HUB_PAGE, '') : '';
    // The hub takes a repository's name in any case, so one spelling stands for all.
    const key = id.toLowerCase();
    if (REPO_ID.test(id) && key !== repoId.toLowerCase() && !named.has(key)) named.set(key, id);
  }
  return named.size ? [...named.values()].slice(0, MAX_BASE_MODELS) : null;
}

// Whether `id` is a Hugging Face repository id, written in any case.
export const isRepoId = id => typeof id === 'string' && REPO_ID.test(id);

// The repository a Hugging Face URL names, as the URL writes it, or null for any other text.
export function hubRepoOf(url) {
  const id = typeof url === 'string' && HUB_PAGE.test(url.trim()) ? url.trim().replace(HUB_PAGE, '').replace(/\/+$/, '') : '';
  return isRepoId(id) ? id : null;
}

// The repository the card of `repoId` says these weights are a quantization of, as the card
// writes it, or null. Only `base_model_relation: quantized` says so: a base model named without
// it is what the model was fine-tuned, merged or adapted from, which are other weights.
export function quantizedFromOf(card, repoId) {
  const bases = card?.base_model_relation === 'quantized' ? baseModelsOf(card, repoId) : null;
  return bases?.length === 1 ? bases[0] : null;
}

// config.json (or Mistral's params.json), or adapter_config.json for LoRA adapters, as an object.
async function readJsonConfig(dir, fileName) {
  const file = await openOrNull(join(dir, fileName));
  if (!file) return null;
  let text;
  try {
    const info = await file.stat();
    if (!info.isFile() || info.size > MAX_CONFIG_BYTES) return null;
    text = await file.readFile('utf8');
  } finally {
    await file.close();
  }
  try {
    const config = JSON.parse(text);
    return isObject(config) ? config : null;
  } catch (e) {
    if (e instanceof SyntaxError) return null;
    throw e;
  }
}

export async function readConfig(dir) {
  return (await readJsonConfig(dir, 'config.json')) ?? (await readJsonConfig(dir, 'params.json'));
}
export const readAdapterConfig = dir => readJsonConfig(dir, 'adapter_config.json');

async function readExact(file, length, position) {
  const buffer = Buffer.alloc(length);
  let offset = 0;
  while (offset < length) {
    const { bytesRead } = await file.read(buffer, offset, length - offset, position + offset);
    if (bytesRead === 0) return null;
    offset += bytesRead;
  }
  return buffer;
}

// The tensor table of one safetensors file and its sizes, or null for a file that is
// not sound safetensors or was never downloaded (a snapshot links to it all the same).
export async function readTensorTable(path) {
  const file = await openOrNull(path);
  if (!file) return null;
  try {
    const info = await file.stat();
    if (!info.isFile()) return null;
    const { size } = info;
    const length = await readExact(file, HEADER_LENGTH_BYTES, 0);
    if (!length) return null;
    const headerBytes = length.readBigUInt64LE();
    if (headerBytes > BigInt(Math.min(MAX_HEADER_BYTES, size - HEADER_LENGTH_BYTES))) return null;
    const header = await readExact(file, Number(headerBytes), HEADER_LENGTH_BYTES);
    if (!header) return null;
    const parsed = JSON.parse(header.toString('utf8'));
    if (!isObject(parsed)) return null;
    const { __metadata__, ...tensors } = parsed;
    return { tensors, file_bytes: size, tensor_bytes: size - HEADER_LENGTH_BYTES - header.length };
  } catch (e) {
    if (e instanceof SyntaxError) return null;
    throw e;
  } finally {
    await file.close();
  }
}

const elementsOf = shape => (Array.isArray(shape) && shape.every(n => Number.isSafeInteger(n) && n >= 0) ? shape.reduce((product, n) => product * n, 1) : NaN);

// The weights one tensor table stands for. An MLX packed tensor holds `bits` of each
// weight in 32-bit words, so its weights are its words times 32 / bits; the scales
// and biases beside it describe the packing and are not weights of the model.
// A packed MXFP4 checkpoint holds two 4-bit weights per U8 byte with a sibling `.weight_scale`.
function parametersIn(tensors: Record<string, any>, quantization, packedMxfp4 = false) {
  let parameters = 0;
  for (const [name, tensor] of Object.entries(tensors)) {
    if (packedMxfp4) {
      if (name.endsWith('.weight_scale') && tensors[name.slice(0, -'_scale'.length)]?.dtype === 'U8') continue;
      if (name.endsWith('.weight') && tensor?.dtype === 'U8' && Object.hasOwn(tensors, `${name}_scale`)) {
        parameters += elementsOf(tensor?.shape) * 2;
        continue;
      }
    }
    const [, layer, part] = /^(.*)\.(weight|scales|biases)$/.exec(name) ?? [];
    const packed = layer !== undefined && tensors[`${layer}.weight`]?.dtype === PACKED_DTYPE && Object.hasOwn(tensors, `${layer}.scales`);
    if (packed && part !== 'weight') continue;
    const bits = packed ? (quantization?.[layer]?.bits ?? quantization?.bits) : PACKED_WORD_BITS;
    if (!wholeBits(bits)) return NaN;
    if (packed && !VERIFIED_PACKINGS.includes(quantization?.[layer]?.mode ?? quantization?.mode)) return NaN;
    parameters += elementsOf(tensor?.shape) * PACKED_WORD_BITS / bits;
  }
  return parameters;
}

// The dtype that most of the bytes of `tables` are stored as, by the place each tensor's
// header gives its data, or null when no tensor states both.
function commonestDtype(tables) {
  const bytes = new Map();
  for (const tensor of tables.flatMap(table => Object.values(table.tensors))) {
    const [begin, end] = Array.isArray(tensor?.data_offsets) ? tensor.data_offsets : [];
    if (typeof tensor?.dtype === 'string' && Number.isSafeInteger(begin) && Number.isSafeInteger(end) && end > begin) {
      bytes.set(tensor.dtype, (bytes.get(tensor.dtype) ?? 0) + end - begin);
    }
  }
  return [...bytes].sort(([a, bytesA], [b, bytesB]) => bytesB - bytesA || (a < b ? -1 : 1))[0]?.[0] ?? null;
}

// Summarizes a single safetensors file as `countWeights` summarizes a directory.
export async function countSingleSafetensors(path) {
  const table = await readTensorTable(path);
  if (!table) return null;
  const parameters = parametersIn(table.tensors, null);
  return {
    parameters: Number.isSafeInteger(parameters) && parameters > 0 ? parameters : null,
    file_bytes: table.file_bytes,
    tensor_bytes: table.tensor_bytes,
    dtype: commonestDtype([table]),
  };
}

// What the safetensors files in a snapshot hold, or null when it has none:
//   parameters               the model's weights, null when the files do not let them be counted
//   file_bytes, tensor_bytes their size on disk, and that size without the headers
//   dtype                    the dtype most of their bytes are stored as (Dtype in safetensors' src/tensor.rs)
// `quantization` is the block of that name in an MLX config.json, when there is one.
export async function countWeights(dir, quantization?, packedMxfp4 = false) {
  let names;
  try {
    names = (await readdir(dir)).filter(name => SAFETENSORS.test(name));
  } catch (e) {
    if (isAbsent(e)) return null;
    throw e;
  }
  const tables = [];
  for (const name of names) {
    const table = await readTensorTable(join(dir, name));
    if (!table) return null;
    tables.push(table);
  }
  if (!tables.length) return null;
  const sum = count => tables.reduce((total, table) => total + count(table), 0);
  const parameters = sum(table => parametersIn(table.tensors, quantization, packedMxfp4));
  return {
    parameters: Number.isSafeInteger(parameters) && parameters > 0 ? parameters : null,
    file_bytes: sum(table => table.file_bytes),
    tensor_bytes: sum(table => table.tensor_bytes),
    dtype: commonestDtype(tables),
  };
}

// Weights stored unquantized, by the safetensors dtype most of their bytes are.
const PLAIN_DTYPES = {
  F32: { label: 'F32', bits: 32, scheme: 'fp' },
  F16: { label: 'F16', bits: 16, scheme: 'fp' },
  BF16: { label: 'BF16', bits: 16, scheme: 'bf' },
  F8_E4M3: { label: 'F8_E4M3', bits: 8, scheme: 'fp' },
  F8_E5M2: { label: 'F8_E5M2', bits: 8, scheme: 'fp' },
};

// Small floats with a shared scale per block, by the name MLX's quantization modes
// (mlx.core.quantize) and transformers' quantization methods both give them. MLX's other mode,
// "affine", packs integers with a scale and a bias per group.
const BLOCK_FLOATS = { mxfp4: { label: 'MXFP4', bits: 4, scheme: 'mxfp' }, mxfp8: { label: 'MXFP8', bits: 8, scheme: 'mxfp' }, nvfp4: { label: 'NVFP4', bits: 4, scheme: 'nvfp' } };

// compressed-tensors' formats that name the float they pack (CompressionFormat in
// compressed_tensors/config/base.py); its other formats say it in each group's weights.
const COMPRESSED_FORMATS = { 'nvfp4-pack-quantized': BLOCK_FLOATS.nvfp4, 'mxfp4-pack-quantized': BLOCK_FLOATS.mxfp4, 'mxfp6-pack-quantized': { label: 'MXFP6', bits: 6, scheme: 'mxfp' }, 'mxfp8-quantized': BLOCK_FLOATS.mxfp8 };
// Its weights' `type` (QuantizationType in compressed_tensors/quantization/quant_args.py).
const COMPRESSED_TYPES = { int: ['INT', 'int'], float: ['FP', 'fp'] };

const wholeBits = bits => (Number.isInteger(bits) && bits > 0 ? bits : null);

// What a compressed-tensors config's groups store their weights as, when every group says the same.
function compressedTensors(config) {
  if (isKeyOf(COMPRESSED_FORMATS, config.format)) return COMPRESSED_FORMATS[config.format];
  const kinds = new Set(Object.values((isObject(config.config_groups) ? config.config_groups : {}) as Record<string, any>)
    .map(group => (isKeyOf(COMPRESSED_TYPES, group?.weights?.type) && wholeBits(group.weights.num_bits) ? `${group.weights.type} ${group.weights.num_bits}` : null)));
  if (kinds.size !== 1 || kinds.has(null)) return null;
  const [type, bits] = [...kinds][0].split(' ');
  const [prefix, scheme] = COMPRESSED_TYPES[type];
  return { label: `${prefix}${bits}`, bits: Number(bits), scheme };
}

// bitsandbytes' 4-bit types: NF4 is a table of sixteen values, no grid.
const BNB_4BIT_TYPES = { nf4: { label: 'bnb NF4', bits: 4, scheme: null }, fp4: { label: 'bnb FP4', bits: 4, scheme: 'fp' } };

// Transformers' quantization methods (QuantizationMethod in src/transformers/utils/quantization_config.py)
// whose configs this reads, each from its own fields; any other is named by its method and the bits it states.
const QUANT_METHODS = {
  awq: config => wholeBits(config.bits) && { label: `AWQ ${config.bits}-bit`, bits: config.bits, scheme: 'int' },
  gptq: config => wholeBits(config.bits) && { label: `GPTQ ${config.bits}-bit`, bits: config.bits, scheme: 'int' },
  fp8: () => ({ label: 'FP8', bits: 8, scheme: 'fp' }),
  mxfp4: () => BLOCK_FLOATS.mxfp4,
  mxfp8: () => BLOCK_FLOATS.mxfp8,
  nvfp4: () => BLOCK_FLOATS.nvfp4,
  // bitsandbytes keeps 8-bit weights as integers.
  bitsandbytes: config => (config.load_in_4bit === true
    ? isKeyOf(BNB_4BIT_TYPES, config.bnb_4bit_quant_type) && BNB_4BIT_TYPES[config.bnb_4bit_quant_type]
    : config.load_in_8bit === true && { label: 'bnb INT8', bits: 8, scheme: 'int' }),
  'compressed-tensors': compressedTensors,
};

// Whether `config` (config.json or Mistral's params.json) declares MXFP4 packed U8 weights.
export function isPackedMxfp4(config) {
  return config?.converted?.PackMxfp4RoutedExperts === true
    || config?.moe?.experts_fake_quant === 'mxfp4'
    || config?.quantization_config?.quant_method === 'mxfp4';
}

// Mistral's params.json `quantization.qformat_weight` names for floating-point weight formats.
const MISTRAL_QFORMATS = { fp8_e4m3: PLAIN_DTYPES.F8_E4M3, fp8_e5m2: PLAIN_DTYPES.F8_E5M2 };

// How a snapshot's weights are stored, as its `config` and `weights` (countWeights) say it, in
// whatever shape that is: normalized by quantizationOf.
function storedAs(config, weights) {
  const mlx = isObject(config?.quantization) && ('bits' in config.quantization || 'mode' in config.quantization) ? config.quantization : null;
  if (mlx) {
    if (mlx.mode !== undefined && mlx.mode !== 'affine') return isKeyOf(BLOCK_FLOATS, mlx.mode) && BLOCK_FLOATS[mlx.mode];
    return wholeBits(mlx.bits) && wholeBits(mlx.group_size) && { label: `${mlx.bits}-bit (g${mlx.group_size})`, bits: mlx.bits, scheme: 'int' };
  }
  if (config?.converted?.PackMxfp4RoutedExperts === true || isKeyOf(BLOCK_FLOATS, config?.moe?.experts_fake_quant)) {
    return isKeyOf(BLOCK_FLOATS, config?.moe?.experts_fake_quant) ? BLOCK_FLOATS[config.moe.experts_fake_quant] : BLOCK_FLOATS.mxfp4;
  }
  if (isObject(config?.quantization) && isKeyOf(MISTRAL_QFORMATS, config.quantization.qformat_weight)) {
    return MISTRAL_QFORMATS[config.quantization.qformat_weight];
  }
  const stated = isObject(config?.quantization_config) ? config.quantization_config : null;
  if (stated) {
    const method = stated.quant_method;
    return isKeyOf(QUANT_METHODS, method) ? QUANT_METHODS[method](stated) : { label: method, bits: wholeBits(stated.bits), scheme: null };
  }
  return isKeyOf(PLAIN_DTYPES, weights?.dtype) && PLAIN_DTYPES[weights.dtype];
}

// The quantization of a snapshot's weights, from its `config` and what `weights` (countWeights)
// found: MLX's `quantization` block, else transformers' `quantization_config`, else, for weights
// stored as they are, the dtype most of their bytes have. The config's `torch_dtype` is what the
// model computes in, not how its weights are kept, and is not read. Null when none of it says.
export const quantizationOf = (config, weights) => normalizeQuantization(storedAs(config, weights) || null);
