// Reads what a GGUF file says about itself: its `general.*` and `split.*` metadata, how
// many experts it has and uses, and the names, shapes, types and places in its tensor table. The
// weights are never read. The layout is the one in
// https://github.com/ggml-org/ggml/blob/master/docs/gguf.md.
//
// A mixture-of-experts model runs each token through a few of the experts in a layer, so an
// engine reads only part of its weights per token. llama.cpp states the counts under
// `<architecture>.expert_count` and `<architecture>.expert_used_count` (one number, or one per
// layer) and names the tensors that hold a layer's experts `blk.<layer>.ffn_gate_exps`,
// `ffn_up_exps`, `ffn_down_exps` and `ffn_gate_up_exps`, or, in files from before it stacked
// them, `blk.<layer>.ffn_gate.<expert>` and so on (LLM_KV_NAMES and LLM_TENSOR_NAMES in its
// src/llama-arch.cpp). The router, a shared expert and everything else are read for every token.
//
// A model file comes from a stranger, so nothing it declares is trusted: every length
// is checked against what is left of the file before a byte is set aside for it.
import { constants as fsConstants } from 'node:fs';
import { open } from 'node:fs/promises';
import { UswarmError } from '../core/uswarm-error.ts';

const OPEN_FLAGS = fsConstants.O_RDONLY | (fsConstants.O_NONBLOCK ?? 0);

// The file is not GGUF, or is damaged, or is laid out in a way this reader refuses.
export class GgufError extends UswarmError {
  static code = 'invalid_gguf' as const;
}

const MAGIC = 'GGUF';
// Version 1 counted in 32 bits and was replaced within weeks; llama.cpp refuses it too.
const SUPPORTED_VERSIONS = [2, 3];
const DEFAULT_ALIGNMENT = 32;
const CHUNK_BYTES = 2 ** 20;
// Real headers stay under a few tens of megabytes, most of it the tokenizer's vocabulary.
const MAX_HEADER_BYTES = 2 ** 28;
const MAX_KEY_BYTES = 65_535; // the specification's own limit
const MAX_KEPT_STRING_BYTES = 2 ** 16;
const MAX_KEPT_ITEMS = 1024;
const MAX_ARRAY_DEPTH = 4;
const MAX_DIMENSIONS = 8;
// Real models have a few thousand tensors; where each one's data starts is kept for this many.
const MAX_TENSORS = 2 ** 20;
const MAX_SHARDS = 256;
// The rest (the tokenizer, the chat template, the architecture's other settings) is walked over.
const KEPT_KEYS = /^(?:general|split)\.|\.expert_(?:used_)?count$|\.context_length$/;
// A tensor of expert weights, and the layer it belongs to.
const EXPERT_TENSOR = /^blk\.(\d+)\.ffn_(?:(?:gate|up|down|gate_up)_exps|(?:gate|up|down)\.\d+)\.weight$/;
// A tensor of a layer, and which.
const LAYER = /^blk\.(\d+)\./;
// The last part of a shard's name, as llama.cpp writes and looks for it.
const SHARD_NAME = /-(\d{5})-of-(\d{5})\.gguf$/;

const STRING = 8;
const ARRAY = 9;
const BOOLEAN = 7;
// Value type: its width in bytes and the Buffer method that reads it.
const SCALARS = {
  0: [1, 'UInt8'], 1: [1, 'Int8'], 2: [2, 'UInt16'], 3: [2, 'Int16'], 4: [4, 'UInt32'], 5: [4, 'Int32'], 6: [4, 'Float'],
  [BOOLEAN]: [1, 'UInt8'], 10: [8, 'BigUInt64'], 11: [8, 'BigInt64'], 12: [8, 'Double'],
};
const UINT32 = 4;
const UINT64 = 10;

// Walks one file front to back, holding at most one chunk of it.
class Cursor {
  #file;
  #end;
  #chunk = Buffer.alloc(0);
  #chunkAt = 0;
  position = 0;
  littleEndian = true;

  constructor(file, fileBytes) {
    this.#file = file;
    this.#end = Math.min(fileBytes, MAX_HEADER_BYTES);
  }

  #remaining() {
    return this.#end - this.position;
  }

  #mustHold(length, what) {
    if (length > this.#remaining()) throw new GgufError(`The ${what} at byte ${this.position} runs past the end of the file or of any real header`);
  }

  skip(length) {
    this.#mustHold(length, 'value');
    this.position += length;
  }

  // The next `length` bytes, which callers keep to at most one chunk.
  async take(length) {
    this.#mustHold(length, 'value');
    let start = this.position - this.#chunkAt;
    if (start < 0 || start + length > this.#chunk.length) {
      const chunkBytes = Math.min(CHUNK_BYTES, this.#remaining());
      const { bytesRead, buffer } = await this.#file.read(Buffer.alloc(chunkBytes), 0, chunkBytes, this.position);
      this.#chunk = buffer.subarray(0, bytesRead);
      this.#chunkAt = this.position;
      start = 0;
      if (bytesRead < length) throw new GgufError(`The file ends at byte ${this.position + bytesRead}, inside its header`);
    }
    this.position += length;
    return this.#chunk.subarray(start, start + length);
  }

  async scalar(type) {
    const [bytes, method] = SCALARS[type];
    const value = (await this.take(bytes))[`read${method}${bytes === 1 ? '' : this.littleEndian ? 'LE' : 'BE'}`]();
    return type === BOOLEAN ? value !== 0 : value;
  }

  // A count of things that each take at least one byte, so it can never exceed what is left.
  async count(what) {
    const value = await this.scalar(UINT64);
    if (value > BigInt(this.#remaining())) throw new GgufError(`The file declares ${what} of ${value} at byte ${this.position - 8}, more than it has room for`);
    return Number(value);
  }

  // A string, or undefined for one that is not wanted or is too long to be a name.
  async string(keep, limit = MAX_KEPT_STRING_BYTES) {
    const length = await this.count('a string length');
    if (!keep || length > limit) return void this.skip(length);
    return (await this.take(length)).toString('utf8');
  }

  // A metadata value, or undefined when it was only walked over.
  async value(type, keep, depth = 0) {
    if (type === STRING) return this.string(keep);
    if (type === ARRAY) return this.#array(keep, depth);
    if (!Object.hasOwn(SCALARS, type)) throw new GgufError(`Unknown value type ${type} at byte ${this.position}`);
    return Number(await this.scalar(type));
  }

  async #array(keep, depth) {
    if (depth === MAX_ARRAY_DEPTH) throw new GgufError(`Arrays are nested more than ${MAX_ARRAY_DEPTH} deep at byte ${this.position}`);
    const itemType = await this.scalar(UINT32);
    const length = await this.count('an array length');
    const keepItems = keep && length <= MAX_KEPT_ITEMS;
    if (!keepItems && Object.hasOwn(SCALARS, itemType)) return void this.skip(length * SCALARS[itemType][0]);
    const items = keepItems ? [] : null;
    for (let i = 0; i < length; i++) {
      const item = await this.value(itemType, keepItems, depth + 1);
      if (keepItems) items.push(item);
    }
    return keepItems && !items.includes(undefined) ? items : undefined;
  }
}

async function readByteOrder(cursor) {
  const version = await cursor.take(4);
  if (SUPPORTED_VERSIONS.includes(version.readUInt32LE())) return version.readUInt32LE();
  // A big-endian file writes every number the other way round, its version included.
  if (SUPPORTED_VERSIONS.includes(version.readUInt32BE())) {
    cursor.littleEndian = false;
    return version.readUInt32BE();
  }
  throw new GgufError(`GGUF version ${version.readUInt32LE()} is not one of ${SUPPORTED_VERSIONS.join(', ')}`);
}

// What the tensor table says: `parameters`, the sum of the elements of every tensor,
// `starts`, where each tensor's data begins within the tensor data, `experts`, the tensors of
// expert weights as { layer, start }, and `types`, each tensor's name and GGML type.
async function readTensorTable(cursor, tensorCount) {
  if (tensorCount > MAX_TENSORS) throw new GgufError(`The file declares ${tensorCount} tensors, more than any real model has`);
  let parameters = 0n;
  const starts = [];
  const experts = [];
  const types = [];
  for (let i = 0; i < tensorCount; i++) {
    const name = await cursor.string(true) ?? '';
    const [, layer] = EXPERT_TENSOR.exec(name) ?? [];
    const dimensions = await cursor.scalar(UINT32);
    if (dimensions > MAX_DIMENSIONS) throw new GgufError(`A tensor declares ${dimensions} dimensions at byte ${cursor.position - 4}`);
    let elements = 1n;
    for (let d = 0; d < dimensions; d++) elements *= await cursor.scalar(UINT64);
    parameters += elements;
    types.push({ name, type: await cursor.scalar(UINT32) });
    const start = Number(await cursor.scalar(UINT64));
    starts.push(start);
    if (layer !== undefined) experts.push({ layer: Number(layer), start });
  }
  if (parameters > BigInt(Number.MAX_SAFE_INTEGER)) throw new GgufError(`The tensor table adds up to ${parameters} elements`);
  return { parameters: Number(parameters), starts, experts, types };
}

// The layer a tensor's name puts it in, or -1 for one outside the layers, as llama.cpp reads it.
const layerOf = name => Number(LAYER.exec(name)?.[1] ?? -1);

// The type most of `types` have, or null for none. llama.cpp's loader walks the tensors by layer
// and then by name (weight_name_comparer in src/llama-model-loader.h) and keeps the first type to
// reach the highest count, so a tie goes the same way here.
function commonestType(types) {
  const counts = new Map();
  let commonest = null;
  const inOrder = types.toSorted((a, b) => layerOf(a.name) - layerOf(b.name) || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  for (const { type } of inOrder) {
    counts.set(type, (counts.get(type) ?? 0) + 1);
    if (commonest === null || counts.get(type) > counts.get(commonest)) commonest = type;
  }
  return commonest;
}

// The bytes of expert weights in each layer, as [layer, bytes] pairs. A tensor's data runs to
// where the next one starts, so its size needs no table of how each tensor type packs its
// elements. A table that places data outside the file is a damaged or a lying one: such a
// tensor counts for nothing, and all of them together for no more than the data there is.
function expertBytesByLayer({ starts, experts }, tensorBytes) {
  const ends = [...starts.filter(s => s >= 0 && s < tensorBytes), tensorBytes].sort((a, b) => a - b);
  const byLayer = new Map();
  let left = tensorBytes;
  let next = 0;
  // Walked in the order of the data, so each tensor's end is found without searching the table again.
  for (const { layer, start } of experts.toSorted((a, b) => a.start - b.start)) {
    if (start < 0 || start >= tensorBytes) continue;
    while (next < ends.length && ends[next] <= start) next++;
    const bytes = Math.min(left, next < ends.length ? ends[next] - start : 0);
    left -= bytes;
    byLayer.set(layer, (byLayer.get(layer) ?? 0) + bytes);
  }
  return [...byLayer];
}

async function readShard(path) {
  const file = await open(path, OPEN_FLAGS);
  try {
    const info = await file.stat();
    if (!info.isFile()) throw new GgufError(`${path} is not a regular file`);
    const { size } = info;
    const cursor = new Cursor(file, size);
    if ((await cursor.take(MAGIC.length)).toString('latin1') !== MAGIC) throw new GgufError(`${path} is not a GGUF file`);
    const version = await readByteOrder(cursor);
    const tensorCount = await cursor.count('a tensor count');
    const pairCount = await cursor.count('a metadata count');
    const metadata = {};
    for (let i = 0; i < pairCount; i++) {
      const key = await cursor.string(true, MAX_KEY_BYTES);
      if (key === undefined) throw new GgufError(`A metadata key is longer than ${MAX_KEY_BYTES} bytes at byte ${cursor.position}`);
      const kept = KEPT_KEYS.test(key);
      const value = await cursor.value(await cursor.scalar(UINT32), kept);
      if (kept && value !== undefined) metadata[key] = value;
    }
    const table = await readTensorTable(cursor, tensorCount);
    const alignment = metadata['general.alignment'] ?? DEFAULT_ALIGNMENT;
    if (!Number.isSafeInteger(alignment) || alignment <= 0) throw new GgufError(`${path} declares an alignment of ${alignment}`);
    const dataAt = Math.ceil(cursor.position / alignment) * alignment;
    if (dataAt > size) throw new GgufError(`${path} ends before its tensor data begins`);
    const tensorBytes = size - dataAt;
    return {
      version, little_endian: cursor.littleEndian, metadata, parameters: table.parameters, file_bytes: size, tensor_bytes: tensorBytes,
      expert_bytes: expertBytesByLayer(table, tensorBytes), types: table.types,
    };
  } finally {
    await file.close();
  }
}

// Every file of the model that `path` is one shard of, first shard first.
async function readShards(path, named, allowFile) {
  const count = named.metadata['split.count'];
  if (!Number.isSafeInteger(count) || count < 1 || count > MAX_SHARDS) throw new GgufError(`${path} declares ${count} shards, over the limit of ${MAX_SHARDS}`);
  const [, , total] = SHARD_NAME.exec(path) ?? [];
  if (Number(total) !== count) throw new GgufError(`${path} is one of ${count} shards but is not named as one`);
  const files = Array.from({ length: count }, (_, i) => path.replace(SHARD_NAME, `-${String(i + 1).padStart(5, '0')}-of-${total}.gguf`));
  const shards = [];
  for (const file of files) {
    if (file === path) {
      shards.push(named);
      continue;
    }
    if (allowFile && !(await allowFile(file))) throw new GgufError(`${file} lies outside the engine's mapped folders`);
    try {
      shards.push(await readShard(file));
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
      throw new GgufError(`${path} is one of ${count} shards and ${file} is missing`, { cause: e });
    }
  }
  shards.forEach((shard, i) => {
    if (shard.metadata['split.no'] !== i) throw new GgufError(`${files[i]} is not shard ${i + 1} of its model`);
  });
  return { files, shards };
}

// The share of a layer's expert weights that no token is run through, going by what the
// model's own architecture states. Zero unless it states both counts and they can be true.
function idleShare(metadata, layer) {
  const architecture = metadata['general.architecture'];
  const count = metadata[`${architecture}.expert_count`];
  const stated = metadata[`${architecture}.expert_used_count`];
  const used = Array.isArray(stated) ? stated[layer] : stated;
  return Number.isInteger(count) && Number.isInteger(used) && used > 0 && used <= count ? 1 - used / count : 0;
}

// What the GGUF model at `path` declares, counted over all of its shards:
//   version, little_endian   the format
//   metadata                 its `general.*` and `split.*` pairs, its expert counts and its context
//                            length; long strings and long arrays are left out
//   context_length           the context the model was trained for, `<architecture>.context_length`, or null
//   parameters               the elements of all its tensors
//   file_bytes, tensor_bytes its size on disk, and that size without the headers
//   active_bytes             its size on disk without the expert weights a token is not run
//                            through: `file_bytes` for a model that states no experts
//   common_tensor_type       the GGML type most of its tensors are stored as, which llama.cpp
//                            takes a file that states no `general.file_type` to be; null for no tensors
//   files                    the files it is made of, in order
// Rejects with GgufError for a file that is not sound GGUF, and with the file system's
// own error for one that cannot be opened.
export async function readGguf(path, { allowFile = null } = {}) {
  const named = await readShard(path);
  const { files, shards } = named.metadata['split.count'] > 1 ? await readShards(path, named, allowFile) : { files: [path], shards: [named] };
  const sum = field => shards.reduce((total, shard) => total + shard[field], 0);
  const [{ version, little_endian, metadata }] = shards;
  const idleBytes = shards.flatMap(shard => shard.expert_bytes).reduce((total, [layer, bytes]) => total + bytes * idleShare(metadata, layer), 0);
  return {
    version, little_endian, metadata, context_length: metadata[`${metadata['general.architecture']}.context_length`] ?? null,
    parameters: sum('parameters'), file_bytes: sum('file_bytes'), tensor_bytes: sum('tensor_bytes'),
    active_bytes: sum('file_bytes') - Math.floor(idleBytes), common_tensor_type: commonestType(shards.flatMap(shard => shard.types)), files,
  };
}
