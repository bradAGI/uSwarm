// Reads what a GGUF file says about itself: its `general.*` and `split.*` metadata and
// the shapes in its tensor table. The weights are never read. The layout is the one in
// https://github.com/ggml-org/ggml/blob/master/docs/gguf.md.
//
// A model file comes from a stranger, so nothing it declares is trusted: every length
// is checked against what is left of the file before a byte is set aside for it.
import { open } from 'node:fs/promises';

// The file is not GGUF, or is damaged, or is laid out in a way this reader refuses.
export class GgufError extends Error {}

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
// The rest (the tokenizer, the chat template, the architecture's settings) is walked over.
const KEPT_KEYS = /^(?:general|split)\./;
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
    const items = [];
    for (let i = 0; i < length; i++) items.push(await this.value(itemType, keepItems, depth + 1));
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

// The sum of the elements of every tensor in the table.
async function countParameters(cursor, tensorCount) {
  let parameters = 0n;
  for (let i = 0; i < tensorCount; i++) {
    await cursor.string(false);
    const dimensions = await cursor.scalar(UINT32);
    if (dimensions > MAX_DIMENSIONS) throw new GgufError(`A tensor declares ${dimensions} dimensions at byte ${cursor.position - 4}`);
    let elements = 1n;
    for (let d = 0; d < dimensions; d++) elements *= await cursor.scalar(UINT64);
    parameters += elements;
    cursor.skip(4 + 8); // its type and where its data starts
  }
  if (parameters > BigInt(Number.MAX_SAFE_INTEGER)) throw new GgufError(`The tensor table adds up to ${parameters} elements`);
  return Number(parameters);
}

async function readShard(path) {
  const file = await open(path);
  try {
    const { size } = await file.stat();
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
    const parameters = await countParameters(cursor, tensorCount);
    const alignment = metadata['general.alignment'] ?? DEFAULT_ALIGNMENT;
    if (!(alignment > 0)) throw new GgufError(`${path} declares an alignment of ${alignment}`);
    const dataAt = Math.ceil(cursor.position / alignment) * alignment;
    if (dataAt > size) throw new GgufError(`${path} ends before its tensor data begins`);
    return { version, little_endian: cursor.littleEndian, metadata, parameters, file_bytes: size, tensor_bytes: size - dataAt };
  } finally {
    await file.close();
  }
}

// Every file of the model that `path` is one shard of, first shard first.
async function readShards(path, named) {
  const count = named.metadata['split.count'];
  const [, , total] = SHARD_NAME.exec(path) ?? [];
  if (Number(total) !== count) throw new GgufError(`${path} is one of ${count} shards but is not named as one`);
  const files = Array.from({ length: count }, (_, i) => path.replace(SHARD_NAME, `-${String(i + 1).padStart(5, '0')}-of-${total}.gguf`));
  const shards = await Promise.all(files.map(async file => {
    if (file === path) return named;
    try {
      return await readShard(file);
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
      throw new GgufError(`${path} is one of ${count} shards and ${file} is missing`, { cause: e });
    }
  }));
  shards.forEach((shard, i) => {
    if (shard.metadata['split.no'] !== i) throw new GgufError(`${files[i]} is not shard ${i + 1} of its model`);
  });
  return { files, shards };
}

// What the GGUF model at `path` declares, counted over all of its shards:
//   version, little_endian   the format
//   metadata                 its `general.*` and `split.*` pairs; long strings and long arrays are left out
//   parameters               the elements of all its tensors
//   file_bytes, tensor_bytes its size on disk, and that size without the headers
//   files                    the files it is made of, in order
// Rejects with GgufError for a file that is not sound GGUF, and with the file system's
// own error for one that cannot be opened.
export async function readGguf(path) {
  const named = await readShard(path);
  const { files, shards } = named.metadata['split.count'] > 1 ? await readShards(path, named) : { files: [path], shards: [named] };
  const sum = field => shards.reduce((total, shard) => total + shard[field], 0);
  const [{ version, little_endian, metadata }] = shards;
  return { version, little_endian, metadata, parameters: sum('parameters'), file_bytes: sum('file_bytes'), tensor_bytes: sum('tensor_bytes'), files };
}
