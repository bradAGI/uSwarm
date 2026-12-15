// Reads what a .rad container, the model file of the radiance inference engine, says about
// itself: its header's strings, the few metadata values a model's facts need, and its weight
// directory and encodings. The weights are never read. The layout is radiance's own
// src/abi/rad_format.h (version 2), with the dtypes of src/abi/rad_types.h and the encodings of
// src/abi/rad_encoding.h; every number is little-endian and every offset from the start of the file.
//
// A container is a stranger's file like any other, so it is checked as radiance's own reader
// (RadFile::validate in src/core/format/radfile.cpp) checks it before anything it declares is
// believed: a table must fit in the file by its count, never by count times size, which a hostile
// count can wrap, and a string must lie in the string blob, which must end in NUL.
//
// A mixture-of-experts container keeps each layer's experts together, an expert's entries
// adjacent, each marked with its layer and its expert (`expert` < 0 for every other weight), and
// rad-convert states the model's expert counts as `n_expert` and `n_expert_used`. A token goes
// through `n_expert_used` of a layer's experts, so the rest of their bytes are not read for it.
import { constants as fsConstants } from 'node:fs';
import { open } from 'node:fs/promises';

const OPEN_FLAGS = fsConstants.O_RDONLY | (fsConstants.O_NONBLOCK ?? 0);

import { isRepoId } from './hf-snapshot.ts';
import { UswarmError } from '../core/uswarm-error.ts';

// The file is not a .rad container, or is damaged, or is laid out in a way this reader refuses.
export class RadError extends UswarmError {
  static code = 'invalid_rad' as const;
}

const MAGIC = 0x31444152; // "RAD1"
// radiance reads one version and refuses every other, asking for the file to be converted again.
const FORMAT_VERSION = 2;
const HEADER_BYTES = 248;
const KV_BYTES = 24;
const ENTRY_BYTES = 136;
const ENCODING_BYTES = 568;
const ENC_PLANE_BYTES = 64;
const ENC_STR = 24;
const MAX_RANK = 6;
const MAX_ENC_PLANES = 8;
// Real containers have a couple of hundred metadata pairs, tens of encodings and tens of thousands
// of weights; past these a file is refused rather than read.
const MAX_METADATA = 2 ** 16;
const MAX_ENCODINGS = 2 ** 12;
const MAX_ENTRIES = 2 ** 22;
// The directory is read this many entries at a time, so a large one is never held whole.
const ENTRIES_PER_READ = 4096;
// The longest string kept; a recipe or a chat template can be longer, and is not needed.
const MAX_KEPT_STRING_BYTES = 2 ** 12;
const KV_INT = 1;
const KV_STR = 2;
const KV_F64 = 100;
// The metadata the facts read: the context rad-convert says the model was trained for, and its expert counts.
const KEPT_METADATA = ['n_ctx_train', 'n_expert', 'n_expert_used'];

// The metadata a container states that is kept (KEPT_METADATA).
export interface RadMetadata {
  n_ctx_train?: number;
  n_expert?: number;
  n_expert_used?: number;
}
const TABLE_PLANE = 1;
// radiance's core dtypes (rad_types.h) by number: the bits of one element, and the kind of number
// it is, for those a weight's values can be stored as directly.
const DTYPES = {
  1: [32, 'fp'], 2: [16, 'fp'], 3: [16, 'bf'], 4: [8, 'fp'], 5: [8, 'fp'], 8: [8, 'int'], 9: [8, 'int'], 10: [16, 'int'], 11: [32, 'int'],
  12: [64, 'int'], 13: [32, 'int'], 14: [8, null], 16: [4, 'int'], 17: [2, 'int'], 18: [4, 'fp'], 19: [4, 'int'], 20: [2, 'int'], 21: [8, null],
  22: [1, 'int'], 23: [3, 'int'], 24: [3, 'int'], 25: [5, 'int'], 26: [5, 'int'], 27: [6, 'int'], 28: [6, 'int'], 29: [7, 'int'], 30: [7, 'int'],
  31: [9, 'int'], 32: [10, 'int'], 33: [11, 'int'], 34: [12, 'int'], 35: [6, 'fp'], 36: [6, 'fp'], 37: [16, 'int'],
};
const FP4 = 18;
const E8M0 = 21;
const FP8_E4M3 = 4;
// Planes that make the codes indices into values rather than the values' own grid.
const CODEBOOK_ROLES = ['table', 'grid'];
// The wording rad-convert writes (src/tools/rad_convert.cpp): "rad-convert " __DATE__ " from "
// and the checkpoint as its last two path components, and a container extended in place appends
// "; extended in place by" and the same again. __DATE__ is "Mmm dd yyyy", a day under ten padded
// with a space.
const CONVERSION = /^rad-convert [A-Z][a-z]{2} [ \d]\d \d{4} from (\S+)$/;
const EXTENDED = '; extended in place by ';
// A checkpoint in the Hugging Face cache ends in its snapshot, whose last two components are no repository.
const CACHE_SNAPSHOT = /^snapshots\/[0-9a-f]{40}$/;

// The Hugging Face repository rad-convert says it converted the container from, or null when the
// text is not its wording, names no repository, or names several (a container extended in place
// from other checkpoints).
export function convertedFrom(createdBy) {
  if (typeof createdBy !== 'string') return null;
  const sources = createdBy.split(EXTENDED).map(part => CONVERSION.exec(part)?.[1] ?? null);
  const [first] = sources;
  const one = sources.every(source => source !== null && source.toLowerCase() === first.toLowerCase());
  return one && first.includes('/') && isRepoId(first) && !CACHE_SNAPSHOT.test(first) ? first : null;
}

// Reads one file by absolute offsets, checking each span against its size first.
class Reader {
  #file;
  size;

  constructor(file, size) {
    this.#file = file;
    this.size = size;
  }

  // Whether `count` items of `bytes` each fit in the file from `offset`, counted without multiplying.
  fits(offset, count, bytes) {
    return offset <= BigInt(this.size) && count <= (BigInt(this.size) - offset) / BigInt(bytes);
  }

  async read(offset, length) {
    const buffer = Buffer.alloc(length);
    let read = 0;
    while (read < length) {
      const { bytesRead } = await this.#file.read(buffer, read, length - read, offset + read);
      if (bytesRead === 0) throw new RadError(`The file ends at byte ${offset + read}, inside a table`);
      read += bytesRead;
    }
    return buffer;
  }
}

// What the header places where, each table checked to lie in the file.
async function readHeader(reader) {
  if (reader.size < HEADER_BYTES) throw new RadError(`${reader.size} bytes is shorter than a .rad header`);
  const header = await reader.read(0, HEADER_BYTES);
  if (header.readUInt32LE(0) !== MAGIC) throw new RadError('Not a .rad container');
  const version = header.readUInt32LE(4);
  if (version !== FORMAT_VERSION) throw new RadError(`.rad version ${version} is not the version ${FORMAT_VERSION} radiance reads`);
  if (header.readBigUInt64LE(8) > BigInt(reader.size)) throw new RadError(`The header claims ${header.readBigUInt64LE(8)} bytes and the file has ${reader.size}: it was cut short`);
  const u64 = at => header.readBigUInt64LE(at);
  const table = (at, bytes, most, what) => {
    const [offset, count] = [u64(at), u64(at + 8)];
    if (count > BigInt(most) || !reader.fits(offset, count, bytes)) throw new RadError(`The ${what} of ${count} at ${offset} does not fit in the file`);
    return { offset: Number(offset), count: Number(count) };
  };
  return {
    version,
    strings: [16, 24, 32, 40, 48].map(u64),
    blob: table(56, 1, reader.size, 'string blob'),
    meta: table(72, KV_BYTES, MAX_METADATA, 'metadata table'),
    directory: table(88, ENTRY_BYTES, MAX_ENTRIES, 'weight directory'),
    encodings: table(120, ENCODING_BYTES, MAX_ENCODINGS, 'encoding table'),
  };
}

// The strings of the blob, read one at a time where they are asked for.
class Strings {
  #reader;
  #blob;

  static async of(reader, blob) {
    if (blob.count === 0 || (await reader.read(blob.offset + blob.count - 1, 1))[0] !== 0) throw new RadError('The string blob is empty or does not end in NUL');
    return new Strings(reader, blob);
  }

  constructor(reader, blob) {
    this.#reader = reader;
    this.#blob = blob;
  }

  check(offset, what) {
    if (offset >= BigInt(this.#blob.count)) throw new RadError(`The ${what} names a string at ${offset}, outside the string blob`);
    return Number(offset);
  }

  // The string at `offset`, or null for one longer than any kept.
  async at(offset, what) {
    const start = this.check(offset, what);
    const bytes = await this.#reader.read(this.#blob.offset + start, Math.min(MAX_KEPT_STRING_BYTES + 1, this.#blob.count - start));
    const end = bytes.indexOf(0);
    return end < 0 ? null : bytes.toString('utf8', 0, end);
  }
}

// Fixed-width text in an encoding: what comes before its first NUL.
const fixedText = (bytes, at) => {
  const field = bytes.subarray(at, at + ENC_STR);
  const end = field.indexOf(0);
  return field.toString('latin1', 0, end < 0 ? ENC_STR : end);
};

// How an encoding stores a weight's values, as { scheme, bits }: the kind of number and the width
// of its codes, the first plane. A scheme is null for codes into a table or grid, and for a scheme
// a quantizer defines for itself; bits are null for one code standing for several values, or a
// dtype the core does not define.
function storedAs(bytes) {
  const scheme = fixedText(bytes, 0);
  const planes = bytes.readInt32LE(48);
  if (planes < 1 || planes > MAX_ENC_PLANES) throw new RadError(`An encoding declares ${planes} planes`);
  const plane = i => {
    const at = 56 + i * ENC_PLANE_BYTES;
    return { role: fixedText(bytes, at), dtype: bytes.readUInt32LE(at + 24), kind: bytes.readUInt32LE(at + 28), valuesPerCode: bytes.readBigInt64LE(at + 40) };
  };
  const all = Array.from({ length: planes }, (_, i) => plane(i));
  const [codes] = all;
  const [bits, kind] = Object.hasOwn(DTYPES, codes.dtype) && codes.valuesPerCode === 1n ? DTYPES[codes.dtype] : [null, null];
  if (codes.role !== 'codes' || bits === null) return { scheme: null, bits: null };
  if (scheme === 'plain') return { scheme: kind, bits };
  if (scheme !== 'affine' || all.some(({ role, kind: planeKind }) => planeKind === TABLE_PLANE && CODEBOOK_ROLES.includes(role))) return { scheme: null, bits };
  const scale = all.find(({ role }) => role === 'scale')?.dtype;
  if (kind === 'fp' && scale === E8M0) return { scheme: 'mxfp', bits };
  if (codes.dtype === FP4 && scale === FP8_E4M3) return { scheme: 'nvfp', bits };
  return { scheme: kind, bits };
}

async function readEncodings(reader, { offset, count }) {
  const bytes = await reader.read(offset, count * ENCODING_BYTES);
  return Array.from({ length: count }, (_, i) => storedAs(bytes.subarray(i * ENCODING_BYTES, (i + 1) * ENCODING_BYTES)));
}

async function readMetadata(reader, strings, { offset, count }) {
  const table = await reader.read(offset, count * KV_BYTES);
  const metadata: RadMetadata = {};
  for (let i = 0; i < count; i++) {
    const at = i * KV_BYTES;
    const key = await strings.at(table.readBigUInt64LE(at), 'metadata key');
    const type = table.readUInt32LE(at + 8);
    if (type === KV_STR) strings.check(table.readBigUInt64LE(at + 16), 'metadata value');
    if (!KEPT_METADATA.includes(key)) continue;
    if (type === KV_INT) metadata[key] = Number(table.readBigInt64LE(at + 16));
    else if (type === KV_F64) metadata[key] = table.readDoubleLE(at + 16);
  }
  return metadata;
}

// Walks the directory a chunk at a time: the elements of every weight, by how each is stored, and
// the bytes of all the weights and of the experts'. A weight is checked as radiance checks it.
async function readDirectory(reader, strings, { offset, count }, encodings) {
  const byKind = new Map();
  let parameters = 0n;
  let weightBytes = 0n;
  let expertBytes = 0n;
  for (let first = 0; first < count; first += ENTRIES_PER_READ) {
    const chunk = Math.min(ENTRIES_PER_READ, count - first);
    const table = await reader.read(offset + first * ENTRY_BYTES, chunk * ENTRY_BYTES);
    for (let i = 0; i < chunk; i++) {
      const at = i * ENTRY_BYTES;
      for (const field of [0, 8, 16]) strings.check(table.readBigUInt64LE(at + field), `weight ${first + i}`);
      const encoding = table.readUInt32LE(at + 24);
      const rank = table.readUInt32LE(at + 28);
      if (encoding >= encodings.length) throw new RadError(`Weight ${first + i} names encoding ${encoding} of ${encodings.length}`);
      if (rank < 1 || rank > MAX_RANK) throw new RadError(`Weight ${first + i} has rank ${rank}`);
      let elements = 1n;
      for (let d = 0; d < rank; d++) {
        const extent = table.readBigInt64LE(at + 32 + d * 8);
        if (extent <= 0n) throw new RadError(`Weight ${first + i} has extent ${extent}`);
        elements *= extent;
      }
      const [start, bytes] = [table.readBigUInt64LE(at + 104), table.readBigUInt64LE(at + 112)];
      if (!reader.fits(start, bytes, 1)) throw new RadError(`Weight ${first + i} lies outside the file`);
      parameters += elements;
      weightBytes += bytes;
      if (table.readInt32LE(at + 84) >= 0) expertBytes += bytes;
      const { scheme, bits } = encodings[encoding];
      const kind = `${scheme} ${bits}`;
      byKind.set(kind, { scheme, bits, parameters: (byKind.get(kind)?.parameters ?? 0n) + elements });
    }
  }
  if (parameters > BigInt(Number.MAX_SAFE_INTEGER)) throw new RadError(`The directory adds up to ${parameters} elements`);
  // Each weight lies in the file, but a hostile directory can place several on the same bytes.
  const within = total => Number(total < BigInt(reader.size) ? total : BigInt(reader.size));
  return { parameters: Number(parameters), weight_bytes: within(weightBytes), expert_bytes: within(expertBytes), stored_as: [...byKind.values()].map(kind => ({ ...kind, parameters: Number(kind.parameters) })) };
}

// The share of the experts' bytes a token is not run through, by the counts the model states;
// zero unless it states both and they can be true.
function idleShare({ n_expert: count, n_expert_used: used }: RadMetadata) {
  return Number.isSafeInteger(count) && Number.isSafeInteger(used) && used > 0 && used <= count ? 1 - used / count : 0;
}

// What the container at `path` declares:
//   version          the format's
//   architecture     its `arch_id`, which selects radiance's architecture plugin
//   model_name       its name, or null where rad-convert named it by its architecture for want of one
//   created_by       rad-convert's note of itself and the checkpoint, and converted_from, the
//                    Hugging Face repository that note names (convertedFrom)
//   metadata         n_ctx_train, n_expert and n_expert_used, where it states them
//   parameters       the elements of all its weights
//   file_bytes       its size on disk, and weight_bytes, the bytes of its weights
//   active_bytes     its size without the expert weights a token is not run through
//   stored_as        [{ scheme, bits, parameters }]: its weights by how they are stored (storedAs)
// Rejects with RadError for a file that is not a sound container, and with the file system's own
// error for one that cannot be opened.
export async function readRad(path) {
  const file = await open(path, OPEN_FLAGS);
  try {
    const info = await file.stat();
    if (!info.isFile()) throw new RadError(`${path} is not a regular file`);
    const reader = new Reader(file, info.size);
    const header = await readHeader(reader);
    const strings = await Strings.of(reader, header.blob);
    const [architecture, modelName, , , createdBy] = await Promise.all(header.strings.map(offset => strings.at(offset, 'header')));
    const metadata = await readMetadata(reader, strings, header.meta);
    const encodings = await readEncodings(reader, header.encodings);
    const { expert_bytes: expertBytes, ...weights } = await readDirectory(reader, strings, header.directory, encodings);
    return {
      version: header.version,
      architecture,
      // rad-convert names a model by its architecture when the checkpoint gives no name.
      model_name: modelName === architecture ? null : modelName,
      created_by: createdBy,
      converted_from: convertedFrom(createdBy),
      metadata,
      file_bytes: reader.size,
      active_bytes: reader.size - Math.floor(expertBytes * idleShare(metadata)),
      ...weights,
    };
  } finally {
    await file.close();
  }
}

// Whether the file at `path` starts as a .rad container does. Rejects with the file system's error.
export async function hasRadMagic(path) {
  const file = await open(path, OPEN_FLAGS);
  try {
    if (!(await file.stat()).isFile()) return false;
    const { bytesRead, buffer } = await file.read(Buffer.alloc(4), 0, 4, 0);
    return bytesRead === 4 && buffer.readUInt32LE(0) === MAGIC;
  } finally {
    await file.close();
  }
}
