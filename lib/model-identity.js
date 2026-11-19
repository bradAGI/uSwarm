// What model a name stands for. Engines report the same weights under many names
// (qwen2.5:0.5b, Qwen/Qwen2.5-0.5B-Instruct, mlx-community/Qwen2.5-0.5B-Instruct-4bit);
// identify() reads a name into the facts that decide whether two names may answer
// for each other, and group_key is equal for exactly the names that may.
//
// The rule: same family, version (with its dated build), size and type, published
// unmodified, at 4 bits per weight or more. Anything else has no group and is known
// by its own name only: a name the table in model-families.js cannot read in full,
// a size the publisher never released, a fine-tune, an uploader nobody has checked,
// a file below 4 bits. A duplicate row costs little; a request sent to the wrong
// model does not, so every doubt ends in "no group".
//
// Quantization is not part of the key. A file below 4 bits has no group at all, so
// Q3 and Q2 files are each known by their own name. A name that states no
// quantization is taken to be at 4 bits or more, by the convention of where it comes
// from: a Hugging Face repository id is the full precision weights, an Ollama
// library tag is that library's default file (4-bit or better for every library
// read, see model-families.js), and a GGUF repository or file without a level is
// what a loader picks by default, Q4_K_M. A file below 4 bits that hides its level
// would join the group of the same model; it would never join another model's.
// Weights trained for quantization (QAT) count as the 4-bit file they are.

import { FAMILIES, KNOWN_UPLOADERS, OLLAMA_SHORT_TAGS } from './model-families.js';

// Part of every key, so a change to the rule starts new groups instead of quietly
// merging names that the old and the new rule read differently.
export const SCHEME_VERSION = 1;

export const TYPES = ['base', 'instruct', 'reasoning', 'embedding'];
export const ENGINE_HINTS = ['ollama', 'huggingface', 'file'];

// Below this many bits per weight a model answers noticeably worse than its group.
export const MIN_GROUPED_BITS = 4;

const TYPE_WORDS = {
  instruct: 'instruct', it: 'instruct', chat: 'instruct',
  base: 'base', text: 'base', pt: 'base',
  thinking: 'reasoning', reasoning: 'reasoning',
};

// A GGUF level: Q4_K_M, Q8_0, IQ3_XXS, and the bare Q8 that MLX repositories use.
const GGUF_LEVEL = /(?<![a-z0-9])i?q([1-8])(?:_(?:[01]|k|[sml]|xs|xxs|xl|nl))*(?![a-z0-9])/;
const PRECISION_BITS = { fp16: 16, f16: 16, bf16: 16, fp8: 8, int8: 8, mxfp8: 8, int4: 4, nvfp4: 4, mxfp4: 4, w4a16: 4 };
const BIT_COUNT = /^(\d+(?:\.\d+)?)bits?$/;
// Ways of quantizing that are 4-bit unless the name says otherwise (GPTQ-Int8).
const FOUR_BIT_METHODS = ['awq', 'gptq', 'qat', 'bnb'];
// Words about packaging, which leave the weights as they are.
const PACKAGING_WORDS = ['gguf', 'mlx', 'hf', 'unsloth'];

const SIZE = /^(?:(\d+)x)?(e?)(\d+(?:\.\d+)?)([mbt])$/;
const UNIT_PARAMETERS = { m: 1e6, b: 1e9, t: 1e12 };
// Llama-4-Scout-17B-16E: sixteen experts of 17B.
const EXPERTS = /^(\d+)e$/;
// A3B, A800M: the parameters active per token in a mixture of experts. No publisher
// ships a dense and a sparse model of one version at one total size, so it adds nothing.
const ACTIVE_PARAMETERS = /^a\d+(?:\.\d+)?[mb]$/;
// A dated or numbered build (2407, 0528, v0.3, 12.2024) or a context length (128k):
// other weights than the family's other builds.
const RELEASE = /^(?:v\d+(?:\.\d+)*|\d{4}|\d{2}\.20\d{2}|\d+k)$/;

const HUB_PREFIX = /^(?:hf\.co|huggingface\.co)\//i;
const GGUF_FILE = /\.gguf$/i;

const knownUploaders = new Set(KNOWN_UPLOADERS);

// Words that are written joined to the number after them: llama3.2, phi4, hermes3.
const FAMILY_WORDS = new Set(FAMILIES.flatMap(entry => entry.names).flatMap(name => name.split(/[^a-z]+/)).filter(word => word.length >= 3));

const splitFamilyWord = token => {
  const [, word, rest] = /^([a-z]+)(\d.*)$/.exec(token) ?? [];
  return FAMILY_WORDS.has(word) ? [word, rest] : [token];
};

// A name as lowercase tokens, with its GGUF level taken out first because a level
// contains the separators the rest is split on.
function tokenize(text) {
  const lower = text.toLowerCase();
  const level = GGUF_LEVEL.exec(lower);
  const tokens = lower.replace(GGUF_LEVEL, ' ')
    .replace(/(?<![\d.])(\d{2})-(20\d{2})(?![\d.])/, '$1.$2') // command-r-08-2024
    // stablelm-2-1_6b and internlm2_5 write a decimal point as an underscore; in Llama_3.2_3B it separates.
    .replace(/(?<![\d.])(\d)_(?=\d)/g, '$1.')
    .split(/[^a-z0-9.]+/)
    .map(token => token.replace(/^\.+|\.+$/g, ''))
    .filter(Boolean)
    .flatMap(splitFamilyWord);
  return { level, tokens };
}

const SPELLINGS = FAMILIES.flatMap(entry => entry.names.map(name => {
  const [start, ...markers] = name.split(' +');
  return { entry, start: start.split('-'), markers };
}));

// The entry whose spelling covers the most of the name (the longest start, then the
// most markers), and the tokens that spelling leaves.
function matchFamily(tokens) {
  let best = null;
  for (const spelling of SPELLINGS) {
    const { start, markers } = spelling;
    const rest = tokens.slice(start.length);
    if (!start.every((token, i) => tokens[i] === token) || !markers.every(marker => rest.includes(marker))) continue;
    if (best && (start.length < best.start.length || (start.length === best.start.length && markers.length <= best.markers.length))) continue;
    best = { ...spelling, rest: markers.reduce((left, marker) => left.toSpliced(left.indexOf(marker), 1), rest) };
  }
  return best;
}

// Where a name comes from decides how to read what it leaves out.
function locate(name) {
  const path = name.replace(HUB_PREFIX, '');
  const segments = path.split(/[\\/]/);
  if (GGUF_FILE.test(path) || path.includes('\\') || segments.length > 2) {
    return { uploader: null, engine_hint: 'file', text: segments.at(-1).replace(GGUF_FILE, '') };
  }
  // Only Ollama pulls from the hub by its address.
  if (segments.length === 2) return { uploader: segments[0], engine_hint: HUB_PREFIX.test(name) ? 'ollama' : 'huggingface', text: segments[1] };
  return { uploader: null, engine_hint: path.includes(':') ? 'ollama' : null, text: path };
}

// bartowski names a conversion Publisher_Model; the publisher is not part of the model's name.
function withoutPublisher(text) {
  const [, publisher, model] = /^([a-z0-9-]+)_(.+)$/i.exec(text) ?? [];
  return publisher && knownUploaders.has(publisher.toLowerCase()) ? model : text;
}

const sizeLabel = (experts, effective, parameters) => {
  const [amount, unit] = parameters >= 1e12 ? [parameters / 1e12, 't'] : parameters >= 1e9 ? [parameters / 1e9, 'b'] : [parameters / 1e6, 'm'];
  return `${experts ? `${experts}x` : ''}${effective}${amount}${unit}`;
};

// A size in the one form every spelling of it shares: 0.5b and 500M are both 500m.
function canonicalSize(token) {
  const [, experts, effective, amount, unit] = SIZE.exec(token);
  // Whole thousandths first: 1.1 * 1e9 is not a whole number in floating point.
  return sizeLabel(experts, effective, Math.round(Number(amount) * 1000) * UNIT_PARAMETERS[unit] / 1000);
}

// The parameters a size stands for. Experts multiply, as the name's own arithmetic
// has it; an effective size (e2b) counts as what it is effective as.
function parametersOf(size) {
  const [, experts = '1', , amount, unit] = SIZE.exec(size);
  return Number(experts) * Math.round(Number(amount) * 1000) * UNIT_PARAMETERS[unit] / 1000;
}

const canonicalRelease = token => token.replace(/^v/, '').replace(/(\.0)+$/, '');

function quantizationOf(level, tokens) {
  const stated = [];
  if (level) stated.push({ bits: Number(level[1]), label: level[0].toUpperCase() });
  for (const token of tokens) {
    const [, count] = BIT_COUNT.exec(token) ?? [];
    if (count) stated.push({ bits: Number(count), label: token });
    else if (Object.hasOwn(PRECISION_BITS, token)) stated.push({ bits: PRECISION_BITS[token], label: token });
    else if (FOUR_BIT_METHODS.includes(token)) stated.push({ bits: null, label: token });
  }
  if (!stated.length) return null;
  const bits = stated.filter(part => part.bits !== null).map(part => part.bits);
  return { bits: bits.length ? Math.min(...bits) : 4, label: stated.map(part => part.label).join('-') };
}

const isQuantizationWord = token => BIT_COUNT.test(token) || Object.hasOwn(PRECISION_BITS, token) || FOUR_BIT_METHODS.includes(token);

// What the tokens after the family say, each read as exactly one thing.
function readRest(rest, sizeNames) {
  const read = { sizes: [], experts: [], types: [], releases: [], latest: false, unknown: [] };
  for (const token of rest) {
    if (Object.hasOwn(sizeNames, token)) read.sizes.push(canonicalSize(sizeNames[token]));
    else if (SIZE.test(token)) read.sizes.push(canonicalSize(token));
    else if (EXPERTS.test(token)) read.experts.push(EXPERTS.exec(token)[1]);
    else if (Object.hasOwn(TYPE_WORDS, token)) read.types.push(TYPE_WORDS[token]);
    else if (RELEASE.test(token)) read.releases.push(canonicalRelease(token));
    else if (token === 'latest') read.latest = true;
    else if (!ACTIVE_PARAMETERS.test(token) && !isQuantizationWord(token) && !PACKAGING_WORDS.includes(token)) read.unknown.push(token);
  }
  const [experts] = read.experts;
  if (experts) read.sizes = read.sizes.map(size => (size.includes('x') ? size : `${experts}x${size}`));
  return read;
}

// The family's facts about a name, or null when the name leaves one open or
// contradicts itself.
function resolve(entry, read, ollamaLibrary) {
  // Ollama's latest moves from one size and build to another.
  if (read.latest) return null;
  const sizes = new Set(read.sizes.length ? read.sizes : [entry.default_size].filter(Boolean).map(canonicalSize));
  const types = new Set(entry.type ? [entry.type, ...read.types] : read.types);
  if (sizes.size !== 1 || types.size > 1) return null;
  const [size] = sizes;
  const listed = entry.sizes.find(known => canonicalSize(known) === size);
  const [type = entry.untyped?.[ollamaLibrary ? 'ollama' : 'hf']] = types;
  if (!listed || !type) return null;
  const releases = [...read.releases];
  if (!releases.length && ollamaLibrary && entry.ollama_releases) {
    if (!Object.hasOwn(entry.ollama_releases, listed)) return null;
    releases.push(entry.ollama_releases[listed]);
  }
  const release = releases.filter(Boolean).join('-');
  return { size, listed, type, release, version: [entry.version, release].filter(Boolean).join('-') || null };
}

const titled = word => word[0].toUpperCase() + word.slice(1);

// Reads a model name as an engine reports it. Always answers, never throws:
//   recognized    false when the name could not be read in full; then only
//                 quantization, uploader and engine_hint say anything
//   family        the line, from model-families.js ('qwen', 'qwen-coder', 'llama-vision')
//   version       the version and dated build ('2.5', '3-2507', '0.3'), null when the family has none
//   size          parameters, as a number
//   type          one of TYPES
//   quantization  { bits, label }, null when the name states none
//   modified      true for anything but the publisher's own weights as far as the
//                 name tells: a fine-tune line, a word the table does not know, an
//                 uploader that is not in KNOWN_UPLOADERS
//   uploader      the account in front of a repository id, as written, or null
//   engine_hint   one of ENGINE_HINTS by the shape of the name, or null
//   group_key     shared by the names that may answer for each other, else null
//   display_name  a label for the group; the name itself when there is no group
export function identify(name) {
  const trimmed = name.trim();
  const { uploader, engine_hint, text } = locate(trimmed);
  const ollamaLibrary = engine_hint === 'ollama' && uploader === null;
  const shortTag = ollamaLibrary && Object.hasOwn(OLLAMA_SHORT_TAGS, text.toLowerCase());
  const { level, tokens } = tokenize(shortTag ? OLLAMA_SHORT_TAGS[text.toLowerCase()] : withoutPublisher(text));
  const unrecognized = {
    recognized: false, family: null, version: null, size: null, type: null,
    quantization: quantizationOf(level, tokens), modified: false, uploader, engine_hint, group_key: null, display_name: trimmed,
  };
  const match = matchFamily(tokens);
  if (!match) return unrecognized;
  const { entry, rest } = match;
  if (entry.modified) return { ...unrecognized, recognized: true, family: entry.family, modified: true };
  const read = readRest(rest, entry.size_names ?? {});
  const facts = resolve(entry, read, ollamaLibrary);
  if (!facts) return unrecognized;
  const { size, listed, type, release, version } = facts;
  const modified = read.unknown.length > 0 || (uploader !== null && !knownUploaders.has(uploader.toLowerCase()));
  const known = { ...unrecognized, recognized: true, family: entry.family, version, size: parametersOf(size), type, modified };
  if (modified || known.quantization?.bits < MIN_GROUPED_BITS) return known;
  return {
    ...known,
    group_key: `v${SCHEME_VERSION}/${entry.family}/${version ?? '-'}/${size}/${type}`,
    display_name: [entry.label, release, listed.toUpperCase().replace('X', 'x'), titled(type)].filter(Boolean).join(' '),
  };
}

// Whether a request for one name may be answered by the other.
export function sameGroup(a, b) {
  if (a === b) return true;
  const key = identify(a).group_key;
  return key !== null && key === identify(b).group_key;
}

// Bits per weight for ordering. A name that states none is full precision when it
// is a plain Hugging Face repository, and otherwise the 4-bit file a loader picks.
function bitsOf(name) {
  const { quantization, engine_hint } = identify(name);
  if (quantization) return quantization.bits;
  return engine_hint === 'huggingface' && !/gguf/i.test(name) ? 16 : MIN_GROUPED_BITS;
}

// The names of one group in the order to try them when nothing else decides:
// least compressed first, then by name so that every node agrees.
export function orderVariants(names) {
  return names
    .map(name => ({ name, bits: bitsOf(name) }))
    .sort((a, b) => b.bits - a.bits || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
    .map(({ name }) => name);
}
