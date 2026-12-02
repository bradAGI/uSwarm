// Reads what a model in the local Hugging Face cache says about itself: the front
// matter of its model card, its config.json, and the tensor shapes in the headers of
// its safetensors files. The weights are never read, and nothing is fetched here.
import { open, readFile, readdir, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

import yaml from 'js-yaml';

// `org/name`, or a bare name for the hub's oldest repositories: each part starts and ends
// with a letter or digit, as the hub requires, so that no part is `.` or `..` in a URL.
const REPO_ID = /^\w(?:[\w.-]*\w)?(?:\/\w(?:[\w.-]*\w)?)?$/;
// A card may name its base by the address of its page instead of by its id.
const HUB_PAGE = /^https:\/\/huggingface\.co\//i;
const COMMIT = /^[0-9a-f]{40}$/;
const FRONT_MATTER = /^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/;
// A card's front matter is a few dozen lines; the prose after it can be long.
const MAX_CARD_BYTES = 2 ** 18;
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

async function openOrNull(path) {
  try {
    return await open(path);
  } catch (e) {
    if (isAbsent(e)) return null;
    throw e;
  }
}

async function readOrNull(path, encoding) {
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

// The card's front matter as an object, or null when there is no card or it declares nothing readable.
export async function readCard(dir) {
  const file = await openOrNull(join(dir, 'README.md'));
  if (!file) return null;
  let text;
  try {
    const { bytesRead, buffer } = await file.read(Buffer.alloc(MAX_CARD_BYTES), 0, MAX_CARD_BYTES, 0);
    text = buffer.toString('utf8', 0, bytesRead);
  } finally {
    await file.close();
  }
  const [, frontMatter] = FRONT_MATTER.exec(text) ?? [];
  if (frontMatter === undefined) return null;
  try {
    const card = yaml.load(frontMatter);
    return isObject(card) ? card : null;
  } catch (e) {
    // Cards are written by hand, and one that is not YAML declares nothing.
    if (e instanceof yaml.YAMLException) return null;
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

// config.json as an object, or null when it is absent or is not a JSON object.
export async function readConfig(dir) {
  const text = await readOrNull(join(dir, 'config.json'), 'utf8');
  if (text === null) return null;
  try {
    const config = JSON.parse(text);
    return isObject(config) ? config : null;
  } catch (e) {
    if (e instanceof SyntaxError) return null;
    throw e;
  }
}

// The tensor table of one safetensors file and its sizes, or null for a file that is
// not sound safetensors or was never downloaded (a snapshot links to it all the same).
async function readTensorTable(path) {
  const file = await openOrNull(path);
  if (!file) return null;
  try {
    const { size } = await file.stat();
    const length = Buffer.alloc(HEADER_LENGTH_BYTES);
    if ((await file.read(length, 0, HEADER_LENGTH_BYTES, 0)).bytesRead < HEADER_LENGTH_BYTES) return null;
    const headerBytes = length.readBigUInt64LE();
    if (headerBytes > BigInt(Math.min(MAX_HEADER_BYTES, size - HEADER_LENGTH_BYTES))) return null;
    const header = Buffer.alloc(Number(headerBytes));
    if ((await file.read(header, 0, header.length, HEADER_LENGTH_BYTES)).bytesRead < header.length) return null;
    const { __metadata__, ...tensors } = JSON.parse(header.toString('utf8'));
    return { tensors, file_bytes: size, tensor_bytes: size - HEADER_LENGTH_BYTES - header.length };
  } catch (e) {
    if (e instanceof SyntaxError) return null;
    throw e;
  } finally {
    await file.close();
  }
}

const elementsOf = shape => (Array.isArray(shape) && shape.every(n => Number.isSafeInteger(n) && n >= 0) ? shape.reduce((product, n) => product * n, 1) : NaN);

// The weights one tensor table stands for. A packed tensor holds `bits` of each
// weight in 32-bit words, so its weights are its words times 32 / bits; the scales
// and biases beside it describe the packing and are not weights of the model.
function parametersIn(tensors, quantization) {
  let parameters = 0;
  for (const [name, tensor] of Object.entries(tensors)) {
    const [, layer, part] = /^(.*)\.(weight|scales|biases)$/.exec(name) ?? [];
    const packed = layer !== undefined && tensors[`${layer}.weight`]?.dtype === PACKED_DTYPE && Object.hasOwn(tensors, `${layer}.scales`);
    if (packed && part !== 'weight') continue;
    const bits = packed ? (quantization?.[layer]?.bits ?? quantization?.bits) : PACKED_WORD_BITS;
    if (packed && !VERIFIED_PACKINGS.includes(quantization?.[layer]?.mode ?? quantization?.mode)) return NaN;
    parameters += elementsOf(tensor?.shape) * PACKED_WORD_BITS / bits;
  }
  return parameters;
}

// What the safetensors files in a snapshot hold, or null when it has none:
//   parameters               the model's weights, null when the files do not let them be counted
//   file_bytes, tensor_bytes their size on disk, and that size without the headers
// `quantization` is the block of that name in an MLX config.json, when there is one.
export async function countWeights(dir, quantization) {
  let names;
  try {
    names = (await readdir(dir)).filter(name => SAFETENSORS.test(name));
  } catch (e) {
    if (isAbsent(e)) return null;
    throw e;
  }
  const tables = await Promise.all(names.map(name => readTensorTable(join(dir, name))));
  if (!tables.length || tables.includes(null)) return null;
  const sum = count => tables.reduce((total, table) => total + count(table), 0);
  const parameters = sum(table => parametersIn(table.tensors, quantization));
  return {
    parameters: Number.isSafeInteger(parameters) && parameters > 0 ? parameters : null,
    file_bytes: sum(table => table.file_bytes),
    tensor_bytes: sum(table => table.tensor_bytes),
  };
}
