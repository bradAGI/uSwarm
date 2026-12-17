// What is known of the models the engines serve, read from the models themselves and
// never guessed from a name: the metadata and tensor table of a GGUF file, the header and weight
// directory of a radiance .rad container and the card beside it, what Ollama reports of the file
// it holds, or the card, config and safetensors headers of a repository in the local Hugging
// Face cache. One thing only is ever asked of the
// network, and only when the owner allows it: a model card (src/server/models/hf-hub.ts), of a
// cached repository whose card was not downloaded with it, and of each model a card that
// declares a license names as its base, when that card is not on this device either.
//
// A record of facts:
//   source           where they were read: one of SOURCES, or null when nothing could be
//   format           'gguf', 'rad' or 'safetensors'
//   parameters       the model's weights, counted from its tensor shapes
//   bits_per_weight  bytes of tensor data times 8 over `parameters`; from Ollama the
//                    bytes are the whole file, header included
//   quantization     how the weights are stored, as { label, bits, scheme } (src/shared/models/quantization.ts):
//                    a GGUF header's `general.file_type`, or else the type most of its tensors
//                    have, as llama.cpp reads a file that states none; Ollama's report of that
//                    header; how a .rad container's encodings store its weights, "Mixed" where
//                    a real share of them is stored at another width; an MLX or transformers
//                    config's quantization block, or else the dtype most of a snapshot's
//                    safetensors bytes have
//   quantization_stated  true when `quantization` is the owner's statement (`model_quantizations`),
//                    which is taken only for a model of which nothing here read one
//   file_bytes       the size of the weights on disk, or what the owner stated of it
//   active_bytes     the part of `file_bytes` an engine reads to make a token: less than
//                    all of it only for a mixture-of-experts GGUF file or .rad container read
//                    here, which says how many experts a token goes through (src/server/models/gguf-header.ts,
//                    src/server/models/rad-header.ts)
//   context_length   the context the model was trained for, as its weights state it: a GGUF
//                    header's `<architecture>.context_length` (Ollama repeats it), a .rad
//                    container's `n_ctx_train`, or a config's `max_position_embeddings`
//   size_stated      true when `file_bytes` is the owner's statement (`model_sizes`), which
//                    is taken only for a model whose size nothing here could read
//   architecture     `general.architecture`, a container's `arch_id` or the config's `model_type`
//   declared_name    `general.name`, or a container's name
//   license          { id, name, link } as declared; see license-terms.ts for what it allows
//   license_check    what was checked for the license, as { status, source, url,
//                    checked_at, failure, retry_at, reason } (see licenseOf in licenses.ts).
//                    The source is 'model-file' (the GGUF header, or a container with no card
//                    beside it), 'ollama', 'local-card' (a card on this device: in the local
//                    cache, or beside a container) or 'hugging-face' (the card of that
//                    repository and revision, looked up on the hub). Never null.
//   base_models      the repositories the card names as what the model was made from
//   base_licenses    for a license read from a card that names base models, what each of
//                    their cards declares, as [{ model, license, check }]: only ever
//                    compared with the model's own license, never put in its place
//   converted_from   the Hugging Face repository whose weights these are a conversion or
//                    quantization of, as the model itself declares and writes it: a GGUF
//                    header's `general.source.repo_url`, the checkpoint rad-convert says it
//                    converted a container from, or a card's one `base_model` with
//                    `base_model_relation: quantized`. A GGUF header's `general.base_model.*`
//                    and a card's other base models name parents, which are other weights
//   source_stated    true when `converted_from` is the owner's statement (`model_sources`),
//                    which is taken only for a model of which nothing here read one
//   source_license   for a stated source, what that repository's card declares, as
//                    { model, license, check }: shown beside the model's own license and never
//                    put in its place, since nothing ties these weights to that repository but
//                    the owner's word
//   repository       for weights served straight from a repository in the Hugging Face cache,
//                    that repository as the engine names it; the fingerprint holds it in lowercase
//   fingerprint     { kind, value } naming the exact weights, of a kind in src/shared/protocol/protocol.ts
//   hashing          true while a fingerprint is still being worked out
//   manifest_digest  from Ollama, the digest of the tag's manifest, which covers the
//                    template and parameters as well as the weights
//   thinking         whether the model reasons apart from its answer, as its engine states it
//                    (src/server/models/thinking-signs.ts): the chat template llama-server shows at
//                    /props, or the capabilities Ollama lists; null where the engine does not say
// Every field the model does not state is null.
//
// A model is its exact weights, so the fingerprint is the SHA-256 of the weights
// wherever one can be had, and two engines that hold the same file give the same one:
//  - llama-server names the file it loaded. A file kept under its own SHA-256, as the
//    Hugging Face cache keeps weights, is taken at that name; any other is read through
//    here, in the background, and has no fingerprint until that is done.
//  - radiance, and vLLM given a path, name the file each model is served from (`root`), which is
//    read like llama-server's, through the folders the owner mapped where the engine runs in a container.
//  - Ollama keeps weights under their SHA-256 and names that file in the Modelfile it
//    shows. Its template and parameters are not part of the identity.
//  - mlx_lm.server and vLLM serve a Hugging Face repository from the local cache; the
//    fingerprint is the repository and the commit the cache holds for `main`.
//  - LM Studio's API states no hash, path or revision, and an engine on another machine
//    has files this node cannot read: those models have no fingerprint.
import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { createReadStream } from 'node:fs';
import { readFile, readdir, realpath, rename, stat, writeFile } from 'node:fs/promises';
import { dirname, isAbsolute, join, posix } from 'node:path';

import { CAPABILITIES } from '../../shared/protocol/protocol.ts';
import { ggufQuantization, ggufQuantizationNamed, quantizationOfParts, statedQuantization } from '../../shared/models/quantization.ts';
import { hostFileAllowed, hostPathOf } from '../engines/engine-paths.ts';
import { GgufError, readGguf } from './gguf-header.ts';
import { CURRENT_REVISION, HubCards } from './hf-hub.ts';
import { CARD_FILE, baseModelsOf, countSingleSafetensors, countWeights, findSnapshot, hubCacheDir, hubRepoOf, isPackedMxfp4, isRepoId, quantizationOf, quantizedFromOf, readAdapterConfig, readCard, readCardFile, readConfig } from './hf-snapshot.ts';
import { isSafeBundleFileName } from '../transfer/file-safety.ts';
import { RadError, hasRadMagic, readRad } from './rad-header.ts';
import { ollamaThinks, templateThinks } from './thinking-signs.ts';
import { log } from '../core/logger.ts';

const isCapabilities = found => found !== null && typeof found === 'object' && CAPABILITIES.every(capability => typeof found[capability] === 'boolean');

export const SOURCES = ['gguf-file', 'rad-file', 'safetensors-file', 'safetensors-dir', 'ollama', 'hf-cache', 'engine'];

const FACT_FIELDS = ['format', 'parameters', 'bits_per_weight', 'quantization', 'file_bytes', 'active_bytes', 'context_length', 'architecture', 'declared_name', 'license', 'license_check', 'base_models', 'base_licenses', 'converted_from', 'source_license', 'repository', 'fingerprint', 'manifest_digest', 'thinking'];

const NO_CHECK = Object.freeze({ status: null, source: null, url: null, checked_at: null, failure: null, retry_at: null, reason: null });
const notLookedUp = reason => ({ ...NO_CHECK, status: 'not-looked-up', reason });
// What reading `source` found: `license`, or that it states none. `answer` is the hub's, for a card looked up.
const readFrom = (source, license, answer = null) => ({ ...NO_CHECK, status: license ? 'stated' : 'none-stated', source, url: answer?.url ?? null, checked_at: answer?.checked_at ?? null });
const LOOKING_UP = Object.freeze({ ...NO_CHECK, status: 'looking-up', source: 'hugging-face' });

const NOTHING = Object.freeze({ source: null, ...Object.fromEntries(FACT_FIELDS.map(field => [field, null])), license_check: notLookedUp('not-hugging-face'), hashing: false, size_stated: false, source_stated: false, quantization_stated: false });

// The facts with the owner's statement of the size, `stated` bytes or undefined, filled in
// where nothing read one. A size read from the weights or reported by the engine is never replaced.
const withStatedSize = (facts, stated) => (facts.file_bytes === null && stated ? { ...facts, file_bytes: stated, active_bytes: stated, size_stated: true } : facts);

// The facts with the quantization the owner stated, a label of STATED_QUANTIZATIONS or undefined,
// filled in where nothing read one. A quantization read from the model is never replaced.
function withStatedQuantization(facts, label) {
  const stated = statedQuantization(label);
  return facts.quantization === null && stated ? { ...facts, quantization: stated, quantization_stated: true } : facts;
}

// An engine on this machine answers at once; this bounds the wait on one that accepts and then says nothing.
const ENGINE_TIMEOUT_MS = 5000;
// More model files than one machine serves, and a bound on the cache file.
const MAX_CACHED_FILES = 256;
const BITS_PER_BYTE = 8;
const BITS_DECIMALS = 1000;

const LOOPBACK_HOST = /^(localhost|127(\.\d{1,3}){3}|\[::1\])$/;
// The OpenAI-compatible API sits under this path; an engine's own endpoints sit beside it.
const OPENAI_SUFFIX = /\/v1$/;
const SHA256_HEX = /^[0-9a-f]{64}$/;
const WEB_LINK = /^https?:\/\//i;
// A file kept under the SHA-256 of its content, as the Hugging Face cache and Ollama keep weights.
const CONTENT_ADDRESSED = /[\\/]blobs[\\/](?:sha256-)?([0-9a-f]{64})$/;
// The first line of an Ollama Modelfile that names a file: the weights. A projector or an adapter comes after it.
const OLLAMA_WEIGHTS = /^FROM .*[\\/]sha256-([0-9a-f]{64})\s*$/m;

const isObject = value => typeof value === 'object' && value !== null && !Array.isArray(value);
const text = value => (typeof value === 'string' && value.trim() ? value.trim() : null);
const count = value => (Number.isSafeInteger(value) && value > 0 ? value : null);
const bitsPerWeight = (bytes, parameters) => (bytes && parameters ? Math.round(bytes * BITS_PER_BYTE * BITS_DECIMALS / parameters) / BITS_DECIMALS : null);
const sha256Of = value => ({ kind: 'sha256', value });
// A file that is not what it should be, or that the system would not let us read.
const isUnreadable = e => e instanceof GgufError || e instanceof RadError || e.syscall !== undefined;

// Only a model file read here says that less than the whole file is read for a token.
const record = (source, known) => ({ ...NOTHING, source, active_bytes: known.file_bytes ?? null, ...known });

// A link is kept only when it can be followed from anywhere: cards also give paths within their repository.
const webLink = value => (WEB_LINK.test(value ?? '') && URL.canParse(value) ? value : null);

// The one way a declared license is read, wherever it was declared.
function licenseFrom(id, name, link) {
  // A card may list several licenses; which one covers the weights it does not say.
  const [only] = Array.isArray(id) && id.length === 1 ? id : [id];
  const license = { id: text(only)?.toLowerCase() ?? null, name: text(name), link: webLink(text(link)) };
  return license.id || license.name ? license : null;
}

const licenseOnCard = card => licenseFrom(card?.license, card?.license_name, card?.license_link);

// `source` is where the metadata was read, which is then where its license was.
function declaredInGguf(metadata, source) {
  const license = licenseFrom(metadata['general.license'], metadata['general.license.name'], metadata['general.license.link']);
  return {
    format: 'gguf',
    architecture: text(metadata['general.architecture']),
    declared_name: text(metadata['general.name']),
    license,
    license_check: readFrom(source, license),
    converted_from: hubRepoOf(metadata['general.source.repo_url']),
  };
}

// The context a model's config says it was trained for, at its top or, for a model of several
// parts (a vision-language model), in its text model's.
const configContext = config => count(config?.max_position_embeddings ?? config?.text_config?.max_position_embeddings);

// The JSON an engine answers with, or null when it has no such endpoint.
async function ask(url: string, apiKey: string | null | undefined, body?: object): Promise<any> {
  try {
    const response = await fetch(url, {
      method: body ? 'POST' : 'GET',
      headers: { 'Content-Type': 'application/json', ...(apiKey && { Authorization: `Bearer ${apiKey}` }) },
      body: body && JSON.stringify(body),
      signal: AbortSignal.timeout(ENGINE_TIMEOUT_MS),
      redirect: 'error',
    });
    if (!response.ok) {
      await response.body?.cancel();
      return null;
    }
    return await response.json();
  } catch (e) {
    // Nothing listening, no answer in time, or an answer that is not JSON.
    if (e instanceof TypeError || e instanceof SyntaxError || e.name === 'TimeoutError') return null;
    throw e;
  }
}

// The engine's own model entries by name; empty when it lists none.
async function listing(api: string, apiKey: string | null | undefined): Promise<Map<string, any>> {
  const listed = await ask(`${api}/models`, apiKey);
  const entries = Array.isArray(listed?.data) ? listed.data : [];
  return new Map(entries.filter(entry => typeof entry?.id === 'string').map(entry => [entry.id, entry]));
}

// The file an engine serves a model from, as the engine names it: the `root` radiance and vLLM list
// each model with, the command line a llama-server router starts it with, or the file a llama-server
// that serves one model says at /props it loaded. An engine of several models in one process answers
// /props for one of them only, so that file is no other model's.
function servedPath(entry, props, listed) {
  if (typeof entry.root === 'string') return entry.root;
  const args = entry.status?.args;
  if (Array.isArray(args)) {
    const flag = args.indexOf('--model');
    return flag < 0 ? null : args[flag + 1];
  }
  return listed === 1 ? props.model_path : null;
}

// The repository an engine that serves from the Hugging Face cache loaded a model from, or null for any other engine.
function servedRepo(entry) {
  // vLLM lists a model under the name it was given to serve and keeps where it came from in `root`.
  if (entry.owned_by === 'vllm') return entry.root;
  // mlx_lm.server lists bare repository ids with no owner; an engine that names an owner keeps its files elsewhere.
  return 'owned_by' in entry ? null : entry.id;
}

// Reads the facts of the models the engines serve, and remembers what cost something to
// find out in the file at `path`: the header and the hash of each model file, for as
// long as the file keeps its size and modification time, what a fingerprinted model
// showed it can do, and what Hugging Face said of a card. Emits `changed` when a
// fingerprint that was being worked out is ready, or a card that was asked for has been
// read, and describing the models again is worthwhile.
export class ModelFacts extends EventEmitter {
  #path;
  #hubCache;
  #hub; // null for facts that are read from this device alone
  #mayAsk; // the owner's switch for asking the hub
  #lookups; // what the hub said in earlier runs, kept as it was while there is no hub to ask
  #files; // model file -> { size, mtime_ms, header, sha256 }
  #pathsBySha = new Map(); // sha256 hex -> canonical host file path (never serialized or exposed)
  #partsByHash = new Map(); // sha256-parts hex -> { kind: 'parts', files, format, partsSha256 } (never serialized or exposed)
  #dirsByRevision = new Map(); // hf-revision -> canonical host snapshot dir (never serialized or exposed)
  #capabilities; // model id -> { chat, completions, embeddings, tools, images }
  #hashing = new Set(); // the files waiting to be read or being read
  // One file at a time: several multi-gigabyte reads at once only slow each other down.
  #queue = Promise.resolve();
  #saving = Promise.resolve();
  #activeStream = null;
  #closed = false;

  constructor(path, hubCache, lookup, { files = {}, capabilities = {}, lookups = {} }) {
    super();
    this.#path = path;
    this.#hubCache = hubCache;
    this.#files = new Map(Object.entries(files));
    // A record that is not a full set of answers, from an older version or a damaged file, is asked again.
    this.#capabilities = new Map(Object.entries(capabilities).filter(([, found]) => isCapabilities(found)));
    this.#lookups = lookups;
    this.#hub = lookup && new HubCards({ ...lookup, records: lookups });
    this.#mayAsk = () => Boolean(lookup?.enabled());
    // A failure is worth showing as much as an answer.
    this.#hub?.on('recorded', () => {
      this.#save()
        .then(() => this.emit('changed'))
        .catch(e => log.error('[models] could not save license lookup cache:', e));
    });
  }

  // `lookup` allows asking Hugging Face for a card that is not on this device, as
  // { enabled, baseUrl }: the owner's switch, read before every request, and where the hub
  // is when it is not the real one. Without it nothing is ever asked.
  static async open(path, { hubCache = hubCacheDir(), lookup = null } = {}) {
    let stored = {};
    try {
      const parsed = JSON.parse(await readFile(path, 'utf8'));
      if (isObject(parsed)) stored = parsed;
      else log.warn(`[models] ignoring malformed cache in ${path}`);
    } catch (e) {
      if (e.code === 'ENOENT') stored = {};
      else if (e instanceof SyntaxError) log.warn(`[models] ignoring corrupt cache in ${path}: ${e.message}`);
      else throw e;
    }
    return new ModelFacts(path, hubCache, lookup, stored);
  }

  // Resolves to a Map from each of `names`, the models an engine lists, to its facts.
  // `url` is the engine's OpenAI base URL. Every name gets a record: an engine that cannot
  // say and a file that cannot be read leave the fields null. Files and the Hugging Face
  // cache are read only for an engine on this machine, and a file an engine names inside one of
  // `paths`, its folders the owner mapped to this machine's (src/server/engines/engine-paths.ts), only in the
  // folder it is mapped to; what an engine states of itself is taken from any engine the owner
  // chose. `stated` holds what the owner stated of models by
  // name, each used only where nothing could be read: `sizes`, the size of the weights (the
  // `model_sizes` setting), `sources`, the repository they were converted from (`model_sources`),
  // and `quantizations`, how they are quantized (`model_quantizations`).
  async describe({ url, apiKey, paths = {}, stated: { sizes = {}, sources = {}, quantizations = {} } = {} }, names) {
    const api = url.replace(/\/+$/, '');
    const root = OPENAI_SUFFIX.test(api) ? api.replace(OPENAI_SUFFIX, '') : null;
    const onThisMachine = LOOPBACK_HOST.test(new URL(api).hostname);
    const hasMappedFolders = Object.keys(paths).length > 0;
    const allowFile = file => hostFileAllowed(file, paths, onThisMachine);
    const files = path => this.#ofServedFile(path, enginePath => hostPathOf(enginePath, paths, onThisMachine), hasMappedFolders, allowFile);
    const factsOf = (root && (await this.#ollama(root, apiKey) ?? await this.#llamaServer(root, api, apiKey, files)))
      ?? await this.#listed(api, apiKey, files, onThisMachine);
    const described = async name => {
      const read = withStatedQuantization(withStatedSize(await factsOf(name), sizes[name]), quantizations[name]);
      const facts = await this.#withStatedSource(read, sources[name]);
      // Where a model on another machine came from cannot be read from here.
      return onThisMachine || facts.license_check.status !== 'not-looked-up' ? facts : { ...facts, license_check: notLookedUp('remote-engine') };
    };
    return new Map(await Promise.all(names.map(async name => [name, await described(name)])));
  }

  // The facts of the model at `path`: a directory of safetensors/LoRA files, a .rad container,
  // a standalone .safetensors file, or a GGUF file. `card` is where a file's card would be.
  async ofModelFile(path, card, allowFile = null) {
    try {
      const info = await stat(path);
      if (info.isDirectory()) return await this.ofModelDir(path, allowFile);
      if (await hasRadMagic(path)) return await this.ofRadFile(path, card);
      if (/\.safetensors$/i.test(path)) return await this.ofSafetensorsFile(path, card);
    } catch (e) {
      if (!isUnreadable(e)) throw e;
      return NOTHING;
    }
    return this.ofGgufFile(path, allowFile);
  }

  // The facts of a standalone single .safetensors file (weights or single-file LoRA adapter).
  async ofSafetensorsFile(path, card = join(dirname(path), CARD_FILE)) {
    try {
      const weights = await countSingleSafetensors(path);
      if (!weights) return NOTHING;
      const real = await realpath(path);
      const fingerprint = await this.#fingerprintOf([path], real);
      const hashing = !fingerprint && !this.#closed;
      if (fingerprint?.kind === 'sha256') this.#pathsBySha.set(fingerprint.value, real);
      const front = card && await readCardFile(card);
      const license = licenseOnCard(front);
      const bases = baseModelsOf(front, '');
      return record('safetensors-file', {
        format: 'safetensors',
        parameters: weights.parameters,
        bits_per_weight: bitsPerWeight(weights.tensor_bytes, weights.parameters),
        quantization: quantizationOf(null, weights),
        file_bytes: weights.file_bytes,
        active_bytes: weights.file_bytes,
        license,
        license_check: readFrom(front ? 'local-card' : 'model-file', license),
        base_models: bases,
        base_licenses: license && bases ? await Promise.all(bases.map(base => this.#cardLicense(base))) : null,
        converted_from: quantizedFromOf(front, ''),
        fingerprint,
        hashing,
      });
    } catch (e) {
      if (!isUnreadable(e)) throw e;
      return NOTHING;
    }
  }

  // The facts of a local safetensors model folder or LoRA adapter folder outside the HF cache
  // (e.g., `mlx_lm.server --model /path/to/dir` or `vllm serve /path/to/dir`).
  async ofModelDir(dirPath, allowFile = null) {
    try {
      const realDir = await realpath(dirPath);
      const [config, adapterConfig] = await Promise.all([readConfig(realDir), readAdapterConfig(realDir)]);
      if (!config && !adapterConfig) return NOTHING;
      const weights = await countWeights(realDir, config?.quantization, isPackedMxfp4(config));
      if (!weights) return NOTHING;
      const entries = (await readdir(realDir)).sort();
      const safePaths = [];
      for (const name of entries) {
        if (!isSafeBundleFileName(name)) continue;
        const target = join(realDir, name);
        let info;
        try { info = await stat(target); } catch { continue; }
        if (!info.isFile()) continue;
        if (allowFile && !(await allowFile(target))) return NOTHING;
        safePaths.push(target);
      }
      if (safePaths.length < 2) return NOTHING;
      const fingerprint = await this.#fingerprintOf(safePaths, safePaths[0]);
      const hashing = !fingerprint && !this.#closed;
      if (fingerprint?.kind === 'sha256-parts') {
        const realFiles = await Promise.all(safePaths.map(f => realpath(f)));
        this.#partsByHash.set(fingerprint.value, { kind: 'parts', files: realFiles, format: 'safetensors', partsSha256: fingerprint.value });
      }
      const front = await readCard(realDir);
      const license = licenseOnCard(front);
      const adapterBase = isRepoId(adapterConfig?.base_model_name_or_path) ? adapterConfig.base_model_name_or_path : null;
      const bases = baseModelsOf(front, '') ?? (adapterBase ? [adapterBase] : null);
      return record('safetensors-dir', {
        format: 'safetensors',
        parameters: weights.parameters,
        bits_per_weight: bitsPerWeight(weights.tensor_bytes, weights.parameters),
        quantization: quantizationOf(config, weights),
        file_bytes: weights.file_bytes,
        active_bytes: weights.file_bytes,
        context_length: configContext(config),
        architecture: text(config?.model_type ?? adapterConfig?.peft_type),
        license,
        license_check: readFrom(front ? 'local-card' : 'model-file', license),
        base_models: bases,
        base_licenses: license && bases ? await Promise.all(bases.map(base => this.#cardLicense(base))) : null,
        converted_from: quantizedFromOf(front, ''),
        fingerprint,
        hashing,
      });
    } catch (e) {
      if (!isUnreadable(e)) throw e;
      return NOTHING;
    }
  }

  // The facts of the radiance container at `path`, and the license of the card at `card`, by
  // default beside it: the card it was published with, which states the weights' own license. A
  // container states none itself. The models a card names as its base are read to compare only.
  async ofRadFile(path, card = join(dirname(path), CARD_FILE)) {
    try {
      const header = await this.#radHeader(path);
      const parameters = count(header.parameters);
      const real = await realpath(path);
      const fingerprint = await this.#fingerprintOf([path], real);
      const hashing = !fingerprint && !this.#closed;
      if (fingerprint?.kind === 'sha256') this.#pathsBySha.set(fingerprint.value, real);
      const front = card && await readCardFile(card);
      const license = licenseOnCard(front);
      const bases = baseModelsOf(front, '');
      return record('rad-file', {
        format: 'rad',
        parameters,
        bits_per_weight: bitsPerWeight(header.weight_bytes, parameters),
        quantization: quantizationOfParts(header.stored_as),
        file_bytes: header.file_bytes,
        active_bytes: header.active_bytes,
        context_length: count(header.metadata.n_ctx_train),
        architecture: text(header.architecture),
        declared_name: text(header.model_name),
        license,
        license_check: readFrom(front ? 'local-card' : 'model-file', license),
        base_models: bases,
        base_licenses: license && bases ? await Promise.all(bases.map(base => this.#cardLicense(base))) : null,
        converted_from: header.converted_from ?? quantizedFromOf(front, ''),
        fingerprint,
        hashing,
      });
    } catch (e) {
      if (!isUnreadable(e)) throw e;
      return NOTHING;
    }
  }

  // The facts of the GGUF model at `path`: one file, or any shard of a split model.
  async ofGgufFile(path, allowFile = null) {
    try {
      const header = await this.#header(path, allowFile);
      if (allowFile) {
        for (const file of header.files) {
          if (file !== path && !(await allowFile(file))) return NOTHING;
        }
      }
      const parameters = count(header.parameters);
      const real = await realpath(path);
      const fingerprint = await this.#fingerprintOf(header.files, real);
      const hashing = !fingerprint && !this.#closed;
      if (fingerprint?.kind === 'sha256' && header.files.length === 1) {
        this.#pathsBySha.set(fingerprint.value, real);
      } else if (fingerprint?.kind === 'sha256-parts' && header.files.length > 1) {
        const realFiles = await Promise.all(header.files.map(file => realpath(file)));
        this.#partsByHash.set(fingerprint.value, { kind: 'parts', files: realFiles, format: 'gguf', partsSha256: fingerprint.value });
      }
      return record('gguf-file', {
        parameters,
        bits_per_weight: bitsPerWeight(header.tensor_bytes, parameters),
        quantization: ggufQuantization(header.metadata['general.file_type'], header.common_tensor_type),
        file_bytes: header.file_bytes,
        active_bytes: header.active_bytes,
        context_length: count(header.context_length),
        ...declaredInGguf(header.metadata, 'model-file'),
        fingerprint,
        hashing,
      });
    } catch (e) {
      if (!isUnreadable(e)) throw e;
      return NOTHING;
    }
  }

  // The facts of a repository in the Hugging Face cache, as it stands at the commit the cache holds for `main`.
  async ofCachedRepo(repoId) {
    const snapshot = await findSnapshot(this.#hubCache, repoId);
    if (!snapshot) return NOTHING;
    const [{ card, check }, config, adapterConfig] = await Promise.all([
      this.#cardOf(repoId, snapshot),
      readConfig(snapshot.dir),
      readAdapterConfig(snapshot.dir),
    ]);
    const weights = await countWeights(snapshot.dir, config?.quantization, isPackedMxfp4(config));
    // The card of this repository at this revision is its publisher's own statement about
    // these weights, wherever it is read, so a license looked up counts as much as one read
    // from the cache. For a conversion that is the word of whoever converted it, so the
    // cards of the models it names as its base are read as well, to compare: a base's
    // license is someone else's statement about other weights, and never fills in for a
    // license the conversion does not declare.
    const license = licenseOnCard(card);
    const adapterBase = isRepoId(adapterConfig?.base_model_name_or_path) && adapterConfig.base_model_name_or_path.toLowerCase() !== repoId.toLowerCase()
      ? adapterConfig.base_model_name_or_path
      : null;
    const bases = baseModelsOf(card, repoId) ?? (adapterBase ? [adapterBase] : null);
    const baseLicenses = license && bases ? await Promise.all(bases.map(base => this.#cardLicense(base))) : null;
    // The hub takes a repository's name in any case, so one spelling stands for all.
    const revision = `${repoId.toLowerCase()}@${snapshot.commit}`;
    if (weights && (config || adapterConfig)) {
      try {
        this.#dirsByRevision.set(revision, await realpath(snapshot.dir));
      } catch {
        // Snapshot vanished before realpath; leave unset.
      }
    }
    return record('hf-cache', {
      format: weights && 'safetensors',
      parameters: weights?.parameters ?? null,
      bits_per_weight: bitsPerWeight(weights?.tensor_bytes, weights?.parameters),
      quantization: quantizationOf(config, weights),
      file_bytes: weights?.file_bytes ?? null,
      context_length: configContext(config),
      architecture: text(config?.model_type ?? adapterConfig?.peft_type),
      license,
      license_check: check,
      base_models: bases,
      base_licenses: baseLicenses,
      converted_from: quantizedFromOf(card, repoId),
      repository: repoId,
      fingerprint: { kind: 'hf-revision', value: revision },
    });
  }

  // What the card of `repo` declares, as { card, check }: read from `snapshot` when the
  // card is there, and otherwise asked of the hub, at the snapshot's revision or, when this
  // device holds none, at the current one. `card` is null until one is read.
  async #cardOf(repo, snapshot) {
    const onDevice = snapshot && await readCard(snapshot.dir);
    if (onDevice) return { card: onDevice, check: readFrom('local-card', licenseOnCard(onDevice)) };
    const answer = this.#hub?.cardOf(repo, snapshot?.commit ?? CURRENT_REVISION) ?? null;
    if (answer?.card) return { card: answer.card, check: readFrom('hugging-face', licenseOnCard(answer.card), answer) };
    if (!this.#mayAsk()) return { card: null, check: notLookedUp('lookup-off') };
    if (!answer) return { card: null, check: LOOKING_UP };
    const { url, checked_at, failure, retry_at } = answer;
    return { card: null, check: { ...NO_CHECK, status: 'failed', source: 'hugging-face', url, checked_at, failure, retry_at } };
  }

  // The facts with the owner's statement of the repository the weights were converted from,
  // `source` or undefined, filled in where nothing read one, and what that repository's card
  // declares beside it. A source read from the model is never replaced.
  async #withStatedSource(facts, source) {
    if (facts.converted_from !== null || !source) return facts;
    return { ...facts, converted_from: source, source_stated: true, source_license: await this.#cardLicense(source) };
  }

  async #cardLicense(model) {
    const { card, check } = await this.#cardOf(model, await findSnapshot(this.#hubCache, model));
    return { model, license: licenseOnCard(card), check };
  }

  // What the model with this id could do when it was last asked, or null when it never was.
  capabilities(modelId) {
    return this.#capabilities.get(modelId) ?? null;
  }

  // Keeps the answers for a fingerprinted model, whose id names the same weights for good; null forgets them.
  async rememberCapabilities(modelId, capabilities) {
    if (capabilities === null) this.#capabilities.delete(modelId);
    else this.#capabilities.set(modelId, capabilities);
    await this.#save();
  }

  // Stops asking the hub and any in-flight hashing, and resolves once what was learned is on disk.
  async close() {
    this.#closed = true;
    this.#activeStream?.destroy();
    this.#hub?.close();
    await this.#queue.catch(() => {});
    await this.#saving.catch(() => {});
  }

  // Writes are chained and go through a rename so a crash never leaves half a file.
  #save() {
    this.#saving = this.#saving.catch(() => {}).then(async () => {
      const kept = { files: Object.fromEntries(this.#files), capabilities: Object.fromEntries(this.#capabilities), lookups: this.#hub?.records() ?? this.#lookups };
      await writeFile(`${this.#path}.tmp`, JSON.stringify(kept), { flush: true, mode: 0o600 });
      await rename(`${this.#path}.tmp`, this.#path);
    });
    return this.#saving;
  }

  // The canonical host path for a verified single-file `sha256` fingerprint on this device, or null.
  filePathOf(fingerprint) {
    return fingerprint?.kind === 'sha256' ? this.#pathsBySha.get(fingerprint.value) ?? null : null;
  }

  // Local disk source for P2P model transfers:
  //   - `{ kind: 'file', filePath, sha256 }` for single-file GGUF, RAD, or standalone .safetensors
  //   - `{ kind: 'parts', files, format, partsSha256 }` for split GGUFs or local safetensors/LoRA directories
  //   - `{ kind: 'dir', dirPath, revision }` for HF-cached MLX/vLLM/LoRA snapshot directories
  // Never serialized or sent in facts.
  transferSourceOf(fingerprint) {
    if (fingerprint?.kind === 'sha256') {
      const filePath = this.#pathsBySha.get(fingerprint.value);
      return filePath ? { kind: 'file', filePath, sha256: fingerprint.value } : null;
    }
    if (fingerprint?.kind === 'sha256-parts') {
      return this.#partsByHash.get(fingerprint.value) ?? null;
    }
    if (fingerprint?.kind === 'hf-revision') {
      const dirPath = this.#dirsByRevision.get(fingerprint.value);
      return dirPath ? { kind: 'dir', dirPath, revision: fingerprint.value } : null;
    }
    return null;
  }

  // What is remembered of a file, which is nothing once its size or modification time has changed.
  async #remembered(path) {
    const info = await stat(path);
    if (!info.isFile()) throw new GgufError(`${path} is not a regular file`);
    const { size, mtimeMs } = info;
    const known = this.#files.get(path);
    if (known?.size === size && known.mtime_ms === mtimeMs) return known;
    const fresh = { size, mtime_ms: mtimeMs };
    this.#files.delete(path);
    this.#files.set(path, fresh);
    if (this.#files.size > MAX_CACHED_FILES) this.#files.delete(this.#files.keys().next().value);
    return fresh;
  }

  // A split model is remembered by the shard it was named by.
  async #header(path, allowFile = null) {
    const file = await this.#remembered(path);
    // A header kept by a version that did not read the active size, the types of the tensors or the context, is read again.
    if (!count(file.header?.active_bytes) || file.header.common_tensor_type === undefined || file.header.context_length === undefined) {
      file.header = await readGguf(path, { allowFile });
      await this.#save();
    }
    return file.header;
  }

  async #radHeader(path) {
    const file = await this.#remembered(path);
    if (!file.rad) {
      file.rad = await readRad(path);
      await this.#save();
    }
    return file.rad;
  }

  // The facts of the file an engine names `enginePath`, found on this machine by `place`, or
  // NOTHING where there is none to read. A card is looked for beside it the same way, so that it
  // too is read only inside a mapped folder.
  async #ofServedFile(enginePath, place, mapped = false, allowFile = null) {
    const path = await place(enginePath);
    if (!path) return NOTHING;
    const cardPath = mapped ? posix.join(posix.dirname(enginePath), CARD_FILE) : join(dirname(enginePath), CARD_FILE);
    return this.ofModelFile(path, await place(cardPath), allowFile);
  }

  // The fingerprint of the weights in `files`, or null while any of them is still to be read.
  // `stored` is where the first of them really lies.
  async #fingerprintOf(files, stored) {
    const [, stated] = (files.length === 1 && CONTENT_ADDRESSED.exec(stored)) || [];
    if (stated) return sha256Of(stated);
    const digests = await Promise.all(files.map(file => this.#sha256(file)));
    if (digests.includes(null)) return null;
    if (files.length === 1) return sha256Of(digests[0]);
    // Part names are left out so that a renamed set of the same parts keeps its fingerprint.
    return { kind: 'sha256-parts', value: createHash('sha256').update(digests.join('\n')).digest('hex') };
  }

  // A file's SHA-256 when it is known for the file as it is now; otherwise null, with the reading started.
  async #sha256(path) {
    const file = await this.#remembered(path);
    // A hash is given out once it has been stored, so a node never says more of a model than it would after a restart.
    if (this.#hashing.has(path)) return null;
    if (file.sha256) return file.sha256;
    if (this.#closed) return null;
    this.#hashing.add(path);
    this.#queue = this.#queue.catch(() => {}).then(() => this.#hash(path, file));
    return null;
  }

  async #hash(path, file) {
    try {
      if (this.#closed) return;
      const hash = createHash('sha256');
      const stream = createReadStream(path);
      this.#activeStream = stream;
      for await (const chunk of stream) {
        if (this.#closed) return;
        hash.update(chunk);
      }
      if (this.#closed) return;
      const after = await stat(path);
      // A file that changed while it was read has a hash that describes neither version; asking again starts over.
      if (after.size === file.size && after.mtimeMs === file.mtime_ms) {
        file.sha256 = hash.digest('hex');
        await this.#save();
      }
    } catch (e) {
      // A file that went away meanwhile has no fingerprint, which asking again will find out.
      if (!this.#closed && !isUnreadable(e)) log.error(`[models] hashing ${path} failed:`, e);
    } finally {
      this.#activeStream = null;
      this.#hashing.delete(path);
      if (!this.#closed) this.emit('changed');
    }
  }

  // Each of the three below resolves to a function from a model's name to its facts, or
  // to null when the engine is not of that kind.

  // Ollama repeats the GGUF metadata of the file it holds and adds its own count of the parameters,
  // and names the file's quantization in its details, which is taken where the metadata states none.
  async #ollama(root, apiKey) {
    const tags = await ask(`${root}/api/tags`, apiKey);
    if (!Array.isArray(tags?.models)) return null;
    return async name => {
      const listed = tags.models.find(model => model?.name === name);
      const shown = listed && await ask(`${root}/api/show`, apiKey, { model: name });
      if (!isObject(shown?.model_info)) return NOTHING;
      const parameters = count(shown.model_info['general.parameter_count']);
      const fileBytes = count(listed.size);
      const [, weights] = OLLAMA_WEIGHTS.exec(text(shown.modelfile) ?? '') ?? [];
      return record('ollama', {
        parameters,
        bits_per_weight: bitsPerWeight(fileBytes, parameters),
        quantization: ggufQuantization(shown.model_info['general.file_type'], null) ?? ggufQuantizationNamed(shown.details?.quantization_level),
        file_bytes: fileBytes,
        context_length: count(shown.model_info[`${shown.model_info['general.architecture']}.context_length`]),
        ...declaredInGguf(shown.model_info, 'ollama'),
        fingerprint: weights ? sha256Of(weights) : null,
        manifest_digest: SHA256_HEX.test(listed.digest ?? '') ? listed.digest : null,
        thinking: ollamaThinks(shown),
      });
    };
  }

  // llama-server says which file it loaded, and what it counted in it. `files` reads a file an engine
  // names; one named by a relative path, which the engine resolves against a working directory this
  // node cannot know, is not read.
  async #llamaServer(root, api, apiKey, files) {
    const props = await ask(`${root}/props`, apiKey);
    if (!isObject(props)) return null;
    const entries = await listing(api, apiKey);
    // /props describes the one model a llama-server loaded at start; a router answers it for none of its models.
    const thinking = entries.size === 1 && ![...entries.values()][0].status ? templateThinks(props) : null;
    return async name => {
      const entry = entries.get(name);
      if (!entry) return NOTHING;
      const parameters = count(entry.meta?.n_params);
      const facts = await files(servedPath(entry, props, entries.size));
      // A file that counts differently from what the engine loaded has been replaced since.
      if (facts.source && (!parameters || facts.parameters === parameters)) return { ...facts, thinking };
      const tensorBytes = count(entry.meta?.size);
      return parameters ? record('engine', { parameters, bits_per_weight: bitsPerWeight(tensorBytes, parameters), file_bytes: tensorBytes, thinking }) : { ...NOTHING, thinking };
    };
  }

  // radiance names the file it serves each model from, and so does vLLM given a path; vLLM and MLX
  // otherwise serve a repository by its id (from the HF cache) or a local model/LoRA folder path.
  async #listed(api, apiKey, files, onThisMachine) {
    const entries = await listing(api, apiKey);
    return async name => {
      const entry = entries.get(name);
      if (!entry) return NOTHING;
      const file = await files(entry.root);
      if (file.source) return file;
      const repo = onThisMachine ? servedRepo(entry) : null;
      if (typeof repo !== 'string') return NOTHING;
      if (isAbsolute(repo)) return files(repo);
      return this.ofCachedRepo(repo);
    };
  }
}
