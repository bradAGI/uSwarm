// What a model says about itself, read from the model and never guessed from its
// name: the metadata and tensor table of a GGUF file, what Ollama reports of the
// file it holds, or the card, config and safetensors headers of a repository in the
// local Hugging Face cache. Nothing is looked up on the network, and no weights are read.
//
// A record of facts:
//   source           where they were read: one of SOURCES, or null when nothing could be
//   parameters       the model's weights, counted from its tensor shapes
//   bits_per_weight  bytes of tensor data times 8 over `parameters`; from Ollama the
//                    bytes are the whole file, header included
//   file_bytes       its size on disk
//   architecture     `general.architecture` or the config's `model_type`
//   declared_name    `general.name`
//   base_model       { id, relation }: the model this copy declares it comes from, as a
//                    lowercase Hugging Face `org/name`, and how, one of RELATIONS or
//                    null when the copy does not say. `id` is null for a base that is
//                    not one Hugging Face repository.
//   license          { id, name, link } as declared; see license-terms.js for what it allows
//   modified         false for a declared conversion, true for a declared fine-tune,
//                    merge or adapter or an Ollama model built on another, else null
//   fingerprint      { kind, value } naming these exact bytes: the SHA-256 of the
//                    weights file when a content-addressed store states it, or the
//                    commit of a cached repository
//   missing          the fields above that could not be established, and `relation`
//                    for a base whose relation is not declared
// Every field the model does not state is null.
import { readFile, realpath, rename, stat, writeFile } from 'node:fs/promises';
import { isAbsolute } from 'node:path';

import { GgufError, readGguf } from './gguf-header.js';
import { countWeights, findSnapshot, hubCacheDir, readCard, readConfig } from './hf-snapshot.js';

// Part of every key, so a change to the rule starts new groups instead of merging old ones with new.
export const SCHEME_VERSION = 1;
export const SOURCES = ['gguf-file', 'ollama', 'hf-cache', 'engine'];
// `conversion` is the same weights in another format or at another precision; the rest are other weights.
export const RELATIONS = ['conversion', 'finetune', 'merge', 'adapter'];

const FACT_FIELDS = ['parameters', 'bits_per_weight', 'file_bytes', 'architecture', 'declared_name', 'base_model', 'license', 'modified', 'fingerprint'];
const NOTHING = Object.fromEntries(FACT_FIELDS.map(field => [field, null]));

// An engine on this machine answers at once; this bounds the wait on one that accepts and then says nothing.
const ENGINE_TIMEOUT_MS = 5000;
// More model files than one machine serves, and a bound on the cache file.
const MAX_CACHED_FILES = 256;
const BITS_PER_BYTE = 8;
const BITS_DECIMALS = 1000;

// A model repository on the Hugging Face hub, by its address or by its id.
const HUB_MODEL = /^(?:https?:\/\/(?:www\.)?(?:huggingface\.co|hf\.co)\/)?([\w.-]+\/[\w.-]+?)\/?$/;
// How a model card names each relation.
const CARD_RELATIONS = { quantized: 'conversion', finetune: 'finetune', merge: 'merge', adapter: 'adapter' };
// The GGUF `general.type` of a file that holds an adapter and not a model.
const ADAPTER_TYPE = 'adapter';
// A file kept under the SHA-256 of its content, as the Hugging Face cache and Ollama keep weights.
const CONTENT_ADDRESSED = /[\\/]blobs[\\/](?:sha256-)?([0-9a-f]{64})$/;
// The line of an Ollama Modelfile that names the weights.
const OLLAMA_WEIGHTS = /^FROM .*[\\/]sha256-([0-9a-f]{64})\s*$/m;

const isObject = value => typeof value === 'object' && value !== null && !Array.isArray(value);
const text = value => (typeof value === 'string' && value.trim() ? value.trim() : null);
const count = value => (Number.isSafeInteger(value) && value > 0 ? value : null);
const bitsPerWeight = (bytes, parameters) => (bytes && parameters ? Math.round(bytes * BITS_PER_BYTE * BITS_DECIMALS / parameters) / BITS_DECIMALS : null);
// A file that is not what it should be, or that the system would not let us read.
const isUnreadable = e => e instanceof GgufError || e.syscall !== undefined;

const hubId = reference => HUB_MODEL.exec(text(reference) ?? '')?.[1].toLowerCase() ?? null;

function record(source, known) {
  const facts = { source, ...NOTHING, ...known };
  const missing = FACT_FIELDS.filter(field => facts[field] === null);
  if (facts.base_model?.relation === null) missing.push('relation');
  return { ...facts, missing };
}

function licenseFrom(id, name, link) {
  // A card may list several licenses; which one covers the weights it does not say.
  const [only] = Array.isArray(id) && id.length === 1 ? id : [id];
  const license = { id: text(only)?.toLowerCase() ?? null, name: text(name), link: text(link) };
  return license.id || license.name ? license : null;
}

const lineage = (id, relation) => ({ base_model: { id, relation }, modified: relation === null ? null : relation !== 'conversion' });
const NO_LINEAGE = { base_model: null, modified: null };

// A GGUF file's `general.base_model.*` is copied from the card of the model it was
// made from, so it names that model's parent and says nothing of how this file
// relates to it. Only `general.source.*` names the model the file was converted from.
function lineageInGguf(metadata) {
  const firstBase = hubId(metadata['general.base_model.0.repo_url']);
  const source = hubId(metadata['general.source.repo_url']) ?? hubId(metadata['general.source.url']);
  if (metadata['general.type'] === ADAPTER_TYPE) return lineage(firstBase, 'adapter');
  if (source) return lineage(source, 'conversion');
  if (metadata['general.base_model.count'] > 1) return lineage(null, 'merge');
  return firstBase ? lineage(firstBase, null) : NO_LINEAGE;
}

function lineageInCard(card) {
  const bases = [card?.base_model ?? []].flat();
  if (!bases.length) return NO_LINEAGE;
  const declared = card.base_model_relation;
  // The hub reads a list of several bases as a merge.
  const relation = Object.hasOwn(CARD_RELATIONS, declared) ? CARD_RELATIONS[declared] : bases.length > 1 ? 'merge' : null;
  return lineage(bases.length === 1 ? hubId(bases[0]) : null, relation);
}

const declaredInGguf = metadata => ({
  architecture: text(metadata['general.architecture']),
  declared_name: text(metadata['general.name']),
  license: licenseFrom(metadata['general.license'], metadata['general.license.name'], metadata['general.license.link']),
  ...lineageInGguf(metadata),
});

// The JSON an engine answers with, or null when it has no such endpoint.
async function ask(url, apiKey, body) {
  try {
    const response = await fetch(url, {
      method: body ? 'POST' : 'GET',
      headers: { 'Content-Type': 'application/json', ...(apiKey && { Authorization: `Bearer ${apiKey}` }) },
      body: body && JSON.stringify(body),
      signal: AbortSignal.timeout(ENGINE_TIMEOUT_MS),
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

// The canonical identity a model's own declarations give it: the base model's id when
// the copy declares itself a conversion of it, else null. Copies with equal keys carry
// the same weights at some precision, by their own account.
export function groupKey(facts) {
  const { base_model: base, modified } = facts;
  if (modified !== false || base?.relation !== 'conversion' || !base.id) return null;
  return `declared-v${SCHEME_VERSION}/${base.id}`;
}

// Reads the facts of the models an engine serves. GGUF headers are remembered in the
// file at `path` for as long as the model file keeps its size and modification time.
export class ModelFacts {
  #path;
  #hubCache;
  #headers; // model file -> { size, mtime_ms, header }
  #saving = Promise.resolve();

  constructor(path, hubCache, headers) {
    this.#path = path;
    this.#hubCache = hubCache;
    this.#headers = headers;
  }

  static async open(path, { hubCache = hubCacheDir() } = {}) {
    let stored = {};
    try {
      stored = JSON.parse(await readFile(path, 'utf8'));
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
    }
    return new ModelFacts(path, hubCache, new Map(Object.entries(stored)));
  }

  // The facts of the model an engine lists as `name`. `url` is the engine's OpenAI
  // base URL. Always resolves to a record: an engine that cannot say and a file
  // that cannot be read leave their fields null.
  async factsOf({ url, apiKey }, name) {
    const api = url.replace(/\/+$/, '');
    const root = api.replace(/\/v1$/, '');
    try {
      return await this.#fromOllama(root, name, apiKey)
        ?? await this.#fromLlamaServer(root, api, name, apiKey)
        ?? await this.#fromHubCache(name)
        ?? record(null, {});
    } catch (e) {
      if (!isUnreadable(e)) throw e;
      return record(null, {});
    }
  }

  // The facts of the GGUF model at `path`: one file, or any shard of a split model.
  async ofGgufFile(path) {
    let header;
    let stored;
    try {
      header = await this.#header(path);
      stored = await realpath(path);
    } catch (e) {
      if (!isUnreadable(e)) throw e;
      return record(null, {});
    }
    const [, sha256] = (header.files.length === 1 && CONTENT_ADDRESSED.exec(stored)) || [];
    const parameters = count(header.parameters);
    return record('gguf-file', {
      parameters,
      bits_per_weight: bitsPerWeight(header.tensor_bytes, parameters),
      file_bytes: header.file_bytes,
      ...declaredInGguf(header.metadata),
      fingerprint: sha256 ? { kind: 'sha256', value: sha256 } : null,
    });
  }

  // A split model is remembered by the shard it was named by.
  async #header(path) {
    const { size, mtimeMs } = await stat(path);
    const cached = this.#headers.get(path);
    if (cached?.size === size && cached.mtime_ms === mtimeMs) return cached.header;
    const header = await readGguf(path);
    this.#headers.delete(path);
    this.#headers.set(path, { size, mtime_ms: mtimeMs, header });
    if (this.#headers.size > MAX_CACHED_FILES) this.#headers.delete(this.#headers.keys().next().value);
    // Writes are chained and go through a rename so a crash never leaves half a file.
    this.#saving = this.#saving.then(async () => {
      await writeFile(`${this.#path}.tmp`, JSON.stringify(Object.fromEntries(this.#headers)));
      await rename(`${this.#path}.tmp`, this.#path);
    });
    await this.#saving;
    return header;
  }

  // Ollama repeats the GGUF metadata of the file it holds and adds its own count of the parameters.
  async #fromOllama(root, name, apiKey) {
    const shown = await ask(`${root}/api/show`, apiKey, { model: name });
    if (!isObject(shown?.model_info)) return null;
    const tags = await ask(`${root}/api/tags`, apiKey);
    const listed = Array.isArray(tags?.models) ? tags.models.find(model => model?.name === name) : undefined;
    const parameters = count(shown.model_info['general.parameter_count']);
    const fileBytes = count(listed?.size);
    const [, sha256] = OLLAMA_WEIGHTS.exec(text(shown.modelfile) ?? '') ?? [];
    const declared = declaredInGguf(shown.model_info);
    return record('ollama', {
      parameters,
      bits_per_weight: bitsPerWeight(fileBytes, parameters),
      file_bytes: fileBytes,
      ...declared,
      // A Modelfile built on another model adds a prompt, a template or an adapter to it.
      modified: text(shown.details?.parent_model) ? true : declared.modified,
      fingerprint: sha256 ? { kind: 'sha256', value: sha256 } : null,
    });
  }

  // llama-server says which file it loaded, and what it counted in it.
  async #fromLlamaServer(root, api, name, apiKey) {
    const props = await ask(`${root}/props`, apiKey);
    if (!isObject(props)) return null;
    const listing = await ask(`${api}/models`, apiKey);
    const meta = Array.isArray(listing?.data) ? listing.data.find(model => model?.id === name)?.meta : undefined;
    const parameters = count(meta?.n_params);
    const path = text(props.model_path);
    if (path && isAbsolute(path) && [path, props.model_alias].includes(name)) {
      const facts = await this.ofGgufFile(path);
      // A file that counts differently from what the engine loaded has been replaced since.
      if (facts.source && (!parameters || facts.parameters === parameters)) return facts;
    }
    return parameters ? record('engine', { parameters, bits_per_weight: bitsPerWeight(count(meta.size), parameters) }) : null;
  }

  // vLLM and MLX serve a repository by its id, from the cache it was downloaded into.
  async #fromHubCache(name) {
    const snapshot = await findSnapshot(this.#hubCache, name);
    if (!snapshot) return null;
    const [card, config] = await Promise.all([readCard(snapshot.dir), readConfig(snapshot.dir)]);
    const weights = await countWeights(snapshot.dir, config?.quantization);
    if (!card && !config && !weights) return null;
    return record('hf-cache', {
      parameters: weights?.parameters ?? null,
      bits_per_weight: bitsPerWeight(weights?.tensor_bytes, weights?.parameters),
      file_bytes: weights?.file_bytes ?? null,
      architecture: text(config?.model_type),
      license: licenseFrom(card?.license, card?.license_name, card?.license_link),
      ...lineageInCard(card),
      fingerprint: { kind: 'hf-commit', value: snapshot.commit },
    });
  }
}
