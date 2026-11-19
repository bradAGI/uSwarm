// An exact fingerprint for a model a local engine serves, where one can be had:
// two nodes with the same fingerprint serve the identical thing.
//
// A fingerprint is { kind, value }, and the kinds are separate spaces. The same
// weights served through two engines usually get two different fingerprints,
// so only fingerprints of one kind can be compared, and a difference between
// kinds says nothing. A fingerprint a peer advertises is only that peer's
// claim: nothing here, or anywhere, proves a peer runs the copy it names.
//
// Where each kind comes from:
//  - Ollama reports a digest per model on its native API. It is the SHA-256 of
//    the manifest the registry published for the tag, which covers the weights
//    and also the template, system prompt and parameters. That is the digest
//    used: two peers give comparable answers only when all of those match, and
//    it is the one the API states outright. The digest of the weights layer
//    alone appears only inside the text of a generated Modelfile.
//  - llama-server reports the path of the file it loaded and no hash, so the
//    file is hashed here. A split model is the hash of its parts' hashes.
//    The file is read as it is now: one replaced after the engine loaded it
//    gets the new file's fingerprint until the engine restarts.
//  - mlx_lm.server and vLLM serve Hugging Face repos from the local cache, so
//    the fingerprint is the repo and the commit that cache holds for `main`.
//    It names the revision; it does not vouch that the cached files are whole.
//    A model the engine was started on with another revision is not noticed.
//  - LM Studio's API exposes no hash, path or revision, and an engine on
//    another machine has files this node cannot see: both get null.
import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { createReadStream } from 'node:fs';
import { readFile, rename, stat, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { isAbsolute, join } from 'node:path';

import { FINGERPRINT_KINDS, huggingFaceFingerprint } from '../lib/standard-copy.js';

const CACHE_FILE = 'fingerprints.json';
// A port with nothing behind it refuses at once; this bounds the wait on one that accepts and then says nothing.
const PROBE_TIMEOUT_MS = 2000;
const LOOPBACK_HOST = /^(localhost|127(\.\d{1,3}){3}|\[::1\])$/;
// The OpenAI-compatible API sits under this path; an engine's own endpoints sit beside it.
const OPENAI_SUFFIX = /\/v1$/;
const SHA256_HEX = /^[0-9a-f]{64}$/;
const COMMIT_HEX = /^[0-9a-f]{40}$/;
// owner/name, which is also what keeps a model's own name from reaching outside the cache directory.
const REPO_ID = /^[\w.-]+\/[\w.-]+$/;
// How llama.cpp names the parts of a split model: name-00001-of-00003.gguf.
const SPLIT_PART = /-(\d{5})-of-(\d{5})\.gguf$/;
const PART_DIGITS = 5;
// A file that is not there, or not ours to read, has no fingerprint; any other failure is a fault worth hearing about.
const UNREADABLE = new Set(['ENOENT', 'ENOTDIR', 'EACCES', 'EISDIR']);

// What an endpoint answers, or null when the engine has no such endpoint or cannot be reached.
async function getJson(url, apiKey) {
  try {
    const response = await fetch(url, {
      headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {},
      signal: AbortSignal.timeout(PROBE_TIMEOUT_MS),
    });
    if (!response.ok) return null;
    return await response.json();
  } catch (e) {
    // Nothing listening, no answer in time, or an answer that is not JSON: this engine does not offer it.
    if (e instanceof TypeError || e instanceof SyntaxError || e.name === 'TimeoutError') return null;
    throw e;
  }
}

// Resolves to what `read` resolves to, or null when the file or directory is not there to read.
async function ifReadable(read) {
  try {
    return await read();
  } catch (e) {
    if (UNREADABLE.has(e.code)) return null;
    throw e;
  }
}

// Where huggingface_hub keeps downloaded repos, by the same rules it applies to its environment.
function huggingFaceCacheDir(env) {
  const home = env.HF_HOME ?? join(env.XDG_CACHE_HOME ?? join(homedir(), '.cache'), 'huggingface');
  return env.HF_HUB_CACHE ?? join(home, 'hub');
}

// The commit the cache holds for a repo's main branch, or null when the repo is not cached whole enough to say.
async function cachedRevision(cacheDir, repo) {
  const repoDir = join(cacheDir, `models--${repo.replace('/', '--')}`);
  const revision = (await ifReadable(() => readFile(join(repoDir, 'refs', 'main'), 'utf8')))?.trim();
  if (!COMMIT_HEX.test(revision ?? '')) return null;
  const snapshot = await ifReadable(() => stat(join(repoDir, 'snapshots', revision)));
  return snapshot?.isDirectory() ? revision : null;
}

// Every file of the model that `path` belongs to, in order: the parts of a split model, else the file itself.
function modelFiles(path) {
  const [suffix, , count] = SPLIT_PART.exec(path) ?? [];
  if (!suffix) return [path];
  const stem = path.slice(0, -suffix.length);
  return Array.from({ length: Number(count) }, (_, i) => `${stem}-${String(i + 1).padStart(PART_DIGITS, '0')}-of-${count}.gguf`);
}

// The file a llama-server model is loaded from. A router lists each model with the command line it starts it with.
function llamaModelPath(entry, props) {
  const args = entry.status?.args;
  if (!Array.isArray(args)) return props.model_path;
  const flag = args.indexOf('--model');
  return flag < 0 ? null : args[flag + 1];
}

// The repo an engine that serves from the Hugging Face cache loaded a model from, or null for any other engine.
function servedRepo(entry) {
  // vLLM lists a model under the name it was given to serve and keeps where it came from in `root`.
  if (entry.owned_by === 'vllm') return entry.root;
  // mlx_lm.server lists bare repo ids with no owner; an engine that names an owner keeps its files elsewhere.
  return 'owned_by' in entry ? null : entry.id;
}

// Fingerprints the models of local engines. Hashing a model file can take minutes, so it happens
// in the background: a model whose hash is not ready has no fingerprint yet, `progress()` says how
// far along each file is, and `changed` is emitted when a file is done and asking again is worthwhile.
export class Fingerprinter extends EventEmitter {
  #cachePath;
  #env;
  #hashed; // path -> { size, mtime_ms, sha256 } of a file as it was when hashed
  #hashing = new Map(); // path -> { path, size_bytes, hashed_bytes } per file waiting or being read
  // One file at a time: several multi-gigabyte reads at once only slow each other down.
  #queue = Promise.resolve();

  constructor(cachePath, hashed, env) {
    super();
    this.#cachePath = cachePath;
    this.#hashed = hashed;
    this.#env = env;
  }

  // Hashes are kept in `dataDir`, so a restart does not read every model file again.
  static async open(dataDir, env = process.env) {
    const cachePath = join(dataDir, CACHE_FILE);
    const saved = await ifReadable(() => readFile(cachePath, 'utf8'));
    return new Fingerprinter(cachePath, new Map(Object.entries(saved ? JSON.parse(saved) : {})), env);
  }

  // Resolves to a Map from each of `names` to its fingerprint, or to null where none can be had
  // (yet). `baseUrl` is the engine's OpenAI-compatible address. Never contacts anything but the engine.
  async fingerprints(baseUrl, names, apiKey) {
    const base = baseUrl.replace(/\/+$/, '');
    const found = new Map(names.map(name => [name, null]));
    const fill = async fingerprintOf => {
      for (const name of names) found.set(name, await fingerprintOf(name));
      return found;
    };
    // An engine elsewhere has its own files and cache, which nothing on this machine can speak for.
    if (!LOOPBACK_HOST.test(new URL(base).hostname)) return found;

    if (OPENAI_SUFFIX.test(base)) {
      const native = base.replace(OPENAI_SUFFIX, '');
      const tags = await getJson(`${native}/api/tags`, apiKey);
      if (Array.isArray(tags?.models)) {
        return fill(name => {
          const digest = tags.models.find(model => model?.name === name)?.digest;
          return SHA256_HEX.test(digest ?? '') ? { kind: FINGERPRINT_KINDS.OLLAMA, value: digest } : null;
        });
      }
      const props = await getJson(`${native}/props`, apiKey);
      if (typeof props?.model_path === 'string') {
        const entries = await this.#listing(base, apiKey);
        return fill(name => {
          const path = entries.has(name) ? llamaModelPath(entries.get(name), props) : null;
          // The engine resolves a relative path against a working directory this node cannot know.
          return typeof path === 'string' && isAbsolute(path) ? this.#fileFingerprint(path) : null;
        });
      }
    }

    const entries = await this.#listing(base, apiKey);
    const cacheDir = huggingFaceCacheDir(this.#env);
    return fill(async name => {
      const repo = entries.has(name) ? servedRepo(entries.get(name)) : null;
      if (!REPO_ID.test(repo ?? '')) return null;
      const revision = await cachedRevision(cacheDir, repo);
      return revision && huggingFaceFingerprint(repo, revision);
    });
  }

  // The files still to be hashed, each with how much of it has been read.
  progress() {
    return [...this.#hashing.values()].map(job => ({ ...job }));
  }

  // The engine's own model entries by name; empty when it lists none.
  async #listing(base, apiKey) {
    const listing = await getJson(`${base}/models`, apiKey);
    const entries = Array.isArray(listing?.data) ? listing.data : [];
    return new Map(entries.filter(entry => typeof entry?.id === 'string').map(entry => [entry.id, entry]));
  }

  // The fingerprint of the model stored at `path`, or null while any of its files is unread or missing.
  async #fileFingerprint(path) {
    const files = modelFiles(path);
    const digests = await Promise.all(files.map(file => this.#digest(file)));
    if (digests.includes(null)) return null;
    if (files.length === 1) return { kind: FINGERPRINT_KINDS.FILE, value: digests[0] };
    // Part names are left out so that a renamed set of the same parts keeps its fingerprint.
    return { kind: FINGERPRINT_KINDS.SPLIT_FILE, value: createHash('sha256').update(digests.join('\n')).digest('hex') };
  }

  // A file's SHA-256 when it is known for the file as it is now; otherwise null, with the hashing started.
  async #digest(path) {
    const file = await ifReadable(() => stat(path));
    if (!file?.isFile()) return null;
    const known = this.#hashed.get(path);
    if (known?.size === file.size && known.mtime_ms === file.mtimeMs) return known.sha256;
    if (!this.#hashing.has(path)) {
      const job = { path, size_bytes: file.size, hashed_bytes: 0 };
      this.#hashing.set(path, job);
      this.#queue = this.#queue.then(() => this.#hash(job, file.mtimeMs));
    }
    return null;
  }

  async #hash(job, mtimeMs) {
    const { path, size_bytes: size } = job;
    const sha256 = await ifReadable(async () => {
      const hash = createHash('sha256');
      for await (const chunk of createReadStream(path)) {
        hash.update(chunk);
        job.hashed_bytes += chunk.length;
      }
      return hash.digest('hex');
    });
    const after = sha256 && await ifReadable(() => stat(path));
    // A file that changed while it was read has a hash that describes neither version; the next request starts over.
    if (after?.size === size && after.mtimeMs === mtimeMs) {
      this.#hashed.set(path, { size, mtime_ms: mtimeMs, sha256 });
      // Through a rename, so a crash never leaves half a file.
      await writeFile(`${this.#cachePath}.tmp`, JSON.stringify(Object.fromEntries(this.#hashed), null, 2));
      await rename(`${this.#cachePath}.tmp`, this.#cachePath);
    }
    this.#hashing.delete(path);
    this.emit('changed');
  }
}
