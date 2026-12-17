// Facts and fingerprints read from models themselves: real files, real engines, and the
// local Hugging Face cache. What a fingerprint is checked against is always computed here, another way.
//
// The Ollama test runs a real Ollama in a throwaway Docker container and downloads a
// model into it, so it runs only when asked:
//   USWARM_OLLAMA_DOCKER=1 node --test tests/server/models/model-facts.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { appendFile, copyFile, mkdir, readFile, readdir, realpath, stat, symlink, unlink, utimes, writeFile } from 'node:fs/promises';
import { dirname, join, relative } from 'node:path';
import { promisify } from 'node:util';

import { normalizeFingerprint } from '../../../src/shared/protocol/protocol.ts';
import { normalizeQuantization } from '../../../src/shared/models/quantization.ts';
import { Engine } from '../../../src/server/engines/engine.ts';
import { modelIdOf, publicName } from '../../../src/server/engines/engine-registry.ts';
import { readGguf } from '../../../src/server/models/gguf-header.ts';
import { countWeights, findSnapshot, hubCacheDir, readConfig } from '../../../src/server/models/hf-snapshot.ts';
import { LICENSE_TERMS, PERMISSIONS, UNKNOWN_TERMS, licenseKey, termsOf } from '../../../src/server/models/license-terms.ts';
import { CHECK_STATUSES, LICENSE_SOURCES, licenseOf } from '../../../src/server/models/licenses.ts';
import { ModelFacts, SOURCES } from '../../../src/server/models/model-facts.ts';
import { readRad } from '../../../src/server/models/rad-header.ts';
import { BIG_ENDIAN_MODEL, ENGINES, llamaServerOrStandIn, MLX_MODEL, MODEL, MODEL_FINGERPRINT, MODEL_PARAMETERS, ON_APPLE_SILICON, ROOT, freePort, rewrittenGguf, scratchDir, sha256OfFile, startKeyedEngine, startNode, startUntil, writtenGguf } from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';
import { MOE_RAD, writtenRad } from '../../support/rad-file.ts';

const TIMEOUT_MS = 300_000;
const OLLAMA_TIMEOUT_MS = 900_000;
const OLLAMA_IMAGE = 'ollama/ollama';
// The smallest chat model in Ollama's library, about 90 MB.
const OLLAMA_MODEL = 'smollm:135m';
const OLLAMA_MANIFEST_URL = 'https://registry.ollama.ai/v2/library/smollm/manifests/135m';
const OLLAMA_MANIFEST_TYPE = 'application/vnd.docker.distribution.manifest.v2+json';
const OLLAMA_WEIGHTS_TYPE = 'application/vnd.ollama.image.model';
// The weights of SmolLM-135M-Instruct, as its publisher's files and every GGUF made from them count them.
const SMOLLM_PARAMETERS = 134_515_008;
// The card Qwen3.8-Flash-Next's radiance container was published with, as its owner keeps it beside the file.
const RAD_CARD = join(ROOT, 'tests/fixtures/radiance-card/README.md');
const EVERY_FIELD = ['format', 'parameters', 'bits_per_weight', 'quantization', 'file_bytes', 'active_bytes', 'context_length', 'architecture', 'declared_name', 'license', 'license_check', 'base_models', 'base_licenses', 'converted_from', 'repository', 'source_license', 'fingerprint', 'manifest_digest', 'thinking'];
const COMMIT = 'a'.repeat(40);
const ALONE = { nostr_relays: [], dht_bootstrap: [], iroh_relays: [] };
const run = promisify(execFile);
const sha256 = data => createHash('sha256').update(data).digest('hex');
const readJson = async path => JSON.parse(await readFile(path, 'utf8'));
const notLookedUp = reason => ({ status: 'not-looked-up', source: null, url: null, checked_at: null, failure: null, retry_at: null, reason });
// Nothing at all was read of a model: every field is null, and its license says why it was not looked up.
const assertNothingRead = (facts, reason, label?) => {
  assert.equal(facts.source, null, label);
  assert.deepEqual(EVERY_FIELD.filter(field => field !== 'license_check' && facts[field] !== null), [], label);
  assert.deepEqual(facts.license_check, notLookedUp(reason), label);
};

const HUB_CACHE = hubCacheDir();
const MLX_SNAPSHOT = await findSnapshot(HUB_CACHE, MLX_MODEL);
const cachedRepos = async () => (await readdir(HUB_CACHE).catch(e => (e.code === 'ENOENT' ? [] : Promise.reject(e))))
  .filter(name => name.startsWith('models--')).map(name => name.slice('models--'.length).replaceAll('--', '/'));

const openFacts = async (options?) => ModelFacts.open(join(await scratchDir(), 'model-facts.json'), options);
// An address where no engine answers.
const nowhere = async () => ({ url: `http://127.0.0.1:${await freePort()}/v1` });
const describedBy = async (facts, engine, name) => (await facts.describe(engine, [name])).get(name);
const namesOf = engine => new Engine(engine.url).models();

// Describes the models again each time a fingerprint is ready, until none is being worked out.
async function whenFingerprinted(facts, engine, names) {
  for (;;) {
    const ready = once(facts, 'changed');
    const described = await facts.describe(engine, names);
    if (![...described.values()].some(model => model.hashing)) return described;
    await ready;
  }
}

// Closes `facts` once no file in `paths` is still being hashed: a hash that lands after a
// second ModelFacts has opened the same store would write it from under that one.
async function closedWhenHashed(facts, paths) {
  for (const path of paths) {
    for (;;) {
      const ready = once(facts, 'changed');
      if (!(await facts.ofGgufFile(path)).hashing) break;
      await ready;
    }
  }
  await facts.close();
}

async function scratchModel() {
  const path = join(await scratchDir(), 'model.gguf');
  await copyFile(MODEL, path);
  return path;
}

// A repository in a Hugging Face cache of its own, holding only a model card.
async function cachedCard(cacheDir, repoId, frontMatter) {
  const repo = join(cacheDir, `models--${repoId.replaceAll('/', '--')}`);
  await mkdir(join(repo, 'refs'), { recursive: true });
  await mkdir(join(repo, 'snapshots', COMMIT), { recursive: true });
  await writeFile(join(repo, 'refs', 'main'), COMMIT);
  await writeFile(join(repo, 'snapshots', COMMIT, 'README.md'), `---\n${frontMatter}\n---\n# A model\n`);
}

function assertWellFormed(facts) {
  assert.ok(facts.source === null || SOURCES.includes(facts.source));
  assert.deepEqual(Object.keys(facts).sort(), ['source', 'hashing', 'size_stated', 'source_stated', 'quantization_stated', ...EVERY_FIELD].sort());
  // Whatever quantization a node reads or is told is one a peer would accept on the wire.
  assert.deepEqual(normalizeQuantization(facts.quantization), facts.quantization);
  if (facts.license) assert.ok(facts.license.id !== null || facts.license.name !== null);
  // Every model says what was checked for its license: a license found says where, and only a lookup has a URL.
  const check = facts.license_check;
  assert.ok(CHECK_STATUSES.includes(check.status));
  assert.equal(facts.license !== null, check.status === 'stated');
  if (check.source !== null) assert.ok(LICENSE_SOURCES.includes(check.source));
  assert.equal(check.url !== null, check.source === 'hugging-face' && check.status !== 'looking-up');
  assert.equal(check.reason !== null, check.status === 'not-looked-up');
  // A base's license is only ever compared with one the model declares.
  if (facts.base_licenses) assert.ok(facts.license && facts.base_models.length === facts.base_licenses.length);
  // A stated source's license is read only beside the source it was stated as.
  assert.equal(facts.source_license !== null, facts.source_stated);
  if (facts.source_stated) assert.equal(facts.source_license.model, facts.converted_from);
  if (facts.parameters !== null) assert.ok(Number.isSafeInteger(facts.parameters) && facts.parameters > 0);
  // Whatever fingerprint a node works out for itself is one a peer would accept on the wire.
  if (facts.fingerprint) assert.deepEqual(normalizeFingerprint(facts.fingerprint), facts.fingerprint);
  // A repository is named only beside the fingerprint that names it in lowercase.
  if (facts.repository) assert.ok(facts.fingerprint.value.startsWith(`${facts.repository.toLowerCase()}@`));
}

test('the license table is well formed, and is keyed by license and not by model', () => {
  for (const [id, terms] of Object.entries(LICENSE_TERMS)) {
    assert.equal(id, id.toLowerCase(), id);
    assert.ok(PERMISSIONS.includes(terms.paid_serving) && PERMISSIONS.includes(terms.sharing), id);
    assert.ok(URL.canParse(terms.text_url), id);
    assert.ok(terms.conditions.every(condition => typeof condition === 'string'), id);
    assert.deepEqual(Object.keys(terms).sort(), ['conditions', 'name', 'paid_serving', 'sharing', 'text_url'], id);
  }
});

test('a declared license decides what may be sold, and anything not read is unknown', () => {
  const permissions = license => [termsOf(license).paid_serving, termsOf(license).sharing];

  assert.deepEqual(permissions({ id: 'apache-2.0', name: null, link: null }), ['allowed', 'allowed']);
  assert.deepEqual(permissions({ id: 'cc-by-nc-4.0', name: null, link: null }), ['forbidden', 'allowed']);
  // As Qwen/Qwen2.5-3B-Instruct and mistralai/Codestral-22B-v0.1 declare theirs.
  assert.deepEqual(permissions({ id: 'other', name: 'qwen-research', link: null }), ['forbidden', 'unknown']);
  assert.deepEqual(permissions({ id: 'other', name: 'mnpl', link: null }), ['forbidden', 'forbidden']);
  // A name beside a license the hub knows does not replace it.
  assert.deepEqual(permissions({ id: 'mit', name: 'mnpl', link: null }), ['allowed', 'allowed']);

  for (const unread of [null, { id: 'other', name: null, link: null }, { id: 'other', name: 'modified-mit', link: null }, { id: 'no-such-license', name: null, link: null }, { id: null, name: 'mit', link: null }, { id: 'constructor', name: null, link: null }]) {
    assert.equal(termsOf(unread), UNKNOWN_TERMS, JSON.stringify(unread));
  }
  // What a peer is told a model is under is the key its terms are found by.
  assert.deepEqual(
    [{ id: 'apache-2.0', name: null }, { id: 'other', name: 'Qwen-Research' }, { id: 'other', name: null }, null].map(licenseKey),
    ['apache-2.0', 'qwen-research', null, null]);
});

test('a GGUF file gives the facts in its header, and its fingerprint once the file has been read', async () => {
  const facts = await openFacts();
  const header = await readGguf(MODEL);
  const known = {
    source: 'gguf-file',
    format: 'gguf',
    parameters: MODEL_PARAMETERS,
    bits_per_weight: 32,
    // The file states no file type; its tensors are 32-bit floats.
    quantization: { label: 'F32', bits: 32, scheme: 'fp' },
    file_bytes: (await stat(MODEL)).size,
    // Every weight of a model without experts is read for every token.
    active_bytes: (await stat(MODEL)).size,
    // As its header states it, under `llama.context_length`.
    context_length: 2048,
    architecture: header.metadata['general.architecture'],
    declared_name: header.metadata['general.name'],
    license: null,
    // The file was read, and it states no license.
    license_check: { status: 'none-stated', source: 'model-file', url: null, checked_at: null, failure: null, retry_at: null, reason: null },
    base_models: null,
    base_licenses: null,
    converted_from: null,
    repository: null,
    source_license: null,
    manifest_digest: null,
    thinking: null,
  };

  // The first answer does not wait for the file to be read; it says the fingerprint is on its way.
  const ready = once(facts, 'changed');
  assert.deepEqual(await facts.ofGgufFile(MODEL), { ...known, fingerprint: null, hashing: true, size_stated: false, source_stated: false, quantization_stated: false });
  await ready;
  const read = await facts.ofGgufFile(MODEL);
  assert.deepEqual(read, { ...known, fingerprint: MODEL_FINGERPRINT, hashing: false, size_stated: false, source_stated: false, quantization_stated: false });
  assert.equal(termsOf(read.license), UNKNOWN_TERMS);
  assertWellFormed(read);
});

test('a mixture-of-experts file gives the size its engine reads per token, also where an earlier version remembered its header without one', async () => {
  const dir = await scratchDir();
  const model = join(dir, 'moe.gguf');
  const store = join(dir, 'model-facts.json');
  const sizes: any = await writtenGguf(model, {
    metadata: { 'general.architecture': 'moe-test', 'moe-test.expert_count': 4, 'moe-test.expert_used_count': 1 },
    tensors: [['token_embd.weight', 1024], ['blk.0.ffn_gate_exps.weight', 4096], ['blk.0.ffn_down_exps.weight', 4096]],
  });
  const expertBytes = sizes.get('blk.0.ffn_gate_exps.weight') + sizes.get('blk.0.ffn_down_exps.weight');
  const { size } = await stat(model);
  const sizesOf = async facts => {
    const { file_bytes, active_bytes } = await facts.ofGgufFile(model);
    return [file_bytes, active_bytes];
  };
  const first = await ModelFacts.open(store);
  assert.deepEqual(await sizesOf(first), [size, size - expertBytes * 3 / 4]);
  await closedWhenHashed(first, [model]);

  // What the version before this one kept of a header says nothing of experts.
  const kept = await readJson(store);
  delete kept.files[model].header.active_bytes;
  await writeFile(store, JSON.stringify(kept));
  assert.deepEqual(await sizesOf(await ModelFacts.open(store)), [size, size - expertBytes * 3 / 4]);
});

test('a GGUF file is a copy of the repository it says it was converted from, and of nothing its parents are', async () => {
  const facts = await openFacts();
  const dir = await scratchDir();
  const headers = {
    // As llama.cpp's converter writes them: where the weights came from, and the models those were made from.
    converted: { 'general.source.repo_url': 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct', 'general.base_model.count': 1, 'general.base_model.0.repo_url': 'https://huggingface.co/Qwen/Qwen2.5-0.5B' },
    parentOnly: { 'general.base_model.count': 1, 'general.base_model.0.repo_url': 'https://huggingface.co/Qwen/Qwen2.5-0.5B' },
    elsewhere: { 'general.source.repo_url': 'https://github.com/someone/model' },
    malformed: { 'general.source.repo_url': 'https://huggingface.co/../../etc' },
  };
  const expected = { converted: 'Qwen/Qwen2.5-0.5B-Instruct', parentOnly: null, elsewhere: null, malformed: null };
  for (const [name, metadata] of Object.entries(headers)) {
    const path = join(dir, `${name}.gguf`);
    await writtenGguf(path, { metadata: { 'general.architecture': 'llama', ...metadata }, tensors: [['token_embd.weight', 16]] });
    assert.equal((await facts.ofGgufFile(path)).converted_from, expected[name], name);
  }
});

test('a big-endian file gives the same facts and a fingerprint of its own', async () => {
  const facts = await openFacts();
  const settledFacts = async path => {
    const ready = once(facts, 'changed');
    if ((await facts.ofGgufFile(path)).hashing) await ready;
    return facts.ofGgufFile(path);
  };
  const [{ fingerprint: big, ...bigEndian }, { fingerprint: little, ...littleEndian }] = [await settledFacts(BIG_ENDIAN_MODEL), await settledFacts(MODEL)];
  assert.deepEqual(bigEndian, littleEndian);
  // The same model in other bytes is another model to the network.
  assert.deepEqual([big, little], [{ kind: 'sha256', value: await sha256OfFile(BIG_ENDIAN_MODEL) }, MODEL_FINGERPRINT]);
  assert.notEqual(modelIdOf(big), modelIdOf(little));
});

test('a file that is not a model, or is not there, gives no facts, no fingerprint and no error', async () => {
  const facts = await openFacts();
  for (const path of [join(ROOT, 'package.json'), join(await scratchDir(), 'absent.gguf'), ROOT]) {
    const nothing = await facts.ofGgufFile(path);
    assertNothingRead(nothing, 'not-hugging-face', path);
    assert.equal(nothing.hashing, false, path);
  }
});

test('a header is read again only when the file changes size or modification time', async () => {
  const dir = await scratchDir();
  const model = join(dir, 'model.gguf');
  const store = join(dir, 'model-facts.json');
  await copyFile(MODEL, model);
  // A whole second, which every file system keeps exactly.
  const mtime = new Date(1_700_000_000_000);
  await utimes(model, mtime, mtime);
  const first = await ModelFacts.open(store);
  const hashed = once(first, 'changed');
  await first.ofGgufFile(model);
  await hashed;
  const remembered = await first.ofGgufFile(model);
  const { size } = await stat(model);

  // Other bytes of the same length under the same timestamp: only a remembered header and hash can still answer.
  await writeFile(model, Buffer.alloc(size));
  await utimes(model, mtime, mtime);
  assert.deepEqual(await (await ModelFacts.open(store)).ofGgufFile(model), remembered);

  await utimes(model, mtime, new Date(mtime.getTime() + 1000));
  assert.equal((await (await ModelFacts.open(store)).ofGgufFile(model)).source, null);
});

test('a llama-server model is fingerprinted by the hash of its file, kept across restarts until the file changes', { timeout: TIMEOUT_MS }, async t => {
  const path = await scratchModel();
  const engine = await llamaServerOrStandIn(t, path);
  const store = join(await scratchDir(), 'model-facts.json');
  const facts = await ModelFacts.open(store);
  const names = await namesOf(engine);
  assert.deepEqual(names, [path]);

  const [[, first]] = [...await (facts as any).describe(engine, names)];
  assert.deepEqual([first.fingerprint, first.hashing], [null, true]);
  assert.deepEqual([...await whenFingerprinted(facts, engine, names)].map(([name, model]) => [name, model.fingerprint]), [[path, MODEL_FINGERPRINT]]);
  const { size, mtimeMs } = await stat(path);
  const { files } = await readJson(store);
  assert.deepEqual([files[path].size, files[path].mtime_ms, files[path].sha256], [size, mtimeMs, MODEL_FINGERPRINT.value]);

  // A node that restarts reads the saved hash: it has the answer at once, with nothing left to read.
  const restarted = await ModelFacts.open(store);
  const again = await (restarted as any).describe({ url: `${engine.url}/` }, [...names, 'not-served']);
  assert.deepEqual([...again].map(([name, model]) => [name, model.fingerprint, model.hashing]), [[path, MODEL_FINGERPRINT, false], ['not-served', null, false]]);

  // More bytes make it another file, with another hash.
  await appendFile(path, 'more');
  assert.deepEqual((await describedBy(restarted, engine, path)).fingerprint, null);
  const changed = { kind: 'sha256', value: await sha256OfFile(path) };
  assert.notDeepEqual(changed, MODEL_FINGERPRINT);
  assert.deepEqual((await whenFingerprinted(restarted, engine, names)).get(path).fingerprint, changed);

  // The same size at another time may be another file.
  await utimes(path, new Date(), new Date(mtimeMs + 60_000));
  assert.deepEqual((await describedBy(restarted, engine, path)).fingerprint, null);
  assert.deepEqual((await whenFingerprinted(restarted, engine, names)).get(path).fingerprint, changed);
  assert.equal((await readJson(store)).files[path].sha256, changed.value);
});

test('the same file served by two engines under two names has one fingerprint and one id, and another file another', { timeout: TIMEOUT_MS }, async t => {
  const [plain, aliased] = await Promise.all([llamaServerOrStandIn(t), llamaServerOrStandIn(t, MODEL, { alias: 'stories' } as any)]);
  const facts = await openFacts();
  const [byPath, byAlias] = [
    (await whenFingerprinted(facts, plain, [plain.model])).get(plain.model),
    (await whenFingerprinted(facts, aliased, ['stories'])).get('stories'),
  ];
  assert.deepEqual([byPath.fingerprint, byAlias.fingerprint], [MODEL_FINGERPRINT, MODEL_FINGERPRINT]);
  assert.equal(modelIdOf(byPath.fingerprint, plain.model), modelIdOf(byAlias.fingerprint, 'stories'));
  // Without a fingerprint the name is all there is: equal names are one model, and never the fingerprinted one.
  assert.equal(modelIdOf(null, 'stories'), modelIdOf(null, 'stories'));
  assert.notEqual(modelIdOf(null, 'stories'), modelIdOf(null, plain.model));
  assert.notEqual(modelIdOf(null, 'stories'), modelIdOf(MODEL_FINGERPRINT, 'stories'));
  assert.notEqual(modelIdOf(MODEL_FINGERPRINT), modelIdOf({ ...MODEL_FINGERPRINT, kind: 'sha256-parts' }));
  assert.match(modelIdOf(MODEL_FINGERPRINT), /^[0-9a-f]{64}$/);
});

test('a model llama-server was given by a relative path has no fingerprint, and still gives what the engine counted', { timeout: TIMEOUT_MS, skip: await absent('llama-server') }, async t => {
  // The file exists under this process's working directory too, and still must not be taken for the engine's.
  const engine = await ENGINES['llama-server'](t, relative(process.cwd(), MODEL));
  const facts = await describedBy(await openFacts(), engine, engine.model);

  assert.deepEqual([facts.source, facts.parameters, facts.bits_per_weight, facts.fingerprint, facts.hashing], ['engine', MODEL_PARAMETERS, 32, null, false]);
  assert.ok(facts.file_bytes > 0);
  assertWellFormed(facts);
});

test('each model of a llama-server router is fingerprinted from its own file', { timeout: TIMEOUT_MS, skip: await absent('llama-server') }, async t => {
  const path = await scratchModel();
  const port = await freePort();
  await startUntil(t, 'llama-server', ['--models-dir', dirname(path), '--host', '127.0.0.1', '--port', String(port)], 'stderr', 'listening on');
  const engine = { url: `http://127.0.0.1:${port}/v1` };
  const names = await namesOf(engine);
  assert.equal(names.length, 1);
  const described = (await whenFingerprinted(await openFacts(), engine, names)).get(names[0]);
  assert.deepEqual(described.fingerprint, MODEL_FINGERPRINT);
  // A router's /props is none of its models': whether one reasons is left to asking it.
  assert.equal(described.thinking, null);
});

test('llama-server states by its chat template whether the one model it loaded reasons', { timeout: TIMEOUT_MS, skip: await absent('llama-server') }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const described = (await (await openFacts() as any).describe(engine, [engine.model])).get(engine.model);
  assert.equal(described.thinking, false);
});

test('a split model is fingerprinted from all of its parts', { timeout: TIMEOUT_MS, skip: await absent('llama-gguf-split', 'llama-server') }, async t => {
  const dir = await scratchDir();
  await run('llama-gguf-split', ['--split-max-tensors', '20', MODEL, join(dir, 'tiny')]);
  const parts = (await readdir(dir)).sort().map(name => join(dir, name));
  assert.ok(parts.length > 1);
  const engine = await ENGINES['llama-server'](t, parts[0]);
  const expected = { kind: 'sha256-parts', value: sha256((await Promise.all(parts.map(sha256OfFile))).join('\n')) };
  const whole = (await whenFingerprinted(await openFacts(), engine, [engine.model])).get(engine.model);
  assert.deepEqual(whole.fingerprint, expected);
  assertWellFormed(whole);

  // With a part gone the rest no longer identify the model.
  await unlink(parts.at(-1));
  assert.equal((await whenFingerprinted(await openFacts(), engine, [engine.model])).get(engine.model).fingerprint, null);
});

test('a model served from a content-addressed store is fingerprinted by the SHA-256 the store states', { timeout: TIMEOUT_MS, skip: await absent('symlinks', 'llama-server') }, async t => {
  const store = await scratchDir();
  await mkdir(join(store, 'blobs'));
  await mkdir(join(store, 'snapshots', COMMIT), { recursive: true });
  await copyFile(MODEL, join(store, 'blobs', MODEL_FINGERPRINT.value));
  const linked = join(store, 'snapshots', COMMIT, 'model.gguf');
  await symlink(join('..', '..', 'blobs', MODEL_FINGERPRINT.value), linked);
  const engine = await ENGINES['llama-server'](t, linked);

  // Nothing has to be read: the store's name for the file is its hash.
  const facts = await describedBy(await openFacts(), engine, engine.model);
  assert.deepEqual([facts.source, facts.parameters, facts.fingerprint, facts.hashing], ['gguf-file', MODEL_PARAMETERS, MODEL_FINGERPRINT, false]);
});

test('a model card declares the license, and the repository and its revision are the fingerprint', async () => {
  const hubCache = await scratchDir();
  // Front matter as these repositories declare it.
  const cards: any[] = [
    ['bartowski/Qwen_Qwen3-0.6B-GGUF', 'base_model: Qwen/Qwen3-0.6B\nbase_model_relation: quantized', null],
    ['unsloth/GLM-5.3-GGUF', 'base_model:\n- zai-org/GLM-5.3\nlicense: other', { id: 'other', name: null, link: null }],
    ['google/gemma-7b-it', 'license: gemma\nbase_model: google/gemma-7b', { id: 'gemma', name: null, link: null }],
    ['mlx-community/Qwen2.5-0.5B-Instruct-4bit', 'license: apache-2.0\nlicense_link: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE', { id: 'apache-2.0', name: null, link: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE' }],
    ['Qwen/Qwen2.5-3B-Instruct', 'license: other\nlicense_name: qwen-research', { id: 'other', name: 'qwen-research', link: null }],
    ['stabilityai/japanese-stablelm-instruct-beta-70b', 'license:\n- llama2', { id: 'llama2', name: null, link: null }],
    ['someone/two-licenses', 'license:\n- mit\n- apache-2.0', null],
    ['someone/not-yaml', 'license: [apache-2.0\n  base_model: : :', null],
  ];
  for (const [repository, card] of cards) await cachedCard(hubCache, repository, card);
  const facts = await openFacts({ hubCache });

  for (const [repository, , license] of cards) {
    const read = await facts.ofCachedRepo(repository);
    assert.equal(read.source, 'hf-cache', repository);
    assert.deepEqual(read.license, license, repository);
    assert.deepEqual(read.fingerprint, { kind: 'hf-revision', value: `${repository.toLowerCase()}@${COMMIT}` });
    // The fingerprint names the repository in lowercase, as the hub matches it; the facts keep it as it is written.
    assert.equal(read.repository, repository);
    assertWellFormed(read);
  }
  for (const absent of ['nobody/never-downloaded', '../../etc']) assert.equal((await facts.ofCachedRepo(absent)).source, null, absent);

  // Only a card that says it is a quantization names what its weights are a copy of: a base model
  // named without that is what the model was fine-tuned, merged or adapted from, other weights.
  const copyOf = { 'bartowski/Qwen_Qwen3-0.6B-GGUF': 'Qwen/Qwen3-0.6B' };
  for (const [repository] of cards) assert.equal((await facts.ofCachedRepo(repository)).converted_from, copyOf[repository] ?? null, repository);

  // A ref that points at a snapshot that is not there names nothing this machine holds.
  const dangling = join(hubCache, 'models--someone--dangling', 'refs');
  await mkdir(dangling, { recursive: true });
  await writeFile(join(dangling, 'main'), COMMIT);
  assert.equal((await facts.ofCachedRepo('someone/dangling')).source, null);
});

// Bytes per element of the safetensors dtypes written below (Dtype in safetensors/src/tensor.rs).
const DTYPE_BYTES = { F32: 4, BF16: 2, F16: 2, F8_E4M3: 1, I32: 4, U32: 4, U8: 1 };

// A safetensors file of `tensors`, each [name, dtype, elements], all zero.
async function writtenSafetensors(path, tensors) {
  let offset = 0;
  const header = Object.fromEntries(tensors.map(([name, dtype, elements]) => {
    const begin = offset;
    offset += elements * DTYPE_BYTES[dtype];
    return [name, { dtype, shape: [elements], data_offsets: [begin, offset] }];
  }));
  const json = Buffer.from(JSON.stringify(header));
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(json.length));
  await writeFile(path, Buffer.concat([length, json, Buffer.alloc(offset)]));
}

// A repository in a Hugging Face cache of its own, holding `config` as its config.json and the safetensors `tensors`.
async function cachedWeights(cacheDir, repoId, config, tensors) {
  await cachedCard(cacheDir, repoId, 'license: apache-2.0');
  const snapshot = join(cacheDir, `models--${repoId.replaceAll('/', '--')}`, 'snapshots', COMMIT);
  await writeFile(join(snapshot, 'config.json'), JSON.stringify(config));
  await writtenSafetensors(join(snapshot, 'model.safetensors'), tensors);
}

// A folder of several files is fingerprinted only once all of them are hashed, and each finishes at its
// own moment. Until then the facts must say a fingerprint is coming: a description with neither a
// fingerprint nor `hashing` is taken for settled, and the model for one that will never be verified.
test('a model folder whose files are still being hashed says so until its fingerprint is ready', async () => {
  const dir = await scratchDir();
  await writeFile(join(dir, 'config.json'), JSON.stringify({ model_type: 'qwen2' }));
  await writeFile(join(dir, 'tokenizer.json'), JSON.stringify({ version: '1.0' }));
  // Large enough that the parts finish hashing at different reads of the folder.
  await writtenSafetensors(join(dir, 'model.safetensors'), [['w', 'F32', 4 * 1024 * 1024]]);
  const facts = await openFacts();
  const seen = [];
  // Many reads at once, again and again, so that some read is under way at the moment a part finishes.
  for (let fingerprinted = false; !fingerprinted;) {
    for (const described of await Promise.all(Array.from({ length: 16 }, () => facts.ofModelDir(dir)))) {
      seen.push([Boolean(described.fingerprint), described.hashing]);
      assert.ok(described.fingerprint || described.hashing, `read ${seen.length}: no fingerprint, and not hashing either`);
      if (described.fingerprint) {
        assert.equal(described.hashing, false);
        assert.equal(described.fingerprint.kind, 'sha256-parts');
        fingerprinted = true;
      }
    }
  }
  assert.ok(seen.length > 1, 'the folder was read at least once before its fingerprint was ready');
  await facts.close();
});

test('weights in the Hugging Face cache are the quantization their config states, or else the type most of their bytes are stored as', async () => {
  const hubCache = await scratchDir();
  // Each config.json is the repository's own, saved in tests/fixtures/hf-config at the revision named; the
  // weights beside it are stored as that repository's are, at a few elements per tensor.
  const repositories = {
    'Qwen/Qwen2.5-0.5B-Instruct-AWQ': ['db09cd27ead7fee40cdee309693cf83601b9c899', 'I32', { label: 'AWQ 4-bit', bits: 4, scheme: 'int' }],
    'Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4': ['c34a4a91629f09f73a285f32dbd26106b033c654', 'I32', { label: 'GPTQ 4-bit', bits: 4, scheme: 'int' }],
    'Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8': ['c68601e5424e69cdaa6e073673e3c94db27b4397', 'I32', { label: 'GPTQ 8-bit', bits: 8, scheme: 'int' }],
    'Qwen/Qwen3-0.6B-FP8': ['e5be08033360965ceca7b0ffd72d521a51331ce0', 'F8_E4M3', { label: 'FP8', bits: 8, scheme: 'fp' }],
    'RedHatAI/Llama-3.2-1B-Instruct-FP8-dynamic': ['e23d444f8d7da0a3e556cae44a7d3c46f127e642', 'F8_E4M3', { label: 'FP8', bits: 8, scheme: 'fp' }],
    'RedHatAI/Qwen3-8B-NVFP4': ['e391349c110709b87bfc2ad2fde3f50dc5839fd8', 'U8', { label: 'NVFP4', bits: 4, scheme: 'nvfp' }],
    'openai/gpt-oss-20b': ['6cee5e81ee83917806bbde320786a8fb61efebee', 'U8', { label: 'MXFP4', bits: 4, scheme: 'mxfp' }],
    'unsloth/Qwen3-0.6B-bnb-4bit': ['5161cad8c3aa1c6aed824ab88d2dd07d516338d0', 'U8', { label: 'bnb NF4', bits: 4, scheme: null }],
    'mlx-community/Qwen3-0.6B-8bit': ['11de96878523501bcaa86104e3c186de07ff9068', 'U32', { label: '8-bit (g64)', bits: 8, scheme: 'int' }],
    'mlx-community/gpt-oss-20b-MXFP4-Q8': ['773a7da77e569019bb0fd17a554b263738d669a3', 'U32', { label: 'MXFP4', bits: 4, scheme: 'mxfp' }],
    // Unquantized: the config's dtype is a declaration, and the weights' own say what they are.
    'mlx-community/Qwen3-0.6B-bf16': ['42096995f6402fde107068cf530136fe64b604f8', 'BF16', { label: 'BF16', bits: 16, scheme: 'bf' }],
    'Qwen/Qwen3-0.6B': ['c1899de289a04d12100db370d81485cdf75e47ca', 'BF16', { label: 'BF16', bits: 16, scheme: 'bf' }],
  };
  const facts = await openFacts({ hubCache });
  for (const [repository, [, dtype, expected]] of Object.entries(repositories)) {
    const config = await readJson(join(ROOT, 'tests/fixtures/hf-config', `${repository.replace('/', '--')}.json`));
    // A norm kept at full precision beside the weights, as every one of these repositories keeps its norms.
    await cachedWeights(hubCache, repository, config, [['model.norm.weight', 'BF16', 4], ['model.layers.0.mlp.down_proj.weight', dtype, 64]]);
    const read = await facts.ofCachedRepo(repository);
    assert.deepEqual([read.quantization, read.quantization_stated], [expected, false], repository);
    assertWellFormed(read);
  }
  // Weights stored otherwise than their config declares are what they are.
  await cachedWeights(hubCache, 'someone/f32', { torch_dtype: 'bfloat16' }, [['model.norm.weight', 'BF16', 4], ['w', 'F32', 64]]);
  assert.deepEqual((await facts.ofCachedRepo('someone/f32')).quantization, { label: 'F32', bits: 32, scheme: 'fp' });
  // A config whose quantization this node cannot read, and weights in packed words with no config to unpack them, say nothing.
  await cachedWeights(hubCache, 'someone/packed', { model_type: 'llama' }, [['w', 'U32', 16]]);
  await cachedWeights(hubCache, 'someone/odd', { quantization_config: { quant_method: '<script>' } }, [['w', 'U8', 16]]);
  await cachedWeights(hubCache, 'someone/hqq', { quantization_config: { quant_method: 'hqq' } }, [['w', 'U8', 16]]);
  assert.deepEqual(await Promise.all(['someone/packed', 'someone/odd', 'someone/hqq'].map(async repo => (await facts.ofCachedRepo(repo)).quantization)),
    [null, null, { label: 'hqq', bits: null, scheme: null }]);
  // A card alone, with no weights, is no quantization either.
  await cachedCard(hubCache, 'someone/card-only', 'license: mit');
  assert.equal((await facts.ofCachedRepo('someone/card-only')).quantization, null);
});

test('a GGUF file is the quantization its header states, or else the one llama.cpp takes its tensors for, also where an earlier version remembered its header without them', { skip: await absent('llama-quantize') }, async () => {
  const dir = await scratchDir();
  const store = join(dir, 'model-facts.json');
  const quantized = join(dir, 'q8.gguf');
  await run('llama-quantize', [MODEL, quantized, 'Q8_0']);
  const q8 = { label: 'Q8_0', bits: 8, scheme: 'int' };
  // The same tensors, with the file type taken out of the header.
  const unstated = await rewrittenGguf(quantized, join(dir, 'unstated.gguf'), { 'general.file_type': null });
  assert.equal((await readGguf(unstated)).metadata['general.file_type'], undefined);
  const first = await ModelFacts.open(store);
  const quantizationOf = async (facts, path) => (await facts.ofGgufFile(path)).quantization;
  assert.deepEqual([await quantizationOf(first, quantized), await quantizationOf(first, unstated)], [q8, q8]);
  // The fixture states no file type and holds 32-bit floats.
  assert.deepEqual(await quantizationOf(first, MODEL), { label: 'F32', bits: 32, scheme: 'fp' });
  await closedWhenHashed(first, [quantized, unstated, MODEL]);

  // What the version before this one kept of a header says nothing of its tensors' types.
  const kept = await readJson(store);
  delete kept.files[unstated].header.common_tensor_type;
  await writeFile(store, JSON.stringify(kept));
  assert.deepEqual(await quantizationOf(await ModelFacts.open(store), unstated), q8);
});

test('the Hugging Face cache is found the way huggingface_hub finds it', () => {
  assert.equal(hubCacheDir({ HF_HUB_CACHE: '/a', HF_HOME: '/b', XDG_CACHE_HOME: '/c' }), '/a');
  assert.equal(hubCacheDir({ HF_HOME: '/b', XDG_CACHE_HOME: '/c' }), join('/b', 'hub'));
  assert.equal(hubCacheDir({ XDG_CACHE_HOME: '/c' }), join('/c', 'huggingface', 'hub'));
});

test('a quantized MLX model in the cache counts the weights it stands for, not the words it packs them in', { skip: !MLX_SNAPSHOT && `${MLX_MODEL} is not in the Hugging Face cache` }, async () => {
  const config = await readConfig(MLX_SNAPSHOT.dir);
  const weights = await countWeights(MLX_SNAPSHOT.dir, config.quantization);

  assert.equal(weights.parameters, SMOLLM_PARAMETERS);
  // Each weight takes its declared bits and a share of its group's 16-bit scale and bias.
  const { bits, group_size } = config.quantization;
  const bitsPerWeight = weights.tensor_bytes * 8 / weights.parameters;
  assert.ok(bitsPerWeight > bits && bitsPerWeight < bits + 2 * 16 / group_size + 0.1, String(bitsPerWeight));
  // Without the config the packed words cannot be turned back into a count.
  assert.equal((await countWeights(MLX_SNAPSHOT.dir, undefined)).parameters, null);
});

test('every repository in the Hugging Face cache yields well-formed facts', async t => {
  const repositories = await cachedRepos();
  if (!repositories.length) return t.skip('the Hugging Face cache is empty');
  const facts = await openFacts();
  for (const repository of repositories) assertWellFormed(await facts.ofCachedRepo(repository));
});

test('an MLX model is fingerprinted by the repository and the revision the Hugging Face cache holds', { timeout: TIMEOUT_MS, skip: !ON_APPLE_SILICON && 'MLX runs only on Apple Silicon' }, async t => {
  const engine = await ENGINES.mlx(t);
  const revision = (await readFile(join(HUB_CACHE, `models--${MLX_MODEL.replace('/', '--')}`, 'refs', 'main'), 'utf8')).trim();
  const facts = await openFacts();
  const described = await (facts as any).describe(engine, [MLX_MODEL, 'org/never-downloaded']);
  const served = described.get(MLX_MODEL);

  assert.deepEqual([served.source, served.format, served.parameters, served.architecture], ['hf-cache', 'safetensors', SMOLLM_PARAMETERS, 'llama']);
  assert.ok(served.bits_per_weight > 4 && served.bits_per_weight < 5, String(served.bits_per_weight));
  const { bits, group_size: groupSize } = (await readConfig(MLX_SNAPSHOT.dir)).quantization;
  assert.deepEqual(served.quantization, { label: `${bits}-bit (g${groupSize})`, bits, scheme: 'int' });
  assert.deepEqual([served.fingerprint, served.repository, served.hashing], [{ kind: 'hf-revision', value: `${MLX_MODEL.toLowerCase()}@${revision}` }, MLX_MODEL, false]);
  assert.equal(described.get('org/never-downloaded').source, null);
  assertWellFormed(served);

  // With another cache in its place, the engine's model is one this node can say nothing about.
  assert.equal((await describedBy(await openFacts({ hubCache: await scratchDir() }), engine, MLX_MODEL)).fingerprint, null);
  // Another server that lists the same repository under an owner keeps its own files, whatever this machine has cached.
  const node = await startNode(t, { ...ALONE, engines: [engine.url] });
  assert.ok((await namesOf({ url: `${node.url}/v1` })).includes(MLX_MODEL));
  assert.equal((await describedBy(facts, { url: `${node.url}/v1` }, MLX_MODEL)).source, null);
});

test('an owner states the size of a model whose weights this node cannot read, and never overrides a size it read', { timeout: TIMEOUT_MS, skip: await absent('llama-server') }, async t => {
  const [engine, silent] = await Promise.all([ENGINES['llama-server'](t), startKeyedEngine(t, '', 'remote-model')]);
  const facts = await openFacts({ hubCache: await scratchDir() });
  const statedSizes = { [engine.model]: 66e9, [silent.model]: 66e9 };
  const sizeOf = async (url, name, stated?) => {
    const described = await describedBy(facts, { url, stated: { sizes: stated } }, name);
    return [described.file_bytes, described.size_stated];
  };
  // An engine that says nothing of its model's size leaves it unknown, until its owner states one.
  assert.deepEqual(await sizeOf(silent.url, silent.model), [null, false]);
  assert.deepEqual(await sizeOf(silent.url, silent.model, statedSizes), [66e9, true]);
  // A stated size is all there is to price from, so it is the active size too.
  assert.equal((await describedBy(facts, { url: silent.url, stated: { sizes: statedSizes } }, silent.model)).active_bytes, 66e9);
  assert.equal((await describedBy(facts, { url: silent.url }, silent.model)).active_bytes, null);
  // A size this node read stands, whatever the owner stated: from the file itself, or as the
  // engine on another machine (here llama-server through the any-address) reported it.
  const read = (await stat(MODEL)).size;
  assert.deepEqual(await sizeOf(engine.url, engine.model, statedSizes), [read, false]);
  const reported = await sizeOf(engine.url.replace('127.0.0.1', '0.0.0.0'), engine.model, statedSizes);
  assert.ok(reported[0] !== null && reported[0] !== 66e9 && reported[1] === false, String(reported));
});

test('an owner states the quantization of a model whose weights this node cannot read, from a fixed list, and never overrides one it read', { timeout: TIMEOUT_MS }, async t => {
  const [engine, silent] = await Promise.all([llamaServerOrStandIn(t), startKeyedEngine(t, '', 'remote-model')]);
  const facts = await openFacts({ hubCache: await scratchDir() });
  const quantizationOf = async (url, name, quantizations?) => {
    const described = await describedBy(facts, { url, stated: { quantizations } }, name);
    assertWellFormed(described);
    return [described.quantization, described.quantization_stated];
  };
  assert.deepEqual(await quantizationOf(silent.url, silent.model), [null, false]);
  assert.deepEqual(await quantizationOf(silent.url, silent.model, { [silent.model]: 'Q4_K_M' }), [{ label: 'Q4_K_M', bits: 4, scheme: 'int' }, true]);
  assert.deepEqual(await quantizationOf(silent.url, silent.model, { [silent.model]: 'FP8' }), [{ label: 'FP8', bits: 8, scheme: 'fp' }, true]);
  // A label that is not on the list states nothing.
  assert.deepEqual(await quantizationOf(silent.url, silent.model, { [silent.model]: 'q4_k_m' }), [null, false]);
  // The file's own header stands, whatever the owner stated.
  assert.deepEqual(await quantizationOf(engine.url, engine.model, { [engine.model]: 'Q4_K_M' }), [{ label: 'F32', bits: 32, scheme: 'fp' }, false]);
});

test('an owner states the repository a model\'s weights were converted from, which is taken only where nothing read one and never lends the model a license', { timeout: TIMEOUT_MS }, async t => {
  const declaring = await rewrittenGguf(MODEL, join(await scratchDir(), 'declaring.gguf'), { 'general.source.repo_url': 'https://huggingface.co/Karpathy/TinyLlamas' });
  const [engine, silent] = await Promise.all([llamaServerOrStandIn(t, declaring), startKeyedEngine(t, '', 'flashnext')]);
  // The engine of custom weights runs on another machine, as far as this node can tell.
  const remote = silent.url.replace('127.0.0.1', '0.0.0.0');
  const hubCache = await scratchDir();
  const source = 'Qwen/Qwen3-0.6B';
  await cachedCard(hubCache, source, 'license: apache-2.0');
  const facts = await openFacts({ hubCache });
  const sources = { [engine.model]: source, [silent.model]: source };
  const described = (url, name, stated?) => describedBy(facts, { url, stated }, name);

  const bare = await described(remote, silent.model);
  assert.deepEqual([bare.converted_from, bare.source_stated, bare.source_license], [null, false, null]);
  const stated = await described(remote, silent.model, { sources });
  assert.deepEqual([stated.converted_from, stated.source_stated], [source, true]);
  assertWellFormed(stated);
  // The card of the repository stated is read, from this device here, and kept beside the model's own
  // license, which stays undeclared: nothing ties these weights to that repository but the owner's word.
  assert.deepEqual(stated.source_license, { model: source, license: { id: 'apache-2.0', name: null, link: null }, check: { status: 'stated', source: 'local-card', url: null, checked_at: null, failure: null, retry_at: null, reason: null } });
  assert.deepEqual([stated.license, stated.license_check], [null, notLookedUp('remote-engine')]);
  const license = licenseOf({ name: silent.model, facts: stated });
  assert.deepEqual([license.license, license.sharing, license.paid_serving, license.stated_source.license], ['unknown', 'unknown', 'unknown', LICENSE_TERMS['apache-2.0'].name]);

  // A source the file declares stands, whatever the owner stated.
  const read = await described(engine.url, engine.model, { sources });
  assert.deepEqual([read.converted_from, read.source_stated, read.source_license], ['Karpathy/TinyLlamas', false, null]);
});

// A radiance container as rad-convert writes it, in a folder of its own beside the card it was
// published with, as the owner keeps one on ai-server. Resolves to { dir, path, header }.
async function radFolder({ card = true, spec = MOE_RAD }: { card?: boolean; spec?: any } = {}) {
  const dir = await realpath(await scratchDir());
  const path = join(dir, 'flash.rad');
  await writtenRad(path, spec);
  if (card) await copyFile(RAD_CARD, join(dir, 'README.md'));
  return { dir, path, header: await readRad(path) };
}

test('a radiance container gives the facts its header states, the license of the card beside it, and its fingerprint once read', async () => {
  const { dir, path, header } = await radFolder();
  // The folder's list of its files states a hash for the container. That is a claim, and changes nothing.
  await writeFile(join(dir, 'files.txt'), `README.md 5020 -\nflash.rad ${header.file_bytes} ${'0'.repeat(64)}\n`);
  const facts = await openFacts({ hubCache: await scratchDir() });
  const base = 'Qwen/Qwen3.8-Flash-Next';
  const known = {
    source: 'rad-file',
    format: 'rad',
    parameters: header.parameters,
    bits_per_weight: Math.round(header.weight_bytes * 8 * 1000 / header.parameters) / 1000,
    // An int8 trunk and 4-bit experts: no one width describes it.
    quantization: { label: 'Mixed 4+8-bit', bits: null, scheme: null },
    file_bytes: header.file_bytes,
    active_bytes: header.active_bytes,
    context_length: MOE_RAD.metadata.n_ctx_train,
    architecture: MOE_RAD.architecture,
    declared_name: MOE_RAD.name,
    // The card published with the weights declares their license; the base model it names is only compared with it.
    license: { id: 'other', name: 'qwen-community-1.0', link: null },
    license_check: { status: 'stated', source: 'local-card', url: null, checked_at: null, failure: null, retry_at: null, reason: null },
    base_models: [base],
    base_licenses: [{ model: base, license: null, check: notLookedUp('lookup-off') }],
    // rad-convert's own note of the checkpoint it converted.
    converted_from: base,
    repository: null,
    source_license: null,
    manifest_digest: null,
    thinking: null,
  };
  const ready = once(facts, 'changed');
  assert.deepEqual(await facts.ofRadFile(path), { ...known, fingerprint: null, hashing: true, size_stated: false, source_stated: false, quantization_stated: false });
  await ready;
  const read = await facts.ofRadFile(path);
  assert.deepEqual(read, { ...known, fingerprint: { kind: 'sha256', value: await sha256OfFile(path) }, hashing: false, size_stated: false, source_stated: false, quantization_stated: false });
  assertWellFormed(read);
  // The license the card names by its name is one whose text was read.
  const license = licenseOf({ name: 'flashnext', facts: read });
  assert.deepEqual([license.license, license.provenance.source], [LICENSE_TERMS['qwen-community-1.0'].name, 'local-card']);
});

test('a radiance container without a card states no license, and what was read of it is never replaced by what its owner stated', { timeout: TIMEOUT_MS }, async t => {
  const { path, header } = await radFolder({ card: false });
  const anonymous = await radFolder({ card: false, spec: { ...MOE_RAD, createdBy: 'converted by hand' } });
  const [engine, other] = await Promise.all([startKeyedEngine(t, '', 'flashnext', '', { root: path }), startKeyedEngine(t, '', 'flashnext', '', { root: anonymous.path })]);
  const facts = await openFacts({ hubCache: await scratchDir() });
  const stated = { sizes: { flashnext: 66e9 }, sources: { flashnext: 'someone/else' }, quantizations: { flashnext: 'Q4_K_M' } };
  const read = await describedBy(facts, { url: engine.url, stated }, 'flashnext');
  assertWellFormed(read);
  assert.deepEqual([read.license, read.license_check.status, read.license_check.source], [null, 'none-stated', 'model-file']);
  assert.deepEqual(
    [read.file_bytes, read.size_stated, read.converted_from, read.source_stated, read.quantization.label, read.quantization_stated],
    [header.file_bytes, false, 'Qwen/Qwen3.8-Flash-Next', false, 'Mixed 4+8-bit', false]);
  // A container whose note names no repository leaves the source to its owner's word.
  const unsourced = await describedBy(facts, { url: other.url, stated }, 'flashnext');
  assert.deepEqual([unsourced.converted_from, unsourced.source_stated, unsourced.file_bytes, unsourced.size_stated], ['someone/else', true, anonymous.header.file_bytes, false]);
});

test('an engine that names its model file by a path in its container is read through the folder its owner mapped, and nowhere outside it', { timeout: TIMEOUT_MS }, async t => {
  const { dir, path, header } = await radFolder();
  const elsewhere = await radFolder();
  const [inContainer, here, escaping, alsoProps] = await Promise.all([
    startKeyedEngine(t, '', 'flashnext', '', { root: '/models/flash.rad' }),
    startKeyedEngine(t, '', 'flashnext', '', { root: path }),
    startKeyedEngine(t, '', 'flashnext', '', { root: `/models/../${relative(dirname(dir), elsewhere.path)}` }),
    // An engine that also answers /props as llama-server does: the file each model is listed with is its own.
    startKeyedEngine(t, '', 'flashnext', MODEL, { root: path }),
  ]);
  const facts = await openFacts({ hubCache: await scratchDir() });
  const describe = (engine, paths?) => describedBy(facts, { url: engine.url, paths }, 'flashnext');
  const folders = { '/models': dir };

  // The container's own path is nothing on this machine until its folder is mapped.
  assertNothingRead(await describe(inContainer), 'not-hugging-face');
  const mapped = await describe(inContainer, folders);
  assert.deepEqual([mapped.source, mapped.file_bytes, mapped.converted_from, mapped.license.name], ['rad-file', header.file_bytes, 'Qwen/Qwen3.8-Flash-Next', 'qwen-community-1.0']);
  // A path that climbs out of the mapped folder is not read, though a file is there.
  assertNothingRead(await describe(escaping, folders), 'not-hugging-face');
  assert.equal((await describe(alsoProps)).format, 'rad');

  // An engine on this machine names a file here as it is; one at another address only through a mapping.
  assert.equal((await describe(here)).source, 'rad-file');
  const remote = here.url.replace('127.0.0.1', '0.0.0.0');
  assertNothingRead(await describedBy(facts, { url: remote }, 'flashnext'), 'remote-engine');
  assert.equal((await describedBy(facts, { url: remote, paths: { [dir]: dir } }, 'flashnext')).source, 'rad-file');
});

test('an engine of several models in one process names at /props the file of only one, which is no other model\'s', { timeout: TIMEOUT_MS }, async t => {
  const fleet = await startKeyedEngine(t, '', 'flashnext,tinfield', MODEL);
  const facts = await openFacts({ hubCache: await scratchDir() });
  for (const name of ['flashnext', 'tinfield']) assertNothingRead(await describedBy(facts, fleet, name), 'not-hugging-face');
});

test('an engine with nothing to tell a model by, an unreachable one and one on another machine all yield no fingerprint', { timeout: TIMEOUT_MS, skip: await absent('llama-server') }, async t => {
  const engine = await ENGINES['llama-server'](t);
  // A µSwarm node answers the OpenAI API and nothing an engine would be recognized by.
  const node = await startNode(t, { ...ALONE, engines: [engine.url] });
  const facts = await openFacts({ hubCache: await scratchDir() });
  assert.deepEqual(await namesOf({ url: `${node.url}/v1` }), [engine.model]);

  for (const unknown of [{ url: `${node.url}/v1` }, { url: `${node.url}/v1`, apiKey: 'secret' }, await nowhere()]) {
    assertNothingRead(await describedBy(facts, unknown, engine.model), 'not-hugging-face', unknown.url);
  }
  // Only a loopback address is taken for this machine: the same engine, with a file that could be read,
  // reached through the any-address is one whose files are elsewhere. What it counted itself still stands.
  const anyAddress = { url: engine.url.replace('127.0.0.1', '0.0.0.0') };
  assert.deepEqual(await namesOf(anyAddress), [engine.model]);
  const elsewhere = await describedBy(facts, anyAddress, engine.model);
  assert.deepEqual([elsewhere.source, elsewhere.parameters, elsewhere.fingerprint, elsewhere.hashing], ['engine', MODEL_PARAMETERS, null, false]);
  // Nor is its license looked for: the file that would say it is on another machine.
  assert.deepEqual(elsewhere.license_check, notLookedUp('remote-engine'));
  // Without the /v1 suffix there is no telling where the engine's own endpoints are.
  assert.equal((await describedBy(facts, { url: engine.url.replace(/\/v1$/, '') }, engine.model)).fingerprint, null);
});

test('what a fingerprinted model can do is remembered across restarts, can be forgotten, and a partial record is asked again', async () => {
  const store = join(await scratchDir(), 'model-facts.json');
  const facts = await ModelFacts.open(store);
  const [chats, speaks, partial] = ['b', 'c', 'd'].map(fill => modelIdOf({ kind: 'sha256', value: fill.repeat(64) }));
  const chatting = { chat: true, completions: true, embeddings: false, tools: true, images: false, thinking: true };
  const silent = { chat: false, completions: false, embeddings: false, tools: false, images: false, thinking: false };
  assert.equal(facts.capabilities(chats), null);
  await facts.rememberCapabilities(chats, chatting);
  await facts.rememberCapabilities(speaks, silent);
  // A record from before `thinking` was asked is a partial one too.
  await facts.rememberCapabilities(partial, { chat: true, completions: true, embeddings: false, tools: true, images: false });

  const restarted = await ModelFacts.open(store);
  assert.deepEqual([restarted.capabilities(chats), restarted.capabilities(speaks), restarted.capabilities(partial)], [chatting, silent, null]);
  await restarted.rememberCapabilities(speaks, null);
  assert.equal((await ModelFacts.open(store)).capabilities(speaks), null);
});

test('Ollama states the SHA-256 of the weights it holds, the same its registry publishes, and repeats what the file declares', {
  timeout: OLLAMA_TIMEOUT_MS, skip: !process.env.USWARM_OLLAMA_DOCKER && 'set USWARM_OLLAMA_DOCKER=1 to run Ollama in Docker',
}, async t => {
  const port = await freePort();
  const container = `uswarm-test-ollama-${port}`;
  // Stopping the foreground client stops the container, and --rm then removes it.
  await startUntil(t, 'docker', ['run', '--rm', '--name', container, '-p', `127.0.0.1:${port}:11434`, OLLAMA_IMAGE], 'stderr', 'Listening on');
  await run('docker', ['exec', container, 'ollama', 'pull', OLLAMA_MODEL]);
  const engine = { url: `http://127.0.0.1:${port}/v1` };
  assert.deepEqual(await namesOf(engine), [OLLAMA_MODEL]);

  const described = await (await openFacts() as any).describe(engine, [OLLAMA_MODEL, 'never-pulled:latest']);
  const facts = described.get(OLLAMA_MODEL);
  const published = await fetch(OLLAMA_MANIFEST_URL, { headers: { Accept: OLLAMA_MANIFEST_TYPE } });
  assert.equal(published.status, 200);
  const manifest = Buffer.from(await published.arrayBuffer());
  const weights = JSON.parse(manifest as any).layers.find(layer => layer.mediaType === OLLAMA_WEIGHTS_TYPE);

  // The identity is the weights file alone, so a llama-server that holds the same GGUF serves the same model.
  assert.deepEqual([facts.fingerprint, facts.hashing], [{ kind: 'sha256', value: weights.digest.replace(/^sha256:/, '') }, false]);
  // The manifest, which covers the template and the parameters too, is kept beside it.
  assert.equal(facts.manifest_digest, sha256(manifest));
  assert.deepEqual([facts.source, facts.format, facts.parameters, facts.architecture], ['ollama', 'gguf', SMOLLM_PARAMETERS, 'llama']);
  assert.ok(facts.bits_per_weight > 4 && facts.bits_per_weight < 8, String(facts.bits_per_weight));
  assert.ok(facts.file_bytes >= weights.size);
  assert.deepEqual([facts.license, facts.license_check.status, facts.license_check.source], [{ id: 'apache-2.0', name: null, link: null }, 'stated', 'ollama']);
  // The file type its header states is the quantization Ollama names in its own details.
  const shown = await (await fetch(`http://127.0.0.1:${port}/api/show`, { method: 'POST', body: JSON.stringify({ model: OLLAMA_MODEL }) })).json();
  assert.deepEqual([facts.quantization?.label, facts.quantization_stated], [shown.details.quantization_level, false]);
  assertWellFormed(facts);
  assert.equal(described.get('never-pulled:latest').source, null);
});

test('a model named by a file path is told to peers by the file name, and every other name is told as it is', () => {
  const files = ['/Users/someone/models/a.gguf', '/home/someone/x/b.gguf', 'C:\\Users\\someone\\models\\c.gguf', 'D:/llm/d.gguf', '\\\\server\\share\\e.gguf'];
  for (const path of files) {
    const told = publicName(path);
    assert.ok(path.endsWith(told) && told.length > 0, path);
    assert.ok(!/[\\/]/.test(told), `${path} became ${told}`);
  }
  for (const name of ['mlx-community/Qwen3-0.6B-4bit', 'qwen3:8b', 'stories', 'models/relative.gguf', 'org/repo@main']) {
    assert.equal(publicName(name), name);
  }
});

test('a Mistral params.json MXFP4 safetensors folder gives context, unpacked parameters, MXFP4 quantization, license and fingerprint', async () => {
  const dir = await scratchDir();
  const params = {
    dim: 3072,
    n_layers: 72,
    max_position_embeddings: 1048576,
    moe: { num_experts: 512, num_experts_per_tok: 10, experts_fake_quant: 'mxfp4' },
    quantization: { qscheme_weight: 'BLOCK', qformat_weight: 'fp8_e4m3' },
    converted: { PackMxfp4RoutedExperts: true },
  };
  await writeFile(join(dir, 'params.json'), JSON.stringify(params));
  await writeFile(join(dir, 'README.md'), '---\nlicense: other\nlicense_name: mistral-5-ecosystem-open-weight-license\nlicense_link: LICENSE.md\n---\n');
  // 8x16 U8 packed MXFP4 weight (= 256 4-bit weights, 128 bytes) + 8x1 U8 scale (8 bytes, skipped) + 4x4 BF16 weight (= 16 weights, 32 bytes).
  const headerObj = {
    'layers.0.experts.0.w1.weight': { dtype: 'U8', shape: [8, 16], data_offsets: [0, 128] },
    'layers.0.experts.0.w1.weight_scale': { dtype: 'U8', shape: [8, 1], data_offsets: [128, 136] },
    'layers.0.norm.weight': { dtype: 'BF16', shape: [4, 4], data_offsets: [136, 168] },
  };
  const headerBuf = Buffer.from(JSON.stringify(headerObj), 'utf8');
  const lenBuf = Buffer.alloc(8);
  lenBuf.writeBigUInt64LE(BigInt(headerBuf.length), 0);
  await writeFile(join(dir, 'consolidated-00001-of-00001.safetensors'), Buffer.concat([lenBuf, headerBuf, Buffer.alloc(168)]));

  const facts = await openFacts();
  let read = await facts.ofModelDir(dir);
  while (read.hashing) {
    await once(facts, 'changed');
    read = await facts.ofModelDir(dir);
  }
  await facts.close();

  assert.equal(read.source, 'safetensors-dir');
  assert.equal(read.format, 'safetensors');
  assert.equal(read.context_length, 1048576);
  assert.equal(read.parameters, 256 + 16);
  assert.deepEqual(read.quantization, { label: 'MXFP4', bits: 4, scheme: 'mxfp' });
  assert.deepEqual(read.license, { id: 'other', name: 'mistral-5-ecosystem-open-weight-license', link: null });
  assert.equal(read.fingerprint?.kind, 'sha256-parts');
  assertWellFormed(read);
});
