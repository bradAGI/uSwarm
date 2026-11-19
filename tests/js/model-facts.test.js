// Facts read from models themselves: real files, real engines, and the local Hugging Face cache.
//
// The Ollama test needs an Ollama that holds the model in OLLAMA_MODEL. One in Docker:
//   docker run -d --name sidecar-test-ollama -p 127.0.0.1:11435:11434 ollama/ollama
//   docker exec sidecar-test-ollama ollama pull smollm:135m
//   SIDECAR_TEST_OLLAMA=http://127.0.0.1:11435 node --test tests/js/model-facts.test.js
//   docker rm -f sidecar-test-ollama && docker rmi ollama/ollama
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { copyFile, mkdir, readFile, readdir, stat, symlink, utimes, writeFile } from 'node:fs/promises';
import { join, relative } from 'node:path';

import { readGguf } from '../../server/gguf-header.js';
import { countWeights, findSnapshot, hubCacheDir, readConfig } from '../../server/hf-snapshot.js';
import { LICENSE_TERMS, PERMISSIONS, UNKNOWN_TERMS, termsOf } from '../../server/license-terms.js';
import { ModelFacts, RELATIONS, SCHEME_VERSION, SOURCES, groupKey } from '../../server/model-facts.js';
import { BIG_ENDIAN_MODEL, ENGINES, MLX_MODEL, MODEL, MODEL_PARAMETERS, ON_APPLE_SILICON, ROOT, freePort, scratchDir, startNode } from './helpers.js';

const TIMEOUT_MS = 120_000;
const OLLAMA = process.env.SIDECAR_TEST_OLLAMA;
const OLLAMA_MODEL = 'smollm:135m';
// The weights of SmolLM-135M-Instruct, as its publisher's files and every GGUF made from them count them.
const SMOLLM_PARAMETERS = 134_515_008;
const EVERY_FIELD = ['parameters', 'bits_per_weight', 'file_bytes', 'architecture', 'declared_name', 'base_model', 'license', 'modified', 'fingerprint'];
const CANONICAL_ID = /^[a-z0-9_.-]+\/[a-z0-9_.-]+$/;
const SHA256 = /^[0-9a-f]{64}$/;
const COMMIT = 'a'.repeat(40);

const HUB_CACHE = hubCacheDir();
const MLX_SNAPSHOT = await findSnapshot(HUB_CACHE, MLX_MODEL);
const cachedRepos = async () => (await readdir(HUB_CACHE).catch(e => (e.code === 'ENOENT' ? [] : Promise.reject(e))))
  .filter(name => name.startsWith('models--')).map(name => name.slice('models--'.length).replaceAll('--', '/'));

const openFacts = async options => ModelFacts.open(join(await scratchDir(), 'model-facts.json'), options);
// An address where no engine answers.
const nowhere = async () => ({ url: `http://127.0.0.1:${await freePort()}/v1` });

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
  assert.deepEqual(facts.missing.filter(field => field !== 'relation').sort(), EVERY_FIELD.filter(field => facts[field] === null).sort());
  assert.equal(facts.missing.includes('relation'), facts.base_model !== null && facts.base_model.relation === null);
  if (facts.base_model) {
    assert.ok(facts.base_model.id === null || CANONICAL_ID.test(facts.base_model.id));
    assert.ok(facts.base_model.relation === null || RELATIONS.includes(facts.base_model.relation));
  }
  if (facts.license) assert.ok(facts.license.id !== null || facts.license.name !== null);
  if (facts.parameters !== null) assert.ok(Number.isSafeInteger(facts.parameters) && facts.parameters > 0);
}

test('a group key exists exactly for an unmodified copy that declares itself a conversion of a known base', () => {
  for (const modified of [true, false, null]) {
    for (const relation of [...RELATIONS, null]) {
      for (const id of ['qwen/qwen3-0.6b', null]) {
        const key = groupKey({ base_model: { id, relation }, modified });
        assert.equal(key !== null, modified === false && relation === 'conversion' && id !== null, JSON.stringify({ modified, relation, id }));
      }
    }
    assert.equal(groupKey({ base_model: null, modified }), null);
  }
});

test('copies that declare the same base share a key whatever else differs, and another base is another key', () => {
  const conversion = id => ({ base_model: { id, relation: 'conversion' }, modified: false });
  const fromGguf = { ...conversion('qwen/qwen3-0.6b'), source: 'gguf-file', bits_per_weight: 4.9, license: null, fingerprint: { kind: 'sha256', value: '0'.repeat(64) } };
  const fromCache = { ...conversion('qwen/qwen3-0.6b'), source: 'hf-cache', bits_per_weight: 16, license: { id: 'apache-2.0', name: null, link: null }, fingerprint: null };

  assert.equal(groupKey(fromGguf), groupKey(fromCache));
  assert.notEqual(groupKey(fromGguf), groupKey(conversion('qwen/qwen3-1.7b')));
  assert.ok(groupKey(fromGguf).includes(`v${SCHEME_VERSION}/`));
});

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
});

test('a GGUF file gives the facts in its header and admits what it does not declare', async () => {
  const facts = await (await openFacts()).ofGgufFile(MODEL);
  const header = await readGguf(MODEL);

  assert.deepEqual(facts, {
    source: 'gguf-file',
    parameters: MODEL_PARAMETERS,
    bits_per_weight: 32,
    file_bytes: (await stat(MODEL)).size,
    architecture: header.metadata['general.architecture'],
    declared_name: header.metadata['general.name'],
    base_model: null,
    license: null,
    modified: null,
    fingerprint: null,
    missing: ['base_model', 'license', 'modified', 'fingerprint'],
  });
  assert.equal(groupKey(facts), null);
  assert.equal(termsOf(facts.license), UNKNOWN_TERMS);
});

test('a big-endian file gives the same facts', async () => {
  const facts = await openFacts();
  assert.deepEqual(await facts.ofGgufFile(BIG_ENDIAN_MODEL), await facts.ofGgufFile(MODEL));
});

test('a file that is not a model, or is not there, gives no facts and no error', async () => {
  const facts = await openFacts();
  for (const path of [join(ROOT, 'package.json'), join(await scratchDir(), 'absent.gguf'), ROOT]) {
    const nothing = await facts.ofGgufFile(path);
    assert.equal(nothing.source, null, path);
    assert.deepEqual(nothing.missing, EVERY_FIELD, path);
    assert.equal(groupKey(nothing), null);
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
  const first = await (await ModelFacts.open(store)).ofGgufFile(model);
  const { size } = await stat(model);

  // Other bytes of the same length under the same timestamp: only a remembered header can still answer.
  await writeFile(model, Buffer.alloc(size));
  await utimes(model, mtime, mtime);
  assert.deepEqual(await (await ModelFacts.open(store)).ofGgufFile(model), first);

  await utimes(model, mtime, new Date(mtime.getTime() + 1000));
  assert.equal((await (await ModelFacts.open(store)).ofGgufFile(model)).source, null);
});

test('a model card declares the license, the base model and how the copy relates to it', async () => {
  const hubCache = await scratchDir();
  // Front matter as these repositories declare it: [repository, card, base_model, modified, license, group].
  const cards = [
    ['bartowski/Qwen_Qwen3-0.6B-GGUF', 'base_model: Qwen/Qwen3-0.6B\nbase_model_relation: quantized', { id: 'qwen/qwen3-0.6b', relation: 'conversion' }, false, null, true],
    ['unsloth/GLM-5.3-GGUF', 'base_model:\n- zai-org/GLM-5.3\nbase_model_relation: quantized\nlicense: other', { id: 'zai-org/glm-5.3', relation: 'conversion' }, false, { id: 'other', name: null, link: null }, true],
    ['google/gemma-7b-it', 'license: gemma\nbase_model: google/gemma-7b\nbase_model_relation: finetune', { id: 'google/gemma-7b', relation: 'finetune' }, true, { id: 'gemma', name: null, link: null }, false],
    ['microsoft/HARC-Qwen2.5-7B-Instruct', 'license: apache-2.0\nbase_model: Qwen/Qwen2.5-7B-Instruct\nbase_model_relation: merge', { id: 'qwen/qwen2.5-7b-instruct', relation: 'merge' }, true, { id: 'apache-2.0', name: null, link: null }, false],
    ['mlx-community/Qwen2.5-0.5B-Instruct-4bit', 'base_model: Qwen/Qwen2.5-0.5B\nlicense: apache-2.0\nlicense_link: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE', { id: 'qwen/qwen2.5-0.5b', relation: null }, null, { id: 'apache-2.0', name: null, link: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE' }, false],
    ['Qwen/Qwen2.5-3B-Instruct', 'license: other\nlicense_name: qwen-research\nbase_model: Qwen/Qwen2.5-3B', { id: 'qwen/qwen2.5-3b', relation: null }, null, { id: 'other', name: 'qwen-research', link: null }, false],
    ['stabilityai/japanese-stablelm-instruct-beta-70b', 'license:\n- llama2', null, null, { id: 'llama2', name: null, link: null }, false],
    ['EmbeddedLLM/Mistral-7B-Merge-14-v0.1', 'base_model:\n- mistralai/Mistral-7B-v0.1\n- HuggingFaceH4/zephyr-7b-beta', { id: null, relation: 'merge' }, true, null, false],
    ['mlx-community/SmolLM-135M-Instruct-4bit', 'library_name: transformers\nlicense: apache-2.0\ntags:\n- mlx', null, null, { id: 'apache-2.0', name: null, link: null }, false],
  ];
  for (const [repository, card] of cards) await cachedCard(hubCache, repository, card);
  await cachedCard(hubCache, 'someone/not-yaml', 'license: [apache-2.0\n  base_model: : :');
  const facts = await openFacts({ hubCache });

  for (const [repository, , base_model, modified, license, grouped] of cards) {
    const read = await facts.factsOf(await nowhere(), repository);
    assert.equal(read.source, 'hf-cache', repository);
    assert.deepEqual([read.base_model, read.modified, read.license], [base_model, modified, license], repository);
    assert.equal(groupKey(read) !== null, grouped, repository);
    assert.deepEqual(read.fingerprint, { kind: 'hf-commit', value: COMMIT });
    assertWellFormed(read);
  }
  for (const undeclared of ['someone/not-yaml', 'nobody/never-downloaded', '../../etc']) {
    assert.equal((await facts.factsOf(await nowhere(), undeclared)).source, null, undeclared);
  }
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
  const engine = await nowhere();
  for (const repository of repositories) assertWellFormed(await facts.factsOf(engine, repository));
});

test('nothing answering, or something that is not an engine, gives no facts and no error', { timeout: TIMEOUT_MS }, async t => {
  const facts = await openFacts({ hubCache: await scratchDir() });
  const node = await startNode(t, { nostr_relays: [], dht_bootstrap: [], iroh_relays: [] });

  for (const engine of [await nowhere(), { url: `${node.url}/v1` }, { url: `${node.url}/v1`, apiKey: 'secret' }]) {
    const nothing = await facts.factsOf(engine, MODEL);
    assert.equal(nothing.source, null);
    assert.deepEqual(nothing.missing, EVERY_FIELD);
  }
});

test('llama-server names the file it loaded, and the facts are that file\'s', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const facts = await openFacts();

  assert.deepEqual(await facts.factsOf(engine, engine.model), await facts.ofGgufFile(MODEL));
  assert.equal((await facts.factsOf(engine, 'some-other-model')).source, null);
});

test('a model served from a content-addressed store is fingerprinted by the SHA-256 the store states', { timeout: TIMEOUT_MS }, async t => {
  const sha256 = createHash('sha256').update(await readFile(MODEL)).digest('hex');
  const store = await scratchDir();
  await mkdir(join(store, 'blobs'));
  await mkdir(join(store, 'snapshots', COMMIT), { recursive: true });
  await copyFile(MODEL, join(store, 'blobs', sha256));
  const linked = join(store, 'snapshots', COMMIT, 'model.gguf');
  await symlink(join('..', '..', 'blobs', sha256), linked);
  const engine = await ENGINES['llama-server'](t, linked);

  const facts = await (await openFacts()).factsOf(engine, engine.model);
  assert.equal(facts.source, 'gguf-file');
  assert.equal(facts.parameters, MODEL_PARAMETERS);
  assert.deepEqual(facts.fingerprint, { kind: 'sha256', value: sha256 });
});

test('llama-server started on a relative path still gives what it counted itself', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t, relative(process.cwd(), MODEL));
  const facts = await (await openFacts()).factsOf(engine, engine.model);

  assert.equal(facts.source, 'engine');
  assert.equal(facts.parameters, MODEL_PARAMETERS);
  assert.equal(facts.bits_per_weight, 32);
  assert.deepEqual(facts.missing, ['file_bytes', 'architecture', 'declared_name', 'base_model', 'license', 'modified', 'fingerprint']);
});

test('a model MLX serves is read from the Hugging Face cache', { timeout: TIMEOUT_MS, skip: !ON_APPLE_SILICON && 'MLX runs only on Apple Silicon' }, async t => {
  const engine = await ENGINES.mlx(t);
  const facts = await (await openFacts()).factsOf(engine, engine.model);

  assert.equal(facts.source, 'hf-cache');
  assert.equal(facts.parameters, SMOLLM_PARAMETERS);
  assert.ok(facts.bits_per_weight > 4 && facts.bits_per_weight < 5, String(facts.bits_per_weight));
  assert.equal(facts.architecture, 'llama');
  assert.equal(facts.fingerprint.kind, 'hf-commit');
  assertWellFormed(facts);
});

test('Ollama repeats what the GGUF file it holds declares', { timeout: TIMEOUT_MS, skip: !OLLAMA && 'set SIDECAR_TEST_OLLAMA to the address of an Ollama that holds smollm:135m' }, async () => {
  const facts = await (await openFacts()).factsOf({ url: `${OLLAMA}/v1` }, OLLAMA_MODEL);

  assert.equal(facts.source, 'ollama');
  assert.equal(facts.parameters, SMOLLM_PARAMETERS);
  assert.ok(facts.bits_per_weight > 4 && facts.bits_per_weight < 8, String(facts.bits_per_weight));
  assert.equal(facts.architecture, 'llama');
  assert.deepEqual(facts.license, { id: 'apache-2.0', name: null, link: null });
  // The file names its parent and not how it relates to it, so it joins no group.
  assert.deepEqual(facts.base_model, { id: 'huggingfacetb/smollm-135m', relation: null });
  assert.equal(groupKey(facts), null);
  assert.equal(facts.fingerprint.kind, 'sha256');
  assert.match(facts.fingerprint.value, SHA256);
  assertWellFormed(facts);
  assert.equal((await (await openFacts()).factsOf({ url: `${OLLAMA}/v1` }, 'no-such-model')).source, null);
});
