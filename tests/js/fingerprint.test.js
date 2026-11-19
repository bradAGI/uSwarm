// Real engines and real files: what a fingerprint is checked against is always computed here, another way.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { appendFile, copyFile, mkdir, readFile, readdir, stat, unlink, utimes } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, join, relative } from 'node:path';
import { promisify } from 'node:util';

import { FINGERPRINT_KINDS, huggingFaceFingerprint } from '../../lib/standard-copy.js';
import { Engine } from '../../server/engines.js';
import { Fingerprinter } from '../../server/fingerprint.js';
import { ENGINES, MLX_MODEL, MODEL, ON_APPLE_SILICON, freePort, scratchDir, startNode, startUntil } from './helpers.js';

const TIMEOUT_MS = 300_000;
const ALONE = { nostr_relays: [], iroh_relays: [] };
const run = promisify(execFile);

const sha256 = data => createHash('sha256').update(data).digest('hex');
const sha256OfFile = async path => sha256(await readFile(path));
const readJson = async path => JSON.parse(await readFile(path, 'utf8'));
const fileOf = value => ({ kind: FINGERPRINT_KINDS.FILE, value });

// Asks until every file being hashed is done, waiting on the fingerprinter's own signal in between.
async function whenHashed(fingerprinter, url, names) {
  let found = await fingerprinter.fingerprints(url, names);
  while (fingerprinter.progress().length) {
    await once(fingerprinter, 'changed');
    found = await fingerprinter.fingerprints(url, names);
  }
  return found;
}

async function scratchModel() {
  const path = join(await scratchDir(), 'model.gguf');
  await copyFile(MODEL, path);
  return path;
}

test('a llama-server model is fingerprinted by the hash of its file, kept until the file changes', { timeout: TIMEOUT_MS }, async t => {
  const path = await scratchModel();
  const engine = await ENGINES['llama-server'](t, path);
  const dataDir = await scratchDir();
  const fingerprinter = await Fingerprinter.open(dataDir);
  const names = (await new Engine(engine.url).models()).map(model => model.name);
  assert.deepEqual(names, [path]);

  // The first answer does not wait for the file to be read; it says the hash is on its way.
  assert.deepEqual([...await fingerprinter.fingerprints(engine.url, names)], [[path, null]]);
  const { size, mtimeMs } = await stat(path);
  assert.deepEqual(fingerprinter.progress().map(job => [job.path, job.size_bytes]), [[path, size]]);

  const original = await sha256OfFile(MODEL);
  assert.deepEqual([...await whenHashed(fingerprinter, engine.url, names)], [[path, fileOf(original)]]);
  assert.deepEqual(fingerprinter.progress(), []);
  assert.deepEqual(await readJson(join(dataDir, 'fingerprints.json')), { [path]: { size, mtime_ms: mtimeMs, sha256: original } });

  // A node that restarts reads the saved hash: it has the answer at once, with nothing left to hash.
  const restarted = await Fingerprinter.open(dataDir);
  assert.deepEqual([...await restarted.fingerprints(`${engine.url}/`, [...names, 'not-served'])], [[path, fileOf(original)], ['not-served', null]]);
  assert.deepEqual(restarted.progress(), []);

  await appendFile(path, 'more');
  assert.deepEqual([...await restarted.fingerprints(engine.url, names)], [[path, null]]);
  const changed = await sha256OfFile(path);
  assert.notEqual(changed, original);
  assert.deepEqual([...await whenHashed(restarted, engine.url, names)], [[path, fileOf(changed)]]);

  // The same size at another time may be another file.
  await utimes(path, new Date(), new Date(mtimeMs + 60_000));
  assert.deepEqual([...await restarted.fingerprints(engine.url, names)], [[path, null]]);
  assert.deepEqual([...await whenHashed(restarted, engine.url, names)], [[path, fileOf(changed)]]);
  assert.equal((await readJson(join(dataDir, 'fingerprints.json')))[path].sha256, changed);
});

test('a model llama-server was given by a relative path has no fingerprint', { timeout: TIMEOUT_MS }, async t => {
  // The file exists under this process's working directory too, and still must not be taken for the engine's.
  const engine = await ENGINES['llama-server'](t, relative(process.cwd(), MODEL));
  const fingerprinter = await Fingerprinter.open(await scratchDir());
  assert.deepEqual([...await fingerprinter.fingerprints(engine.url, [engine.model])], [[engine.model, null]]);
  assert.deepEqual(fingerprinter.progress(), []);
});

test('each model of a llama-server router is fingerprinted from its own file', { timeout: TIMEOUT_MS }, async t => {
  const path = await scratchModel();
  const port = await freePort();
  await startUntil(t, 'llama-server', ['--models-dir', dirname(path), '--host', '127.0.0.1', '--port', String(port)], 'stderr', 'listening on');
  const url = `http://127.0.0.1:${port}/v1`;
  const names = (await new Engine(url).models()).map(model => model.name);
  assert.equal(names.length, 1);
  const fingerprinter = await Fingerprinter.open(await scratchDir());
  assert.deepEqual([...await whenHashed(fingerprinter, url, names)], [[names[0], fileOf(await sha256OfFile(MODEL))]]);
});

test('a split model is fingerprinted from all of its parts', { timeout: TIMEOUT_MS }, async t => {
  const dir = await scratchDir();
  await run('llama-gguf-split', ['--split-max-tensors', '20', MODEL, join(dir, 'tiny')]);
  const parts = (await readdir(dir)).sort().map(name => join(dir, name));
  assert.ok(parts.length > 1);
  const engine = await ENGINES['llama-server'](t, parts[0]);
  const fingerprinter = await Fingerprinter.open(await scratchDir());
  const expected = sha256((await Promise.all(parts.map(sha256OfFile))).join('\n'));
  assert.deepEqual([...await whenHashed(fingerprinter, engine.url, [engine.model])], [[engine.model, { kind: FINGERPRINT_KINDS.SPLIT_FILE, value: expected }]]);

  // With a part gone the rest no longer identify the model.
  await unlink(parts.at(-1));
  const afterLoss = await Fingerprinter.open(await scratchDir());
  assert.deepEqual([...await whenHashed(afterLoss, engine.url, [engine.model])], [[engine.model, null]]);
});

test('an MLX model is fingerprinted by the revision the Hugging Face cache holds', { timeout: TIMEOUT_MS, skip: !ON_APPLE_SILICON && 'MLX runs only on Apple Silicon' }, async t => {
  const engine = await ENGINES.mlx(t);
  const hub = process.env.HF_HUB_CACHE ?? join(process.env.HF_HOME ?? join(homedir(), '.cache', 'huggingface'), 'hub');
  const revision = (await readFile(join(hub, `models--${MLX_MODEL.replace('/', '--')}`, 'refs', 'main'), 'utf8')).trim();
  const expected = [[MLX_MODEL, huggingFaceFingerprint(MLX_MODEL, revision)], ['org/never-downloaded', null]];
  const names = expected.map(([name]) => name);
  const empty = await scratchDir();

  const fingerprinter = await Fingerprinter.open(await scratchDir());
  assert.deepEqual([...await fingerprinter.fingerprints(engine.url, names)], expected);
  assert.deepEqual(fingerprinter.progress(), []);

  // The cache is found the way huggingface_hub finds it: HF_HUB_CACHE first, then HF_HOME.
  const withEnv = async env => [...await (await Fingerprinter.open(await scratchDir(), env)).fingerprints(engine.url, names)];
  assert.deepEqual(await withEnv({ HF_HUB_CACHE: hub, HF_HOME: empty }), expected);
  assert.deepEqual(await withEnv({ HF_HOME: dirname(hub) }), expected);
  assert.deepEqual(await withEnv({ HF_HUB_CACHE: empty, HF_HOME: dirname(hub) }), names.map(name => [name, null]));

  // Another server that lists the same repo under an owner keeps its own files, whatever this machine has cached.
  const node = await startNode(t, { ...ALONE, engines: [engine.url] });
  assert.ok((await new Engine(`${node.url}/v1`).models()).some(model => model.name === MLX_MODEL));
  assert.deepEqual([...await fingerprinter.fingerprints(`${node.url}/v1`, [MLX_MODEL])], [[MLX_MODEL, null]]);

  // A ref that points at a snapshot that is not there names nothing this machine holds.
  const dangling = join(empty, `models--${MLX_MODEL.replace('/', '--')}`, 'refs');
  await mkdir(dangling, { recursive: true });
  await copyFile(join(hub, `models--${MLX_MODEL.replace('/', '--')}`, 'refs', 'main'), join(dangling, 'main'));
  assert.deepEqual(await withEnv({ HF_HUB_CACHE: empty }), names.map(name => [name, null]));
});

test('an engine with nothing to fingerprint by, an unreachable one and a remote one all yield none', { timeout: TIMEOUT_MS }, async t => {
  const engine = await ENGINES['llama-server'](t);
  // A Sidecar node answers the OpenAI API and nothing an engine would be recognized by.
  const node = await startNode(t, { ...ALONE, engines: [engine.url] });
  const fingerprinter = await Fingerprinter.open(await scratchDir());
  const none = [[engine.model, null]];
  assert.deepEqual((await new Engine(`${node.url}/v1`).models()).map(model => model.name), [engine.model]);
  assert.deepEqual([...await fingerprinter.fingerprints(`${node.url}/v1`, [engine.model])], none);
  assert.deepEqual([...await fingerprinter.fingerprints(`http://127.0.0.1:${await freePort()}/v1`, [engine.model])], none);
  // Only a loopback address is taken for this machine: the same engine, with a file that could be read,
  // reached through the any-address is treated as one whose files are elsewhere.
  const anyAddress = engine.url.replace('127.0.0.1', '0.0.0.0');
  assert.deepEqual((await new Engine(anyAddress).models()).map(model => model.name), [engine.model]);
  assert.deepEqual([...await fingerprinter.fingerprints(anyAddress, [engine.model])], none);
  // Without the /v1 suffix there is no telling where the engine's own endpoints are.
  assert.deepEqual([...await fingerprinter.fingerprints(engine.url.replace(/\/v1$/, ''), [engine.model])], none);
  assert.deepEqual(fingerprinter.progress(), []);
});
