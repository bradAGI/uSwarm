// Fetches the real models that the tests gated on an environment variable use, as pinned in
// tests/models/models.json, into a directory: `node tests/models/fetch-models.ts <directory>`. A file already
// there is kept only if its SHA-256 is the pinned one, and every download is checked against it.
// Prints NAME=path for each variable, for `env $(node tests/models/fetch-models.ts <directory>) npm test`
// or for CI's $GITHUB_ENV; progress goes to stderr.
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, readFile, rename, rm } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';

const HUB = 'https://huggingface.co';
const models = JSON.parse(await readFile(new URL('models.json', import.meta.url), 'utf8'));

if (process.argv.length !== 3) {
  console.error('usage: node tests/models/fetch-models.ts <directory>');
  process.exit(2);
}
const directory = resolve(process.argv[2]);
await mkdir(directory, { recursive: true });

async function sha256Of(path) {
  const hash = createHash('sha256');
  try {
    for await (const chunk of createReadStream(path)) hash.update(chunk);
  } catch (e) {
    if (e.code === 'ENOENT') return null;
    throw e;
  }
  return hash.digest('hex');
}

async function download({ repo, revision, file, sha256 }, path) {
  const url = `${HUB}/${repo}/resolve/${revision}/${file}`;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} answered ${response.status}`);
  const hash = createHash('sha256');
  const part = `${path}.part`;
  const hashing = new Transform({ transform(chunk, encoding, done) { hash.update(chunk); done(null, chunk); } });
  await pipeline(Readable.fromWeb(response.body as any), hashing, createWriteStream(part));
  const got = hash.digest('hex');
  if (got !== sha256) {
    await rm(part);
    throw new Error(`${url} has SHA-256 ${got}, not the pinned ${sha256}`);
  }
  await rename(part, path);
}

for (const model of models) {
  // The repository is part of the name: two repositories may hold files of the same name.
  const path = join(directory, `${model.repo.replace('/', '--')}--${model.file}`);
  if (await sha256Of(path) === model.sha256) {
    console.error(`${model.file}: present`);
  } else {
    console.error(`${model.file}: downloading ${(model.bytes / 1e6).toFixed(0)} MB from ${model.repo}`);
    await download(model, path);
  }
  console.log(`${model.env}=${path}`);
}
