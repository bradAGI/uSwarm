// A real Ollama in a throwaway Docker container. It downloads the image and a model, so it runs only when asked:
//   SIDECAR_OLLAMA_DOCKER=1 node --test tests/js/fingerprint-ollama.test.js
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { promisify } from 'node:util';

import { FINGERPRINT_KINDS } from '../../lib/standard-copy.js';
import { Engine } from '../../server/engines.js';
import { Fingerprinter } from '../../server/fingerprint.js';
import { freePort, scratchDir, startUntil } from './helpers.js';

const TIMEOUT_MS = 900_000;
const IMAGE = 'ollama/ollama';
// The smallest chat model in Ollama's library, about 90 MB.
const LIBRARY_MODEL = 'smollm';
const TAG = '135m';
const NAME = `${LIBRARY_MODEL}:${TAG}`;
const MANIFEST_URL = `https://registry.ollama.ai/v2/library/${LIBRARY_MODEL}/manifests/${TAG}`;
const MANIFEST_TYPE = 'application/vnd.docker.distribution.manifest.v2+json';
const run = promisify(execFile);

test('an Ollama model is fingerprinted by the digest of the manifest its registry publishes', {
  timeout: TIMEOUT_MS, skip: !process.env.SIDECAR_OLLAMA_DOCKER && 'set SIDECAR_OLLAMA_DOCKER=1 to run Ollama in Docker',
}, async t => {
  const port = await freePort();
  const container = `sidecar-test-ollama-${port}`;
  // Stopping the foreground client stops the container, and --rm then removes it.
  await startUntil(t, 'docker', ['run', '--rm', '--name', container, '-p', `127.0.0.1:${port}:11434`, IMAGE], 'stderr', 'Listening on');
  await run('docker', ['exec', container, 'ollama', 'pull', NAME]);

  const url = `http://127.0.0.1:${port}/v1`;
  const names = (await new Engine(url).models()).map(model => model.name);
  assert.deepEqual(names, [NAME]);
  const fingerprinter = await Fingerprinter.open(await scratchDir());
  const found = await fingerprinter.fingerprints(url, [...names, 'never-pulled:latest']);

  const manifest = await fetch(MANIFEST_URL, { headers: { Accept: MANIFEST_TYPE } });
  assert.equal(manifest.status, 200);
  const published = createHash('sha256').update(Buffer.from(await manifest.arrayBuffer())).digest('hex');
  assert.deepEqual([...found], [[NAME, { kind: FINGERPRINT_KINDS.OLLAMA, value: published }], ['never-pulled:latest', null]]);
  assert.deepEqual(fingerprinter.progress(), []);
});
