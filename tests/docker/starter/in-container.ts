// Runs inside the image of tests/docker/starter/Dockerfile, where Ollama is installed and idle:
// a node starts it, downloads a starter model through it, serves that model, and takes
// Ollama down with it when it closes or is told to end. See starter.test.ts.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { createInterface } from 'node:readline';

import { sseEvents } from '../../../src/shared/protocol/sse-events.ts';
import { startApp } from '../../../src/server/app.ts';
import { OLLAMA_URL } from '../../../src/server/engines/engine-detection.ts';
import { STARTER_MODELS } from '../../../src/server/engines/starter-data.ts';
import { ROOT, request, scratchDir } from '../../support/helpers.ts';

const ALONE = { nostr_relays: [], iroh_relays: [] };
const OLLAMA_PROGRAM = '/usr/bin/ollama';
const [MODEL] = STARTER_MODELS;
const ollamaVersion = () => fetch(`${new URL(OLLAMA_URL).origin}/api/version`);
const assertOllamaGone = () => assert.rejects(ollamaVersion(), (error: any) => error.cause?.code === 'ECONNREFUSED');

// Every event of a download, read to the end of the stream.
async function pull(node, model) {
  const response = await fetch(`${node.url}/api/starter/pull`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model, share: true }),
  });
  assert.equal(response.status, 200);
  return (Array as any).fromAsync(sseEvents(response.body));
}

async function nodeStartsOllamaAndServesAStarterModel() {
  const dataDir = await scratchDir();
  const node = await startApp({ dataDir, port: 0, settings: ALONE });
  const idle = (await request(node, 'GET', '/api/starter')).body;
  assert.deepEqual([idle.ollama.path, idle.ollama.running, idle.ollama.started_here], [OLLAMA_PROGRAM, false, false]);
  await assertOllamaGone();

  const started = await request(node, 'POST', '/api/starter/start', {});
  assert.equal(started.status, 200, JSON.stringify(started.body));
  assert.deepEqual([started.body.ollama.running, started.body.ollama.started_here], [true, true]);
  assert.equal(started.body.ollama.version, (await (await ollamaVersion()).json()).version);
  // Never a second copy.
  assert.equal((await request(node, 'POST', '/api/starter/start', {})).status, 409);

  const events = await pull(node, MODEL.name);
  const progress = events.slice(0, -1);
  assert.deepEqual(events.at(-1), { outcome: 'ready' });
  assert.ok(progress.length > 1 && progress.every(event => event.model === MODEL.name));
  const completed = progress.map(event => event.completed);
  assert.ok(completed.some(bytes => bytes > 0 && bytes < MODEL.size_bytes), 'progress was reported while the download ran');
  // The size the page shows before the download is the size the registry delivers.
  assert.deepEqual([progress.at(-1).completed, progress.at(-1).total], [MODEL.size_bytes, MODEL.size_bytes]);

  // The engine was added without anyone typing its address, and its model is listed.
  const stored = JSON.parse(await readFile(join(dataDir, 'settings.json'), 'utf8'));
  // The download asked for the model to be shared, which is the one way a starter model reaches peers.
  assert.deepEqual([stored.engines, stored.shared_models], [[OLLAMA_URL], [MODEL.name]]);
  const [engine] = node.sidecar.state().engines;
  assert.deepEqual([engine.url, engine.error, engine.models.map(model => [model.name, model.share_requested])], [OLLAMA_URL, null, [[MODEL.name, true]]]);
  const after = (await request(node, 'GET', '/api/starter')).body;
  assert.deepEqual([after.pull, after.models.find(model => model.name === MODEL.name).pulled], [null, true]);

  await node.close();
  await assertOllamaGone();
}

// The node as the launcher and the service run it: ended with a signal, it stops the Ollama it started.
async function signaledNodeStopsItsOllama() {
  const child = spawn('node', [join(ROOT, 'src/server/cli.ts'), '--port', '0', '--data-dir', await scratchDir(), '--nostr-relays', '', '--iroh-relays', ''],
    { stdio: ['ignore', 'pipe', 'inherit'] });
  const lines = createInterface({ input: child.stdout });
  const [first] = await once(lines, 'line');
  lines.on('line', () => {});
  const node = { url: JSON.parse(first).url };
  assert.equal((await request(node, 'POST', '/api/starter/start', {})).status, 200);
  assert.equal((await ollamaVersion()).status, 200);

  child.kill('SIGTERM');
  const [code] = await once(child, 'exit');
  assert.equal(code, 0);
  await assertOllamaGone();
}

await nodeStartsOllamaAndServesAStarterModel();
await signaledNodeStopsItsOllama();
console.log('ok');
