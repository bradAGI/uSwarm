// Whether a model is loaded in its engine's memory, as real engines report it, and how an
// asking node uses that word from its peers.
//
// The Ollama test runs a real Ollama in a throwaway Docker container and downloads a
// model into it, so it runs only when asked:
//   USWARM_OLLAMA_DOCKER=1 node --test tests/server/engines/loaded.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { once } from 'node:events';
import { copyFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';
import { promisify } from 'node:util';

import { Engine } from '../../../src/server/engines/engine.ts';
import { loadedModels } from '../../../src/server/engines/engine-registry.ts';
import { ALONE, CHAT, ENGINES, MODEL, MODEL_ID, chatRequest, freePort, request, scratchDir, sharing, startLlamaRouter, startNode, startRelay, startUntil, stateWhen } from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';

const TIMEOUT_MS = 300_000;
const OLLAMA_TIMEOUT_MS = 900_000;
const OLLAMA_IMAGE = 'ollama/ollama';
// The smallest chat model in Ollama's library, about 90 MB.
const OLLAMA_MODEL = 'smollm:135m';
const run = promisify(execFile);

const loadedHere = state => state.engines[0].models[0].loaded;
const offersOf = state => state.network_models.find(model => model.model_id === MODEL_ID)?.offers ?? [];

test('llama-server reports its model loaded, a router reports a model it unloaded, and an asker picks the warm one of two equal providers', { timeout: TIMEOUT_MS, skip: await absent('llama-server') }, async t => {
  const relay = await startRelay(t);
  // Prices pinned, so the two providers ask the same and only being loaded tells them apart.
  const swarm = { ...ALONE, nostr_relays: [relay.url], price_floor: 1, price_ceiling: 1 };

  // A router holding a copy of the model: the same weights, so the same model to the network.
  const modelsDir = await scratchDir();
  await copyFile(MODEL, join(modelsDir, 'stories260K.gguf'));
  const router = await startLlamaRouter(t, modelsDir);
  const coldNode = await startNode(t, { ...swarm, ...sharing(router) });
  // Asking the model whether it chats loaded it; unloaded, it is cold, which the node finds when it looks again.
  await stateWhen(coldNode, state => loadedHere(state) === true);
  await router.unload();
  assert.equal((await request(coldNode, 'POST', '/api/refresh', {})).status, 200);
  assert.equal(loadedHere(coldNode.facade.state()), false);

  // The cold provider is met first, so without its word on being loaded the asker would go to it.
  const asker = await startNode(t, swarm);
  await stateWhen(asker, state => offersOf(state).length === 1);
  assert.deepEqual(offersOf(asker.facade.state()).map(offer => offer.loaded), [false]);

  const single = await ENGINES['llama-server'](t);
  const warmNode = await startNode(t, { ...swarm, ...sharing(single) });
  await stateWhen(warmNode, state => loadedHere(state) === true);
  const seen = await stateWhen(asker, state => offersOf(state).length === 2);
  const loadedBy = Object.fromEntries(offersOf(seen).map(offer => [offer.peer_id, offer.loaded]));
  assert.deepEqual(loadedBy, { [coldNode.facade.peerId]: false, [warmNode.facade.peerId]: true });
  assert.deepEqual(...(offersOf(seen).map(offer => offer.price) as [unknown, unknown]));

  const reply = await request(asker, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'p2p' });
  assert.equal(reply.status, 200, JSON.stringify(reply.body));
  assert.equal(reply.body.uswarm.peer, warmNode.facade.peerId);
});

// A server that lists one model, under `ownedBy`, and counts the times it was asked for the list.
// `asked(times)` resolves once it has been asked that many times in all.
async function startLister(t, ownedBy) {
  let count = 0;
  const server = createServer((req, res) => {
    const found = req.url === '/v1/models';
    res.writeHead(found ? 200 : 404, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify(found ? { data: [{ id: ownedBy, owned_by: ownedBy }] } : {}));
    if (found) {
      count += 1;
      server.emit('listed');
    }
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => {
    server.close();
    server.closeAllConnections();
  });
  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`,
    count: () => count,
    async asked(times) {
      while (count < times) await once(server, 'listed');
    },
  };
}

test('an engine that does not say what is loaded is told apart from one that cannot be reached', async t => {
  const silent = await startLister(t, 'radiance');
  assert.deepEqual(await loadedModels(silent.url), new Map());
  assert.equal(await loadedModels(`http://127.0.0.1:${await freePort()}/v1`), null);
});

test('an engine that does not say what is loaded is left to sleep between listings, while one that does is asked again and again', { timeout: TIMEOUT_MS }, async t => {
  const silent = await startLister(t, 'radiance');
  const telling = await startLister(t, 'llamacpp');
  const node = await startNode(t, { ...ALONE, engines: [silent.url, telling.url] }, undefined, { loadedCheckMs: 20 });
  // Listing the engines asked both. One check asks them side by side, so one already under way may
  // still end: it has once the telling engine has been asked twice more, so the count is read then.
  await telling.asked(telling.count() + 2);
  await telling.asked(telling.count() + 2);
  const atRest = silent.count();
  await telling.asked(telling.count() + 5);
  assert.equal(silent.count(), atRest);

  // Listing the engines again asks it again.
  assert.equal((await request(node, 'POST', '/api/refresh', {})).status, 200);
  assert.ok(silent.count() > atRest);
});

test('Ollama says which models it holds in memory: none until one is asked, then that one', {
  timeout: OLLAMA_TIMEOUT_MS, skip: !process.env.USWARM_OLLAMA_DOCKER && 'set USWARM_OLLAMA_DOCKER=1 to run Ollama in Docker',
}, async t => {
  const port = await freePort();
  const container = `uswarm-test-ollama-${port}`;
  // Stopping the foreground client stops the container, and --rm then removes it.
  await startUntil(t, 'docker', ['run', '--rm', '--name', container, '-p', `127.0.0.1:${port}:11434`, OLLAMA_IMAGE], 'stderr', 'Listening on');
  await run('docker', ['exec', container, 'ollama', 'pull', OLLAMA_MODEL]);
  const url = `http://127.0.0.1:${port}/v1`;
  assert.deepEqual(await loadedModels(url), new Map([[OLLAMA_MODEL, false]]));
  // Only the load matters here, not what the model says.
  await new Engine(url).infer(OLLAMA_MODEL, chatRequest(2), { onDelta: () => {} });
  assert.deepEqual(await loadedModels(url), new Map([[OLLAMA_MODEL, true]]));
});
