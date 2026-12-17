// Which software an engine is, from what it says of itself, and the sampling fields each kind honors.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';

import { engineKindOf, samplingOf } from '../../../src/server/engines/engine-kind.ts';
import { SAMPLING_PARAMETERS } from '../../../src/shared/protocol/inference-request.ts';
import { ENGINES, freePort } from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';

// A real HTTP server that answers GETs of the paths in `answers` with their JSON, and 404 to the rest.
async function startAnswering(t, answers: Record<string, unknown>) {
  const server = createServer((req, res) => {
    const found = Object.hasOwn(answers, req.url);
    res.writeHead(found ? 200 : 404, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify(found ? answers[req.url] : { error: 'not found' }));
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => {
    server.close();
    server.closeAllConnections();
  });
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
}

const listing = (...entries) => ({ '/v1/models': { object: 'list', data: entries } });

test('each kind of engine honors the sampling fields its own source reads, and an unknown one none', () => {
  for (const kind of ['llama-server', 'vllm', 'ollama', 'lm-studio', 'mlx', 'radiance'] as const) assert.deepEqual(samplingOf(kind), SAMPLING_PARAMETERS, kind);
  assert.deepEqual(samplingOf('gpu-pool'), ['temperature', 'top_p', 'seed']);
  assert.deepEqual(samplingOf(null), []);
  assert.deepEqual(SAMPLING_PARAMETERS, ['temperature', 'top_p', 'frequency_penalty', 'presence_penalty', 'seed', 'stop']);
  // Each answer is a copy: changing it changes nothing for the next engine.
  samplingOf('vllm').pop();
  assert.equal(samplingOf('vllm').length, SAMPLING_PARAMETERS.length);
});

test('an engine is known by the owner its models name, its own listing routes, or none at all', async t => {
  const kindOf = async answers => engineKindOf(await startAnswering(t, answers));
  assert.equal(await kindOf(listing({ id: 'qwen', object: 'model', owned_by: 'llamacpp' })), 'llama-server');
  assert.equal(await kindOf(listing({ id: 'Qwen/Qwen3-0.6B', object: 'model', owned_by: 'vllm', root: 'Qwen/Qwen3-0.6B' })), 'vllm');
  assert.equal(await kindOf(listing({ id: 'qwen', object: 'model', owned_by: 'radiance' })), 'radiance');
  assert.equal(await kindOf(listing({ id: 'pool', object: 'model', owned_by: 'uswarm-pipeline' })), 'gpu-pool');
  assert.equal(await kindOf(listing({ id: 'pool', object: 'model', owned_by: 'uswarm-pipeline-coop' })), 'gpu-pool');
  // Ollama names a model's namespace, and LM Studio its own owner word: their own routes tell them.
  assert.equal(await kindOf({ ...listing({ id: 'qwen3:0.6b', object: 'model', owned_by: 'library' }), '/api/tags': { models: [{ name: 'qwen3:0.6b' }] } }), 'ollama');
  assert.equal(await kindOf({ ...listing({ id: 'qwen3-0.6b', object: 'model', owned_by: 'organization_owner' }), '/api/v1/models': { models: [{ key: 'qwen3-0.6b', loaded_instances: [] }] } }), 'lm-studio');
  // mlx_lm.server names no owner at all.
  assert.equal(await kindOf(listing({ id: 'mlx-community/Qwen3-0.6B-4bit', object: 'model', created: 0 })), 'mlx');
  // Anything else is not known: another owner, owners of two kinds, no models, or no answer.
  assert.equal(await kindOf(listing({ id: 'm', object: 'model', owned_by: 'koboldcpp' })), null);
  assert.equal(await kindOf(listing({ id: 'a', owned_by: 'llamacpp' }, { id: 'b', owned_by: 'vllm' })), null);
  assert.equal(await kindOf(listing()), null);
  assert.equal(await kindOf({}), null);
  assert.equal(await engineKindOf(`http://127.0.0.1:${await freePort()}/v1`), null);
});

test('a real llama-server is known as one', { skip: await absent('llama-server') }, async t => {
  const engine = await ENGINES['llama-server'](t);
  assert.equal(await engineKindOf(engine.url), 'llama-server');
});
