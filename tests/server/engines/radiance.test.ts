// A model the radiance engine serves from a .rad container, end to end: a real HTTP engine that
// lists its model with the path of its file inside a container (tests/support/engines/keyed-engine.ts, as
// radiance lists it), a container in a folder on this machine beside the card it was published
// with, a node that maps the engine's folder to that one, and a peer that buys from it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { copyFile, realpath } from 'node:fs/promises';
import { join } from 'node:path';

import { modelIdOf } from '../../../src/server/engines/engine-registry.ts';
import { ROOT, chatRequest, pinned, publicly, scratchDir, sha256OfFile, startKeyedEngine, startNode, startRelay, stateWhen, tokenPriced } from '../../support/helpers.ts';
import { MOE_RAD, writtenRad } from '../../support/rad-file.ts';

const TIMEOUT_MS = 120_000;
const SOURCE = 'Qwen/Qwen3.8-Flash-Next';

test('a model radiance serves from a container in a mapped folder reaches peers with its card\'s license, its quantization, its context and its fingerprint', { timeout: TIMEOUT_MS }, async t => {
  const folder = await realpath(await scratchDir());
  const file = join(folder, 'flash.rad');
  await writtenRad(file, MOE_RAD);
  await copyFile(join(ROOT, 'tests/fixtures/radiance-card/README.md'), join(folder, 'README.md'));
  const [engine, relay] = await Promise.all([startKeyedEngine(t, '', 'flashnext', '', { root: '/models/flash.rad' }), startRelay(t)]);
  const fingerprint = { kind: 'sha256', value: await sha256OfFile(file) };

  // The node starts once the container has been hashed and its model asked what it can do.
  const provider = await startNode(t, { ...pinned(relay), engines: [engine.url], engine_paths: { [engine.url]: { '/models': folder } }, ...publicly(engine), ...tokenPriced(engine) });
  const [own] = provider.sidecar.state().engines[0].models;
  assert.deepEqual(
    [own.model_id, own.verified, own.facts.source, own.facts.format, own.facts.converted_from, own.facts.context_length, own.facts.quantization.label, own.license.license, own.shared],
    [modelIdOf(fingerprint), true, 'rad-file', 'rad', SOURCE, MOE_RAD.metadata.n_ctx_train, 'Mixed 4+8-bit', 'Qwen Community License 1.0', true]);
  assert.deepEqual(own.fingerprint, fingerprint);

  // A peer sees what the provider read, as its claim: the license by the id the card names, and the listing of the checkpoint it was converted from.
  const consumer = await startNode(t, pinned(relay));
  const { network_models: [offered], network_listings: [listing] } = await stateWhen(consumer, state => state.network_models.length === 1) as any;
  assert.deepEqual(
    [offered.model_id, offered.fingerprint, offered.license, offered.license_terms.license, offered.quantization, offered.context_length, offered.format, offered.converted_from],
    [own.model_id, fingerprint, 'qwen-community-1.0', 'Qwen Community License 1.0', own.facts.quantization, MOE_RAD.metadata.n_ctx_train, 'rad', SOURCE]);
  assert.equal(listing.listing_id, `hf:${SOURCE.toLowerCase()}`);
  const answer = await consumer.sidecar.infer({ model: offered.model_id, request: chatRequest(), mode: 'p2p' });
  assert.ok(answer.reply.text.length > 0);

  // Without the mapping, the path inside the container is nothing on this machine: the model is known by its name alone.
  await provider.sidecar.updateSettings({ engine_paths: {} });
  const [unread] = provider.sidecar.state().engines[0].models;
  assert.deepEqual([unread.model_id, unread.verified, unread.facts.source, unread.facts.license], [modelIdOf(null, engine.model), false, null, null]);
});
