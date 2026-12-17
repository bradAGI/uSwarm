// How the network's models are worked out from peers' catalogs: what is said of reasoning and sampling.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { basename, join } from 'node:path';

import { networkModels } from '../../../src/server/network/network-catalog.ts';
import { NO_OBSERVATIONS } from '../../../src/shared/economy/provider-score.ts';
import { parseMessage } from '../../../src/shared/protocol/protocol.ts';
import type { PeerMessage } from '../../../src/shared/protocol/protocol.ts';
import { SAMPLING_PARAMETERS } from '../../../src/shared/protocol/inference-request.ts';
import { ENGINES, MODEL, joinAsPeer, pinned, rewrittenGguf, scratchDir, startNode, startRelay, stateWhen } from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';

const MODEL_ID = 'a'.repeat(64);
const HERE = {
  accounting: { answered: () => 0, account: () => ({ standing: 0 }) },
  memory: { observations: () => NO_OBSERVATIONS },
  spotChecks: { of: () => null },
};

// A peer's session holding the one catalog entry it sent, read as a node reads it off the wire.
const session = (peer, entry) => ({
  remotePeerId: peer,
  nickname: peer,
  models: (parseMessage(JSON.stringify({ type: 'catalog', models: [{ model_id: MODEL_ID, name: 'm', price: { input: 1, output: 4 }, ...entry }] })) as PeerMessage<'catalog'>).models,
});

test('a network model honors the sampling every provider honors, and reasons if any provider says it does', () => {
  const llama = session('p1', { capabilities: ['chat', 'thinking'], sampling: ['temperature', 'top_p', 'frequency_penalty', 'presence_penalty', 'seed', 'stop'] });
  const pool = session('p2', { capabilities: ['chat'], sampling: ['temperature', 'top_p', 'seed'] });
  // A node too old to say what its engine honors, or whether the model reasons.
  const older = session('p3', { capabilities: ['chat'] });

  const [both] = networkModels([llama, pool], HERE);
  assert.deepEqual([both.sampling, both.capabilities], [['temperature', 'top_p', 'seed'], ['chat', 'thinking']]);
  const [withOlder] = networkModels([llama, pool, older], HERE);
  assert.deepEqual(withOlder.sampling, []);
  const [alone] = networkModels([older], HERE);
  assert.deepEqual([alone.sampling, alone.capabilities], [[], ['chat']]);
});

// A chat template that reads the switch a thinking model's template reads (`enable_thinking`),
// as Qwen3's does; llama-server shows it at /props, and that is how a node learns the model reasons.
const THINKING_TEMPLATE = "{% for message in messages %}{{ message['content'] }}{% endfor %}{% if enable_thinking is defined and not enable_thinking %}{% endif %}";

test('a provider tells peers the sampling its llama-server honors and which model reasons, and the asker shows the same', { skip: await absent('llama-server'), timeout: 120_000 }, async t => {
  const thinkingFile = await rewrittenGguf(MODEL, join(await scratchDir(), 'thinking.gguf'), { 'tokenizer.chat_template': THINKING_TEMPLATE });
  const [plain, thinking, relay] = await Promise.all([ENGINES['llama-server'](t), ENGINES['llama-server'](t, thinkingFile), startRelay(t)]);
  const names = [plain.model, thinking.model];
  const provider = await startNode(t, { ...pinned(relay), engines: [plain.url, thinking.url], shared_models: names, public_override: names });
  const local = Object.fromEntries(provider.facade.state().engines.flatMap(engine => engine.models).map(model => [model.name, model]));
  // What the provider read of its own two models: llama-server honors every sampling field, and
  // only the model whose template has a thinking switch reasons.
  assert.deepEqual(names.map(name => [local[name].sampling, local[name].thinking, local[name].shared]), [[SAMPLING_PARAMETERS, false, true], [SAMPLING_PARAMETERS, true, true]]);
  const [plainId, thinkingId] = names.map(name => local[name].model_id);
  const served = Object.keys(local[plain.model].capabilities).filter(capability => local[plain.model].capabilities[capability] && capability !== 'thinking');
  assert.ok(served.includes('chat'), JSON.stringify(local[plain.model].capabilities));

  // What it sends a peer, as that peer reads it off the wire.
  const listener = await joinAsPeer(t, relay.url);
  const catalog = () => listener.inbox.findLast(message => message.type === 'catalog');
  await listener.until(() => catalog()?.models.length === 2);
  const sent = Object.fromEntries(catalog().models.map(entry => [entry.model_id, entry]));
  assert.deepEqual([sent[plainId].sampling, sent[thinkingId].sampling], [SAMPLING_PARAMETERS, SAMPLING_PARAMETERS]);
  assert.deepEqual(sent[plainId].capabilities, served);
  assert.deepEqual(sent[thinkingId].capabilities, [...served, 'thinking']);

  // A real node asking shows each network model as the provider said it.
  const asker = await startNode(t, pinned(relay));
  const seen = await stateWhen(asker, state => state.network_models.length === 2);
  const shown = Object.fromEntries(seen.network_models.map(model => [model.model_id, model]));
  assert.deepEqual([plainId, thinkingId].map(id => [shown[id].name, shown[id].sampling, shown[id].capabilities]), [
    [basename(plain.model), SAMPLING_PARAMETERS, served],
    [basename(thinking.model), SAMPLING_PARAMETERS, [...served, 'thinking']],
  ]);
});
