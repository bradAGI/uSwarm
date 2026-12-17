// How the network's models are worked out from peers' catalogs: what is said of reasoning and sampling.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { networkModels } from '../../../src/server/network/network-catalog.ts';
import { NO_OBSERVATIONS } from '../../../src/shared/economy/provider-score.ts';
import { parseMessage } from '../../../src/shared/protocol/protocol.ts';
import type { PeerMessage } from '../../../src/shared/protocol/protocol.ts';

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
