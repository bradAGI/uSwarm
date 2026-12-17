// store/store.ts and store/actions/node.ts: how the page's state changes and who is told.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// The store reads the page's saved views as it loads: an empty browser store.
Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: { getItem: () => null, setItem: () => {}, removeItem: () => {} } });
const { getState, subscribe, update } = await pageModule('store/store.ts');
const { receiveNodeState, sendRequest } = await pageModule('store/actions/node.ts');

test('an update merges its patch, or the patch a function of the state makes, and tells every listener once', () => {
  const told = [];
  const stop = subscribe((state, patch) => told.push([state.welcomeStep, patch]));
  try {
    assert.deepEqual(update({ welcomeStep: 2 }), { welcomeStep: 2 });
    assert.equal(getState().welcomeStep, 2);
    update(state => ({ welcomeStep: state.welcomeStep + 1 }));
    assert.deepEqual(told, [[2, { welcomeStep: 2 }], [3, { welcomeStep: 3 }]]);
  } finally {
    stop();
  }
  // A listener that stopped listening is told nothing more.
  update({ welcomeStep: 1 });
  assert.equal(told.length, 2);
});

const NODE = {
  peer_id: 'self',
  engines: [{ url: 'http://127.0.0.1:8080/v1', error: null, models: [{ model_id: 'm1', name: 'tiny', capabilities: null, facts: {}, share_requested: false, shareable: true, license: { sharing: 'allowed' } }] }],
  groups: [],
  seeded_models: [],
  network_models: [],
  network_listings: [],
  local_listings: [{ listing_id: 'tiny', name: 'tiny', copies: [{ model_id: 'm1' }], price_range: null }],
};

test('a state from the node is stored with everything worked out from it, in one update', () => {
  const patches = [];
  const stop = subscribe((_state, patch) => patches.push(Object.keys(patch).sort()));
  try {
    receiveNodeState(NODE);
  } finally {
    stop();
  }
  assert.deepEqual(patches, [['attention', 'catalog', 'models', 'node', 'rows']]);
  const state = getState();
  assert.equal(state.node, NODE);
  assert.deepEqual(state.models.map(m => [m.model_id, m.local]), [['m1', true]]);
  assert.deepEqual(state.rows.map(row => row.model_id), ['m1']);
  assert.deepEqual([state.attention.count, state.catalog], [0, []]);
});

test("a request is stored as the node's state only when its answer is one", async () => {
  receiveNodeState(NODE);
  const before = getState().node;
  const answer = await sendRequest(async () => ({ ok: true }));
  assert.deepEqual(answer, { ok: true });
  assert.equal(getState().node, before, 'an answer that is not a state leaves the state alone');
  const next = { ...NODE, engines: [] };
  assert.equal(await sendRequest(async () => next), next);
  assert.equal(getState().node, next);
});
