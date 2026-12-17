// store/selectors.ts: what the Models list draws and what Chat can talk to, from the node's state.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// The store reads the page's saved views as it loads: an empty browser store.
Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: { getItem: () => null, setItem: () => {}, removeItem: () => {} } });
const { buildAllModels, buildModelRows, chatListings, chatModels, chatTargets, chatTargetOf, copiesOf, rowKey } = await pageModule('store/selectors.ts');

const CHATS = { chat: true, completions: true, embeddings: false, tools: false, images: false };
const EMBEDS = { chat: false, completions: false, embeddings: true, tools: false, images: false };
const engineModel = (model_id, name, capabilities = CHATS) => ({ model_id, name, capabilities, facts: { format: 'gguf', file_bytes: 1 } });

// A node holding two models on an engine and a file no engine serves, while peers offer two more
// and a swarm seeds one; `q4` and `q8` are two copies of one repository.
const NODE = {
  engines: [{ url: 'http://127.0.0.1:8080/v1', cluster: false, models: [engineModel('q4', 'Qwen3-4B Q4'), engineModel('emb', 'nomic-embed', EMBEDS)] }],
  seeded_models: [{ model_id: 'disk', name: 'on-disk.gguf', facts: { format: 'gguf' } }],
  network_models: [
    { model_id: 'q8', name: 'Qwen3-4B Q8', peers: 2, capabilities: ['chat'] },
    { model_id: 'llama', name: 'Llama', peers: 1, capabilities: ['chat'] },
  ],
  swarm_models: [{ model_id: 'seed', name: 'seeded', seeders: 3 }, { model_id: 'llama', name: 'Llama', seeders: 1 }],
  local_listings: [
    { listing_id: 'qwen/qwen3-4b', name: 'Qwen3-4B', copies: [{ model_id: 'q4' }], price_range: null, providers: 0 },
    { listing_id: 'emb', name: 'nomic-embed', copies: [{ model_id: 'emb' }], price_range: null, providers: 0 },
  ],
  network_listings: [
    { listing_id: 'qwen/qwen3-4b', name: 'Qwen3-4B', copies: [{ model_id: 'q8' }], price_range: { low: 1, high: 2 }, best_tokens_per_second: 40, providers: 2 },
    { listing_id: 'llama', name: 'Llama', copies: [{ model_id: 'llama' }], price_range: null, best_tokens_per_second: 10, providers: 1 },
  ],
};

test('every model is listed once: what an engine here serves, then files on disk, then peers\' and swarms\'', () => {
  const models = buildAllModels(NODE);
  assert.deepEqual(models.map(m => [m.model_id, m.local, m.source]), [
    ['q4', true, 'http://127.0.0.1:8080/v1'],
    ['emb', true, 'http://127.0.0.1:8080/v1'],
    ['disk', true, 'models_dir'],
    ['q8', false, '2 peers'],
    ['llama', false, '1 peer'],
    ['seed', false, 'swarm'],
  ]);
  // A file on disk no engine serves has no price and no peers; a model only seeded has its seeders.
  assert.deepEqual([models[2].seeded_only, models[2].price, models[2].peers], [true, { input: 0, output: 0 }, 0]);
  assert.deepEqual([models[5].swarm_only, models[5].peers], [true, 3]);
  // An engine's facts are read onto the model.
  assert.equal(models[0].format, 'gguf');
});

test('a file on disk that peers also serve is had through them, since no engine here can answer it', () => {
  const node = { ...NODE, network_models: [...NODE.network_models, { model_id: 'disk', name: 'on-disk.gguf', peers: 4, capabilities: ['chat'] }] };
  const disk = buildAllModels(node).find(m => m.model_id === 'disk');
  assert.deepEqual([disk.local, disk.source], [false, '4 peers']);
});

test('the Models list has a row per listing, of its copy alone or of all its copies, and rows for files and swarms', () => {
  const models = buildAllModels(NODE);
  const rows = buildModelRows(NODE, models);
  assert.deepEqual(rows.map(rowKey), ['q4', 'emb', 'disk', 'q8', 'llama', 'seed']);
  // A network row carries its listing's best speed; a local one never does.
  assert.deepEqual([rows[0].best_tokens_per_second, rows[3].best_tokens_per_second], [null, 40]);
  // Two copies in one listing are one row that opens to them.
  const twoCopies = { ...NODE, local_listings: [{ listing_id: 'qwen/qwen3-4b', name: 'Qwen3-4B', copies: [{ model_id: 'q4' }, { model_id: 'emb' }], price_range: null }] };
  const [row] = buildModelRows(twoCopies, models);
  assert.equal(rowKey(row), 'local qwen/qwen3-4b');
  assert.deepEqual(copiesOf(row).map(m => m.model_id), ['q4', 'emb']);
  assert.equal(chatTargetOf(row), 'qwen/qwen3-4b');
  assert.equal(chatTargetOf(rows[0]), 'q4');
  assert.deepEqual(copiesOf(rows[0]).map(m => m.model_id), ['q4']);
});

test('chat is had with models that chat, and with a listing whose copies here and on the network together are more than one', () => {
  const models = buildAllModels(NODE);
  const state = { node: NODE, models, rows: buildModelRows(NODE, models) };
  // The embedding model does not chat, nor does a model only seeded, which can be downloaded but
  // answers nothing; a model whose capabilities are not known yet (the file on disk) is offered.
  assert.deepEqual(chatModels(state).map(m => m.model_id), ['q4', 'disk', 'q8', 'llama']);
  const [listing] = chatListings(state);
  assert.deepEqual({ ...listing, copies: listing.copies.map(m => m.model_id) }, { model_id: 'qwen/qwen3-4b', name: 'Qwen3-4B', listing: true, local: true, copies: ['q4', 'q8'], providers: 2 });
  // Exact models come first, so a conversation with none chosen gets one.
  assert.deepEqual(chatTargets(state).map(target => target.model_id), ['q4', 'disk', 'q8', 'llama', 'qwen/qwen3-4b']);
});
