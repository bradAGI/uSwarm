// The Activity view (src/page/views/activity/activity-view.ts) in the real page, in a headless
// Chromium: a node holding signed receipts of its dealings with two peers over two models, one peer
// connected to it over a local relay and both models served by its own engines. Narrowing to a peer
// or a model shows the totals of exactly those receipts, and a row's peer or model opens it in
// Peers or in the Library.
import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import test from 'node:test';

import { chromium, type Page } from 'playwright';

import { modelIdOf } from '../../src/server/engines/engine-registry.ts';
import { loadOrCreateIdentity } from '../../src/server/network/load-or-create-identity.ts';
import { acceptNotice, idOf, llamaServerOrStandIn, MODEL, MODEL_ID, pinned, rewrittenGguf, scratchDir, sha256OfFile, startNode, startRelay, stateWhen } from '../support/helpers.ts';
import { newIdentity, signedReceipt } from '../support/receipt-fixtures.ts';
import { absent } from '../support/requirements.ts';

// The two totals the view shows, as text: Swarm Points shared and used.
const totals = async (page: Page) => ({
  served: await page.locator('#activity-totals [data-total="served"] strong').textContent(),
  used: await page.locator('#activity-totals [data-total="used"] strong').textContent(),
});
// Waits until the totals read `expected`, and fails with what they last read if they never do.
async function totalsAre(page: Page, expected: { served: string, used: string }) {
  await page.waitForFunction(({ served, used }) => document.querySelector('#activity-totals [data-total="served"] strong')?.textContent === served
    && document.querySelector('#activity-totals [data-total="used"] strong')?.textContent === used, expected, { timeout: 10_000 }).catch(() => {});
  assert.deepEqual(await totals(page), expected);
}

test('narrowing Activity to a peer or a model shows exactly those receipts\' totals, and a row opens its peer in Peers or its model in the Library', { skip: await absent('chromium'), timeout: 180_000 }, async t => {
  const dir = await scratchDir();
  const otherFile = await rewrittenGguf(MODEL, join(dir, 'other.gguf'), { 'general.name': 'other stories' });
  const [engine, otherEngine, relay] = await Promise.all([llamaServerOrStandIn(t), llamaServerOrStandIn(t, otherFile), startRelay(t)]);

  // The owner's node and the peer that will be connected, each with its identity made ahead so
  // that receipts between them can be signed before either starts; the second peer stays away.
  const [ownerDir, friendDir] = [await scratchDir(), await scratchDir()];
  const [owner, friend, stranger] = [await loadOrCreateIdentity(join(ownerDir, 'identity.json')), await loadOrCreateIdentity(join(friendDir, 'identity.json')), await newIdentity()];
  const friendNode = await startNode(t, { ...pinned(relay), nickname: 'friend' }, friendDir);
  const otherId = modelIdOf({ kind: 'sha256', value: await sha256OfFile(otherFile) });

  // Base units each: one point is 10,000. The owner served the friend and the stranger MODEL_ID,
  // and used the other model from both.
  const now = Date.now();
  const receipts = await Promise.all([
    signedReceipt(owner, friend, { modelId: MODEL_ID, tokens: 1, price: 1200, timestamp: now }),
    signedReceipt(friend, owner, { modelId: otherId, tokens: 1, price: 300, timestamp: now }),
    signedReceipt(owner, stranger, { modelId: MODEL_ID, tokens: 1, price: 50_000, timestamp: now }),
    signedReceipt(stranger, owner, { modelId: otherId, tokens: 1, price: 7, timestamp: now }),
  ]);
  await writeFile(join(ownerDir, 'receipts.jsonl'), receipts.map(receipt => `${JSON.stringify(receipt)}\n`).join(''));
  const node = await startNode(t, { ...pinned(relay), engines: [engine.url, otherEngine.url] }, ownerDir);
  await stateWhen(node, state => state.peers.some(peer => peer.peer_id === idOf(friendNode)) && state.activity.rows.length === 4);
  assert.deepEqual(node.facade.state().engines.flatMap(listing => listing.models.map(model => model.model_id)).sort(), [MODEL_ID, otherId].sort());
  assert.equal(idOf(friendNode), friend.peerId);

  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(node.url);
  await acceptNotice(page);
  await page.locator('#nav button[data-view="credits"]').click();
  await page.locator('#activity-peer').waitFor();

  // Every peer and model: 1,200 + 50,000 shared, 300 + 7 used.
  await totalsAre(page, { served: '5.12', used: '0.0307' });
  const choices = async (id: string) => page.locator(`#${id} option`).evaluateAll(options => options.map(option => (option as HTMLOptionElement).value).filter(Boolean).sort());
  assert.deepEqual(await choices('activity-peer'), [friend.peerId, stranger.peerId].sort());
  assert.deepEqual(await choices('activity-model'), [MODEL_ID, otherId].sort());

  await page.locator('#activity-peer').selectOption(friend.peerId);
  await totalsAre(page, { served: '0.12', used: '0.03' });
  await page.locator('#activity-model').selectOption(otherId);
  await totalsAre(page, { served: '0', used: '0.03' });
  await page.locator('#activity-peer').selectOption('');
  await totalsAre(page, { served: '0', used: '0.0307' });
  await page.locator('#activity-model').selectOption(MODEL_ID);
  await totalsAre(page, { served: '5.12', used: '0' });
  await page.locator('#activity-peer').selectOption(stranger.peerId);
  await totalsAre(page, { served: '5', used: '0' });
  await page.locator('[data-activity-clear]').click();
  await totalsAre(page, { served: '5.12', used: '0.0307' });

  // By model, each row's model is a listed one, and opens in the Library on its own row.
  const rows = page.locator('#activity-table tbody tr');
  assert.equal(await rows.count(), 2);
  await page.locator(`#activity-table [data-open-model="${otherId}"]`).click();
  await page.locator('#view-models').waitFor({ state: 'visible' });
  await page.locator(`#models-tbody tr[data-model-id="${otherId}"][aria-selected="true"]`).waitFor();
  assert.equal(await page.locator('#models-tbody tr[aria-selected="true"]').count(), 1);

  // By peer, the connected peer opens in Peers, chosen; the one away is a name alone.
  await page.locator('#nav button[data-view="credits"]').click();
  await page.locator('#activity-tabs [data-group="peer"]').click();
  await page.locator('#activity-tabs [data-group="peer"][aria-selected="true"]').waitFor();
  assert.equal(await rows.count(), 2);
  assert.equal(await page.locator(`#activity-table [data-open-peer="${stranger.peerId}"]`).count(), 0);
  await page.locator(`#activity-table [data-open-peer="${friend.peerId}"]`).click();
  await page.locator('#view-peers').waitFor({ state: 'visible' });
  await page.locator(`#peers-tbody tr[data-peer-id="${friend.peerId}"][aria-selected="true"]`).waitFor();
  assert.equal(await page.locator('#peers-tbody tr[aria-selected="true"]').count(), 1);
  assert.deepEqual(errors, []);
});
