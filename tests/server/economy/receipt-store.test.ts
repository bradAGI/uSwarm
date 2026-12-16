import { before, test } from 'node:test';
import assert from 'node:assert/strict';
import { appendFile, readFile, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { MAX_CLOCK_SKEW_MS, MAX_RECEIPT_IDS, MAX_RECEIPTS_PER_MESSAGE, RECEIPT_VERSION, normalizeReceiptIds, normalizeReceipts, receiptId } from '../../../src/shared/economy/receipts.ts';
import { TOKENS_PER_PRICE } from '../../../src/shared/economy/pricing.ts';
import { ServedGraph, creditLine, standing, unbacked } from '../../../src/shared/economy/standing.ts';
import { ReceiptStore } from '../../../src/server/economy/receipt-store.ts';
import { scratchDir } from '../../support/helpers.ts';
import { NOW, generator, newIdentities, signedReceipt } from '../../support/receipt-fixtures.ts';

let self;
let peers;
before(async () => { [self, ...peers] = await newIdentities(9); });

const newPath = async () => join(await scratchDir(), 'receipts.jsonl');
const openStore = async (limits, path?, owner = self) => ReceiptStore.open(path ?? await newPath(), owner.peerId, limits);
const linesOf = async path => (await readFile(path, 'utf8')).split('\n').filter(Boolean);
const idsOf = receipts => Promise.all(receipts.map(receiptId));

// Receipts for the same pair, each a millisecond newer than the one before.
const series = (provider, consumer, count, start = NOW - 100_000) =>
  Promise.all(Array.from({ length: count }, (_, i) => signedReceipt(provider, consumer, { timestamp: start + i, tokens: 1 + i })));

async function addAll(store, receipts) {
  const added = [];
  for (const receipt of receipts) added.push(await store.add(receipt, NOW));
  return added;
}

// The edges of a graph as sorted text, for comparing two graphs.
const edgesOf = graph => [...graph.nodes()].flatMap(node => [...graph.servedBy(node)].map(([to, credits]) => `${node}>${to}:${credits}`)).sort();

function graphOf(receipts) {
  const graph = new ServedGraph();
  for (const { provider, consumer, credits } of receipts) graph.add(provider, consumer, credits);
  return graph;
}

test('a store that is closed has written every receipt that was arriving, still being verified or already on its way to disk', async () => {
  const path = await newPath();
  const store = await openStore(undefined, path);
  const receipts = await series(self, peers[0], 3);
  // Not awaited: a node is closed while its peers' receipts are still coming in.
  const arriving = receipts.map(receipt => store.add(receipt, NOW));
  await store.close();
  assert.deepEqual((await idsOf((await linesOf(path)).map(line => JSON.parse(line)))).sort(), (await idsOf(receipts)).sort());
  assert.deepEqual(await Promise.all(arriving), [true, true, true]);
});

test('a receipt is stored once however often it arrives, and survives a restart', async () => {
  const path = await newPath();
  const store = await openStore(undefined, path);
  const [a, b] = peers;
  const receipts = [await signedReceipt(self, a, { tokens: 10 }), await signedReceipt(self, a, { tokens: 5 }), await signedReceipt(a, b, { tokens: 7 })];
  assert.deepEqual(await addAll(store, receipts), [true, true, true]);
  assert.deepEqual(await addAll(store, receipts), [false, false, false]);
  // The same receipt with the fields in another order, as a peer might send it.
  assert.equal(await store.add(Object.fromEntries(Object.entries(receipts[0]).reverse()), NOW), false);
  assert.equal(store.size, 3);
  assert.equal(store.graph.served(self.peerId, a.peerId), 30);
  assert.equal(store.graph.served(a.peerId, b.peerId), 14);

  const reopened = await openStore(undefined, path);
  assert.equal(reopened.size, 3);
  assert.deepEqual(edgesOf(reopened.graph), edgesOf(store.graph));
  for (const id of await idsOf(receipts)) assert.deepEqual(reopened.get(id), store.get(id));
  assert.deepEqual(await addAll(reopened, receipts), [false, false, false]);
  assert.equal((await linesOf(path)).length, 3);
});

test('a flood of copies arriving at once is one receipt and one line on disk', async () => {
  const path = await newPath();
  const store = await openStore(undefined, path);
  const receipt = await signedReceipt(peers[0], peers[1]);
  const added = await Promise.all(Array.from({ length: 200 }, () => store.add(structuredClone(receipt), NOW)));
  assert.equal(added.filter(Boolean).length, 1);
  assert.equal(store.graph.served(peers[0].peerId, peers[1].peerId), receipt.credits);
  assert.equal((await linesOf(path)).length, 1);
});

test('nothing unverified is stored or written', async () => {
  const path = await newPath();
  const store = await openStore(undefined, path);
  const [a, b, c] = peers;
  const receipt = await signedReceipt(a, b);
  const other = await signedReceipt(a, c);
  const rejected = [
    { ...receipt, credits: receipt.credits + 1 },
    { ...receipt, completion_tokens: receipt.completion_tokens + 1, credits: receipt.credits + receipt.output_price / TOKENS_PER_PRICE },
    { ...receipt, consumer_signature: other.consumer_signature },
    { ...receipt, provider_signature: receipt.consumer_signature },
    { ...receipt, provider: c.peerId },
    { ...receipt, provider_key: c.publicKey },
    { ...receipt, model_id: 'x'.repeat(10_000) },
    { ...receipt, nonce: 7 },
    await signedReceipt(a, b, { timestamp: NOW + MAX_CLOCK_SKEW_MS + 1 }),
    null, 'receipt', [], {},
  ];
  for (const hostile of rejected) assert.equal(await store.add(hostile, NOW), false);
  assert.equal(store.size, 0);
  assert.deepEqual(edgesOf(store.graph), []);
  await assert.rejects(stat(path), { code: 'ENOENT' });
});

test('the graph is always the sum of the receipts held, within the limits, whatever arrives', async () => {
  const limits = { ownPerCounterparty: 3, foreign: 8 };
  const rng = generator(5);
  const everyone = [self, ...peers];
  const path = await newPath();
  const store = await openStore(limits, path);
  const offeredSoFar = [];
  for (let i = 0; i < 150; i++) {
    const provider = everyone[Math.floor(rng() * everyone.length)];
    const consumer = everyone.filter(peer => peer !== provider)[Math.floor(rng() * (everyone.length - 1))];
    const receipt = await signedReceipt(provider, consumer, { timestamp: NOW - Math.floor(rng() * 1000), tokens: 1 + Math.floor(rng() * 50) });
    offeredSoFar.push(receipt);
    await store.add(receipt, NOW);
    // Old receipts keep coming back, as they do from peers that still hold them.
    await store.add(offeredSoFar[Math.floor(rng() * offeredSoFar.length)], NOW);
  }
  const ids = await idsOf(offeredSoFar);
  const held = offeredSoFar.filter((_, index) => store.has(ids[index]));
  assert.equal(held.length, store.size);
  assert.deepEqual(edgesOf(store.graph), edgesOf(graphOf(held)));
  const isOwn = r => r.provider === self.peerId || r.consumer === self.peerId;
  assert.ok(held.filter(r => !isOwn(r)).length <= limits.foreign);
  for (const peer of peers) {
    const withPeer = offeredSoFar.filter(r => isOwn(r) && (r.provider === peer.peerId || r.consumer === peer.peerId));
    const kept = held.filter(r => withPeer.includes(r));
    assert.equal(kept.length, Math.min(withPeer.length, limits.ownPerCounterparty));
    // The ones kept are the newest.
    const oldestKept = Math.min(...kept.map(r => r.timestamp));
    assert.ok(withPeer.filter(r => !kept.includes(r)).every(r => r.timestamp <= oldestKept));
  }
  const reopened = await openStore(limits, path);
  assert.deepEqual(edgesOf(reopened.graph), edgesOf(store.graph));
  assert.equal(reopened.size, store.size);
});

test('the answers counted for each model are always the receipts held for it, within the limits, whatever arrives', async () => {
  const limits = { ownPerCounterparty: 3, foreign: 8 };
  const rng = generator(11);
  const everyone = [self, ...peers];
  const models = ['model-a', 'model-b', 'model-c'];
  const path = await newPath();
  const store = await openStore(limits, path);
  const offeredSoFar = [];
  for (let i = 0; i < 120; i++) {
    const provider = everyone[Math.floor(rng() * everyone.length)];
    const consumer = everyone.filter(peer => peer !== provider)[Math.floor(rng() * (everyone.length - 1))];
    const modelId = models[Math.floor(rng() * models.length)];
    const receipt = await signedReceipt(provider, consumer, { timestamp: NOW - Math.floor(rng() * 1000), modelId });
    offeredSoFar.push(receipt);
    await store.add(receipt, NOW);
    await store.add(offeredSoFar[Math.floor(rng() * offeredSoFar.length)], NOW);
  }
  const ids = await idsOf(offeredSoFar);
  const held = offeredSoFar.filter((_, index) => store.has(ids[index]));
  const reopened = await openStore(limits, path);
  for (const modelId of [...models, 'never-served']) {
    const count = held.filter(receipt => receipt.model_id === modelId).length;
    assert.equal(store.answered(modelId), count, modelId);
    assert.equal(reopened.answered(modelId), count, modelId);
  }
});

test('no flood of foreign receipts pushes out an own receipt or cuts a counterparty below its share', async () => {
  const limits = { ownPerCounterparty: 4, foreign: 20 };
  const store = await openStore(limits);
  const [honest, attacker, third, ...sybils] = peers;
  const own = [...await series(self, honest, 4), ...await series(attacker, self, 1)];
  await addAll(store, own);
  // Ten receipts about the honest counterparty, older than anything the attacker will send.
  const aboutHonest = await series(honest, third, 10, NOW - 500_000);
  await addAll(store, aboutHonest);
  // Receipts about nobody this node deals with, even older: the first to go.
  const far = await series(third, sybils[0], 5, NOW - 900_000);
  await addAll(store, far);
  assert.equal(store.size, 20);

  const flood = (await Promise.all(sybils.map(sybil => series(attacker, sybil, 12)))).flat();
  await addAll(store, flood);

  for (const id of await idsOf(own)) assert.ok(store.has(id), 'own receipts stay');
  for (const id of await idsOf(aboutHonest)) assert.ok(store.has(id), 'the honest counterparty keeps its half of the room');
  for (const id of await idsOf(far)) assert.ok(!store.has(id), 'far receipts went first');
  assert.equal(store.size, own.length + limits.foreign);
  assert.equal(store.graph.served(honest.peerId, third.peerId), aboutHonest.reduce((sum, r) => sum + r.credits, 0));
});

test('own receipts with one counterparty are capped, oldest dropped, and others are untouched', async () => {
  const store = await openStore({ ownPerCounterparty: 3, foreign: 10 });
  const [a, b] = peers;
  const withA = await series(self, a, 6);
  const withB = await series(b, self, 2);
  await addAll(store, [...withB, ...withA]);
  const [idsA, idsB] = [await idsOf(withA), await idsOf(withB)];
  assert.deepEqual(idsA.map(id => store.has(id)), [false, false, false, true, true, true]);
  assert.ok(idsB.every(id => store.has(id)));
  assert.equal(store.graph.served(self.peerId, a.peerId), withA.slice(3).reduce((sum, r) => sum + r.credits, 0));
  // One older than everything kept for that counterparty is not taken in again.
  assert.equal(await store.add(withA[0], NOW), false);
});

test('a node offers what it earned, newest first, and a summary never exceeds its bound', async () => {
  const store = await openStore({ ownPerCounterparty: 400, foreign: 400 });
  const [a, b, c] = peers;
  const earned = await series(self, a, MAX_RECEIPT_IDS / 2 + 10);
  const spent = await series(b, self, 3);
  const foreign = await series(b, c, MAX_RECEIPT_IDS / 2 + 10);
  await addAll(store, [...foreign, ...spent, ...earned]);

  const newestEarned = (await idsOf(earned)).reverse();
  assert.deepEqual(await idsOf(store.offered(5)), newestEarned.slice(0, 5));
  assert.ok(store.offered().length <= MAX_RECEIPTS_PER_MESSAGE);
  assert.ok(store.offered(10_000).every(r => r.provider === self.peerId));

  const summary = store.summary();
  assert.equal(summary.length, MAX_RECEIPT_IDS);
  assert.deepEqual(normalizeReceiptIds(summary), summary, 'a summary passes the peer\'s own normalizer');
  assert.deepEqual(summary.slice(0, MAX_RECEIPT_IDS / 2), newestEarned.slice(0, MAX_RECEIPT_IDS / 2));
  const newestForeign = (await idsOf(foreign)).reverse();
  assert.deepEqual(summary.slice(MAX_RECEIPT_IDS / 2), newestForeign.slice(0, MAX_RECEIPT_IDS / 2), 'the rest is the newest of everything else');
});

test('two nodes exchange exactly what the other lacks, a bounded message at a time', async () => {
  const [a, b, c] = peers;
  const alice = await openStore(undefined, undefined, a);
  const bob = await openStore(undefined, undefined, b);
  const earned = await series(a, c, MAX_RECEIPTS_PER_MESSAGE + 20);
  await addAll(alice, earned);
  await addAll(bob, earned.slice(0, 10));

  let rounds = 0;
  // Each round is what the wire carries: ids one way, the missing ids back, then receipts.
  for (let wanted = bob.missing(normalizeReceiptIds(alice.summary())); wanted.length > 0; wanted = bob.missing(normalizeReceiptIds(alice.summary()))) {
    const message = JSON.parse(JSON.stringify(alice.select(normalizeReceiptIds(wanted))));
    assert.ok(message.length <= MAX_RECEIPTS_PER_MESSAGE);
    const added = await addAll(bob, normalizeReceipts(message));
    assert.ok(added.every(Boolean), 'nothing already held is sent again');
    rounds++;
  }
  assert.equal(rounds, 2);
  assert.deepEqual(edgesOf(bob.graph), edgesOf(alice.graph));
  assert.deepEqual(alice.missing(bob.summary()), []);
  assert.deepEqual(alice.select(['0'.repeat(64)]), []);
});

test('receipts gossiped between real stores give a stranger standing, and a ring none', async () => {
  const [a, b, c, ring1, ring2] = peers;
  const stores = new Map(await Promise.all([a, b, c].map(async peer => [peer, await openStore(undefined, undefined, peer)] as const)));
  const sync = async (from, to) => addAll(stores.get(to), normalizeReceipts(stores.get(from).select(stores.get(to).missing(stores.get(from).summary()))));

  // a serves b, b serves c. c has never met a.
  const ab = await signedReceipt(a, b, { tokens: 500, price: 1 });
  const bc = await signedReceipt(b, c, { tokens: 300, price: 1 });
  await addAll(stores.get(a), [ab]);
  await addAll(stores.get(b), [ab, bc]);
  await addAll(stores.get(c), [bc]);
  // The ring signs for itself and tells c.
  await addAll(stores.get(c), [await signedReceipt(ring1, ring2, { tokens: 1_000_000 }), await signedReceipt(ring2, ring1, { tokens: 1_000_000 })]);
  assert.equal(standing(stores.get(c).graph, c.peerId, a.peerId).standing, 0, 'before c hears of a');

  await sync(b, c);
  const limits = { unconfirmedCap: 200, newcomerAllowance: 0, newcomerBudget: 0 };
  const view = stores.get(c).graph;
  const seen = standing(view, c.peerId, a.peerId);
  assert.equal(seen.standing, 300);
  assert.equal(creditLine(seen, unbacked(view, c.peerId), limits), 200, 'capped, since c took no part in the receipt it rests on');
  for (const member of [ring1, ring2]) {
    assert.equal(creditLine(standing(view, c.peerId, member.peerId), unbacked(view, c.peerId), limits), 0);
  }

  // c serves a on that credit, and the receipt lowers a's standing with c at once.
  const ca = await signedReceipt(c, a, { tokens: 200, price: 1 });
  await addAll(stores.get(c), [ca]);
  assert.equal(standing(view, c.peerId, a.peerId).standing, 100);
  assert.equal(unbacked(view, c.peerId), 0, 'what c served a is covered by what it owed b');
  // Once b hears of it, b sees that a has spent 200 of the 500 it earned from b.
  await sync(c, b);
  assert.equal(standing(stores.get(b).graph, b.peerId, a.peerId).standing, 300);
});

test('a line cut short by a crash is dropped and the file made whole again', async () => {
  const path = await newPath();
  const store = await openStore(undefined, path);
  const [first, second] = await series(peers[0], peers[1], 2);
  await store.add(first, NOW);
  await appendFile(path, JSON.stringify(second).slice(0, 40));

  const reopened = await openStore(undefined, path);
  assert.equal(reopened.size, 1);
  assert.equal(await reopened.add(second, NOW), true);
  const again = await openStore(undefined, path);
  assert.deepEqual(await idsOf(await Promise.all((await linesOf(path)).map(line => JSON.parse(line)))), await idsOf([first, second]));
  assert.equal(again.size, 2);
});

test('a damaged file is reported, not silently read as empty', async () => {
  const path = await newPath();
  const receipt = await signedReceipt(peers[0], peers[1]);
  await writeFile(path, `${JSON.stringify(receipt)}\nnot json\n`);
  await assert.rejects(openStore(undefined, path), SyntaxError);
  await writeFile(path, `${JSON.stringify({ ...receipt, credits: 1 })}\n`);
  await assert.rejects(openStore(undefined, path), /not a receipt/);
});

test('receipts an earlier version wrote are dropped when the file is opened, and the rest are kept', async () => {
  const path = await newPath();
  const [kept, other] = await series(peers[0], peers[1], 2);
  // A receipt as the version before this one wrote it: one price, in credits per token.
  const { input_price, output_price, ...body } = other;
  const outdated = { ...body, v: RECEIPT_VERSION - 1, price: 2 };
  await writeFile(path, [outdated, kept, outdated].map(receipt => `${JSON.stringify(receipt)}\n`).join(''));

  const store = await openStore(undefined, path);
  assert.equal(store.size, 1);
  assert.deepEqual(store.get(await receiptId(kept)), kept);
  assert.equal(store.graph.served(peers[0].peerId, peers[1].peerId), kept.credits);
  // Pre-migration file is backed up before compacting outdated receipts away.
  const backup = await readFile(`${path}.v3-backup`, 'utf8');
  assert.equal(backup.trim().split('\n').length, 3);
  // The file holds what the store holds, so the next version of it is never read twice.
  assert.deepEqual((await linesOf(path)).map(line => JSON.parse(line)), [kept]);
  assert.equal(await store.add(other, NOW), true);
  assert.equal((await openStore(undefined, path)).size, 2);
  // A version this one has never heard of is damage, not history.
  await writeFile(path, `${JSON.stringify({ ...kept, v: RECEIPT_VERSION + 1 })}\n`);
  await assert.rejects(openStore(undefined, path), /not a receipt/);
});

test('the file stays bounded while receipts come and go', async () => {
  const limits = { ownPerCounterparty: 4, foreign: 5 };
  const path = await newPath();
  const store = await openStore(limits, path);
  // More receipts than the 2 × 1024 lines the file may reach before it is compacted (MIN_LINES_BEFORE_COMPACTION
  // in receipt-store.ts), so it is compacted at least once and ends with under half that many lines.
  const added = 2100;
  const receipts = await series(peers[0], peers[1], added);
  await addAll(store, receipts);
  assert.equal(store.size, limits.foreign);
  const lines = await linesOf(path);
  assert.ok(lines.length < added / 2, `${lines.length} lines for ${store.size} receipts`);
  const reopened = await openStore(limits, path);
  assert.deepEqual(await idsOf(receipts.slice(-limits.foreign)), (await idsOf(receipts)).filter(id => reopened.has(id)));
});
