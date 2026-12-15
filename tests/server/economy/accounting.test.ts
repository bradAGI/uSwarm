// The accounting of one node, on a real ledger, receipt store and settings file, with real keys.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { join } from 'node:path';

import { generateKeyPair, identityFrom } from '../../../src/shared/protocol/identity.ts';
import { receiptId, verifyReceipt } from '../../../src/shared/economy/receipts.ts';
import { Accounting, LEADERBOARD_ROWS, MAX_UNSIGNED_IN_A_ROW, TOP_UP_REQUESTS } from '../../../src/server/economy/accounting.ts';
import { Ledger } from '../../../src/server/economy/ledger.ts';
import { ReceiptStore } from '../../../src/server/economy/receipt-store.ts';
import { SettingsStore } from '../../../src/server/config/settings-store.ts';
import { scratchDir } from '../../support/helpers.ts';
import { generator, newIdentities, perToken, signedReceipt } from '../../support/receipt-fixtures.ts';

const ALLOWANCE = 100;
const LIMITS = { newcomer_credit: ALLOWANCE, receipt_credit_cap: 1000, newcomer_credit_budget: 400 };

interface Books extends Omit<Accounting, 'served' | 'reserve'> {
  served(request: Parameters<Accounting['served']>[0], billed, forSale?): ReturnType<Accounting['served']>;
  reserve(peerId, credits, forSale?): ReturnType<Accounting['reserve']>;
}

// A node's books: `peer` is how it appears in a request, `accounting` what is under test.
// `options` are the rest of what an Accounting takes: its timeouts, and the credit peers bought.
async function party(t, { limits = LIMITS, ...options }: { limits?: Record<string, number>, countersignTimeoutMs?: number, bought?: (peerId: string) => number } = {}) {
  const dir = await scratchDir();
  const identity = await identityFrom(await generateKeyPair());
  const settings = await SettingsStore.open(join(dir, 'settings.json'));
  await settings.update(limits);
  const ledger = await Ledger.open(join(dir, 'ledger.json'));
  const receipts = await ReceiptStore.open(join(dir, 'receipts.jsonl'), identity.peerId);
  const accounting: Books = new Accounting({ identity, ledger, receipts, settings, ...options });
  t.after(() => accounting.close());
  return { dir, identity, settings, ledger, receipts, accounting, peer: { peerId: identity.peerId, publicKey: identity.publicKey } };
}

let jobs = 0;
// One request `provider` answered for `consumer`, as each side describes it to its own books.
function exchange(provider, consumer, price = 2) {
  const terms = { jobId: `job ${++jobs}`, modelId: 'model-a', price: perToken(price), nonce: `nonce ${jobs}` };
  return { jobId: terms.jobId, served: { peer: consumer.peer, ...terms }, used: { peer: provider.peer, ...terms } };
}
// At two credits a token written and half a credit a token read, this comes to 26 credits.
const BILL = { prompt: 12, reply: 10 };

// Books a request on both sides and has both sign its receipt. Resolves to the receipt.
async function settle(provider, consumer, billed = BILL, price?) {
  const { jobId, served, used } = exchange(provider, consumer, price);
  const offer = await provider.accounting.served(served, billed);
  await consumer.accounting.used(used, billed);
  const { receipt } = await consumer.accounting.offered(provider.peer.peerId, jobId, offer);
  assert.equal(await provider.accounting.countersigned(consumer.peer.peerId, jobId, receipt), true);
  return receipt;
}

test('a served request is booked by both sides and leaves one receipt that both hold and anyone can check', async t => {
  const [provider, consumer] = await Promise.all([party(t), party(t)]);
  const { jobId, served, used } = exchange(provider, consumer);
  const offer = await provider.accounting.served(served, BILL);
  await consumer.accounting.used(used, BILL);
  const { receipt } = await consumer.accounting.offered(provider.peer.peerId, jobId, offer);

  // A signature that is not the consumer's is turned away, and the offer stays open for the real one.
  assert.equal(await provider.accounting.countersigned(consumer.peer.peerId, jobId, { ...receipt, consumer_signature: receipt.provider_signature }), false);
  assert.equal(await provider.accounting.countersigned(consumer.peer.peerId, 'another job', receipt), false);
  assert.equal(await provider.accounting.countersigned(consumer.peer.peerId, jobId, receipt), true);
  // An offer is answered once: sent again, it finds nothing waiting for it.
  assert.equal(await provider.accounting.countersigned(consumer.peer.peerId, jobId, receipt), false);
  assert.equal(await consumer.accounting.offered(provider.peer.peerId, jobId, offer), null);

  const id = await receiptId(receipt);
  assert.deepEqual([provider.receipts.get(id), consumer.receipts.get(id)], [receipt, receipt]);
  assert.ok(await verifyReceipt(receipt, Date.now()));
  // The receipt says what the ledgers say: the tokens read and written, each at its price.
  assert.deepEqual([receipt.input_price, receipt.output_price, receipt.prompt_tokens, receipt.completion_tokens, receipt.credits], [500_000, 2_000_000, 12, 10, 26]);
  assert.deepEqual(provider.ledger.account(consumer.peer.peerId), { served: 26, used: 0, payable: 0 });
  assert.deepEqual(consumer.ledger.account(provider.peer.peerId), { served: 0, used: 26, payable: 0 });
  assert.deepEqual([provider.accounting.receiptsHeld, consumer.accounting.receiptsHeld], [1, 1]);

  // With nobody else involved a peer's standing is its balance, and each side estimates the other's view of it the same way.
  const debtor = provider.accounting.account(consumer.peer.peerId);
  assert.deepEqual(debtor, { served: 26, used: 0, standing: -26, credit: ALLOWANCE - 26, prepaid: 0, unsigned_receipts: 0 });
  assert.equal(consumer.accounting.account(provider.peer.peerId).standing, 26);
  assert.deepEqual([consumer.accounting.standingWith(provider.peer.peerId), provider.accounting.standingWith(consumer.peer.peerId)], [-26, 26]);
});

test('an offer that claims more than the consumer measured is not signed, and each side keeps its own books', async t => {
  const [provider, consumer] = await Promise.all([party(t), party(t)]);
  const { jobId, served, used } = exchange(provider, consumer);
  const offer = await provider.accounting.served(served, { ...BILL, reply: 11 });
  await consumer.accounting.used(used, BILL);
  // The refusal names the model, so the provider is held to have failed at that model.
  assert.deepEqual(await consumer.accounting.offered(provider.peer.peerId, jobId, offer), { refused: 'completion_tokens', modelId: used.modelId });
  assert.deepEqual([provider.ledger.account(consumer.peer.peerId).served, consumer.ledger.account(provider.peer.peerId).used], [28, 26]);
  assert.deepEqual([provider.accounting.receiptsHeld, consumer.accounting.receiptsHeld], [0, 0]);

  // A count that makes no valid receipt is booked all the same, with nothing to sign.
  const tooMuch = exchange(provider, consumer, 1);
  assert.equal(await provider.accounting.served(tooMuch.served, { prompt: 0, reply: 2 ** 41 }), null);
  assert.equal(provider.ledger.account(consumer.peer.peerId).served, 28 + 2 ** 41);
});

test('offers left unsigned are counted in a row, a signature clears the count, and at the limit the peer is no longer served', async t => {
  // An offer lapses after a millisecond here; the test waits for the node to say so, never for the clock.
  const [provider, consumer] = await Promise.all([party(t, { countersignTimeoutMs: 1 }), party(t)]);
  const unsigned = () => provider.accounting.account(consumer.peer.peerId).unsigned_receipts;
  const lapsedTo = async count => {
    while (unsigned() < count) await once(provider.accounting, 'changed');
    assert.equal(unsigned(), count);
  };
  for (let lapse = 1; lapse < MAX_UNSIGNED_IN_A_ROW; lapse++) {
    await provider.accounting.served(exchange(provider, consumer).served, BILL);
    await lapsedTo(lapse);
    assert.equal(provider.accounting.withholdsReceipts(consumer.peer.peerId), false);
  }
  await provider.accounting.served(exchange(provider, consumer).served, BILL);
  await lapsedTo(MAX_UNSIGNED_IN_A_ROW);
  assert.equal(provider.accounting.withholdsReceipts(consumer.peer.peerId), true);
  assert.equal(provider.accounting.receiptsHeld, 0);

  // With time to answer, a job id used twice leaves the first offer unanswered, and signing the second clears the record.
  const [patient, other] = await Promise.all([party(t), party(t)]);
  const twice = exchange(patient, other);
  await patient.accounting.served(twice.served, BILL);
  const offer = await patient.accounting.served(twice.served, BILL);
  assert.equal(patient.accounting.account(other.peer.peerId).unsigned_receipts, 1);
  await other.accounting.used(twice.used, BILL);
  const { receipt } = await other.accounting.offered(patient.peer.peerId, twice.jobId, offer);
  assert.equal(await patient.accounting.countersigned(other.peer.peerId, twice.jobId, receipt), true);
  assert.equal(patient.accounting.account(other.peer.peerId).unsigned_receipts, 0);
});

test('a peer may draw its allowance, plus its standing through peers this node was served by up to the cap, and never on receipts that lead nowhere', async t => {
  const [node, middle] = await Promise.all([party(t), party(t)]);
  const [earner, stranger, ...ring] = await newIdentities(4);
  const line = peer => node.accounting.account(peer.peerId).credit;
  const fresh = fields => ({ timestamp: Date.now(), ...fields });

  // The middle peer served this node 26 credits; the earner served the middle peer 400.
  await settle(middle, node);
  assert.equal(line(earner), ALLOWANCE);
  assert.equal(await node.accounting.learn(await signedReceipt(earner, middle.identity, fresh({ tokens: 200 }))), true);
  // What reaches this node through the middle peer is the smaller of the two, and the line follows at once.
  assert.deepEqual(node.accounting.account(earner.peerId), { served: 0, used: 0, standing: 26, credit: ALLOWANCE + 26, prepaid: 0, unsigned_receipts: 0 });
  assert.equal(line(stranger), ALLOWANCE);

  // Two identities that sign a fortune for each other get the allowance and nothing more.
  await node.accounting.learn(await signedReceipt(ring[0], ring[1], fresh({ tokens: 1e6, price: 1000 })));
  await node.accounting.learn(await signedReceipt(ring[1], ring[0], fresh({ tokens: 1e6, price: 1000 })));
  assert.deepEqual(ring.map(line), [ALLOWANCE, ALLOWANCE]);
  assert.deepEqual(ring.map(peer => node.accounting.account(peer.peerId).standing), [0, 0]);

  // The line is what a reservation is held against: all of it, counting what is already held, and not a credit more.
  assert.equal(node.accounting.reserve(earner.peerId, ALLOWANCE + 27), null);
  const release = node.accounting.reserve(earner.peerId, ALLOWANCE + 20);
  // What the peer is told it may still draw is exactly what one more reservation could take.
  assert.equal(node.accounting.creditLeft(earner.peerId), 6);
  assert.equal(node.accounting.reserve(earner.peerId, 7), null);
  const last = node.accounting.reserve(earner.peerId, 6);
  assert.equal(node.accounting.creditLeft(earner.peerId), 0);
  last();
  release();
  assert.equal(node.accounting.creditLeft(earner.peerId), line(earner));
  assert.equal(node.accounting.reserve(stranger.peerId, ALLOWANCE + 1), null);

  // Standing that rests on others' receipts counts only up to the cap.
  await node.settings.update({ receipt_credit_cap: 10 });
  assert.equal(line(earner), ALLOWANCE + 10);
  await node.settings.update({ receipt_credit_cap: 0 });
  assert.equal(line(earner), ALLOWANCE);

  // Credit given on trust has one budget for everyone: once peers owe that much, a newcomer gets none.
  await node.settings.update({ receipt_credit_cap: LIMITS.receipt_credit_cap });
  const debtors = await Promise.all(Array.from({ length: 4 }, () => party(t)));
  for (const debtor of debtors) await settle(node, debtor, { prompt: 20, reply: 45 });
  assert.equal(line(stranger), 0);
  assert.equal(line(earner), 26, 'what is backed does not come out of that budget');
});

test('the ranking is this node\'s own view, bounded, and always shows the node itself', async t => {
  const node = await party(t);
  const [first, ...others] = await newIdentities(LEADERBOARD_ROWS + 3);
  for (const other of others) await node.accounting.learn(await signedReceipt(other, first, { timestamp: Date.now() }));
  const rows = node.accounting.leaderboard();
  // Nobody here has served this node, so all rank alike and the node's own row may fall inside the top or be added after it.
  assert.ok(rows.length === LEADERBOARD_ROWS || rows.length === LEADERBOARD_ROWS + 1, `${rows.length} rows`);
  assert.deepEqual(rows.filter(row => row.peer_id === node.peer.peerId), [{ peer_id: node.peer.peerId, backed: 0, served: 0, consumed: 0 }]);
});

test('the ranking counts a receipt from the moment it is held, though it is not yet on disk', async t => {
  const node = await party(t);
  const [first, second, consumer] = await newIdentities(3);
  await node.accounting.learn(await signedReceipt(first, consumer, { timestamp: Date.now() }));
  const ranked = () => node.accounting.leaderboard().map(row => row.peer_id);
  assert.ok(!ranked().includes(second.peerId));
  // Whatever reads the books while the receipt is being written sees it in the ranking as well as in the count.
  let seen;
  node.receipts.once('changed', () => (seen = [node.accounting.receiptsHeld, ranked().includes(second.peerId)]));
  await node.accounting.learn(await signedReceipt(second, consumer, { timestamp: Date.now() }));
  assert.deepEqual(seen, [2, true]);
});

test('standing is worked out once per peer and kept until a receipt or a booking changes it', async t => {
  // A node that was served by twenty peers, in a network of a hundred with a thousand receipts between them.
  const node = await party(t, { limits: { ...LIMITS, newcomer_credit_budget: 1e9 } });
  const random = generator(11);
  const peers = await newIdentities(100);
  const pick = () => peers[Math.floor(random() * peers.length)];
  for (const provider of await Promise.all(Array.from({ length: 20 }, () => party(t)))) {
    await settle(provider, node);
    peers.push(provider.identity);
  }
  for (let i = 0; i < 1000; i++) {
    const provider = pick();
    const consumer = pick();
    if (provider !== consumer) await node.accounting.learn(await signedReceipt(provider, consumer, { tokens: 1 + Math.floor(random() * 500), timestamp: Date.now() }));
  }
  const timed = work => {
    const started = performance.now();
    work();
    return performance.now() - started;
  };
  const reserve = peer => node.accounting.reserve(peer.peerId, 1)?.();

  // The first request after a change pays for the flow; the ones after it, from any peer already seen, do not.
  const cold = peers.slice(0, 50).map(peer => timed(() => reserve(peer)));
  const warm = peers.slice(0, 50).map(peer => timed(() => reserve(peer)));
  const mean = times => times.reduce((sum, time) => sum + time, 0) / times.length;
  t.diagnostic(`deciding whether to serve, ${node.accounting.receiptsHeld} receipts held: ${mean(cold).toFixed(3)} ms the first time for a peer (worst ${Math.max(...cold).toFixed(3)} ms), ${mean(warm).toFixed(4)} ms after that`);
  assert.ok(mean(warm) < mean(cold));

  // A new receipt is seen by the very next decision.
  const [newcomer] = await newIdentities(1);
  const before = node.accounting.account(newcomer.peerId).credit;
  await node.accounting.learn(await signedReceipt(newcomer, peers.at(-1), { tokens: 5, timestamp: Date.now() }));
  assert.equal(node.accounting.account(newcomer.peerId).credit, before + 10);
});

// A provider whose peers can buy credit: `buy(peer, credits)` is a payment that has settled.
async function seller(t, limits = LIMITS) {
  const sold = new Map();
  const provider = await party(t, { limits, bought: peerId => sold.get(peerId) ?? 0 });
  const buy = (peer, credits) => {
    sold.set(peer.peer.peerId, (sold.get(peer.peer.peerId) ?? 0) + credits);
    provider.accounting.purchased();
  };
  // Serves `credits` to a peer, of a model that may be sold or of one that may not.
  const serve = (peer, credits, forSale) => provider.accounting.served(exchange(provider, peer, 1).served, { prompt: 0, reply: credits }, forSale);
  const fits = (peer, credits, forSale) => {
    const release = provider.accounting.reserve(peer.peer.peerId, credits, forSale);
    release?.();
    return Boolean(release);
  };
  const seen = peer => {
    const { standing, credit, prepaid } = provider.accounting.account(peer.peer.peerId);
    return { standing, credit, prepaid };
  };
  return { provider, buy, serve, fits, seen };
}

test('credit a peer bought pays for models that may be sold, first what it was already served, and never counts as standing', async t => {
  const { provider, buy, serve, fits, seen } = await seller(t);
  const buyer = await party(t);
  const id = buyer.peer.peerId;
  const ranking = () => provider.accounting.leaderboard().map(row => ({ ...row }));

  // Served on trust first: it owes 60, and paying for exactly that is all it is asked for.
  await serve(buyer, 60, true);
  assert.deepEqual(seen(buyer), { standing: -60, credit: ALLOWANCE - 60, prepaid: 0 });
  const request = ALLOWANCE / TOP_UP_REQUESTS;
  assert.equal(provider.accounting.topUp(id, request), 60);
  const ranked = ranking();
  buy(buyer, 60);
  assert.deepEqual(seen(buyer), { standing: 0, credit: ALLOWANCE, prepaid: 0 });
  assert.equal(provider.accounting.topUp(id, request), 0);

  // Bought ahead, it is credit for models that may be sold and for no others, and no standing at all.
  buy(buyer, 140);
  assert.deepEqual(seen(buyer), { standing: 0, credit: ALLOWANCE, prepaid: 140 });
  assert.deepEqual([fits(buyer, ALLOWANCE + 140, true), fits(buyer, ALLOWANCE + 141, true)], [true, false]);
  assert.deepEqual([fits(buyer, ALLOWANCE, false), fits(buyer, ALLOWANCE + 1, false)], [true, false]);
  await serve(buyer, 100, true);
  assert.deepEqual(seen(buyer), { standing: 0, credit: ALLOWANCE, prepaid: 40 });
  await serve(buyer, 30, false);
  assert.deepEqual(seen(buyer), { standing: -30, credit: ALLOWANCE - 30, prepaid: 40 });

  // The ranking counts what was served and nothing that was bought.
  assert.deepEqual(ranking(), ranked.map(row => (row.peer_id === provider.peer.peerId ? { ...row, backed: row.backed + 130 } : row)));
  assert.deepEqual(provider.ledger.account(id), { served: 190, used: 0, payable: 160 });
});

test('a peer is asked to buy what its request needs a few times over, and enough to be served even where trust has run out', async t => {
  // No credit on trust: a stranger buys ahead, for this request and the next few.
  const strict = await seller(t, { ...LIMITS, newcomer_credit: 1 });
  const stranger = await party(t);
  const request = 25;
  assert.equal(strict.provider.accounting.topUp(stranger.peer.peerId, request), TOP_UP_REQUESTS * request - 1);

  // What all newcomers owe together has passed the budget, so paying off its own debt would
  // not get this peer served: it is asked for that and for the request on top.
  const { provider, buy, serve, fits } = await seller(t);
  const [debtor, ...others] = await Promise.all(Array.from({ length: 4 }, () => party(t)));
  await serve(debtor, ALLOWANCE, true);
  for (const other of others) await serve(other, ALLOWANCE, false);
  await provider.settings.update({ newcomer_credit_budget: 3 * ALLOWANCE });
  provider.accounting.purchased();
  const asked = provider.accounting.topUp(debtor.peer.peerId, request);
  assert.equal(asked, ALLOWANCE + TOP_UP_REQUESTS * request);
  buy(debtor, asked);
  assert.deepEqual([fits(debtor, TOP_UP_REQUESTS * request, true), fits(debtor, TOP_UP_REQUESTS * request + 1, true)], [true, false]);
});

test('concurrent newcomer reservations cannot collectively exceed newcomer_credit_budget', async t => {
  const provider = await party(t, { limits: { ...LIMITS, newcomer_credit: 200, newcomer_credit_budget: 250 } });
  const [first, second] = await Promise.all([party(t), party(t)]);
  const heldFirst = provider.accounting.reserve(first.peer.peerId, 200, false);
  assert.ok(heldFirst, 'first newcomer gets its allowance within budget');
  // Only 50 of the 250 budget remains while the first request is in flight.
  assert.equal(provider.accounting.reserve(second.peer.peerId, 100, false), null);
  const heldSecond = provider.accounting.reserve(second.peer.peerId, 50, false);
  assert.ok(heldSecond, 'second newcomer fits inside remaining budget');
  heldFirst();
  heldSecond();
});
