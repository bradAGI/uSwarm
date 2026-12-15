// Receipt gossip between real stores, over real signed wire sessions joined back to back.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { EventEmitter, once } from 'node:events';
import { join } from 'node:path';

import { WireSession } from '../../../src/shared/protocol/wire-session.ts';
import { MAX_RECEIPT_IDS, MAX_RECEIPTS_PER_MESSAGE, receiptId } from '../../../src/shared/economy/receipts.ts';
import { RECEIPT_BURST, ReceiptGossip } from '../../../src/server/economy/receipt-gossip.ts';
import { ReceiptStore } from '../../../src/server/economy/receipt-store.ts';
import { scratchDir } from '../../support/helpers.ts';
import { newIdentities, newIdentity, signedReceipt } from '../../support/receipt-fixtures.ts';

// A node as far as receipts go: its store, its gossip, and `changed`, emitted whenever it stores a receipt.
// `shows(peer, receipt)` is whether it lets a peer see a receipt.
async function node(shows: (peer?, receipt?) => boolean = () => true) {
  const identity = await newIdentity();
  const receipts = await ReceiptStore.open(join(await scratchDir(), 'receipts.jsonl'), identity.peerId);
  const changed = new EventEmitter();
  const learn = async receipt => {
    const added = await receipts.add(receipt, Date.now());
    if (added) changed.emit('changed');
    return added;
  };
  const holds = async count => {
    while (receipts.size < count) await once(changed, 'changed');
  };
  return { identity, receipts, learn, holds, gossip: new ReceiptGossip({ receipts, learn, shows }) };
}

// Connects two nodes as a link does. Resolves to each end's session, to `sent`, every message that crossed, by
// sender, and to `crossed`, which emits `message` as each one arrives.
async function connect(a, b) {
  const sent = new Map([[a, []], [b, []]]);
  const crossed = new EventEmitter();
  const ends = new Map();
  const end = (self, other) => new Promise<WireSession>(ready => {
    const session = new WireSession({
      identity: self.identity,
      write: frame => ends.get(other).receive(frame),
      onReady: () => ready(session),
      onMessage: message => {
        sent.get(other).push(message);
        crossed.emit('message');
        const handle = { receipt_summary: m => self.gossip.summarized(session, m.ids), receipt_request: m => self.gossip.requested(session, m.ids), receipt_batch: m => self.gossip.delivered(session, m.receipts) };
        return handle[message.type](message);
      },
    });
    ends.set(self, session);
  });
  const opening = [end(a, b), end(b, a)];
  for (const session of ends.values()) session.hello();
  const [toB, toA] = await Promise.all(opening);
  a.gossip.connected(toB);
  b.gossip.connected(toA);
  return { toB, toA, sent, crossed };
}

const minted = async count => {
  const [provider, consumer] = await newIdentities(2);
  return Promise.all(Array.from({ length: count }, () => signedReceipt(provider, consumer, { timestamp: Date.now() })));
};
const ids = store => store.summary().sort();

test('two nodes that connect end up holding the same receipts, and what one learns later travels on to the peers of its peers', async () => {
  const [a, b, c] = await Promise.all([node(), node(), node()]);
  // More than one message carries, so the rest has to be asked for again.
  const total = 2 * MAX_RECEIPTS_PER_MESSAGE + 7;
  for (const receipt of await minted(total)) await a.learn(receipt);
  for (const receipt of await minted(3)) await b.learn(receipt);

  const { sent } = await connect(a, b);
  await Promise.all([a.holds(total + 3), b.holds(total + 3)]);
  assert.deepEqual(ids(a.receipts), ids(b.receipts));
  for (const messages of sent.values()) {
    for (const message of messages.filter(m => m.type === 'receipt_batch')) assert.ok(message.receipts.length <= MAX_RECEIPTS_PER_MESSAGE, `${message.receipts.length} receipts in one batch`);
  }

  // C knows only B. It is brought everything on connecting, and then what A learns afterwards, through B.
  await connect(b, c);
  await c.holds(total + 3);
  const [late] = await minted(1);
  await a.learn(late);
  a.gossip.advertise([await receiptId(late)]);
  await c.holds(total + 4);
  assert.deepEqual(ids(c.receipts), ids(a.receipts));
});

test('a peer cannot make a node check receipts it did not ask for, or ask for more than one summary\'s worth', async () => {
  const [honest, hostile] = await Promise.all([node(), node()]);
  const { toB: fromHonest, toA: toHonest, sent } = await connect(honest, hostile);
  const requested = () => sent.get(honest).filter(m => m.type === 'receipt_request').flatMap(m => m.ids);

  // Sound receipts nobody asked for are not stored: their sender chose them, so they are not worth a signature check.
  const [unasked, named, forged] = await minted(3);
  await toHonest.send({ type: 'receipt_batch', receipts: [unasked] });
  // One that was named and asked for is; one whose signature is another key's is not, though it was asked for too.
  const bad = { ...forged, consumer_signature: forged.provider_signature };
  await toHonest.send({ type: 'receipt_summary', ids: [await receiptId(named), await receiptId(bad)] });
  await toHonest.send({ type: 'receipt_batch', receipts: [bad, named] });
  await honest.holds(1);
  assert.deepEqual(ids(honest.receipts), [await receiptId(named)]);

  // Names for receipts that never come: what the node asks for stops at one summary's worth, however many are named.
  for (let i = 0; i < 5; i++) {
    await toHonest.send({ type: 'receipt_summary', ids: Array.from({ length: MAX_RECEIPT_IDS }, () => randomBytes(32).toString('hex')) });
  }
  // Messages keep their order each way: once one sent after the flood has been handled, and one
  // the node sent after that has arrived, everything it asked for in between has arrived too.
  await toHonest.send({ type: 'receipt_request', ids: [] });
  await fromHonest.send({ type: 'receipt_request', ids: [] });
  const open = new Set(requested());
  assert.ok(open.size > 2 && open.size - 2 <= RECEIPT_BURST, `${open.size} receipts asked for`);
  assert.equal(honest.receipts.size, 1);
});

test('a receipt a node does not let a peer see is never named to it nor sent, even when asked for by id', async () => {
  const hiddenReceipts = await minted(3);
  const hiddenParty = hiddenReceipts[0].provider;
  const a = await node((peer, receipt) => receipt.provider !== hiddenParty && receipt.consumer !== hiddenParty);
  const b = await node();
  const shown = await minted(2);
  for (const receipt of [...hiddenReceipts, ...shown]) await a.learn(receipt);
  const hidden = await Promise.all(hiddenReceipts.map(receiptId));

  const { toA, sent, crossed } = await connect(a, b);
  await b.holds(shown.length);
  // Asked by id for the hidden ones and then for one it may see, A answers in order: once the second answer is in, the first was nothing.
  a.gossip.advertise(hidden);
  await toA.send({ type: 'receipt_request', ids: hidden });
  await toA.send({ type: 'receipt_request', ids: [await receiptId(shown[0])] });
  while (sent.get(a).filter(m => m.type === 'receipt_batch').length < 2) await once(crossed, 'message');
  const named = sent.get(a).flatMap(m => m.ids ?? (m.receipts ?? []).map(r => r.provider));
  assert.ok(!named.some(entry => hidden.includes(entry) || entry === hiddenParty), 'nothing of the hidden receipts crossed');
  assert.deepEqual(ids(b.receipts), (await Promise.all(shown.map(receiptId))).sort());
});
