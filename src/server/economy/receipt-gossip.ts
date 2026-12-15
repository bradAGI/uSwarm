// Receipts passed between connected peers (`receipt_summary`, `receipt_request`,
// `receipt_batch`), metered per connection so no peer can make this node check or send without bound.
import { MAX_RECEIPT_IDS, receiptId } from '../../shared/economy/receipts.ts';
import type { PeerMessageSink } from '../network/peer-session.ts';

// What one peer may make this node do with receipts: a burst the size of one summary, then
// a steady trickle. Checking a receipt costs two signature verifications and sending one
// costs its bytes, so both directions are metered, each on its own.
export const RECEIPT_BURST = MAX_RECEIPT_IDS;
const RECEIPTS_PER_SECOND = 32;
const MAX_TRACKED_ALLOWANCES = 512;

// A budget that refills at a steady rate up to a ceiling.
class Allowance {
  #left = RECEIPT_BURST;
  #at = performance.now();

  // Takes up to `wanted` from what is left and returns how many it gave.
  take(wanted) {
    const now = performance.now();
    this.#left = Math.min(RECEIPT_BURST, this.#left + (now - this.#at) / 1000 * RECEIPTS_PER_SECOND);
    this.#at = now;
    const given = Math.min(wanted, Math.floor(this.#left));
    this.#left -= given;
    return given;
  }
}

// Passes receipts between this node and the peers it is connected to. A node names the
// receipts it holds (`receipt_summary`), is asked for the ones the other lacks
// (`receipt_request`) and sends them in batches (`receipt_batch`).
//
// Nothing a peer sends is taken on trust or without bound: a receipt is checked only if
// this node asked that peer for it, asking is metered per peer, and every receipt is
// verified before it is stored. A peer's batches are worked through one at a time and
// off the path that serves requests.
//
// `receipts` is the store, read here and never written; `learn(receipt)` stores a receipt
// if it verifies and resolves to whether it was added. A peer is anything with `send(message)`,
// and is named or sent only the receipts `shows(peer, receipt)` lets it see.
export class ReceiptGossip {
  #receipts;
  #learn;
  #shows;
  #peers = new Map(); // peer -> { asked, receiving, sending, working }
  #allowances = new Map(); // remotePeerId -> { receiving, sending } (survives reconnects)

  constructor({ receipts, learn, shows }) {
    this.#receipts = receipts;
    this.#learn = learn;
    this.#shows = shows;
  }

  #budgetFor(peer) {
    const id = peer?.remotePeerId;
    if (!id) return { receiving: new Allowance(), sending: new Allowance() };
    let budget = this.#allowances.get(id);
    if (!budget) {
      budget = { receiving: new Allowance(), sending: new Allowance() };
    } else {
      this.#allowances.delete(id);
    }
    this.#allowances.set(id, budget);
    if (this.#allowances.size > MAX_TRACKED_ALLOWANCES) {
      this.#allowances.delete(this.#allowances.keys().next().value);
    }
    return budget;
  }

  connected(peer) {
    const { receiving, sending } = this.#budgetFor(peer);
    this.#peers.set(peer, { asked: new Set(), receiving, sending, working: Promise.resolve() });
    this.#name(peer, this.#receipts.summary());
  }

  disconnected(peer) {
    this.#peers.delete(peer);
  }

  // Tells every connected peer but `source` that this node now holds these receipts.
  advertise(ids, source = null) {
    for (const peer of this.#peers.keys()) if (peer !== source) this.#name(peer, ids);
  }

  // A peer named receipts it holds: the ones missing here are asked for, as far as its allowance goes.
  summarized(peer: PeerMessageSink, ids) {
    const state = this.#peers.get(peer);
    if (!state) return;
    const { asked, receiving } = state;
    const missing = this.#receipts.missing(ids).filter(id => !asked.has(id));
    // What was asked for and never sent still counts, so a peer is never owed more than one summary's worth.
    const wanted = missing.slice(0, receiving.take(Math.min(missing.length, MAX_RECEIPT_IDS - asked.size)));
    if (!wanted.length) return;
    for (const id of wanted) asked.add(id);
    peer.send({ type: 'receipt_request', ids: wanted });
  }

  // A peer asked for receipts: it gets the ones held here, as many as one message and its allowance carry.
  requested(peer: PeerMessageSink, ids) {
    const state = this.#peers.get(peer);
    if (!state) return;
    const held = this.#receipts.select(ids).filter(receipt => this.#shows(peer, receipt));
    const receipts = held.slice(0, state.sending.take(held.length));
    if (receipts.length) peer.send({ type: 'receipt_batch', receipts });
  }

  // A peer sent receipts. Resolves once this batch, and every batch of its before, has been worked through.
  delivered(peer, receipts) {
    const state = this.#peers.get(peer);
    if (!state) return Promise.resolve();
    state.working = state.working.catch(() => {}).then(() => this.#take(peer, state.asked, receipts));
    return state.working;
  }

  async #take(peer: PeerMessageSink, asked, receipts) {
    const added = [];
    let answered = 0;
    for (const receipt of receipts) {
      const id = await receiptId(receipt);
      // One that was not asked for is not worth a signature check: its sender chose it, not this node.
      if (!asked.delete(id)) continue;
      answered++;
      if (await this.#learn(receipt)) added.push(id);
    }
    if (added.length) this.advertise(added, peer);
    // One message carries only so many, so the rest are asked for again, for as long as the peer keeps answering.
    if (answered && asked.size && this.#peers.has(peer)) peer.send({ type: 'receipt_request', ids: [...asked] });
  }

  #name(peer: PeerMessageSink, ids) {
    const shown = ids.filter(id => {
      const receipt = this.#receipts.get(id);
      return receipt && this.#shows(peer, receipt);
    });
    if (shown.length) peer.send({ type: 'receipt_summary', ids: shown });
  }
}
