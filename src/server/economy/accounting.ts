// The one place for the rules of credit: what is booked when a request ends, the receipt both
// sides sign over it, and how far a peer may draw on this node (its credit line).
import { EventEmitter } from 'node:events';

import { cost } from '../../shared/economy/pricing.ts';
import { countersign, receiptBody, receiptId, signAsProvider } from '../../shared/economy/receipts.ts';
import { creditLine, leaderboard, standing, unbacked } from '../../shared/economy/standing.ts';
import type { Ledger } from './ledger.ts';
import { log } from '../core/logger.ts';

// How long a consumer has to return a receipt offer with its signature.
const COUNTERSIGN_TIMEOUT_MS = 30_000;
// A peer that lets this many offers in a row go unsigned is not served again while this node runs.
// Each unsigned reply is work this node can show to nobody else, so this, plus whatever was
// in flight when the last one lapsed, is the most one peer can take that way.
export const MAX_UNSIGNED_IN_A_ROW = 3;
// Replies this node was given whose offer has not arrived; past it the oldest is no longer waited for.
const MAX_EXPECTED_OFFERS = 256;
// Anyone can sign receipts between identities of their own, so the known peers have no useful bound; the page gets the top of the ranking.
export const LEADERBOARD_ROWS = 100;
// A peer that pays is asked for enough credit to cover the request in hand this many times
// over: payments are final, so each one is kept small, and one per request would cost more
// in fees than it moves.
export const TOP_UP_REQUESTS = 4;

const keyOf = (peerId, jobId) => `${peerId} ${jobId}`;

// Credits between this node and everyone else. One rule each for what is booked when a
// request has been answered, for the receipt both sides sign over it, and for how far a
// peer may draw on this node.
//
// The ledger is the truth about this node's own dealings: what it served and used is
// booked there whether or not a receipt follows, and standing reads this node's own edges
// from it. Receipts are what this node can show to others, and all it knows of dealings
// it took no part in. So the two cannot disagree: no decision reads this node's own
// dealings from a receipt.
//
// Credit a peer bought with money is a separate thing, and is not reputation. It pays for
// what this node served the peer of models that may be sold, first what was served already
// and then what is served next, and whatever it has paid for is left out of the peer's
// debts here. It is never an edge of the served graph, so it earns no standing with this
// node or any other, cannot be spent by another peer, and is on no leaderboard.
//
// A request is `{ peer: { peerId, publicKey }, jobId, modelId, price, nonce }` and `billed`
// is what `billedRequest` gave for it: the tokens, which cost what `cost` says at that price. Emits `changed` when an account, a standing or the
// receipts held change.
// A request as it is booked: who the other side is, and the terms its receipt names.
export interface AccountedRequest {
  peer: { peerId: string; publicKey: string };
  jobId: string;
  modelId: string;
  price: { input: number; output: number };
  nonce: string;
}

export class Accounting extends EventEmitter {
  #identity;
  #ledger: Ledger;
  #receipts;
  #settings;
  #bought;
  #countersignTimeoutMs;
  #dealingsNow = null;
  // Standing is a maximum flow over the receipts, so it is worked out once per peer and
  // kept until a receipt or a booking changes what it rests on.
  #standings = new Map(); // "evaluator subject" -> the result of `standing`
  #owedOnTrust = null;
  #ranking = null;
  #awaited = new Map(); // "peer job" -> { id, timer }: an offer of ours the consumer has yet to sign
  #expected = new Map(); // "peer job" -> the receipt body this node worked out for a reply it was given
  #unsigned = new Map(); // peer id -> the offers in a row it has let lapse

  // `bought(peerId)` is the credit a peer has bought from this node in settled payments
  // (the payment journal's figure); call `purchased()` whenever it has grown.
  constructor({ identity, ledger, receipts, settings, bought = () => 0, countersignTimeoutMs = COUNTERSIGN_TIMEOUT_MS }: {
    identity: any;
    ledger: Ledger;
    receipts: any;
    settings: any;
    bought?: (peerId: string) => number;
    countersignTimeoutMs?: number;
  }) {
    super();
    this.#identity = identity;
    this.#ledger = ledger;
    this.#receipts = receipts;
    this.#settings = settings;
    this.#bought = bought;
    this.#countersignTimeoutMs = countersignTimeoutMs;
    // The count of receipts held moves the moment the store takes one in, so what is worked out from them must too.
    receipts.on('changed', () => this.#forget());
  }

  // A peer's account as the owner sees it: the credits exchanged, its standing here, how
  // many more credits it may draw right now, what is left of the credit it bought (good for
  // models that may be sold, on top of `credit`), and the receipt offers in a row it left unsigned.
  account(peerId) {
    const { served, used, payable } = this.#ledger.account(peerId);
    return {
      served,
      used,
      standing: this.#standing(this.#identity.peerId, peerId).standing,
      credit: Math.max(0, this.#lineOf(peerId, false)),
      prepaid: Math.max(0, this.#bought(peerId) - payable),
      unsigned_receipts: this.#unsigned.get(peerId) ?? 0,
    };
  }

  totals() {
    return this.#ledger.totals();
  }

  // The receipts this node is a party to: its dealings, dated and by model, where both sides signed.
  ownReceipts() {
    return this.#receipts.own();
  }

  // The answers to requests for a model that the receipts held here record.
  answered(modelId) {
    return this.#receipts.answered(modelId);
  }

  get receiptsHeld() {
    return this.#receipts.size;
  }

  // The best-ranked peers by the service they gave that reaches this node, and this node itself. Not to be modified.
  leaderboard() {
    if (!this.#ranking) {
      const rows = leaderboard(this.#receipts.graph, this.#identity.peerId, this.#ledger.accounts());
      const top = rows.slice(0, LEADERBOARD_ROWS);
      this.#ranking = top.some(row => row.peer_id === this.#identity.peerId) ? top : [...top, rows.find(row => row.peer_id === this.#identity.peerId)];
    }
    return this.#ranking;
  }

  // This node's standing with a peer, in credits, as the receipts held here have that peer
  // see it. The peer reads its own dealings from its ledger, so this is an estimate.
  standingWith(peerId) {
    return this.#standing(peerId, this.#identity.peerId).standing;
  }

  // Whether the peer has left so many offers unsigned that it is no longer served.
  withholdsReceipts(peerId) {
    return (this.#unsigned.get(peerId) ?? 0) >= MAX_UNSIGNED_IN_A_ROW;
  }

  // Sets `credits` aside for a request of the peer's before it is served. Returns the function
  // that frees them again, or null when the peer's credit line does not reach that far.
  // `forSale` says whether the model asked for may be sold: only then does bought credit count.
  reserve(peerId, credits, forSale) {
    return this.#ledger.reserve(peerId, credits, this.#lineOf(peerId, forSale, true));
  }

  // How many credits a peer could still set aside for a request of a model that is not sold:
  // its line less what its requests in flight hold. It is what the peer is told it may spend here.
  creditLeft(peerId, forSale = false) {
    return Math.max(0, this.#lineOf(peerId, forSale, true) - this.#ledger.held(peerId));
  }

  // How much credit a peer would have to buy for a request of `credits`, for a model that may
  // be sold, to fit its line `TOP_UP_REQUESTS` times over. What it buys pays first for what it
  // was already served, so a peer this node extends credit to pays after the fact, a little at
  // a time, and one it extends none buys a little ahead. Zero when its line is long enough
  // and only requests in flight stand in the way.
  topUp(peerId, credits) {
    const target = TOP_UP_REQUESTS * credits;
    const bought = this.#bought(peerId);
    const short = target - this.#lineOf(peerId, true);
    if (short <= 0) return 0;
    if (this.#lineAfterBuying(peerId, bought + short) >= target) return short;
    // Paying for past service did not lengthen the line by as much (a cap on trust is in the
    // way). Past everything owed, each credit bought is one more credit to draw.
    const owed = Math.max(0, this.#ledger.account(peerId).payable - bought);
    return owed + Math.max(0, target - this.#lineAfterBuying(peerId, bought + owed));
  }

  // Tells the books that the credit some peer bought has grown.
  purchased() {
    this.#changed();
  }

  // Books a request this node answered, of a model that may be sold when `forSale`. Resolves
  // to the receipt offer for the consumer to sign, or to null when the amounts make no valid receipt.
  async served({ peer, jobId, ...terms }: AccountedRequest, billed, forSale) {
    const credits = cost(billed, terms.price);
    // Booked before anything is awaited: in the turn the reservation is released, so the peer's line never looks longer than it is.
    const booked = this.#book(peer.peerId, { served: credits, payable: forSale ? credits : 0 });
    const body = this.#bodyOf(this.#identity, peer, terms, billed);
    await booked;
    if (!body) return null;
    const offer = await signAsProvider(body, this.#identity.privateKey);
    const key = keyOf(peer.peerId, jobId);
    // A job id used twice leaves the first offer without an answer.
    if (this.#awaited.has(key)) this.#lapsed(key, peer.peerId);
    this.#awaited.set(key, {
      id: await receiptId(body),
      jobId,
      peerId: peer.peerId,
      offer,
      timer: setTimeout(() => this.#lapsed(key, peer.peerId), this.#countersignTimeoutMs),
    });
    return offer;
  }

  // Any receipt offers still awaiting `peerId`'s countersignature (re-sent on reconnect if a link dropped before delivery).
  pendingOffersFor(peerId) {
    return [...this.#awaited.values()]
      .filter(entry => entry.peerId === peerId)
      .map(({ jobId, offer }) => ({ jobId, offer }));
  }

  // Drops a pending offer that could not be delivered (e.g. peer disconnected before it was sent),
  // so the peer is not penalized for failing to sign an offer it never received.
  cancelAwaited(peerId, jobId) {
    const key = keyOf(peerId, jobId);
    const awaited = this.#awaited.get(key);
    if (!awaited) return;
    clearTimeout(awaited.timer);
    this.#awaited.delete(key);
  }

  // Takes the consumer's signature on an offer of ours. Resolves to whether the receipt is
  // the one offered, fully signed, and now stored.
  async countersigned(peerId, jobId, receipt) {
    const key = keyOf(peerId, jobId);
    const awaited = this.#awaited.get(key);
    // The id covers every field both sides agreed on, so the same id is the same receipt.
    if (!awaited || await receiptId(receipt) !== awaited.id) return false;
    // The signatures are checked on the way into the store, unless gossip already brought the receipt there.
    if (!this.#receipts.has(awaited.id) && !await this.learn(receipt)) return false;
    clearTimeout(awaited.timer);
    this.#awaited.delete(key);
    if (this.#unsigned.delete(peerId)) this.emit('changed');
    return true;
  }

  // Books a request a peer answered for this node, and notes the receipt this node expects to be offered for it.
  async used({ peer, jobId, ...terms }: AccountedRequest, billed) {
    const booked = this.#book(peer.peerId, { used: cost(billed, terms.price) });
    const body = this.#bodyOf(peer, this.#identity, terms, billed);
    if (body) {
      this.#expected.set(keyOf(peer.peerId, jobId), body);
      if (this.#expected.size > MAX_EXPECTED_OFFERS) this.#expected.delete(this.#expected.keys().next().value);
    }
    await booked;
  }

  // Answers a provider's offer. Resolves to `{ receipt }`, signed by both and stored, when it
  // says what this node worked out for itself; to `{ refused, modelId }` naming what differs,
  // and the model the reply was of, when it does not; and to null when no reply of that peer's
  // is waiting for an offer.
  async offered(peerId, jobId, offer) {
    const key = keyOf(peerId, jobId);
    const expected = this.#expected.get(key);
    if (!expected) return null;
    this.#expected.delete(key);
    const answer = await countersign(offer, expected, this.#identity.privateKey);
    if (answer.refused) return { ...answer, modelId: expected.model_id };
    await this.learn(answer.receipt);
    return answer;
  }

  // Stores a receipt from anywhere if it verifies and is new. Resolves to whether it was added.
  // Like a booking, it is announced only once it is on disk.
  async learn(receipt) {
    const added = await this.#receipts.add(receipt, Date.now());
    if (added) this.emit('changed');
    return added;
  }

  // Resolves once every booking and receipt that was under way is on disk.
  async close() {
    for (const { timer } of this.#awaited.values()) clearTimeout(timer);
    this.#awaited.clear();
    await Promise.all([this.#ledger.close(), this.#receipts.close()]);
  }

  #bodyOf(provider, consumer, { modelId, price, nonce }, billed) {
    return receiptBody({ provider, consumer, modelId, price, nonce, tokens: billed, timestamp: Date.now() });
  }

  // What is worked out from the ledger is dropped at once, since the ledger in memory has
  // changed; the change is announced only once it is on disk, so nothing shown or acted on
  // is a booking a crash could still lose.
  #book(peerId, entry) {
    const saved = this.#ledger.record(peerId, entry);
    this.#forget();
    return saved.then(() => this.emit('changed'));
  }

  #lapsed(key, peerId) {
    clearTimeout(this.#awaited.get(key).timer);
    this.#awaited.delete(key);
    this.#unsigned.set(peerId, (this.#unsigned.get(peerId) ?? 0) + 1);
    log.warn(`[p2p] ${peerId} did not sign the receipt for a reply it was given`);
    this.emit('changed');
  }

  #changed() {
    this.#forget();
    this.emit('changed');
  }

  #forget() {
    this.#standings.clear();
    this.#dealingsNow = null;
    this.#owedOnTrust = null;
    this.#ranking = null;
  }

  #standing(evaluator, subject) {
    const key = `${evaluator} ${subject}`;
    if (!this.#standings.has(key)) {
      const accounts = evaluator === this.#identity.peerId ? this.#dealings() : undefined;
      this.#standings.set(key, standing(this.#receipts.graph, evaluator, subject, accounts));
    }
    return this.#standings.get(key);
  }

  // This node's own dealings as its credit decisions read them: what bought credit has paid
  // for is not owed, so it is left out of what each peer was served. When `includeOtherHeldFor`
  // is set, in-flight reservations held by every OTHER peer are counted as served so concurrent
  // newcomers or peers sharing a 2-hop intermediary cannot overshoot the trust budget together.
  #dealings() {
    this.#dealingsNow ??= this.#dealingsIf(peerId => this.#bought(peerId));
    return this.#dealingsNow;
  }

  #dealingsIf(bought, excludeHeldFor = null) {
    const accounts = this.#ledger.accounts().map(account => ({ ...account, served: account.served - Math.min(bought(account.peer_id), account.payable) }));
    if (excludeHeldFor === null || !this.#ledger.hasReservations) return accounts;
    const byPeer = new Map(accounts.map(a => [a.peer_id, a]));
    for (const [peerId, held] of this.#ledger.reservedEntries()) {
      if (peerId === excludeHeldFor) continue;
      // Subtract only the portion of `held` that is not already covered by that peer's prepaid balance.
      const existing = byPeer.get(peerId);
      const prepaid = Math.max(0, bought(peerId) - (existing?.payable ?? 0));
      const trustHeld = Math.max(0, held - prepaid);
      if (!trustHeld) continue;
      if (existing) existing.served += trustHeld;
      else byPeer.set(peerId, { peer_id: peerId, served: trustHeld, used: 0, payable: 0 });
    }
    return [...byPeer.values()];
  }

  #limits() {
    return {
      unconfirmedCap: this.#settings.get('receipt_credit_cap'),
      newcomerAllowance: this.#settings.get('newcomer_credit'),
      newcomerBudget: this.#settings.get('newcomer_credit_budget'),
    };
  }

  // How many more credits a peer may draw: its standing here, with the part that rests on
  // other peers' receipts capped, plus what is left for it of the credit given on trust.
  // For a model that may be sold, what is left of the credit it bought comes on top, whole:
  // it is settled value, so no cap on trust applies to it.
  #lineOf(peerId, forSale, countOtherHeld = false) {
    let accountStanding;
    let owed;
    if (countOtherHeld && this.#ledger.hasOtherReservations(peerId)) {
      const dealings = this.#dealingsIf(other => this.#bought(other), peerId);
      accountStanding = standing(this.#receipts.graph, this.#identity.peerId, peerId, dealings);
      owed = unbacked(this.#receipts.graph, this.#identity.peerId, dealings);
    } else {
      this.#owedOnTrust ??= unbacked(this.#receipts.graph, this.#identity.peerId, this.#dealings());
      accountStanding = this.#standing(this.#identity.peerId, peerId);
      owed = this.#owedOnTrust;
    }
    const line = creditLine(accountStanding, owed, this.#limits());
    return forSale ? Math.max(0, line) + Math.max(0, this.#bought(peerId) - this.#ledger.account(peerId).payable) : line;
  }

  // The line a peer would have, for a model that may be sold, had it bought `bought` credits in all.
  #lineAfterBuying(peerId, bought) {
    const [graph, self] = [this.#receipts.graph, this.#identity.peerId];
    const dealings = this.#dealingsIf(other => (other === peerId ? bought : this.#bought(other)));
    const line = creditLine(standing(graph, self, peerId, dealings), unbacked(graph, self, dealings), this.#limits());
    return Math.max(0, line) + Math.max(0, bought - this.#ledger.account(peerId).payable);
  }
}
