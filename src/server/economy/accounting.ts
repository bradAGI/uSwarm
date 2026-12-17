// The one place for the rules of credit: what is booked when a request ends, the receipt both
// sides sign over it, and how far a peer may draw on this node (its credit line).
import { EventEmitter } from 'node:events';

import { DEFAULT_IDLE_UNCHOKE_CAP } from '../../shared/economy/credits.ts';
import { cost } from '../../shared/economy/pricing.ts';
import { countersign, receiptBody, receiptId, signAsProvider } from '../../shared/economy/receipts.ts';
import { creditLine, leaderboard, standing, unbacked } from '../../shared/economy/standing.ts';
import type { Ledger } from './ledger.ts';
import { log } from '../core/logger.ts';

// Trust debt older than this ages out of `owedOnTrust` so throwaway identities cannot exhaust
// `newcomer_credit_budget` permanently.
export const TRUST_DEBT_TTL_MS = 30 * 24 * 60 * 60 * 1000;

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
  #countersignTimeoutMs;
  #dealingsNow = null;
  // Standing is a maximum flow over the receipts, so it is worked out once per peer and
  // kept until a receipt or a booking changes what it rests on.
  #standings = new Map(); // "evaluator subject" -> the result of `standing`
  #heldLines = new Map(); // "peerId" -> cached `#lineOf(peerId, true)` for `#heldLinesVersion`
  #heldLinesVersion = -1;
  #owedOnTrust = null;
  #ranking = null;
  #awaited = new Map(); // "peer job" -> { id, timer }: an offer of ours the consumer has yet to sign
  #expected = new Map(); // "peer job" -> the receipt body this node worked out for a reply it was given
  #unsigned = new Map(); // peer id -> the offers in a row it has let lapse

  constructor({ identity, ledger, receipts, settings, countersignTimeoutMs = COUNTERSIGN_TIMEOUT_MS }: {
    identity: any;
    ledger: Ledger;
    receipts: any;
    settings: any;
    countersignTimeoutMs?: number;
  }) {
    super();
    this.#identity = identity;
    this.#ledger = ledger;
    this.#receipts = receipts;
    this.#settings = settings;
    this.#countersignTimeoutMs = countersignTimeoutMs;
    // The count of receipts held moves the moment the store takes one in, so what is worked out from them must too.
    receipts.on('changed', () => this.#forget());
  }

  // A peer's account as the owner sees it: the credits exchanged, its standing here, how
  // many more credits it may draw right now, and the receipt offers in a row it left unsigned.
  account(peerId) {
    const { served, used } = this.#ledger.account(peerId);
    return {
      served,
      used,
      standing: this.#standing(this.#identity.peerId, peerId).standing,
      credit: Math.max(0, this.#lineOf(peerId)),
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

  // Whether `peerId` has directly served this node (bilateral verified contribution in our own
  // ledger) — never a self-claimed catalog, and never unconfirmed 2-hop receipts that must stay
  // bounded by `receipt_credit_cap`.
  hasVerifiedContribution(peerId) {
    return this.#ledger.account(peerId).used > 0;
  }

  // Sets `credits` aside for a request of the peer's before it is served. Returns the function
  // that frees them again, or null when the peer's credit line does not reach that far.
  reserve(peerId, credits) {
    return this.#ledger.reserve(peerId, credits, this.#lineOf(peerId, true));
  }

  // Reserves `credits` against an extended, per-peer capped allowance for idle seeding, so an
  // idle-unchoked peer still has in-flight reservations and bounded debt rather than unlimited credit.
  reserveIdle(peerId, credits) {
    const idleCap = Math.max(this.#settings.get('newcomer_credit') * 4, DEFAULT_IDLE_UNCHOKE_CAP);
    const usedIdle = this.#ledger.unchoked(peerId);
    const idleLeft = Math.max(0, idleCap - usedIdle);
    if (idleLeft <= 0) return null;
    const extendedLine = Math.max(0, this.#lineOf(peerId, true)) + idleLeft;
    return this.#ledger.reserve(peerId, credits, extendedLine);
  }

  // How many credits a peer could still set aside for a request: its line less what its requests
  // in flight hold. It is what the peer is told it may spend here.
  creditLeft(peerId) {
    return Math.max(0, this.#lineOf(peerId, true) - this.#ledger.held(peerId));
  }

  // Books a request this node answered. Resolves to the receipt offer for the consumer to sign,
  // or to null when the amounts make no valid receipt.
  async served({ peer, jobId, ...terms }: AccountedRequest, billed, { unchoked = false }: { unchoked?: boolean } = {}) {
    const credits = cost(billed, terms.price);
    // Booked before anything is awaited: in the turn the reservation is released, so the peer's line never looks longer than it is.
    const booked = this.#book(peer.peerId, unchoked ? { served: credits, unchoked: credits } : { served: credits });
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

  #forget() {
    this.#standings.clear();
    this.#heldLines.clear();
    this.#heldLinesVersion = -1;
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

  // This node's own dealings as its credit decisions read them. When `excludeHeldFor` is set,
  // in-flight reservations held by every OTHER peer are counted as served so concurrent
  // newcomers or peers sharing a 2-hop intermediary cannot overshoot the trust budget together.
  #dealings() {
    this.#dealingsNow ??= this.#dealingsWithHeld();
    return this.#dealingsNow;
  }

  #dealingsWithHeld(excludeHeldFor = null) {
    const accounts = this.#ledger.accounts().map(account => ({ ...account }));
    if (excludeHeldFor === null || !this.#ledger.hasReservations) return accounts;
    const byPeer = new Map(accounts.map(a => [a.peer_id, a]));
    for (const [peerId, held] of this.#ledger.reservedEntries()) {
      if (peerId === excludeHeldFor) continue;
      const existing = byPeer.get(peerId);
      if (existing) existing.served += held;
      else byPeer.set(peerId, { peer_id: peerId, served: held, used: 0, payable: 0 });
    }
    return [...byPeer.values()];
  }

  // Dealings adjusted for computing `owedOnTrust`: idle-unchoked debt and stale trust debt older
  // than `TRUST_DEBT_TTL_MS` are excluded so neither idle seeding nor abandoned throwaway
  // identities can permanently exhaust `newcomer_credit_budget` for honest newcomers.
  #dealingsForTrust(accounts, now = Date.now()) {
    return accounts.map(a => {
      const unchoked = this.#ledger.unchoked(a.peer_id);
      const trustServed = Math.max(0, a.served - unchoked);
      const servedAt = this.#ledger.trustServedAt(a.peer_id);
      const expired = servedAt > 0 && (now - servedAt) > TRUST_DEBT_TTL_MS;
      return { ...a, served: expired ? 0 : trustServed };
    });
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
  #lineOf(peerId, countOtherHeld = false) {
    let accountStanding;
    let owed;
    if (countOtherHeld && this.#ledger.hasOtherReservations(peerId)) {
      const ver = this.#ledger.reservationVersion;
      if (this.#heldLinesVersion !== ver) {
        this.#heldLines.clear();
        this.#heldLinesVersion = ver;
      }
      if (this.#heldLines.has(peerId)) return this.#heldLines.get(peerId);
      const dealings = this.#dealingsWithHeld(peerId);
      accountStanding = standing(this.#receipts.graph, this.#identity.peerId, peerId, dealings);
      owed = unbacked(this.#receipts.graph, this.#identity.peerId, this.#dealingsForTrust(dealings));
      const line = creditLine(accountStanding, owed, this.#limits());
      this.#heldLines.set(peerId, line);
      return line;
    }
    this.#owedOnTrust ??= unbacked(this.#receipts.graph, this.#identity.peerId, this.#dealingsForTrust(this.#dealings()));
    accountStanding = this.#standing(this.#identity.peerId, peerId);
    owed = this.#owedOnTrust;
    return creditLine(accountStanding, owed, this.#limits());
  }
}
