// Credit bought from peers and sold to them over the wire, through the cashier: the
// `payment_required`, `payment`, `payment_response` and `payment_query` messages.
import { PaymentError } from '../payments/payment-error.ts';
import { partyOf } from './party-of.ts';
import type { PeerSession } from './peer-session.ts';
import { log } from '../core/logger.ts';

// Per-peer payment/query rate limit so one peer cannot flood facilitator/RPC calls.
const PAYMENT_RATE_WINDOW_MS = 60_000;
const MAX_PAYMENTS_PER_WINDOW = 20;
const MAX_TRACKED_PAYMENT_PEERS = 512;

// Credit bought from peers and sold to them over the wire (`payment_required`, `payment`,
// `payment_response`, `payment_query`), through the cashier (src/server/payments/cashier.ts). `isLive(session)`
// says whether a session's peer is still connected, and `changed` is called once what a payment
// did is known. A provider that says nothing of a payment for `replyInactivityMs` is given up on.
export class PeerPayments {
  #cashier;
  #accounting;
  #isLive;
  #changed;
  #replyInactivityMs;
  #paying = new Map(); // nonce of a payment of ours -> { session, answered, failed } while its provider has yet to answer
  #buying = new Map(); // peerId -> in-flight #buyCredit promise so concurrent requests don't double-pay
  #paymentHits = new Map(); // peerId -> timestamps of recent inbound payment/payment_query messages

  constructor({ cashier, accounting, isLive, changed, replyInactivityMs }) {
    this.#cashier = cashier;
    this.#accounting = accounting;
    this.#isLive = isLive;
    this.#changed = changed;
    this.#replyInactivityMs = replyInactivityMs;
  }

  // Whether a peer may send another payment or payment query now.
  #allowPaymentMessage(peerId) {
    const now = performance.now();
    const recent = (this.#paymentHits.get(peerId) ?? []).filter(at => now - at < PAYMENT_RATE_WINDOW_MS);
    if (recent.length >= MAX_PAYMENTS_PER_WINDOW) {
      this.#paymentHits.set(peerId, recent);
      return false;
    }
    recent.push(now);
    this.#paymentHits.delete(peerId);
    this.#paymentHits.set(peerId, recent);
    if (this.#paymentHits.size > MAX_TRACKED_PAYMENT_PEERS) {
      this.#paymentHits.delete(this.#paymentHits.keys().next().value);
    }
    return true;
  }

  // Pays a peer for the credit it offered and resolves once the payment has settled and this
  // node believes it. Throws PaymentError when no payment was made, or none this node can confirm.
  buyCredit(session, quote) {
    const peerId = session.remotePeerId;
    if (!this.#buying.has(peerId)) {
      const buying = this.#executeBuyCredit(session, quote).finally(() => this.#buying.delete(peerId));
      this.#buying.set(peerId, buying);
    }
    return this.#buying.get(peerId);
  }

  async #executeBuyCredit(session: PeerSession, quote) {
    if (!this.#isLive(session)) throw new PaymentError('no_answer', 'The peer disconnected before payment began');
    const payload = await this.#cashier.pay(partyOf(session), quote);
    if (!this.#isLive(session)) throw new PaymentError('no_answer', 'The peer disconnected before the payment could be sent');
    const { nonce } = payload.payload.authorization;
    const key = nonce.toLowerCase();
    const settlement = await new Promise((answered, failed) => {
      const timeout = setTimeout(() => failed(new PaymentError('no_answer', 'The peer did not say what became of the payment')), this.#replyInactivityMs);
      this.#paying.set(key, { session, answered, failed, timeout });
      session.send({ type: 'payment', payload });
    }).finally(() => {
      const pending = this.#paying.get(key);
      if (pending) clearTimeout(pending.timeout);
      this.#paying.delete(key);
    });
    await this.#cashier.resolve(session.remotePeerId, nonce, settlement);
    this.#changed();
    return BigInt(payload.accepted.amount);
  }

  // A provider's word on a payment of ours: the answer a payment in hand is waiting for, or
  // the answer to what this node asked on connecting about one whose first answer was lost.
  async answered(session, nonce, settlement) {
    const waiting = this.#paying.get(nonce.toLowerCase());
    if (waiting?.session === session) return waiting.answered(settlement);
    try {
      await this.#cashier.resolve(session.remotePeerId, nonce, settlement);
    } catch (e) {
      if (!(e instanceof PaymentError)) throw e;
      log.warn(`[p2p] a payment to ${session.remotePeerId} stays unconfirmed: ${e.reason}`);
    }
    this.#changed();
  }

  // A peer's `payment` message: settles its payment for credit, and tells it how that went,
  // unless it sent too many of late.
  received(session, payload) {
    if (!this.#allowPaymentMessage(session.remotePeerId)) return;
    return this.#sellCredit(session, payload);
  }

  // Settles a peer's payment for credit, and tells it how that went.
  async #sellCredit(session: PeerSession, payload) {
    const settlement = await this.#cashier.settle(session.remotePeerId, payload);
    session.send({ type: 'payment_response', nonce: payload.payload.authorization.nonce, settlement });
  }

  // A peer's `payment_query`: tells it what became of a payment of its, from the journal,
  // unless it sent too many of late.
  async queried(session: PeerSession, { payer, nonce }) {
    if (!this.#allowPaymentMessage(session.remotePeerId)) return;
    session.send({ type: 'payment_response', nonce, settlement: await this.#cashier.lookup(session.remotePeerId, payer, nonce) });
  }

  // Tells a peer about to be refused for lack of credit what credit it can buy, if any is sold:
  // enough for a request of `credits` a few times over (`Accounting.topUp`).
  async offerCredit(session: PeerSession, jobId, credits) {
    if (!this.#cashier.accepting) return;
    const offer = await this.#cashier.quote(this.#accounting.topUp(session.remotePeerId, credits));
    if (offer) session.send({ type: 'payment_required', job_id: jobId, ...offer });
  }

  // A closed connection can never say what became of a payment sent on it.
  disconnected(session) {
    for (const payment of this.#paying.values()) {
      if (payment.session === session) payment.failed(new PaymentError('no_answer', 'The peer disconnected before it said what became of the payment'));
    }
  }
}
