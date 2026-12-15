// The buyer's side of a payment: it signs what a provider asks only when that is within the
// owner's limits (network, token, cap per payment and per day, balance, timeout), journals the
// spend, and believes a reported settlement only when the chain shows it.
import { isPaymentRequiredV2 } from '@x402/core/schemas';
import { isAddress, isHash } from 'viem';

import { PaymentError } from './payment-error.ts';
import { creditOf, journalEntry } from './payment-journal.ts';
import { SCHEME, parseResource, sameAddress } from './payment-requirements.ts';

const DAY_MS = 24 * 60 * 60 * 1000;
// A transfer authorization must last long enough to avoid rapid expire-and-lapse abuse.
const MIN_TIMEOUT_SECONDS = 30;

// The buyer's side: pays what a provider asks when that is within the owner's limits.
export class PaymentBuyer {
  #wallet;
  #journal;
  #denylist;
  // One payment at a time, so two cannot both fit under the daily cap that only one fits under.
  #turn = Promise.resolve();

  constructor({ wallet, journal, denylist }) {
    this.#wallet = wallet;
    this.#journal = journal;
    this.#denylist = denylist;
  }

  // Signs a PaymentPayload for a PaymentRequired from the peer `providerPeerId` and journals
  // the spend. Throws PaymentError when the request is outside `limits`, SanctionedAddressError
  // when the recipient is denylisted.
  pay(paymentRequired, limits, providerPeerId) {
    const paying = this.#turn.then(() => this.#pay(paymentRequired, limits, providerPeerId));
    // The next payment waits for this one whether or not it succeeded; the caller gets the failure.
    this.#turn = paying.catch(() => {});
    return paying;
  }

  async #pay(paymentRequired, limits, providerPeerId) {
    if (!isPaymentRequiredV2(paymentRequired)) throw new PaymentError('malformed', 'Not an x402 v2 payment request');
    const { credits, peerId } = parseResource(paymentRequired.resource);
    if (peerId !== providerPeerId) throw new PaymentError('wrong_resource', 'The request is for credits with another peer');

    const onNetwork = paymentRequired.accepts.filter(option => option.scheme === SCHEME && option.network === limits.network);
    if (!onNetwork.length) throw new PaymentError('network_not_allowed', `Payments are only made on ${limits.network}`);
    const requirements = onNetwork.find(option => sameAddress(option.asset, limits.asset.address));
    if (!requirements) throw new PaymentError('asset_not_allowed', `Payments are only made in ${limits.asset.address}`);

    if (!/^[1-9]\d*$/.test(requirements.amount)) throw new PaymentError('malformed', 'The amount is not a positive integer');
    const amount = BigInt(requirements.amount);
    if (amount !== BigInt(credits)) {
      throw new PaymentError('wrong_amount', `${requirements.amount} base units of the token for ${credits} base units of credit: a payment buys exactly its amount in credit`);
    }
    if (amount > BigInt(limits.maxPerPayment)) throw new PaymentError('over_payment_cap', `${requirements.amount} is above the cap for one payment`);
    const scope = { network: limits.network, asset: limits.asset.address };
    if (requirements.extra?.name !== limits.asset.name || requirements.extra?.version !== limits.asset.version) {
      throw new PaymentError('asset_not_allowed', 'The payment domain parameters do not match the configured asset');
    }
    const rawBalance = typeof limits.readBalance === 'function' ? await limits.readBalance() : limits.balance;
    if (rawBalance !== null && rawBalance !== undefined) {
      const available = BigInt(rawBalance) - this.#journal.pendingPaid(scope);
      if (amount > available) throw new PaymentError('insufficient_funds', `The wallet holds less than ${requirements.amount}`);
    }
    if (this.#journal.paidSince(Date.now() - DAY_MS, scope) + amount > BigInt(limits.maxPerDay)) {
      throw new PaymentError('over_daily_cap', `${requirements.amount} would pass the daily spending cap`);
    }
    // The authorization must neither be too short (enabling rapid lapse abuse) nor longer than the owner allows.
    if (requirements.maxTimeoutSeconds < Math.min(MIN_TIMEOUT_SECONDS, limits.maxTimeoutSeconds)) {
      throw new PaymentError('timeout_too_short', `The payment timeout of ${requirements.maxTimeoutSeconds} seconds is too short`);
    }
    if (requirements.maxTimeoutSeconds > limits.maxTimeoutSeconds) {
      throw new PaymentError('timeout_too_long', `The payment would stay valid for ${requirements.maxTimeoutSeconds} seconds`);
    }
    if (!isAddress(requirements.payTo)) throw new PaymentError('malformed', 'The recipient is not an address');
    this.#denylist.assertAllowed(requirements.payTo);

    const payload = { ...await this.#wallet.signPayment(requirements), resource: paymentRequired.resource };
    await this.#journal.record({
      ...journalEntry('paid', providerPeerId, requirements.payTo, requirements, limits.asset, payload.payload.authorization),
      transaction: '',
      status: 'signed',
      valid_before: Number(payload.payload.authorization.validBefore),
    });
    return payload;
  }

  // Journals the provider's SettlementResponse for `entry`, a payment from `pay` as the journal
  // holds it, and resolves to the credits bought. The response is only the provider's word:
  // `onChain(transaction)` resolves to whether the chain shows the transfer, and a transfer it
  // does not show is refused. Without `onChain` the payment is journaled as `unconfirmed`.
  async confirm(entry, settlement, onChain) {
    if (!settlement?.success || !isHash(settlement.transaction)) {
      throw new PaymentError(settlement?.errorReason || 'settlement_failed', `The provider did not settle the payment: ${settlement?.errorReason}`);
    }
    if (onChain && !await onChain(settlement.transaction)) {
      throw new PaymentError('not_on_chain', 'The provider reported a transfer that the chain does not show');
    }
    await this.#journal.record({ ...entry, transaction: settlement.transaction, status: onChain ? 'confirmed' : 'unconfirmed' });
    return creditOf(entry);
  }
}
