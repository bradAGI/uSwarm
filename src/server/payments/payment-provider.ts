// The provider's side of a payment, x402 v2's `exact` scheme: it quotes credit, checks a payment
// against what it asks now, and grants the credit only once a facilitator the owner chose has
// settled the transfer on chain. The PaymentRequired, PaymentPayload and SettlementResponse
// objects are x402's own, unchanged, so they can travel inside peer messages or over plain HTTP.
import { x402Version } from '@x402/core';
import { x402Facilitator } from '@x402/core/facilitator';
import { HTTPFacilitatorClient } from '@x402/core/http';
import { isPaymentPayloadV2 } from '@x402/core/schemas';
import { SettleError, VerifyError } from '@x402/core/types';
import { toFacilitatorEvmSigner } from '@x402/evm';
import { ExactEvmScheme } from '@x402/evm/exact/facilitator';
import { createWalletClient, defineChain, http, isAddress, isHash, publicActions } from 'viem';

import { formatCredits } from '../../shared/economy/money.ts';
import { PaymentError } from './payment-error.ts';
import { journalEntry, journalKey } from './payment-journal.ts';
import { SCHEME, parseResource, requirementsFor, resourceUrl, sameAddress } from './payment-requirements.ts';
import { chainIdOf } from './wallet.ts';

// A facilitator someone else runs, at a URL the owner chose. There is deliberately no default:
// x402's own client falls back to a public facilitator when it is given no URL.
export function remoteFacilitator(url) {
  if (!url) throw new Error('A facilitator URL is required');
  return new HTTPFacilitatorClient({ url });
}

// The owner's own facilitator, in this process: `account` is a viem account of the owner's
// that holds the chain's native coin and pays the gas for every settlement.
export function selfFacilitator({ network, rpcUrl, account }) {
  const chain = defineChain({
    id: chainIdOf(network),
    name: network,
    nativeCurrency: { name: 'Ether', symbol: 'ETH', decimals: 18 },
    rpcUrls: { default: { http: [rpcUrl] } },
  });
  const client = createWalletClient({ account, chain, transport: http(rpcUrl) }).extend(publicActions);
  // viem's client types need strictNullChecks to be read as an object.
  const signer = toFacilitatorEvmSigner({ ...(client as any), address: account.address });
  return new x402Facilitator().register(network, new ExactEvmScheme(signer));
}

// The provider's side: asks for payment and turns a settled payment into credits.
export class PaymentProvider {
  #peerId;
  #facilitator;
  #journal;
  #denylist;
  #newestBlock;
  // Authorizations being settled right now, so the same one sent twice at once settles once.
  #settling = new Set();

  // `facilitator` comes from `remoteFacilitator` or `selfFacilitator`. `newestBlock()` resolves
  // to the chain's newest block number as a decimal string, or to null when there is no RPC
  // server to ask; it is noted with each payment about to be settled.
  constructor({ peerId, facilitator, journal, denylist, newestBlock = async () => null }) {
    this.#peerId = peerId;
    this.#facilitator = facilitator;
    this.#journal = journal;
    this.#denylist = denylist;
    this.#newestBlock = newestBlock;
  }

  // The PaymentRequired for `credits` base units of credit, which cost as many base units of the token.
  quote(credits, terms) {
    if (!Number.isSafeInteger(credits) || credits <= 0) throw new PaymentError('wrong_resource', 'Credits must be a positive integer');
    return {
      x402Version,
      resource: { url: resourceUrl(this.#peerId, credits), description: `${formatCredits(credits)} µSwarm credits, for service from this peer only` },
      accepts: [requirementsFor(credits, terms)],
    };
  }

  // Verifies and settles a PaymentPayload from the peer `payerPeerId`. Resolves, only after the
  // transfer has settled, to { credits, amount, transaction, payer, settlement }, where
  // `settlement` is the facilitator's SettlementResponse. Throws PaymentError or SanctionedAddressError.
  async settle(payload, terms, payerPeerId) {
    if (!isPaymentPayloadV2(payload)) throw new PaymentError('malformed', 'Not an x402 v2 payment payload');
    const { credits, peerId } = parseResource(payload.resource);
    if (peerId !== this.#peerId) throw new PaymentError('wrong_resource', 'The payment is for another provider');
    const authorization: any = payload.payload?.authorization;
    if (!authorization || !isAddress(authorization.from) || !isHash(authorization.nonce)
      || !/^\d+$/.test(authorization.value) || !/^\d+$/.test(authorization.validBefore)) {
      throw new PaymentError('malformed', 'The payment carries no transfer authorization');
    }

    // The payload is checked against what this provider asks now, never against what the payload claims was asked.
    const expected = requirementsFor(credits, terms);
    const { accepted } = payload;
    if (accepted.scheme !== SCHEME) throw new PaymentError('wrong_scheme', `Only the ${SCHEME} scheme is accepted`);
    if (accepted.network !== expected.network) throw new PaymentError('wrong_network', `Payment must be on ${expected.network}`);
    if (!sameAddress(accepted.asset, expected.asset)) throw new PaymentError('wrong_asset', `Payment must be in ${expected.asset}`);
    if (!sameAddress(accepted.payTo, expected.payTo) || !sameAddress(authorization.to, expected.payTo)) {
      throw new PaymentError('wrong_pay_to', `Payment must go to ${expected.payTo}`);
    }
    if (accepted.amount !== expected.amount || authorization.value !== expected.amount) {
      throw new PaymentError('wrong_amount', `${credits} base units of credit cost ${expected.amount} base units of the token`);
    }
    if (terms.minSale && credits < terms.minSale) {
      throw new PaymentError('below_minimum', `Payments must buy at least ${terms.minSale} base units of credit`);
    }
    const nowSec = Math.floor(Date.now() / 1000);
    if (BigInt(authorization.validBefore) * 1000n <= BigInt(Date.now())) {
      throw new PaymentError('expired', 'The transfer authorization has expired');
    }
    if (terms.maxTimeoutSeconds && BigInt(authorization.validBefore) > BigInt(nowSec + terms.maxTimeoutSeconds + 60)) {
      throw new PaymentError('timeout_too_long', `The authorization stays valid past the ${terms.maxTimeoutSeconds}s limit`);
    }
    this.#denylist.assertAllowed(authorization.from);

    const scope = { network: expected.network, asset: expected.asset };
    const key = journalKey({ direction: 'received', wallet: authorization.from, nonce: authorization.nonce, ...scope });
    const begun = this.#journal.find('received', authorization.from, authorization.nonce, scope);
    // One that was begun and never seen to settle may be tried again: the chain carries out an authorization once.
    if (this.#settling.has(key) || begun?.status === 'settled') {
      throw new PaymentError('replay', 'This payment has already been used');
    }
    this.#settling.add(key);
    try {
      const entry = {
        ...journalEntry('received', payerPeerId, authorization.from, expected, terms.asset, authorization),
        pay_to: expected.payTo,
        valid_before: Number(authorization.validBefore),
        // The first attempt's block stands: the transfer may have happened at any time since.
        from_block: begun?.from_block ?? await this.#newestBlock(),
      };
      // Written before the facilitator can move anything, so that a crash from here on leaves a trace to follow.
      const noteIntent = () => this.#journal.record({ ...entry, transaction: '', status: 'settling' });
      const settlement = await this.#settleThroughFacilitator(payload, expected, noteIntent);
      await this.#journal.record({ ...entry, transaction: settlement.transaction, status: 'settled' });
      return { credits, amount: expected.amount, transaction: settlement.transaction, payer: authorization.from, settlement };
    } finally {
      this.#settling.delete(key);
    }
  }

  async #settleThroughFacilitator(payload, requirements, noteIntent) {
    let verified;
    let settlement;
    try {
      verified = await this.#facilitator.verify(payload, requirements);
      if (verified.isValid) {
        await noteIntent();
        settlement = await this.#facilitator.settle(payload, requirements);
      }
    } catch (e) {
      // A remote facilitator answers a refusal with an HTTP error, which its client throws.
      if (e instanceof VerifyError || e instanceof SettleError) throw new PaymentError('facilitator_refused', e.message);
      throw e;
    }
    if (!verified.isValid) {
      throw new PaymentError('facilitator_refused', `The facilitator rejected the payment: ${verified.invalidReason}`);
    }
    if (!settlement.success || !isHash(settlement.transaction)) {
      throw new PaymentError('settlement_failed', `The payment did not settle: ${settlement.errorReason}`);
    }
    return settlement;
  }
}
