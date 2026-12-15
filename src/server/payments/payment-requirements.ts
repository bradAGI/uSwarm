// What a payment is for and on what terms, as both sides read it: the x402 `exact` requirements
// a provider asks, and the resource URL that names the provider and the credits bought.
//
// A payment buys one base unit of credit for each base unit of the token (a token of six decimals,
// src/server/config/settings-store.ts), so there is no exchange rate to agree on, and none to get wrong.
// Amounts are integers in the token's base units (USDC has six decimals, so 1 USDC is 1000000).
//   asset:  { address, name, version, decimals }  name and version are the token's EIP-712 domain
//   terms:  { network, asset, payTo, maxTimeoutSeconds }                           what a provider asks
//   limits: { network, asset, maxPerPayment, maxPerDay, maxTimeoutSeconds, balance }  what a buyer allows
// `balance` is what the buyer's wallet holds, or null when that could not be read.
import { isAddress, isAddressEqual } from 'viem';

import { PaymentError } from './payment-error.ts';

export const SCHEME = 'exact';
const RESOURCE = /^sidecar:\/\/([0-9a-f]+)\/credits\/([1-9]\d*)$/;

// The resource a payment is for names the provider and the number of credits, so a payload
// says by itself what was bought and from whom.
export const resourceUrl = (peerId, credits) => `sidecar://${peerId}/credits/${credits}`;

export function parseResource(resource) {
  const match = RESOURCE.exec(resource?.url ?? '');
  if (!match || !Number.isSafeInteger(Number(match[2]))) {
    throw new PaymentError('wrong_resource', 'The payment does not name a number of credits');
  }
  return { peerId: match[1], credits: Number(match[2]) };
}

export const requirementsFor = (credits, terms) => ({
  scheme: SCHEME,
  network: terms.network,
  asset: terms.asset.address,
  amount: String(credits),
  payTo: terms.payTo,
  maxTimeoutSeconds: terms.maxTimeoutSeconds,
  extra: { name: terms.asset.name, version: terms.asset.version },
});

export const sameAddress = (a, b) => isAddress(a) && isAddress(b) && isAddressEqual(a, b);
