// The x402 v2 objects a payment between two peers is made of, as they cross the wire inside
// signed peer messages: PaymentRequired (what a provider asks), PaymentPayload (the buyer's
// signed transfer authorization) and SettlementResponse (what became of it). They keep the
// standard's own field names, so each is the object an x402 facilitator expects.
//
// Everything here comes from a peer. Each normalizer returns the object with only the
// fields this node uses, every one of the right type and bounded, or null: nothing is cut
// to fit, because a payment that is not exactly what was signed is not that payment.
export const X402_VERSION = 2;
export const MAX_PAYMENT_OPTIONS = 4;

const MAX_LABEL_LENGTH = 64;
const MAX_TEXT_LENGTH = 256;
// An ECDSA signature is 132 characters of hex; a contract wallet's can run longer.
const MAX_SIGNATURE_LENGTH = 2048;
const ADDRESS = /^0x[0-9a-fA-F]{40}$/;
const HASH = /^0x[0-9a-fA-F]{64}$/;
const HEX = /^0x[0-9a-fA-F]+$/;
// A uint256 in decimal has at most 78 digits.
const AMOUNT = /^\d{1,78}$/;

const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const matching = (pattern, v, max = MAX_SIGNATURE_LENGTH) => (typeof v === 'string' && v.length <= max && pattern.test(v) ? v : null);
const label = (v, max = MAX_LABEL_LENGTH) => (typeof v === 'string' && v.length > 0 && v.length <= max ? v : null);

export const normalizeAddress = v => matching(ADDRESS, v);
export const normalizeHash = v => matching(HASH, v);

function resource(raw) {
  const url = isObject(raw) ? label(raw.url, MAX_TEXT_LENGTH) : null;
  if (!url) return null;
  return typeof raw.description === 'string' ? { url, description: raw.description.slice(0, MAX_TEXT_LENGTH) } : { url };
}

// One way of paying: the x402 PaymentRequirements of the `exact` scheme on an EVM chain.
function requirements(raw) {
  if (!isObject(raw) || !isObject(raw.extra)) return null;
  const [scheme, network, name, version] = [raw.scheme, raw.network, raw.extra.name, raw.extra.version].map(v => label(v));
  const [asset, payTo, amount] = [normalizeAddress(raw.asset), normalizeAddress(raw.payTo), matching(AMOUNT, raw.amount)];
  const valid = scheme && network && name && version && asset && payTo && amount
    && Number.isSafeInteger(raw.maxTimeoutSeconds) && raw.maxTimeoutSeconds > 0;
  return valid ? { scheme, network, asset, amount, payTo, maxTimeoutSeconds: raw.maxTimeoutSeconds, extra: { name, version } } : null;
}

export function normalizePaymentRequired(raw) {
  if (!isObject(raw) || raw.x402Version !== X402_VERSION || !Array.isArray(raw.accepts)) return null;
  if (raw.accepts.length === 0 || raw.accepts.length > MAX_PAYMENT_OPTIONS) return null;
  const accepts = raw.accepts.map(requirements);
  const paidFor = resource(raw.resource);
  return paidFor && accepts.every(Boolean) ? { x402Version: X402_VERSION, resource: paidFor, accepts } : null;
}

// An EIP-3009 transfer authorization, the amounts and times as decimal strings.
function authorization(raw) {
  if (!isObject(raw)) return null;
  const [from, to, nonce] = [normalizeAddress(raw.from), normalizeAddress(raw.to), normalizeHash(raw.nonce)];
  const [value, validAfter, validBefore] = [raw.value, raw.validAfter, raw.validBefore].map(v => matching(AMOUNT, v));
  return from && to && nonce && value && validAfter && validBefore ? { from, to, value, validAfter, validBefore, nonce } : null;
}

export function normalizePaymentPayload(raw) {
  if (!isObject(raw) || raw.x402Version !== X402_VERSION || !isObject(raw.payload)) return null;
  const [paidFor, accepted] = [resource(raw.resource), requirements(raw.accepted)];
  const [signature, signed] = [matching(HEX, raw.payload.signature), authorization(raw.payload.authorization)];
  return paidFor && accepted && signature && signed
    ? { x402Version: X402_VERSION, resource: paidFor, accepted, payload: { signature, authorization: signed } }
    : null;
}

// A settlement names its transaction when it succeeded, and its reason when it did not.
export function normalizeSettlement(raw) {
  if (!isObject(raw) || typeof raw.success !== 'boolean') return null;
  const network = label(raw.network);
  if (!network) return null;
  const payer = normalizeAddress(raw.payer);
  if (raw.success) {
    const transaction = normalizeHash(raw.transaction);
    return transaction && { success: true, transaction, network, ...(payer && { payer }) };
  }
  const errorReason = label(raw.errorReason);
  return errorReason && { success: false, transaction: '', network, errorReason, ...(payer && { payer }) };
}

// A wallet binding (src/server/payments/wallet.ts): the address and the two signatures over it. Nothing is verified here.
export function normalizeBinding(raw) {
  if (!isObject(raw)) return null;
  const [address, peer_signature, wallet_signature] = [normalizeAddress(raw.address), label(raw.peer_signature, MAX_TEXT_LENGTH), matching(HEX, raw.wallet_signature)];
  return address && peer_signature && wallet_signature ? { address, peer_signature, wallet_signature } : null;
}
