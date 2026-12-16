// A receipt is the record of one served request, signed by the provider and the
// consumer. Anyone holding it can check, with nothing but the receipt, that both
// peers it names agreed to it: each public key hashes to the peer id it stands
// for and each signature covers the same canonical bytes.
//
// What a receipt proves and what it does not:
//  - Two valid signatures prove both key holders agreed to the body. Neither can
//    deny it later without claiming its key was stolen.
//  - They do not prove any work happened. Two colluding peers can sign receipts
//    for nothing, and no signature scheme can stop that; `src/shared/economy/standing.ts` is what
//    makes such receipts worthless to everyone outside the collusion.
//  - A consumer can take a reply and refuse to countersign. The provider is then
//    left with the consumer's signed request frame, which shows that the consumer
//    asked for that model at that price. It does not show that a reply was
//    delivered or how long it was, so it earns the provider nothing with third
//    parties. The provider still books the debt in its own ledger and stops
//    serving that consumer, so the loss is bounded by one peer's credit line.
//  - The same receipt shared twice has the same id, so whoever stores receipts by
//    id counts it once. The id covers the body only: ECDSA signatures are not
//    unique, so an id over them would let one receipt be counted many times.
//  - A timestamp orders receipts for storage and gossip and never changes what a
//    receipt is worth, so lying about the time gains nothing. One dated in the
//    future is still refused, or it would stay "newest" for as long as it liked.
import { importPeerKey } from '../protocol/identity.ts';
import { cost } from './pricing.ts';

// Version 4 is the first signed as uswarm-receipt-v1, at the protocol's move to uswarm_v1; receipts of
// version 3 and earlier were signed as the old name's and are dropped as outdated.
export const RECEIPT_VERSION = 4;
const SIGNING_CONTEXT = 'uswarm-receipt-v1';
const SIGN_ALGORITHM = { name: 'ECDSA', hash: 'SHA-256' };

// How far a receipt's timestamp may differ from the clock of whoever checks it.
export const MAX_CLOCK_SKEW_MS = 5 * 60 * 1000;
// Sums of receipts stay exact integers well past any amount a node could serve.
export const MAX_RECEIPT_CREDITS = 2 ** 40;
export const MAX_RECEIPT_IDS = 512;
export const MAX_RECEIPTS_PER_MESSAGE = 64;

const MAX_LABEL_LENGTH = 64;
const PEER_ID = /^[0-9a-f]{32}$/;
const RECEIPT_ID = /^[0-9a-f]{64}$/;
// A raw P-256 public key is 65 bytes and a signature 64: both are 88 characters of base64.
const BASE64_88 = /^[A-Za-z0-9+/]{86}(?:[A-Za-z0-9+/]{2}|[A-Za-z0-9+/]=|==)$/;
const CONTROL_CHARACTER = /[\u0000-\u001f\u007f]/;

// The order of the fields in the canonical form. It never changes within a version.
const BODY_FIELDS = [
  'v', 'provider', 'consumer', 'provider_key', 'consumer_key', 'model_id',
  'input_price', 'output_price', 'prompt_tokens', 'completion_tokens', 'credits', 'nonce', 'timestamp',
];

// The signed body of a receipt, in `BODY_FIELDS` order: prices in base units of credit per million
// tokens, `credits` exactly `cost` of the rest.
export interface ReceiptBody {
  v: number;
  provider: string;
  consumer: string;
  provider_key: string;
  consumer_key: string;
  model_id: string;
  input_price: number;
  output_price: number;
  prompt_tokens: number;
  completion_tokens: number;
  credits: number;
  nonce: string;
  timestamp: number;
}
// A body with the provider's signature, as the provider offers it.
export interface ReceiptOffer extends ReceiptBody {
  provider_signature: string;
}
// A receipt with both signatures.
export interface Receipt extends ReceiptOffer {
  consumer_signature: string;
}
// String.prototype.isWellFormed is ES2024; the target's lib is ES2023.
type WellFormedString = string & { isWellFormed(): boolean };

const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const matching = (v, pattern) => (typeof v === 'string' && pattern.test(v) ? v : null);
// Free text that goes into the canonical form: a line break in it would let two
// different receipts serialize to the same bytes.
const label = v =>
  (typeof v === 'string' && v.length > 0 && v.length <= MAX_LABEL_LENGTH && !CONTROL_CHARACTER.test(v) && (v as WellFormedString).isWellFormed() ? v : null);
const positive = v => (Number.isSafeInteger(v) && v > 0 ? v : null);
const tokens = v => (Number.isSafeInteger(v) && v >= 0 ? v : null);

const toBase64 = bytes => btoa(String.fromCharCode(...new Uint8Array(bytes)));
const fromBase64 = text => Uint8Array.from(atob(text), c => c.charCodeAt(0));
const toHex = bytes => [...new Uint8Array(bytes)].map(b => b.toString(16).padStart(2, '0')).join('');

function normalizeBody(raw): ReceiptBody | null {
  if (!isObject(raw) || raw.v !== RECEIPT_VERSION) return null;
  const body = {
    v: RECEIPT_VERSION,
    provider: matching(raw.provider, PEER_ID),
    consumer: matching(raw.consumer, PEER_ID),
    provider_key: matching(raw.provider_key, BASE64_88),
    consumer_key: matching(raw.consumer_key, BASE64_88),
    model_id: label(raw.model_id),
    input_price: positive(raw.input_price),
    output_price: positive(raw.output_price),
    prompt_tokens: tokens(raw.prompt_tokens),
    completion_tokens: tokens(raw.completion_tokens),
    credits: positive(raw.credits),
    nonce: label(raw.nonce),
    timestamp: positive(raw.timestamp),
  };
  if (Object.values(body).includes(null) || body.provider === body.consumer) return null;
  // The total is stated so a reader need not multiply, and checked so it cannot disagree with its parts.
  const total = cost({ prompt: body.prompt_tokens, reply: body.completion_tokens }, { input: body.input_price, output: body.output_price });
  return total === body.credits && total <= MAX_RECEIPT_CREDITS ? body : null;
}

function normalizeSigned(raw, signatureFields) {
  const body = normalizeBody(raw);
  if (!body) return null;
  const signatures = signatureFields.map(field => matching(raw[field], BASE64_88));
  return signatures.includes(null) ? null : { ...body, ...Object.fromEntries(signatureFields.map((field, i) => [field, signatures[i]])) };
}

// Whether `raw` is a receipt as a version before this one wrote it. Such a receipt is history
// this version cannot read, where anything else that is not a receipt is damage.
export const isOutdatedReceipt = raw => isObject(raw) && Number.isInteger(raw.v) && raw.v > 0 && raw.v < RECEIPT_VERSION;

// The nonce a consumer picks for a request, which ends up in its receipt. Null when it could not stand in one.
export const normalizeNonce = label;

// A body with the provider's signature, as the provider sends it to the consumer. Null when malformed.
export const normalizeOffer = (raw): ReceiptOffer | null => normalizeSigned(raw, ['provider_signature']) as ReceiptOffer | null;
// A receipt with both signatures. Null when malformed; the signatures are not checked here.
export const normalizeReceipt = (raw): Receipt | null => normalizeSigned(raw, ['provider_signature', 'consumer_signature']) as Receipt | null;

// A list of receipt ids from a peer. Null unless every entry is an id and the list is within bounds.
export function normalizeReceiptIds(raw) {
  if (!Array.isArray(raw) || raw.length > MAX_RECEIPT_IDS) return null;
  const ids = raw.map(v => matching(v, RECEIPT_ID));
  return ids.includes(null) ? null : [...new Set(ids)];
}

// A batch of receipts from a peer. Malformed entries are dropped; null when it is not a list or is too long.
export function normalizeReceipts(raw) {
  if (!Array.isArray(raw) || raw.length > MAX_RECEIPTS_PER_MESSAGE) return null;
  return raw.map(normalizeReceipt).filter(Boolean);
}

// The body of the receipt for one reply, or null when the parts do not make a valid
// receipt: a reply billed at nothing has no receipt. `provider` and `consumer` are
// each `{ peerId, publicKey }`, `price` is `{ input, output }` in credits per million tokens
// and `tokens` the `{ prompt, reply }` billed. `credits` is always what those tokens cost at that price.
export function receiptBody({ provider, consumer, modelId, price, tokens, nonce, timestamp }) {
  return normalizeBody({
    v: RECEIPT_VERSION,
    provider: provider.peerId,
    consumer: consumer.peerId,
    provider_key: provider.publicKey,
    consumer_key: consumer.publicKey,
    model_id: modelId,
    input_price: price.input,
    output_price: price.output,
    prompt_tokens: tokens.prompt,
    completion_tokens: tokens.reply,
    credits: cost(tokens, price),
    nonce,
    timestamp,
  });
}

// The exact bytes both peers sign and every reader hashes: the signing context,
// then each body field in `BODY_FIELDS` order, joined by a line feed, as UTF-8.
// Integers are written in decimal without sign, padding or exponent.
export const canonicalBytes = body =>
  new TextEncoder().encode([SIGNING_CONTEXT, ...BODY_FIELDS.map(field => body[field])].join('\n'));

// SHA-256 of the canonical bytes, in hex.
export const receiptId = async body => toHex(await crypto.subtle.digest('SHA-256', canonicalBytes(body)));

const sign = async (body, privateKey) => toBase64(await crypto.subtle.sign(SIGN_ALGORITHM, privateKey, canonicalBytes(body)));

// True when `signature` over the body was made by the key `publicKey`, and that key is the one `peerId` is derived from.
async function signedBy(body, peerId, publicKey, signature) {
  const imported = await importPeerKey(publicKey);
  return imported !== null && imported.peerId === peerId
    && crypto.subtle.verify(SIGN_ALGORITHM, imported.key, fromBase64(signature), canonicalBytes(body));
}

export const signAsProvider = async (body, privateKey) => ({ ...body, provider_signature: await sign(body, privateKey) });

// The first field in which a provider's body differs from the one the consumer worked
// out for itself, or null when they agree. Clocks differ, so the timestamp only has to be close.
export function bodyMismatch(expected, offered) {
  const differs = field => (field === 'timestamp'
    ? Math.abs(expected.timestamp - offered.timestamp) > MAX_CLOCK_SKEW_MS
    : expected[field] !== offered[field]);
  return BODY_FIELDS.find(differs) ?? null;
}

// The consumer's half. Resolves to `{ receipt }`, or to `{ refused }` naming why nothing
// was signed: `malformed`, the body field that differs from `expected`, or `provider_signature`.
export async function countersign(rawOffer, expected, privateKey) {
  const offer = normalizeOffer(rawOffer);
  if (!offer) return { refused: 'malformed' };
  const mismatch = bodyMismatch(expected, offer);
  if (mismatch) return { refused: mismatch };
  // Without the provider's valid signature the receipt would be worthless, and the consumer's signature on it a blank check.
  if (!await signedBy(offer, offer.provider, offer.provider_key, offer.provider_signature)) return { refused: 'provider_signature' };
  return { receipt: { ...offer, consumer_signature: await sign(offer, privateKey) } };
}

// Checks a receipt from anywhere, as any third party can. Resolves to `{ id, receipt }`
// with the normalized receipt, or to null when it is malformed, dated later than
// `now` (milliseconds) allows, or either signature is not by the peer it names.
export async function verifyReceipt(raw, now) {
  const receipt = normalizeReceipt(raw);
  if (!receipt || receipt.timestamp > now + MAX_CLOCK_SKEW_MS) return null;
  const valid = await signedBy(receipt, receipt.provider, receipt.provider_key, receipt.provider_signature)
    && await signedBy(receipt, receipt.consumer, receipt.consumer_key, receipt.consumer_signature);
  return valid ? { id: await receiptId(receipt), receipt } : null;
}
