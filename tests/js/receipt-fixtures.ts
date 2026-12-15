// Real identities and fully signed receipts for the tests.
import { generateKeyPair, identityFrom, newNonce } from '../../src/shared/protocol/identity.ts';
import { OUTPUT_PRICE_PER_INPUT_PRICE, TOKENS_PER_PRICE } from '../../src/shared/economy/pricing.ts';
import { countersign, receiptBody, signAsProvider } from '../../src/shared/economy/receipts.ts';

export const NOW = Date.UTC(2026, 0, 1);

export const newIdentity = () => generateKeyPair().then(identityFrom);
export const newIdentities = count => Promise.all(Array.from({ length: count }, newIdentity));

// A fixed seed keeps a failure reproducible.
export function generator(seed) {
  let state = seed;
  return () => (state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32;
}

// The price at which every token written costs `credits` whole credits, and reading a quarter of that.
export const perToken = credits => ({ input: credits * TOKENS_PER_PRICE / OUTPUT_PRICE_PER_INPUT_PRICE, output: credits * TOKENS_PER_PRICE });

// The body of a receipt for `tokens` tokens written at `price` credits each.
export const bodyFor = (provider, consumer, { tokens = 10, price = 2, timestamp = NOW, nonce = newNonce(), modelId = 'model-a' } = {}) =>
  receiptBody({ provider, consumer, modelId, price: perToken(price), tokens: { prompt: 0, reply: tokens }, nonce, timestamp });

// A receipt made the way two peers make one: the provider signs, the consumer checks and countersigns.
export async function signedReceipt(provider, consumer, fields?) {
  const body = bodyFor(provider, consumer, fields);
  const { receipt } = await countersign(await signAsProvider(body, provider.privateKey), body, consumer.privateKey);
  return receipt;
}
