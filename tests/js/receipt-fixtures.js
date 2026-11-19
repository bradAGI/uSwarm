// Real identities and fully signed receipts for the tests.
import { generateKeyPair, identityFrom, newNonce } from '../../lib/identity.js';
import { countersign, receiptBody, signAsProvider } from '../../lib/receipts.js';

export const NOW = Date.UTC(2026, 0, 1);

export const newIdentity = () => generateKeyPair().then(identityFrom);
export const newIdentities = count => Promise.all(Array.from({ length: count }, newIdentity));

// A fixed seed keeps a failure reproducible.
export function generator(seed) {
  let state = seed;
  return () => (state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32;
}

export const bodyFor = (provider, consumer, { tokens = 10, price = 2, timestamp = NOW, nonce = newNonce(), modelId = 'model-a' } = {}) =>
  receiptBody({ provider, consumer, modelId, price, promptTokens: 0, completionTokens: tokens, nonce, timestamp });

// A receipt made the way two peers make one: the provider signs, the consumer checks and countersigns.
export async function signedReceipt(provider, consumer, fields) {
  const body = bodyFor(provider, consumer, fields);
  const { receipt } = await countersign(await signAsProvider(body, provider.privateKey), body, consumer.privateKey);
  return receipt;
}
