import { before, test } from 'node:test';
import assert from 'node:assert/strict';

import { newNonce } from '../../../src/shared/protocol/identity.ts';
import {
  MAX_CLOCK_SKEW_MS, MAX_RECEIPT_CREDITS, MAX_RECEIPT_IDS, MAX_RECEIPTS_PER_MESSAGE,
  bodyMismatch, canonicalBytes, countersign, normalizeOffer, normalizeReceipt, normalizeReceiptIds, normalizeReceipts,
  receiptBody, receiptId, signAsProvider, verifyReceipt,
} from '../../../src/shared/economy/receipts.ts';
import { cost } from '../../../src/shared/economy/pricing.ts';
import { NOW, bodyFor, generator, newIdentities, perToken, signedReceipt } from '../../support/receipt-fixtures.ts';

let provider;
let consumer;
let stranger;
before(async () => { [provider, consumer, stranger] = await newIdentities(3); });

// Signs `body` with both keys without any of the checks an honest peer makes.
async function signedBlindly(body, providerKey = provider.privateKey, consumerKey = consumer.privateKey) {
  const sign = async key => btoa(String.fromCharCode(...new Uint8Array(
    await crypto.subtle.sign({ name: 'ECDSA', hash: 'SHA-256' }, key, canonicalBytes(body)))));
  return { ...body, provider_signature: await sign(providerKey), consumer_signature: await sign(consumerKey) };
}

test('a receipt signed by both peers verifies for a third party and names what was agreed', async () => {
  const receipt = await signedReceipt(provider, consumer, { tokens: 7, price: 3 });
  const verified = await verifyReceipt(JSON.parse(JSON.stringify(receipt)), NOW);
  assert.deepEqual(verified.receipt, receipt);
  assert.equal(verified.id, await receiptId(receipt));
  assert.equal(receipt.credits, 21);
  assert.equal(receipt.provider, provider.peerId);
  assert.equal(receipt.consumer, consumer.peerId);
});

test('the canonical form is the documented one, byte for byte', () => {
  const body = bodyFor(provider, consumer, { tokens: 5, price: 4, nonce: 'n-1', timestamp: 1234, modelId: 'm/1' });
  const expected = ['sidecar-receipt-v3', 3, provider.peerId, consumer.peerId, provider.publicKey, consumer.publicKey,
    'm/1', 1_000_000, 4_000_000, 0, 5, 20, 'n-1', 1234].join('\n');
  assert.equal(new TextDecoder().decode(canonicalBytes(body)), expected);
});

test('the id depends on the body alone: not on signatures, key order or extra fields', async () => {
  const body = bodyFor(provider, consumer);
  const first = await signedBlindly(body);
  const second = await signedBlindly(body);
  assert.notEqual(first.provider_signature, second.provider_signature, 'ECDSA signatures differ each time');
  const reordered = Object.fromEntries(Object.entries(second).reverse());
  const ids = await Promise.all([body, first, second, reordered, { ...first, extra: 1 }].map(receiptId));
  assert.equal(new Set(ids).size, 1);
});

test('changing any body field changes the id and breaks both signatures', async () => {
  const receipt = await signedReceipt(provider, consumer);
  const id = await receiptId(receipt);
  const changes = {
    provider: stranger.peerId, consumer: stranger.peerId, provider_key: stranger.publicKey, consumer_key: stranger.publicKey,
    model_id: 'model-b', nonce: newNonce(), timestamp: receipt.timestamp - 1,
  };
  for (const [field, value] of Object.entries(changes)) {
    const changed = { ...receipt, [field]: value };
    assert.notEqual(await receiptId(changed), id, field);
    assert.equal(await verifyReceipt(changed, NOW), null, field);
  }
  // Amounts have to stay consistent to get as far as the signature check.
  for (const part of ['input_price', 'output_price']) {
    const repriced = { ...receipt, [part]: 2 * receipt[part] };
    repriced.credits = cost({ prompt: repriced.prompt_tokens, reply: repriced.completion_tokens }, { input: repriced.input_price, output: repriced.output_price });
    assert.deepEqual(normalizeReceipt(repriced), repriced, part);
    assert.notEqual(await receiptId(repriced), id, part);
    assert.equal(await verifyReceipt(repriced, NOW), null, part);
  }
  const moved = { ...receipt, prompt_tokens: receipt.completion_tokens, completion_tokens: 0, input_price: receipt.output_price };
  assert.deepEqual(normalizeReceipt(moved), moved);
  assert.notEqual(await receiptId(moved), id);
  assert.equal(await verifyReceipt(moved, NOW), null);
});

test('a consumer countersigns only the body it computed itself, and learns which field differs', async () => {
  const fields = { tokens: 10, price: 2, nonce: newNonce() };
  const expected = bodyFor(provider, consumer, fields);
  const terms = { provider, consumer, modelId: expected.model_id, tokens: { prompt: 0, reply: 10 }, nonce: fields.nonce, timestamp: NOW };
  // Fields are compared in canonical order, so a longer reply shows up as its token count before its total.
  const offers = {
    completion_tokens: bodyFor(provider, consumer, { ...fields, tokens: 11 }),
    input_price: bodyFor(provider, consumer, { ...fields, price: 3 }),
    output_price: receiptBody({ ...terms, price: { ...perToken(2), output: perToken(3).output } }),
    model_id: bodyFor(provider, consumer, { ...fields, modelId: 'model-b' }),
    nonce: bodyFor(provider, consumer, { ...fields, nonce: newNonce() }),
    timestamp: bodyFor(provider, consumer, { ...fields, timestamp: NOW + MAX_CLOCK_SKEW_MS + 1 }),
    consumer: bodyFor(provider, stranger, fields),
  };
  for (const [field, body] of Object.entries(offers)) {
    const offer = await signAsProvider(body, provider.privateKey);
    assert.deepEqual(await countersign(offer, expected, consumer.privateKey), { refused: field });
  }
  const skewed = await signAsProvider(bodyFor(provider, consumer, { ...fields, timestamp: NOW - MAX_CLOCK_SKEW_MS }), provider.privateKey);
  assert.ok((await countersign(skewed, expected, consumer.privateKey)).receipt, 'a clock within the allowed skew is accepted');
  assert.equal(bodyMismatch(expected, expected), null);
});

test('a consumer does not countersign an offer the provider did not validly sign', async () => {
  const body = bodyFor(provider, consumer);
  const forged = await signAsProvider(body, stranger.privateKey);
  assert.deepEqual(await countersign(forged, body, consumer.privateKey), { refused: 'provider_signature' });
  assert.deepEqual(await countersign({ ...body }, body, consumer.privateKey), { refused: 'malformed' });
  assert.deepEqual(await countersign('offer', body, consumer.privateKey), { refused: 'malformed' });
});

test('a signature by a key that is not the named peer is rejected, whichever side forges it', async () => {
  const body = bodyFor(provider, consumer);
  assert.ok(await verifyReceipt(await signedBlindly(body), NOW));
  assert.equal(await verifyReceipt(await signedBlindly(body, stranger.privateKey), NOW), null);
  assert.equal(await verifyReceipt(await signedBlindly(body, provider.privateKey, stranger.privateKey), NOW), null);
  // A stranger names a peer id it does not own but supplies its own key, which it can sign with.
  const impersonating = { ...body, provider_key: stranger.publicKey };
  assert.equal(await verifyReceipt(await signedBlindly(impersonating, stranger.privateKey), NOW), null);
  const signed = await signedBlindly(body);
  const swapped = { ...signed, provider_signature: signed.consumer_signature, consumer_signature: signed.provider_signature };
  assert.equal(await verifyReceipt(swapped, NOW), null);
});

test('validly signed receipts with inconsistent amounts are rejected', async () => {
  const body = bodyFor(provider, consumer, { tokens: 10, price: 2 });
  const inconsistent = [
    { credits: 21 },
    { credits: 19 },
    { credits: 2_000_000 },
    // A prompt adds half a credit here, which is billed as a whole one.
    { prompt_tokens: 1 },
    { output_price: 1 },
    { input_price: 1, prompt_tokens: 1_000_000 },
    { credits: 0, completion_tokens: 0 },
    { output_price: 2 ** 50, completion_tokens: 2 ** 30, credits: 2 ** 60 },
    { output_price: 1_000_000, completion_tokens: MAX_RECEIPT_CREDITS + 1, credits: MAX_RECEIPT_CREDITS + 1 },
  ];
  for (const change of inconsistent) {
    assert.equal(await verifyReceipt(await signedBlindly({ ...body, ...change }), NOW), null, JSON.stringify(change));
  }
  // The same changes with the total they come to are receipts, up to the most one may hold.
  for (const change of [{ prompt_tokens: 1, credits: 21 }, { output_price: 1, credits: 1 }, { output_price: 1_000_000, completion_tokens: MAX_RECEIPT_CREDITS, credits: MAX_RECEIPT_CREDITS }]) {
    assert.ok(await verifyReceipt(await signedBlindly({ ...body, ...change }), NOW), JSON.stringify(change));
  }
});

test('a receipt may be old but not from the future', async () => {
  const future = await signedBlindly(bodyFor(provider, consumer, { timestamp: NOW + MAX_CLOCK_SKEW_MS + 1 }));
  assert.equal(await verifyReceipt(future, NOW), null);
  assert.ok(await verifyReceipt(future, NOW + 1), 'accepted once its time has come');
  assert.ok(await verifyReceipt(await signedBlindly(bodyFor(provider, consumer, { timestamp: 1 })), NOW));
});

test('a reply billed at nothing has no receipt, and nobody serves itself', () => {
  assert.equal(bodyFor(provider, consumer, { tokens: 0 }), null);
  assert.equal(bodyFor(provider, provider), null);
});

test('the normalizer rejects every malformed field and never throws on hostile input', async () => {
  const receipt = await signedReceipt(provider, consumer);
  assert.deepEqual(normalizeReceipt({ ...receipt, extra: 'dropped' }), receipt);
  const { provider_signature: _, ...unsigned } = receipt;
  assert.equal(normalizeReceipt(unsigned), null);
  const { consumer_signature: __, ...offer } = receipt;
  assert.deepEqual(normalizeOffer(receipt), offer);

  const hostileValues = [undefined, null, '', 0, -1, 1.5, NaN, Infinity, 2 ** 53, true, [], {}, ['a'], 'x'.repeat(100_000),
    'a\nb', 'a\u0000b', '\ud800', receipt.provider.toUpperCase(), `${receipt.provider}0`, `${receipt.provider_key}A`, receipt.provider_key.slice(1)];
  // Free-text fields accept any short printable string, so a mangled id is a valid label.
  const validLabels = [receipt.provider.toUpperCase(), `${receipt.provider}0`];
  for (const field of Object.keys(receipt)) {
    for (const value of hostileValues) {
      if (value === receipt[field] || (['model_id', 'nonce'].includes(field) && validLabels.includes(value as string))) continue;
      assert.equal(normalizeReceipt({ ...receipt, [field]: value }), null, `${field}=${String(value).slice(0, 20)}`);
    }
    const { [field]: removed, ...missing } = receipt as Record<string, any>;
    assert.equal(normalizeReceipt(missing), null, `missing ${field}`);
  }
  // The last is a receipt as the version before this one wrote it: its one price was per token.
  const { input_price, output_price, ...priceless } = receipt;
  for (const hostile of [null, undefined, 42, 'receipt', [], [receipt], Object.create(null), { v: 2 }, { ...priceless, v: 1, price: 2 }, { ...receipt, v: 1 }]) {
    assert.equal(normalizeReceipt(hostile), null);
    assert.equal(await verifyReceipt(hostile, NOW), null);
  }
  // Hostile values in several fields at once: whatever survives is still internally consistent.
  const rng = generator(7);
  for (let i = 0; i < 500; i++) {
    const mixed = Object.fromEntries(Object.keys(receipt)
      .map(f => [f, rng() < 0.7 ? receipt[f] : hostileValues[Math.floor(rng() * hostileValues.length)]]));
    const normalized = normalizeReceipt(mixed);
    if (normalized) {
      assert.equal(normalized.credits, cost({ prompt: normalized.prompt_tokens, reply: normalized.completion_tokens }, { input: normalized.input_price, output: normalized.output_price }));
    }
  }
});

test('gossip lists are bounded and exact', async () => {
  const id = await receiptId(bodyFor(provider, consumer));
  assert.deepEqual(normalizeReceiptIds([id, id]), [id], 'duplicates collapse');
  assert.deepEqual(normalizeReceiptIds([]), []);
  for (const hostile of [null, 'ids', { length: 1 }, [id, 1], [id.slice(1)], [id.toUpperCase()], [`${id}00`], [[id]],
    Array.from({ length: MAX_RECEIPT_IDS + 1 }, () => id)]) {
    assert.equal(normalizeReceiptIds(hostile), null);
  }
  const receipt = await signedReceipt(provider, consumer);
  assert.deepEqual(normalizeReceipts([receipt, null, { ...receipt, credits: 1 }, 'x']), [receipt]);
  assert.equal(normalizeReceipts(Array.from({ length: MAX_RECEIPTS_PER_MESSAGE + 1 }, () => receipt)), null);
  assert.equal(normalizeReceipts({ 0: receipt, length: 1 }), null);
});
