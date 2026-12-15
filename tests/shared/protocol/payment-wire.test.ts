import { test } from 'node:test';
import assert from 'node:assert/strict';

import { MAX_PAYMENT_OPTIONS } from '../../../src/shared/protocol/payment-wire.ts';
import { parseMessage } from '../../support/protocol-fixtures.ts';

test('payment messages cross the wire whole, and anything that is not exactly an x402 object is refused', () => {
  const address = fill => `0x${fill.repeat(40)}`;
  const hash = fill => `0x${fill.repeat(64)}`;
  const accepted = { scheme: 'exact', network: 'eip155:8453', asset: address('a'), amount: '3150', payTo: address('b'), maxTimeoutSeconds: 120, extra: { name: 'USD Coin', version: '2' } };
  const resource = { url: `sidecar://${'c'.repeat(32)}/credits/63`, description: '63 Sidecar credits' };
  const required = { x402Version: 2, resource, accepts: [accepted] };
  const authorization = { from: address('d'), to: address('b'), value: '3150', validAfter: '0', validBefore: '1795000000', nonce: hash('e') };
  const payload = { x402Version: 2, resource, accepted, payload: { signature: `0x${'f'.repeat(130)}`, authorization } };
  const binding = { address: address('b'), peer_signature: 'c2lnbmF0dXJl', wallet_signature: `0x${'1'.repeat(130)}` };
  const settled = { success: true, transaction: hash('2'), network: 'eip155:8453', payer: address('d') };
  const refused = { success: false, transaction: '', network: 'eip155:8453', errorReason: 'expired' };
  const messages = {
    payment_required: { type: 'payment_required', job_id: 'job1', required, binding },
    payment: { type: 'payment', payload },
    payment_response: { type: 'payment_response', nonce: hash('e'), settlement: settled },
    payment_query: { type: 'payment_query', payer: address('d'), nonce: hash('e') },
  };
  const parsed = message => parseMessage(JSON.stringify(message));
  for (const message of [...Object.values(messages), { ...messages.payment_response, settlement: refused }]) assert.deepEqual(parsed(message), message);
  // What this node does not use is left behind, and what remains is still the standard's object.
  assert.deepEqual(parsed({ ...messages.payment, payload: { ...payload, extensions: { x: 1 }, accepted: { ...accepted, extra: { ...accepted.extra, more: 'x'.repeat(1e5) } } } }), messages.payment);

  const without = (object, key) => Object.fromEntries(Object.entries(object).filter(([name]) => name !== key));
  const rejected = [
    ...Object.keys(messages.payment_required).filter(key => key !== 'type').map(key => without(messages.payment_required, key)),
    ...Object.keys(accepted).map(key => ({ ...messages.payment_required, required: { ...required, accepts: [without(accepted, key)] } })),
    ...Object.keys(authorization).map(key => ({ type: 'payment', payload: { ...payload, payload: { ...payload.payload, authorization: without(authorization, key) } } })),
    ...Object.keys(binding).map(key => ({ ...messages.payment_required, binding: without(binding, key) })),
    { ...messages.payment_required, required: { ...required, x402Version: 1 } },
    { ...messages.payment_required, required: { ...required, accepts: [] } },
    // More ways to pay than a node will weigh are refused whole, never cut to the first few.
    { ...messages.payment_required, required: { ...required, accepts: Array(MAX_PAYMENT_OPTIONS + 1).fill(accepted) } },
    // An amount is a whole number of base units, as text: never a number that floating point could bend, never negative.
    ...[3150, '-1', '1.5', '0x10', '9'.repeat(79)].map(amount => ({ ...messages.payment_required, required: { ...required, accepts: [{ ...accepted, amount }] } })),
    ...['b'.repeat(40), address('g'), `${address('b')}00`].map(payTo => ({ ...messages.payment_required, required: { ...required, accepts: [{ ...accepted, payTo }] } })),
    { type: 'payment', payload: { ...payload, payload: { authorization } } },
    { type: 'payment', payload: { ...payload, payload: { ...payload.payload, signature: 'signed' } } },
    { type: 'payment' },
    // A settlement that succeeded names its transaction, and one that failed its reason.
    { ...messages.payment_response, settlement: { ...settled, transaction: '' } },
    { ...messages.payment_response, settlement: without(refused, 'errorReason') },
    { ...messages.payment_response, settlement: { ...settled, success: 'yes' } },
    { ...messages.payment_response, nonce: 'e' },
    { ...messages.payment_query, payer: 'me' },
    without(messages.payment_query, 'nonce'),
  ];
  for (const message of rejected) assert.equal(parsed(message), null, JSON.stringify(message).slice(0, 200));
});
