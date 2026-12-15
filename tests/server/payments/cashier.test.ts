import { test } from 'node:test';
import assert from 'node:assert/strict';
import { HttpRequestError } from 'viem';
import { publicMessage } from '../../../src/server/payments/cashier.ts';

const RPC = 'https://user:pass@base-mainnet.example.com/v2/SECRETKEY123?apikey=SECRET456';

test('publicMessage never passes on an RPC URL or the key in it', () => {
  const viem = new HttpRequestError({ url: RPC, status: 401, body: { method: 'eth_sendRawTransaction' } });
  assert.match(viem.message, /SECRETKEY123/, 'viem itself names the URL');
  for (const message of [publicMessage(viem), publicMessage(new Error(`fetch to ${RPC} failed`)), publicMessage(new Error(`bad "${RPC}"`))]) {
    assert.doesNotMatch(message, /SECRET|user:pass/, message);
  }
  assert.equal(publicMessage(new Error(`fetch to ${RPC} failed`)), 'fetch to https://base-mainnet.example.com/… failed');
  assert.equal(publicMessage(new Error('insufficient funds')), 'insufficient funds');
});
