import { after, before, describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { randomBytes, randomInt } from 'node:crypto';
import { once } from 'node:events';
import { readFile, stat, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';

import { authorizationTypes } from '@x402/evm';
import { isHash, toHex } from 'viem';
import { generatePrivateKey, privateKeyToAccount } from 'viem/accounts';

import { generateKeyPair, identityFrom } from '../../../src/shared/protocol/identity.ts';
import { chainHead, findSettlement, seenOnChain } from '../../../src/server/payments/chain.ts';
import { PaymentBuyer } from '../../../src/server/payments/payment-buyer.ts';
import { PaymentError } from '../../../src/server/payments/payment-error.ts';
import { PaymentJournal } from '../../../src/server/payments/payment-journal.ts';
import { PaymentProvider, remoteFacilitator, selfFacilitator } from '../../../src/server/payments/payment-provider.ts';
import { BUNDLED_SNAPSHOT, Denylist, SanctionedAddressError, updateOfacList } from '../../../src/server/payments/denylist.ts';
import { bindingFor, bindingStatement, chainIdOf, loadOrCreateWallet, loadWallet, readWalletKey, verifyWalletBinding } from '../../../src/server/payments/wallet.ts';
import { startChain } from '../../support/chain.ts';
import { absent } from '../../support/requirements.ts';
import { scratchDir } from '../../support/helpers.ts';

const TIMEOUT_MS = 120_000;
const USDC = 1_000_000n;
const NOBODY = new Denylist([]);
// How long a buyer waits for a transaction its provider reported; one that was never sent is given up on after this.
const CONFIRMATION_TIMEOUT_MS = 500;

const newIdentity = () => generateKeyPair().then(identityFrom);
const refusedFor = reason => error => error instanceof PaymentError && error.reason === reason;
// Payments a provider's journal holds as settled: only these are credit.
const received = journal => journal.entries().filter(entry => entry.direction === 'received' && entry.status === 'settled');
// A payment as the buyer's journal holds it.
const journaled = (journal, payload) => journal.find('paid', payload.payload.authorization.to, payload.payload.authorization.nonce);

// Serves `handle(request body) -> response body` as JSON over HTTP on a free local port.
async function serveJson(t, handle) {
  const server = createServer(async (request, response) => {
    const chunks = await (Array as any).fromAsync(request);
    const { status = 200, type = 'application/json', body } = await handle(request.url, Buffer.concat(chunks).toString());
    response.writeHead(status, { 'Content-Type': type }).end(body);
  }).listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => server.close());
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
}

describe('payments on a local chain', { timeout: TIMEOUT_MS, skip: await absent('hardhat') }, () => {
  let chain;
  before(async () => { chain = await startChain(); });
  after(() => chain.close());

  // A provider and a buyer with funded wallets, each on its own data directory, and a fresh token.
  async function newMarket({ buyerFunds = 10n * USDC, providerDenylist = NOBODY, gas = true } = {}) {
    const [providerDir, buyerDir] = [await scratchDir(), await scratchDir()];
    const [providerId, buyerId] = [(await newIdentity()).peerId, (await newIdentity()).peerId];
    const providerWallet = await loadOrCreateWallet(join(providerDir, 'wallet.json'));
    const buyerWallet = await loadOrCreateWallet(join(buyerDir, 'wallet.json'));
    const token = await chain.deployToken();
    await chain.mint(token, buyerWallet.address, buyerFunds);
    const gasKey = generatePrivateKey();
    if (gas) await chain.fundGas(privateKeyToAccount(gasKey).address);

    const asset = { address: token, name: 'USD Coin', version: '2', decimals: 6 };
    const facilitator = selfFacilitator({ network: chain.network, rpcUrl: chain.rpcUrl, account: privateKeyToAccount(gasKey) });
    const providerJournal = await PaymentJournal.open(join(providerDir, 'payments.jsonl'));
    const buyerJournal = await PaymentJournal.open(join(buyerDir, 'payments.jsonl'));
    return {
      providerDir, buyerDir, providerId, buyerId, providerWallet, buyerWallet, token, asset, facilitator, providerJournal, buyerJournal,
      gasAccount: privateKeyToAccount(gasKey).address,
      terms: { network: chain.network, asset, payTo: providerWallet.address, maxTimeoutSeconds: 60 },
      limits: { network: chain.network, asset, maxPerPayment: USDC, maxPerDay: 2n * USDC, maxTimeoutSeconds: 300, balance: null },
      // Asks the chain whether `transaction` settled `payload`, as a buyer does before it believes a provider.
      onChain: payload => transaction => seenOnChain({
        rpcUrl: chain.rpcUrl, network: chain.network, asset: token, from: buyerWallet.address, to: payload.accepted.payTo,
        value: payload.accepted.amount, nonce: payload.payload.authorization.nonce, transaction, timeoutMs: CONFIRMATION_TIMEOUT_MS,
      }),
      provider: new PaymentProvider({
        peerId: providerId, facilitator, journal: providerJournal, denylist: providerDenylist,
        newestBlock: () => chainHead({ rpcUrl: chain.rpcUrl, network: chain.network }),
      }),
      // Looks on the chain for the transfer a journal entry of the provider's was begun for.
      settlementOf: entry => findSettlement({
        rpcUrl: chain.rpcUrl, network: chain.network, asset: token, from: entry.wallet, to: entry.pay_to,
        value: entry.amount, nonce: entry.nonce, fromBlock: entry.from_block,
      }),
      buyer: new PaymentBuyer({ wallet: buyerWallet, journal: buyerJournal, denylist: NOBODY }),
      providerBalance: () => chain.balanceOf(token, providerWallet.address),
    };
  }

  // Asserts that the provider was neither paid nor recorded a sale.
  async function assertNothingSold(market) {
    assert.equal(await market.providerBalance(), 0n);
    assert.deepEqual(received(market.providerJournal), []);
    assert.equal(market.providerJournal.creditsWith(market.buyerId).received, 0);
  }

  test('a payment moves tokens on chain and both sides journal the same sale', async () => {
    const m = await newMarket();
    // 100,000 credits cost 0.1 USDC: a payment buys a credit for each of the token's smallest parts.
    const quote = m.provider.quote(100_000, m.terms);
    const payload = await m.buyer.pay(quote, m.limits, m.providerId);
    const sale = await m.provider.settle(payload, m.terms, m.buyerId);

    assert.equal(sale.credits, 100_000);
    assert.equal(sale.amount, '100000');
    assert.equal(await m.providerBalance(), 100_000n);
    assert.equal(await chain.balanceOf(m.token, m.buyerWallet.address), 10n * USDC - 100_000n);
    const receipt = await chain.reader.getTransactionReceipt({ hash: sale.transaction });
    assert.equal(receipt.status, 'success');

    assert.equal(await m.buyer.confirm(journaled(m.buyerJournal, payload), sale.settlement, m.onChain(payload)), 100_000);
    // The provider's entry says where and from when to look for the transfer, and the chain has it there.
    const [{ pay_to, from_block, valid_before: collectableUntil, ...sold }] = m.providerJournal.entries();
    const [{ valid_before, ...bought }] = m.buyerJournal.entries();
    assert.ok(valid_before * 1000 > Date.now());
    assert.deepEqual([pay_to, collectableUntil], [m.providerWallet.address, valid_before]);
    assert.equal(await m.settlementOf({ ...sold, pay_to, from_block }), sale.transaction);
    assert.equal(await m.settlementOf({ ...sold, pay_to, from_block, nonce: toHex(randomBytes(32)) }), null);
    assert.deepEqual(
      { ...sold, timestamp: null },
      { ...bought, timestamp: null, direction: 'received', peer_id: m.buyerId, wallet: m.buyerWallet.address, status: 'settled' });
    assert.equal(bought.status, 'confirmed');
    assert.deepEqual(
      { direction: bought.direction, peer_id: bought.peer_id, wallet: bought.wallet, amount: bought.amount, usd: bought.usd, transaction: bought.transaction },
      { direction: 'paid', peer_id: m.providerId, wallet: m.providerWallet.address, amount: '100000', usd: '0.1', transaction: sale.transaction });
    assert.deepEqual(m.providerJournal.creditsWith(m.buyerId), { paid: 0, received: 100_000 });
    assert.deepEqual(m.buyerJournal.creditsWith(m.providerId), { paid: 100_000, received: 0 });
  });

  test('a payment settles through a facilitator reached over HTTP', async t => {
    const m = await newMarket();
    const url = await serveJson(t, async (path, body) => {
      const { paymentPayload, paymentRequirements } = JSON.parse(body);
      const answer = await m.facilitator[path.slice(1)](paymentPayload, paymentRequirements);
      return { body: JSON.stringify(answer) };
    });
    const provider = new PaymentProvider({ peerId: m.providerId, facilitator: remoteFacilitator(url), journal: m.providerJournal, denylist: NOBODY });
    const payload = await m.buyer.pay(provider.quote(1000, m.terms), m.limits, m.providerId);
    const sale = await provider.settle(payload, m.terms, m.buyerId);
    assert.equal(await m.providerBalance(), 1000n, 'a thousand credits cost a thousand base units');
    assert.ok(isHash(sale.transaction));
  });

  test('a facilitator must be chosen: none is assumed', () => {
    assert.throws(() => remoteFacilitator(''), /facilitator URL is required/);
  });

  test('a payment is credited once, however often and however quickly it is sent again', async () => {
    const m = await newMarket();
    const first = await m.buyer.pay(m.provider.quote(1000, m.terms), m.limits, m.providerId);
    await m.provider.settle(first, m.terms, m.buyerId);
    await assert.rejects(m.provider.settle(first, m.terms, m.buyerId), refusedFor('replay'));

    // After a restart the journal is all the provider remembers.
    const restarted = new PaymentProvider({
      peerId: m.providerId, facilitator: m.facilitator, denylist: NOBODY,
      journal: await PaymentJournal.open(join(m.providerDir, 'payments.jsonl')),
    });
    await assert.rejects(restarted.settle(first, m.terms, m.buyerId), refusedFor('replay'));

    const second = await m.buyer.pay(m.provider.quote(1000, m.terms), m.limits, m.providerId);
    const outcomes = await Promise.allSettled([m.provider.settle(second, m.terms, m.buyerId), m.provider.settle(second, m.terms, m.buyerId)]);
    assert.deepEqual(outcomes.map(outcome => outcome.status).sort(), ['fulfilled', 'rejected']);
    // The copy is turned away here, before a second transaction could be sent for the chain to reject.
    assert.ok(refusedFor('replay')(outcomes.find(outcome => outcome.status === 'rejected').reason));

    assert.equal(await m.providerBalance(), 2000n);
    assert.equal(received(m.providerJournal).length, 2);
  });

  test('a payment for less than the credit it names is refused', async () => {
    const m = await newMarket();
    // Signed by a wallet directly: the buyer's own code signs nothing but the exact amount.
    const quote = m.provider.quote(1000, m.terms);
    const underpaid = { ...await m.buyerWallet.signPayment({ ...quote.accepts[0], amount: '500' }), resource: quote.resource };
    await assert.rejects(m.provider.settle(underpaid, m.terms, m.buyerId), refusedFor('wrong_amount'));
    // Claiming the full amount was accepted does not change what was signed.
    const relabeled = { ...underpaid, accepted: { ...underpaid.accepted, amount: quote.accepts[0].amount } };
    await assert.rejects(m.provider.settle(relabeled, m.terms, m.buyerId), refusedFor('wrong_amount'));
    // Nor does naming more credits than a whole payment bought.
    const exact = await m.buyer.pay(quote, m.limits, m.providerId);
    const inflated = { ...exact, resource: m.provider.quote(4000, m.terms).resource };
    await assert.rejects(m.provider.settle(inflated, m.terms, m.buyerId), refusedFor('wrong_amount'));
    await assertNothingSold(m);
  });

  test('a payment to someone else is refused', async () => {
    const m = await newMarket();
    const elsewhere = { ...m.terms, payTo: privateKeyToAccount(generatePrivateKey()).address };
    const payload = await m.buyer.pay(m.provider.quote(1000, elsewhere), m.limits, m.providerId);
    await assert.rejects(m.provider.settle(payload, m.terms, m.buyerId), refusedFor('wrong_pay_to'));
    const relabeled = { ...payload, accepted: { ...payload.accepted, payTo: m.terms.payTo } };
    await assert.rejects(m.provider.settle(relabeled, m.terms, m.buyerId), refusedFor('wrong_pay_to'));
    await assertNothingSold(m);
  });

  test('a payment on another network or in another token is refused', async () => {
    const m = await newMarket();
    const otherNetwork = { ...m.terms, network: 'eip155:1' };
    const offChain = await m.buyer.pay(m.provider.quote(1000, otherNetwork), { ...m.limits, network: otherNetwork.network }, m.providerId);
    await assert.rejects(m.provider.settle(offChain, m.terms, m.buyerId), refusedFor('wrong_network'));

    const otherAsset = { ...m.asset, address: await chain.deployToken() };
    await chain.mint(otherAsset.address, m.buyerWallet.address, USDC);
    const otherToken = await m.buyer.pay(m.provider.quote(1000, { ...m.terms, asset: otherAsset }), { ...m.limits, asset: otherAsset }, m.providerId);
    await assert.rejects(m.provider.settle(otherToken, m.terms, m.buyerId), refusedFor('wrong_asset'));
    // Relabeled as the right token, the signature no longer matches and the facilitator refuses it.
    const relabeled = { ...otherToken, accepted: { ...otherToken.accepted, asset: m.token } };
    await assert.rejects(m.provider.settle(relabeled, m.terms, m.buyerId), refusedFor('facilitator_refused'));
    await assertNothingSold(m);
    assert.equal(await chain.balanceOf(otherAsset.address, m.providerWallet.address), 0n);
  });

  test('a payment for another provider\'s credits is refused', async () => {
    const m = await newMarket();
    const other = new PaymentProvider({ peerId: m.buyerId, facilitator: m.facilitator, journal: m.providerJournal, denylist: NOBODY });
    const payload = await m.buyer.pay(other.quote(1000, m.terms), m.limits, m.buyerId);
    await assert.rejects(m.provider.settle(payload, m.terms, m.buyerId), refusedFor('wrong_resource'));
    await assertNothingSold(m);
  });

  test('an expired authorization is refused', async () => {
    const m = await newMarket();
    const payer = privateKeyToAccount(generatePrivateKey());
    await chain.mint(m.token, payer.address, USDC);
    const quote = m.provider.quote(1000, m.terms);
    const [accepted] = quote.accepts;
    const authorization = {
      from: payer.address, to: accepted.payTo, value: accepted.amount, validAfter: '0',
      validBefore: String(Math.floor(Date.now() / 1000) - 1), nonce: toHex(randomBytes(32)),
    };
    const signature = await payer.signTypedData({
      domain: { name: m.asset.name, version: m.asset.version, chainId: chainIdOf(chain.network), verifyingContract: m.token },
      types: authorizationTypes,
      primaryType: 'TransferWithAuthorization',
      message: { ...authorization, value: BigInt(authorization.value), validAfter: 0n, validBefore: BigInt(authorization.validBefore) },
    });
    const payload = { x402Version: quote.x402Version, resource: quote.resource, accepted, payload: { authorization, signature } };
    await assert.rejects(m.provider.settle(payload, m.terms, m.buyerId), refusedFor('expired'));
    await assertNothingSold(m);
  });

  test('a payment below payment_min_sale or with an overly distant validBefore is refused', async () => {
    const m = await newMarket();
    const small = await m.buyer.pay(m.provider.quote(500, m.terms), m.limits, m.providerId);
    await assert.rejects(m.provider.settle(small, { ...m.terms, minSale: 1000 }, m.buyerId), refusedFor('below_minimum'));

    // Far-future validBefore exceeds the provider's maxTimeoutSeconds window.
    const farQuote = m.provider.quote(1000, { ...m.terms, maxTimeoutSeconds: 3600 });
    const farPayload = await m.buyer.pay(farQuote, { ...m.limits, maxTimeoutSeconds: 7200 }, m.providerId);
    await assert.rejects(m.provider.settle(farPayload, m.terms, m.buyerId), refusedFor('timeout_too_long'));
    await assertNothingSold(m);
  });

  test('no credits are granted for a payment the payer cannot cover', async () => {
    const m = await newMarket({ buyerFunds: 999n });
    const payload = await m.buyer.pay(m.provider.quote(1000, m.terms), m.limits, m.providerId);
    await assert.rejects(m.provider.settle(payload, m.terms, m.buyerId), refusedFor('facilitator_refused'));
    await assertNothingSold(m);
    // Once the payer has the money, the same payment goes through.
    await chain.mint(m.token, m.buyerWallet.address, 1n);
    assert.equal((await m.provider.settle(payload, m.terms, m.buyerId)).credits, 1000);
  });

  test('no credits are granted when the transfer cannot be submitted', async () => {
    const m = await newMarket({ gas: false });
    const payload = await m.buyer.pay(m.provider.quote(1000, m.terms), m.limits, m.providerId);
    await assert.rejects(m.provider.settle(payload, m.terms, m.buyerId), refusedFor('settlement_failed'));
    await assertNothingSold(m);
    // The attempt is on record as begun, which is what a node that had crashed here would find. The chain shows nothing came of it.
    const [begun] = m.providerJournal.entries();
    assert.deepEqual([begun.status, begun.transaction, begun.amount], ['settling', '', '1000']);
    assert.equal(await m.settlementOf(begun), null);
    // It can be tried again: once there is gas, the same payment settles, once.
    await chain.fundGas(m.gasAccount);
    assert.equal((await m.provider.settle(payload, m.terms, m.buyerId)).credits, 1000);
    await assert.rejects(m.provider.settle(payload, m.terms, m.buyerId), refusedFor('replay'));
    assert.deepEqual([await m.providerBalance(), received(m.providerJournal).length, m.providerJournal.entries().length], [1000n, 1, 1]);
  });

  test('a provider takes no payment from a sanctioned wallet, however the address is spelled', async () => {
    const buyerDir = await scratchDir();
    const wallet = await loadOrCreateWallet(join(buyerDir, 'wallet.json'));
    const m = await newMarket({ providerDenylist: new Denylist([wallet.address.toUpperCase().replace('0X', '0x')]) });
    await chain.mint(m.token, wallet.address, USDC);
    const buyer = new PaymentBuyer({ wallet, journal: await PaymentJournal.open(join(buyerDir, 'payments.jsonl')), denylist: NOBODY });
    const payload = await buyer.pay(m.provider.quote(1000, m.terms), m.limits, m.providerId);
    await assert.rejects(m.provider.settle(payload, m.terms, m.buyerId), SanctionedAddressError);
    await assertNothingSold(m);
  });

  test('a buyer signs nothing for a sanctioned wallet', async () => {
    const m = await newMarket();
    const buyer = new PaymentBuyer({ wallet: m.buyerWallet, journal: m.buyerJournal, denylist: new Denylist([m.providerWallet.address.toLowerCase()]) });
    await assert.rejects(buyer.pay(m.provider.quote(1000, m.terms), m.limits, m.providerId), SanctionedAddressError);
    assert.deepEqual(m.buyerJournal.entries(), []);
  });

  test('a buyer pays only within its limits', async () => {
    const m = await newMarket();
    const refuses = (quote, limits, reason) => assert.rejects(m.buyer.pay(quote, limits, m.providerId), refusedFor(reason));
    const quote = m.provider.quote(1000, m.terms);

    await refuses(quote, { ...m.limits, maxPerPayment: 999n }, 'over_payment_cap');
    await refuses(quote, { ...m.limits, balance: 999n }, 'insufficient_funds');
    await refuses(quote, { ...m.limits, network: 'eip155:1' }, 'network_not_allowed');
    await refuses(quote, { ...m.limits, asset: { ...m.asset, address: m.providerWallet.address } }, 'asset_not_allowed');
    await refuses(quote, { ...m.limits, maxTimeoutSeconds: m.terms.maxTimeoutSeconds - 1 }, 'timeout_too_long');
    await assert.rejects(m.buyer.pay(quote, m.limits, m.buyerId), refusedFor('wrong_resource'));
    // A payment buys exactly its amount in credit: asked for more, or for less, the buyer signs nothing.
    for (const amount of ['2000', '999']) await refuses({ ...quote, accepts: [{ ...quote.accepts[0], amount }] }, m.limits, 'wrong_amount');
    assert.deepEqual(m.buyerJournal.entries(), []);

    await m.buyer.pay(quote, m.limits, m.providerId);
    assert.equal(m.buyerJournal.entries().length, 1);
  });

  test('a buyer stops at its daily cap, across restarts and for payments made at the same moment', async () => {
    const m = await newMarket();
    const limits = { ...m.limits, maxPerDay: 2000n };
    const quote = () => m.provider.quote(1000, m.terms);

    await m.buyer.pay(quote(), limits, m.providerId);
    const restarted = new PaymentBuyer({ wallet: m.buyerWallet, denylist: NOBODY, journal: await PaymentJournal.open(join(m.buyerDir, 'payments.jsonl')) });
    const outcomes = await Promise.allSettled([restarted.pay(quote(), limits, m.providerId), restarted.pay(quote(), limits, m.providerId)]);
    assert.deepEqual(outcomes.map(outcome => outcome.status).sort(), ['fulfilled', 'rejected']);
    assert.ok(refusedFor('over_daily_cap')(outcomes.find(outcome => outcome.status === 'rejected').reason));
    await assert.rejects(restarted.pay(m.provider.quote(1, m.terms), limits, m.providerId), refusedFor('over_daily_cap'));
  });

  test('what the provider received equals what the buyer paid, over any run of payments', async () => {
    const m = await newMarket();
    const limits = { ...m.limits, maxPerDay: 10n * USDC };
    for (let i = 0; i < 5; i++) {
      const payload = await m.buyer.pay(m.provider.quote(randomInt(1, 20_000), m.terms), limits, m.providerId);
      await m.buyer.confirm(journaled(m.buyerJournal, payload), (await m.provider.settle(payload, m.terms, m.buyerId)).settlement, m.onChain(payload));
    }
    const sum = (entries, field) => entries.reduce((total, entry) => total + BigInt(entry[field]), 0n);
    const sold = m.providerJournal.entries();
    const bought = m.buyerJournal.entries();
    assert.equal(sum(sold, 'amount'), sum(bought, 'amount'));
    assert.equal(sum(sold, 'amount'), await m.providerBalance());
    // Each side counts exactly what moved as the credit bought.
    assert.equal(BigInt(m.providerJournal.creditsWith(m.buyerId).received), sum(sold, 'amount'));
    assert.equal(BigInt(m.buyerJournal.creditsWith(m.providerId).paid), sum(bought, 'amount'));
    assert.deepEqual(sold.map(entry => entry.transaction), bought.map(entry => entry.transaction));
  });

  test('a buyer believes a reported settlement only when the chain shows that very transfer', async () => {
    const m = await newMarket();
    const first = await m.buyer.pay(m.provider.quote(1000, m.terms), m.limits, m.providerId);
    const second = await m.buyer.pay(m.provider.quote(1000, m.terms), m.limits, m.providerId);
    const { settlement } = await m.provider.settle(first, m.terms, m.buyerId);
    const refusesAs = (payload, claimed) =>
      assert.rejects(m.buyer.confirm(journaled(m.buyerJournal, payload), claimed, m.onChain(payload)), refusedFor('not_on_chain'));

    // A transaction nobody sent, and a real one that settled another payment of the same amount to the same wallet.
    await refusesAs(first, { ...settlement, transaction: toHex(randomBytes(32)) });
    await refusesAs(second, settlement);
    assert.deepEqual(m.buyerJournal.entries().map(entry => entry.status), ['signed', 'signed']);
    await assert.rejects(m.buyer.confirm(journaled(m.buyerJournal, second), { success: false, errorReason: 'replay', transaction: '' }, m.onChain(second)), refusedFor('replay'));

    assert.equal(await m.buyer.confirm(journaled(m.buyerJournal, first), settlement, m.onChain(first)), 1000);
    assert.deepEqual(m.buyerJournal.entries().map(entry => entry.status), ['confirmed', 'signed']);
  });

  test('the wallet reads its token balance, and refuses an RPC server for another chain', async () => {
    const m = await newMarket({ buyerFunds: 3n * USDC });
    const where = { rpcUrl: chain.rpcUrl, network: chain.network, asset: m.token };
    assert.equal(await m.buyerWallet.balance(where), 3n * USDC);
    assert.equal(await m.providerWallet.balance(where), 0n);
    await assert.rejects(m.buyerWallet.balance({ ...where, network: 'eip155:8453' }), /serves chain/);
  });

  test('the journal survives a restart and exports every payment as CSV', async () => {
    const m = await newMarket();
    const unsettled = await m.buyer.pay(m.provider.quote(500, m.terms), m.limits, m.providerId);
    const payload = await m.buyer.pay(m.provider.quote(1500, m.terms), m.limits, m.providerId);
    // No RPC server to ask: the provider's word is kept, and marked as that.
    await m.buyer.confirm(journaled(m.buyerJournal, payload), (await m.provider.settle(payload, m.terms, m.buyerId)).settlement, null);

    const path = join(m.buyerDir, 'payments.jsonl');
    const reopened = await PaymentJournal.open(path);
    assert.deepEqual(reopened.entries(), m.buyerJournal.entries());
    // A payment that was signed but never reported settled is kept, without a transaction.
    assert.deepEqual(reopened.entries().map(entry => [entry.amount, isHash(entry.transaction), entry.status]), [['500', false, 'signed'], ['1500', true, 'unconfirmed']]);
    assert.deepEqual(reopened.unsettled(m.providerId).map(entry => entry.nonce), [unsettled.payload.authorization.nonce]);
    assert.equal(reopened.find('paid', m.providerWallet.address, unsettled.payload.authorization.nonce).transaction, '');
    assert.deepEqual(reopened.creditsWith(m.providerId), { paid: 1500, received: 0 });
    if (process.platform !== 'win32') assert.equal((await stat(path)).mode & 0o777, 0o600);

    const [header, ...rows] = reopened.toCsv().trimEnd().split('\n').map(line => line.split(','));
    assert.deepEqual(
      rows.map(row => Object.fromEntries(row.map((value, i) => [header[i], value]))),
      reopened.entries().map(({ nonce, valid_before, ...entry }) => entry));

    // Until it lapses, a signed payment counts as spent: it can still be collected.
    assert.equal(reopened.paidSince(0), 2000n);
    await reopened.record({ ...reopened.unsettled(m.providerId)[0], status: 'lapsed' });
    assert.equal(reopened.paidSince(0), 1500n);
    assert.deepEqual(reopened.unsettled(m.providerId), []);
  });
});

test('payments journaled while credit was of another size stay on record and buy no credit now', async () => {
  const path = join(await scratchDir(), 'payments.jsonl');
  const peer = (await newIdentity()).peerId;
  const entry = (nonce, more?) => ({
    timestamp: new Date().toISOString(), direction: 'received', peer_id: peer, wallet: privateKeyToAccount(generatePrivateKey()).address, amount: '50000',
    network: 'eip155:84532', asset: '0x036CbD53842c5426634e7929541eC2318f3dCF7e', transaction: toHex(randomBytes(32)), usd: '0.05', status: 'settled', nonce, ...more,
  });
  // The first was bought at 50,000 base units for a million credits of the earlier size.
  await writeFile(path, `${JSON.stringify(entry(toHex(randomBytes(32)), { credits: 1_000_000 }))}\n`);
  const journal = await PaymentJournal.open(path);
  assert.equal(journal.creditsWith(peer).received, 0);
  await journal.record(entry(toHex(randomBytes(32))));
  assert.equal(journal.creditsWith(peer).received, 50_000);
  const reopened = await PaymentJournal.open(path);
  assert.deepEqual([reopened.entries().length, reopened.creditsWith(peer).received], [2, 50_000]);
  assert.equal(reopened.toCsv().trimEnd().split('\n').length, 3, 'both are in the records exported');
});

test('the wallet keeps the same address across restarts, in a file only its owner can read', async () => {
  const path = join(await scratchDir(), 'wallet.json');
  const first = await loadOrCreateWallet(path);
  const second = await loadOrCreateWallet(path);
  assert.equal(second.address, first.address);
  assert.equal((await loadWallet(path)).address, first.address);
  // Nothing is created by looking: a node whose owner never turned payments on has no wallet.
  const nowhere = join(await scratchDir(), 'wallet.json');
  assert.deepEqual([await loadWallet(nowhere), await readWalletKey(nowhere)], [null, null]);
  await assert.rejects(stat(nowhere), { code: 'ENOENT' });
  // Windows has no owner-only mode bits to check.
  if (process.platform !== 'win32') assert.equal((await stat(path)).mode & 0o777, 0o600);
});

test('a wallet binding holds only for the peer and the wallet that both signed it', async () => {
  const [alice, mallory] = [await newIdentity(), await newIdentity()];
  const wallet = await loadOrCreateWallet(join(await scratchDir(), 'wallet.json'));
  const other = await loadOrCreateWallet(join(await scratchDir(), 'wallet.json'));
  const binding = await wallet.bind(alice);

  assert.equal(await verifyWalletBinding(binding, alice.publicKey), true);
  assert.equal(await verifyWalletBinding(JSON.parse(JSON.stringify(binding)), alice.publicKey), true);
  assert.equal(await verifyWalletBinding({ ...binding, address: other.address }, alice.publicKey), false);
  assert.equal(await verifyWalletBinding(binding, mallory.publicKey), false);
  // Mallory signs for Alice's wallet with her own identity, but cannot sign with the wallet.
  const claimed = { ...await other.bind(mallory), address: wallet.address };
  assert.equal(await verifyWalletBinding(claimed, mallory.publicKey), false);
  assert.equal(await verifyWalletBinding({ ...binding, wallet_signature: (await other.bind(alice)).wallet_signature }, alice.publicKey), false);
  // A wallet whose key the node does not hold is bound by signing the statement elsewhere.
  const cold = privateKeyToAccount(generatePrivateKey());
  const signedElsewhere = await cold.signMessage({ message: bindingStatement(alice.peerId, cold.address) });
  assert.equal(await verifyWalletBinding(await bindingFor(alice, cold.address, signedElsewhere), alice.publicKey), true);
  assert.equal(await verifyWalletBinding(await bindingFor(mallory, cold.address, signedElsewhere), mallory.publicKey), false);
  for (const junk of [null, {}, { ...binding, wallet_signature: `0x${'ab'.repeat(65)}` }, { ...binding, peer_signature: 7 }]) {
    assert.equal(await verifyWalletBinding(junk, alice.publicKey), false, JSON.stringify(junk));
  }
});

test('the denylist reads the owner\'s file and matches EVM addresses in any case', async () => {
  const dir = await scratchDir();
  const listed = privateKeyToAccount(generatePrivateKey()).address;
  const alsoListed = privateKeyToAccount(generatePrivateKey()).address;
  await writeFile(join(dir, 'sanctions.txt'), `# my own list\n\n${listed.toLowerCase()}\n  ${alsoListed}  \n`);
  const denylist = await Denylist.load([join(dir, 'sanctions.txt'), join(dir, 'missing.txt')]);

  assert.equal(denylist.size, 2);
  assert.throws(() => denylist.assertAllowed(listed), SanctionedAddressError);
  assert.equal(denylist.has(alsoListed.toLowerCase()), true);
  assert.equal(denylist.has(privateKeyToAccount(generatePrivateKey()).address), false);
  assert.equal(denylist.has('# my own list'), false);
});

test('the bundled sanctions snapshot loads as a denylist of EVM addresses', async () => {
  // Lines as the loader reads them: a checkout with CRLF endings must load the same addresses.
  const lines = (await readFile(BUNDLED_SNAPSHOT, 'utf8')).split('\n').map(line => line.trim()).filter(line => line && !line.startsWith('#'));
  assert.ok(lines.length > 0);
  assert.ok(lines.every(line => /^0x[0-9a-f]{40}$/.test(line)));
  assert.equal((await Denylist.load([BUNDLED_SNAPSHOT])).size, lines.length);
});

test('the sanctions updater keeps the EVM addresses of a published list and refuses a list without any', async t => {
  const eth = privateKeyToAccount(generatePrivateKey()).address;
  const usdc = privateKeyToAccount(generatePrivateKey()).address;
  const id = (type, number) => `<id><uid>1</uid><idType>${type}</idType>\n        <idNumber>${number}</idNumber></id>`;
  const lists = {
    '/sdn.xml': `<?xml version="1.0" standalone="yes"?><sdnList><sdnEntry><idList>
      ${id('Digital Currency Address - ETH', eth)}
      ${id('Digital Currency Address - USDC', usdc)}
      ${id('Digital Currency Address - ETH', eth.toLowerCase())}
      ${id('Digital Currency Address - XBT', '1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN2')}
      ${id('Passport', '0x1234')}
    </idList></sdnEntry></sdnList>`,
    '/empty.xml': '<?xml version="1.0" standalone="yes"?><sdnList></sdnList>',
  };
  const url = await serveJson(t, path => (lists[path] ? { type: 'text/xml', body: lists[path] } : { status: 404, body: '' }));
  const path = join(await scratchDir(), 'sanctions-ofac.txt');

  assert.equal(await updateOfacList(path, `${url}/sdn.xml`), 2);
  const denylist = await Denylist.load([path]);
  assert.equal(denylist.size, 2);
  assert.ok(denylist.has(eth) && denylist.has(usdc));

  await assert.rejects(updateOfacList(path, `${url}/empty.xml`), /No digital currency addresses/);
  await assert.rejects(updateOfacList(path, `${url}/gone.xml`), /HTTP 404/);
  assert.equal((await Denylist.load([path])).size, 2);
});
