// Payments between real nodes: a real engine, a real relay, and a real chain in this process
// (tests/support/chain.ts) that every payment settles on. No test reaches a public server or chain.
import { after, before, describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { EventEmitter, once } from 'node:events';
import { watch } from 'node:fs';
import { readFile, stat, writeFile } from 'node:fs/promises';
import { createServer, request as httpRequest } from 'node:http';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';

import { authorizationTypes } from '@x402/evm';
import OpenAI from 'openai';
import { formatUnits, toHex } from 'viem';
import { generatePrivateKey, privateKeyToAccount } from 'viem/accounts';

import { ACTIVITY_PERIODS, dayOf, summarize } from '../../../src/shared/economy/activity.ts';
import { worstCaseTokens } from '../../../src/shared/economy/credits.ts';
import { generateKeyPair, identityFrom } from '../../../src/shared/protocol/identity.ts';
import { CREDIT_DECIMALS, fromBaseUnits } from '../../../src/shared/economy/money.ts';
import { cost, suggestedPrice } from '../../../src/shared/economy/pricing.ts';
import { CREDIT_REFUSAL } from '../../../src/shared/protocol/protocol.ts';
import { TOP_UP_REQUESTS } from '../../../src/server/economy/accounting.ts';
import { startApp } from '../../../src/server/app.ts';
import { SANCTIONED_REFUSAL, UNSERVED_REFUSAL } from '../../../src/server/payments/cashier.ts';
import { modelIdOf } from '../../../src/server/engines/engine-registry.ts';
import { InvalidSettingsError } from '../../../src/server/config/settings-store.ts';
import { chainIdOf, loadOrCreateWallet } from '../../../src/server/payments/wallet.ts';
import { startChain } from '../../support/chain.ts';
import { CHAT, llamaServerOrStandIn, MODEL_ID, ROOT, freePort, TOKEN_PRICE, tokenPriced, chatRequest, joinAsPeer, request, scratchDir, startNode, sharing, startNodeProcess, startRelay, startUntil, startUsagelessEngine, stateWhen } from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';

const TIMEOUT_MS = 300_000;
// A node that announces itself nowhere and uses no iroh relay reaches no public server.
// Nor does it fetch the public sanctions list: a test that wants one fetched serves its own.
const ALONE = { nostr_relays: [], dht_bootstrap: [], iroh_relays: [], sanctions_list_url: '' };
const USDC = 1_000_000;
// A provider that gives a stranger no credit worth the name: one credit, strict enforcement even when idle.
const NO_CREDIT = { newcomer_credit: 1, idle_seeding: false };
// The owner's statement that the test model may be served for payment; without it the license is unknown.
const FOR_SALE = { license: 'Terms that allow paid serving', sharing: 'allowed', paid_serving: 'allowed' };
// How long a buyer waits for the chain to show a transaction; one that was never sent is given up on after this.
const CONFIRMATION_MS = 500;
// A token as the settings name one. No chain is asked about it where only its shape matters.
const TOKEN = { address: `0x${'1'.repeat(40)}`, name: 'USD Coin', version: '2', decimals: 6 };

const idOf = node => node.sidecar.peerId;
const peerRow = (state, peerId) => state.peers.find(peer => peer.peer_id === peerId);
const ranked = (state, peerId) => state.leaderboard.find(row => row.peer_id === peerId);
const journalOf = async node => (await request(node, 'GET', '/api/payments')).body;
const ask = (node, model, max_tokens = CHAT.max_tokens) =>
  request(node, 'POST', '/v1/chat/completions', { ...CHAT, model, max_tokens, mode: 'p2p' });
// Resolves once the peers `node` sees offering a model are exactly `providers`.
const offering = (node, ...providers) => stateWhen(node, state =>
  state.peers.filter(peer => peer.models.length > 0).map(peer => peer.peer_id).sort().join() === providers.map(idOf).sort().join());

// Accepts the payments disclosure as the page does, then saves `settings`. Resolves to the node's wallet address.
async function withPayments(node, settings) {
  const { disclosure } = (await request(node, 'GET', '/api/state')).body.payments;
  const accepted = await request(node, 'POST', '/api/payments/disclosure', { version: disclosure.version });
  assert.equal(accepted.status, 200, JSON.stringify(accepted.body));
  const saved = await request(node, 'PUT', '/api/settings', settings);
  assert.equal(saved.status, 200, JSON.stringify(saved.body));
  return saved.body.payments.wallet;
}

describe('payments between nodes', { timeout: TIMEOUT_MS, skip: await absent('hardhat') }, () => {
  let chain;
  before(async () => { chain = await startChain(); });
  after(() => chain.close());

  // What a test needs to trade: an engine, a relay, a fresh token, and makers of providers
  // and buyers on that token. Prices are pinned so that credit figures are exact.
  async function newMarket(t) {
    const [engine, relay] = await Promise.all([llamaServerOrStandIn(t), startRelay(t)]);
    const asset = { address: await chain.deployToken(), name: 'USD Coin', version: '2', decimals: 6 };
    const swarm = { ...ALONE, nostr_relays: [relay.url], price_floor: 1, price_ceiling: 1 };
    const onChain = { payment_network: chain.network, payment_asset: asset, payment_rpc_url: chain.rpcUrl };
    const price = TOKEN_PRICE;
    const worstCase = cost(worstCaseTokens(chatRequest()), price);

    // A data directory whose owner says the model may be sold, or says nothing about it.
    async function dataDir({ forSale = true, sanctioned = [] } = {}) {
      const dir = await scratchDir();
      if (forSale) await writeFile(join(dir, 'licenses.json'), JSON.stringify({ [engine.model]: FOR_SALE }));
      if (sanctioned.length) await writeFile(join(dir, 'sanctions.txt'), sanctioned.join('\n'));
      return dir;
    }

    // A provider that accepts payments and settles them itself, its wallet holding the gas for that.
    async function provider({ dir, settings = {}, accept = true, timeouts }: { dir?: string; settings?: Record<string, unknown>; accept?: boolean; timeouts?: any } = {}) {
      const node = await startNode(t, {
        ...swarm, ...onChain, ...NO_CREDIT, ...sharing(engine), nickname: 'provider',
        payment_facilitator: 'self', payment_min_sale: 1, ...settings,
      }, dir ?? await dataDir(), timeouts);
      if (!accept) return { node, wallet: null };
      const wallet = await withPayments(node, { accept_payments: true });
      await chain.fundGas(wallet);
      return { node, wallet };
    }

    // A buyer that pays automatically from a wallet holding `funds`.
    async function buyer({ dir, settings = {}, funds = 10 * USDC, timeouts }: { dir?: string; settings?: Record<string, unknown>; funds?: number; timeouts?: any } = {}) {
      const node = await startNode(t, { ...swarm, ...onChain, ...settings }, dir ?? await scratchDir(), timeouts);
      const wallet = await withPayments(node, { pay_automatically: true });
      if (funds) await chain.mint(asset.address, wallet, BigInt(funds));
      return { node, wallet };
    }

    const balance = wallet => chain.balanceOf(asset.address, wallet);
    return { engine, relay, asset, swarm, onChain, price, worstCase, modelId: MODEL_ID, dataDir, provider, buyer, balance };
  }

  test('a node with no credit is quoted, pays from its wallet, is served and gets a receipt; the chain and both journals agree, and the credit it bought is nobody\'s standing', async t => {
    const m = await newMarket(t);
    const funds = 10 * USDC;
    const seller = await m.provider();
    const customer = await m.buyer({ funds });
    await offering(customer.node, seller.node);

    // One credit of allowance: the first request is refused, quoted and paid for, then served. A payment
    // buys a credit for each base unit of USDC, so the quote is for as many base units as it buys credits.
    const credits = TOP_UP_REQUESTS * m.worstCase - 1;
    const amount = BigInt(credits);
    const reply = await ask(customer.node, m.modelId);
    assert.equal(reply.status, 200, JSON.stringify(reply.body));
    assert.equal(reply.body.sidecar.peer, idOf(seller.node));
    const billed = reply.body.sidecar.cost;
    assert.ok(billed > 0 && billed <= m.worstCase);

    // Exactly the quoted amount left one wallet and reached the other.
    assert.equal(await m.balance(seller.wallet), amount);
    assert.equal(await m.balance(customer.wallet), BigInt(funds) - amount);
    const [[sold], [bought]] = await Promise.all([journalOf(seller.node), journalOf(customer.node)]);
    // The provider's entry also says where the money went and from which block the chain can be asked about it.
    const { timestamp: soldAt, pay_to, from_block, valid_before: collectableUntil, ...sale } = sold;
    const { timestamp: boughtAt, valid_before, ...purchase } = bought;
    assert.deepEqual(sale, { ...purchase, direction: 'received', peer_id: idOf(customer.node), wallet: customer.wallet, status: 'settled' });
    assert.deepEqual([pay_to, collectableUntil], [seller.wallet, valid_before]);
    assert.ok(BigInt(from_block) <= (await chain.reader.getTransactionReceipt({ hash: sale.transaction })).blockNumber);
    assert.deepEqual(
      [purchase.direction, purchase.peer_id, purchase.wallet, purchase.amount, purchase.network, purchase.asset, purchase.status],
      ['paid', idOf(seller.node), seller.wallet, amount.toString(), chain.network, m.asset.address, 'confirmed']);
    assert.equal((await chain.reader.getTransactionReceipt({ hash: purchase.transaction })).status, 'success');

    // The request left a receipt like any other, for what was served and not for what was bought.
    const [served, used]: any[] = await Promise.all([seller.node, customer.node].map(node => stateWhen(node, state => state.receipts_held === 1)));
    assert.deepEqual([served.totals, used.totals], [{ served: billed, used: 0 }, { served: 0, used: billed }]);

    // The credit bought is kept apart: what is left of it is the buyer's to draw, and its standing is untouched.
    const account = peerRow(served, idOf(customer.node));
    assert.deepEqual([account.served, account.standing, account.credit, account.prepaid], [billed, 0, 1, credits - billed]);

    // The next request is served from what is left, with no further payment.
    const again = await ask(customer.node, m.modelId);
    assert.equal(again.status, 200, JSON.stringify(again.body));
    assert.equal(await m.balance(seller.wallet), amount);
    const total = billed + again.body.sidecar.cost;
    const drawn = peerRow(await stateWhen(seller.node, state => state.receipts_held === 2), idOf(customer.node));
    assert.deepEqual([drawn.standing, drawn.prepaid], [0, credits - total]);

    // A third node is brought both receipts. Nowhere does the bought credit count as service or as standing.
    const third = await startNode(t, m.swarm);
    const boards = await Promise.all([seller.node, customer.node, third].map(node => stateWhen(node, state => state.receipts_held === 2 && state.peers.length === 2)));
    for (const [i, board] of boards.entries()) {
      const [providerRow, buyerRow] = [ranked(board, idOf(seller.node)), ranked(board, idOf(customer.node))];
      const whose = `on the ${['seller', 'customer', 'third node'][i]}'s board`;
      assert.deepEqual([providerRow.served, providerRow.consumed], [total, 0], whose);
      assert.deepEqual([buyerRow.backed, buyerRow.served, buyerRow.consumed], [0, 0, total], whose);
    }
    const stranger = peerRow(boards[2], idOf(customer.node));
    assert.deepEqual([stranger.standing, stranger.prepaid], [0, 0]);
    assert.equal(peerRow(boards[1], idOf(seller.node)).prepaid, 0);
    t.diagnostic(`a request of at most ${m.worstCase} credits was refused on a line of 1; the provider quoted ${credits} credits (${TOP_UP_REQUESTS} such requests, less the line) `
      + `for ${amount} base units of USDC; the two requests then cost ${billed} and ${again.body.sidecar.cost} credits, leaving ${credits - total} bought credits`);
  });

  test('a peer that is extended credit is served first and pays afterwards, a little at a time', async t => {
    const m = await newMarket(t);
    // Enough for one request and not for two.
    const allowance = m.worstCase + 1;
    const seller = await m.provider({ settings: { newcomer_credit: allowance } });
    const customer = await m.buyer();
    await offering(customer.node, seller.node);

    const first = await ask(customer.node, m.modelId);
    assert.equal(first.status, 200, JSON.stringify(first.body));
    assert.deepEqual(await journalOf(customer.node), []);
    const owed = first.body.sidecar.cost;

    // The second request does not fit what is left of the allowance. What is bought pays first for the request already served.
    const credits = TOP_UP_REQUESTS * m.worstCase - (allowance - owed);
    const second = await ask(customer.node, m.modelId);
    assert.equal(second.status, 200, JSON.stringify(second.body));
    assert.equal(await m.balance(seller.wallet), BigInt(credits));
    assert.deepEqual((await journalOf(customer.node)).map(entry => entry.amount), [String(credits)]);
    const served = owed + second.body.sidecar.cost;
    const account = peerRow(await stateWhen(seller.node, state => state.receipts_held === 2), idOf(customer.node));
    assert.deepEqual([account.served, account.standing, account.credit, account.prepaid], [served, 0, allowance, credits - served]);
    t.diagnostic(`with an allowance of ${allowance} credits the first request (${owed} credits) was served unpaid; the second was quoted ${credits} credits, `
      + `of which ${owed} paid for the first, ${second.body.sidecar.cost} for the second, and ${credits - served} stay as bought credit`);
  });

  test('each side\'s activity adds up, by day, by model and by peer, to exactly its ledger and its payment journal, and its export holds the same rows', async t => {
    const m = await newMarket(t);
    const seller = await m.provider();
    const customer = await m.buyer();
    await offering(customer.node, seller.node);
    // The first request is paid for; the credit it buys covers the rest.
    for (let i = 0; i < 3; i++) {
      const reply = await ask(customer.node, m.modelId);
      assert.equal(reply.status, 200, JSON.stringify(reply.body));
    }
    // Every reply is on a receipt both sides signed once the books and the receipts held agree.
    const signedFor = ({ activity: { ledger, receipted } }) => ledger.served + ledger.used > 0 && ledger.served === receipted.served && ledger.used === receipted.used;

    for (const [node, other] of [[seller.node, customer.node], [customer.node, seller.node]]) {
      const state: any = await stateWhen(node, signedFor);
      const now = Date.now();
      const wallet = (await request(node, 'GET', '/api/wallet')).body;
      const account = peerRow(state, idOf(other));
      const books = { served: account.served, used: account.used, received_usd: wallet.earned_usd, paid_usd: wallet.spent_usd };
      assert.deepEqual([state.totals.served, state.totals.used], [account.served, account.used]);
      assert.ok(Number(books.received_usd) + Number(books.paid_usd) > 0, JSON.stringify(books));
      for (const days of ACTIVITY_PERIODS) {
        const summary = summarize(state.activity.rows, days, now);
        assert.deepEqual(summary.totals, books);
        assert.deepEqual(summary.by_peer, [{ peer_id: idOf(other), ...books }]);
        assert.deepEqual(summary.by_model, [{ model_id: m.modelId, served: books.served, used: books.used, received_usd: '0', paid_usd: '0' }]);
        assert.deepEqual(summary.by_day.at(-1), { day: dayOf(now), ...books });

        const csv = await (await fetch(`${node.url}/api/activity/export?days=${days}`)).text();
        const [header, ...lines] = csv.trimEnd().split('\n').map(line => line.split(','));
        assert.deepEqual(
          lines.map(line => Object.fromEntries(line.map((value, i) => [header[i], value]))),
          state.activity.rows.map(row => ({ ...row, served_credits: fromBaseUnits(row.served, CREDIT_DECIMALS), used_credits: fromBaseUnits(row.used, CREDIT_DECIMALS) }))
            .map(row => Object.fromEntries(header.map(column => [column, String(row[column])]))));
      }
      assert.equal((await request(node, 'GET', '/api/activity/export?days=5')).status, 400);
    }
  });

  test('nothing is paid while payments are off on either side, the wallet is short, or a cap would be passed', async t => {
    const m = await newMarket(t);
    const seller = await m.provider({ accept: false });
    const customer = await m.buyer({ funds: 0 });
    await offering(customer.node, seller.node);
    const amount = TOP_UP_REQUESTS * m.worstCase - 1;
    const set = (node, settings) => request(node, 'PUT', '/api/settings', settings).then(saved => assert.equal(saved.status, 200, JSON.stringify(saved.body)));
    // Asks, and resolves to the refusal's message. Nobody's journal or balance may have moved.
    const refusal = async () => {
      const reply = await ask(customer.node, m.modelId);
      assert.equal(reply.status, 502, JSON.stringify(reply.body));
      assert.deepEqual([await journalOf(seller.node), await journalOf(customer.node)], [[], []]);
      return reply.body.error.message;
    };
    const refusedFor = async reason => {
      const message = await refusal();
      assert.ok(message.includes(`(${reason})`), message);
    };
    const refusedUnquoted = async () => {
      const message = await refusal();
      assert.ok(message.includes(CREDIT_REFUSAL) && !message.includes('No credit was bought'), message);
    };

    // The provider does not sell: no price is quoted, and the refusal is the one for lack of credit.
    await refusedUnquoted();
    const sellerWallet = await withPayments(seller.node, { accept_payments: true });
    await chain.fundGas(sellerWallet);
    // The buyer does not pay: the quote is left alone.
    await set(customer.node, { pay_automatically: false });
    await refusedUnquoted();
    await set(customer.node, { pay_automatically: true });

    await refusedFor('insufficient_funds');
    const funds = 10 * USDC;
    await chain.mint(m.asset.address, customer.wallet, BigInt(funds));
    await set(customer.node, { payment_max_per_payment: amount - 1, payment_max_per_day: amount - 1 });
    await refusedFor('over_payment_cap');
    assert.deepEqual([await m.balance(sellerWallet), await m.balance(customer.wallet)], [0n, BigInt(funds)]);

    // A day's cap that holds one payment and not two: the first is made, and when its credit is used up no second one follows.
    await set(customer.node, { payment_max_per_payment: amount, payment_max_per_day: amount });
    let reply = await ask(customer.node, m.modelId);
    assert.equal(reply.status, 200, JSON.stringify(reply.body));
    let answered = 0;
    for (; reply.status === 200; reply = await ask(customer.node, m.modelId)) answered += 1;
    assert.ok(answered >= TOP_UP_REQUESTS, `${answered} requests were served from one payment`);
    assert.ok(reply.body.error.message.includes('(over_daily_cap)'), reply.body.error.message);
    assert.deepEqual([await m.balance(sellerWallet), await m.balance(customer.wallet)], [BigInt(amount), BigInt(funds - amount)]);
    assert.equal((await journalOf(customer.node)).length, 1);
  });

  test('a request through an API key never pays: where the owner\'s own request buys credit, the key\'s is refused for lack of it and no money moves', async t => {
    const m = await newMarket(t);
    const funds = 10 * USDC;
    const seller = await m.provider();
    const customer = await m.buyer({ funds, settings: { api_listen: `127.0.0.1:${await freePort()}` } });
    await offering(customer.node, seller.node);
    const { key } = (await request(customer.node, 'POST', '/api/keys', { name: 'friend' })).body;
    const keyed = new OpenAI({ baseURL: `${customer.node.sidecar.state().api_keys.listener.url}/v1`, apiKey: key, maxRetries: 0 });

    await assert.rejects(keyed.chat.completions.create({ ...CHAT, model: m.modelId, mode: 'p2p' } as any), e => e instanceof OpenAI.APIError && e.status === 502 && e.code === 'insufficient_credit');
    assert.deepEqual([await journalOf(customer.node), await journalOf(seller.node)], [[], []]);
    assert.equal(await m.balance(customer.wallet), BigInt(funds));

    // The owner's own request, the same in every other way, is quoted, pays and is answered.
    const owned = await ask(customer.node, m.modelId);
    assert.equal(owned.status, 200, JSON.stringify(owned.body));
    assert.equal((await journalOf(customer.node)).length, 1);
  });

  test('a model whose license is not known to allow paid serving is served for credit and never priced in money', async t => {
    const m = await newMarket(t);
    const seller = await m.provider({ dir: await m.dataDir({ forSale: false }) });
    const customer = await m.buyer();
    await offering(customer.node, seller.node);
    assert.equal(seller.node.sidecar.state().engines[0].models[0].sellable, false);

    const refused = await ask(customer.node, m.modelId);
    assert.equal(refused.status, 502);
    assert.ok(refused.body.error.message.includes(CREDIT_REFUSAL) && !refused.body.error.message.includes('No credit was bought'), refused.body.error.message);
    // Given credit, the same provider serves the same model, and money stays out of it.
    await seller.node.sidecar.updateSettings({ newcomer_credit: m.worstCase });
    const served = await ask(customer.node, m.modelId);
    assert.equal(served.status, 200, JSON.stringify(served.body));
    assert.deepEqual([await journalOf(seller.node), await journalOf(customer.node)], [[], []]);
    assert.equal(await m.balance(seller.wallet), 0n);
  });

  test('a wallet on either side\'s sanctions list stops the payment with its own reason, and is not tried again', async t => {
    const m = await newMarket(t);
    // The wallets exist before their nodes start, so each list can name one.
    const listedDir = await scratchDir();
    const listed = (await loadOrCreateWallet(join(listedDir, 'wallet.json'))).address;
    const seller = await m.provider({ dir: await m.dataDir({ sanctioned: [listed.toLowerCase()] }) });
    const banned = await m.buyer({ dir: listedDir });
    const wary = await m.buyer({ dir: await m.dataDir({ forSale: false, sanctioned: [seller.wallet] }) });
    assert.equal(banned.wallet, listed);
    await Promise.all([offering(banned.node, seller.node), offering(wary.node, seller.node)]);
    const refusedTwice = async customer => {
      for (let attempt = 0; attempt < 2; attempt++) {
        const reply = await ask(customer.node, m.modelId);
        assert.equal(reply.status, 502);
        assert.ok(reply.body.error.message.includes(`(${SANCTIONED_REFUSAL})`), reply.body.error.message);
      }
    };

    // The provider takes nothing from a listed wallet. The buyer signed once, hears why, and does not sign again.
    await refusedTwice(banned);
    assert.deepEqual((await journalOf(banned.node)).map(entry => [entry.status, entry.transaction]), [['signed', '']]);
    // The buyer signs nothing for a listed wallet.
    await refusedTwice(wary);
    assert.deepEqual(await journalOf(wary.node), []);

    assert.deepEqual(await journalOf(seller.node), []);
    assert.deepEqual(await Promise.all([seller, banned, wary].map(party => m.balance(party.wallet))), [0n, 10n * BigInt(USDC), 10n * BigInt(USDC)]);
  });

  // The link a hand-driven peer has to a node, once it has one.
  async function linkTo(peer, node) {
    const find = () => [...peer.links].find(link => link.remotePeerId === idOf(node));
    await peer.until(find);
    return find();
  }
  const received = (peer, type) => peer.inbox.filter(message => message.type === type);

  test('a buyer pays only an address bound to the peer it deals with, on its own network and in its own token, and believes a settlement only when the chain shows it', async t => {
    const m = await newMarket(t);
    const funds = 10 * USDC;
    const checking = await m.buyer({ funds, timeouts: { paymentConfirmationMs: CONFIRMATION_MS } });
    const trusting = await m.buyer({ funds, settings: { payment_rpc_url: '' } });
    // A peer driven by hand plays the provider: it refuses for lack of credit and quotes what the test tells it to.
    const peer = await joinAsPeer(t, m.relay.url);
    const stranger = await identityFrom(await generateKeyPair());
    const wallet = await loadOrCreateWallet(join(await scratchDir(), 'wallet.json'));
    const elsewhere = await loadOrCreateWallet(join(await scratchDir(), 'wallet.json'));
    const name = 'plain-model';
    // A model of no known size.
    const price = suggestedPrice(null);
    const terms = { network: chain.network, asset: m.asset, payTo: wallet.address, maxTimeoutSeconds: 60 };
    // A thousand credits for a thousand base units of USDC.
    const quoteFor = (overrides?) => ({
      x402Version: 2,
      resource: { url: `sidecar://${peer.identity.peerId}/credits/1000`, description: '$0.001 of Sidecar credit' },
      accepts: [{
        scheme: 'exact', network: terms.network, asset: terms.asset.address, amount: '1000', payTo: terms.payTo,
        maxTimeoutSeconds: terms.maxTimeoutSeconds, extra: { name: terms.asset.name, version: terms.asset.version }, ...overrides,
      }],
    });

    async function dealWith(customer) {
      const link = await linkTo(peer, customer.node);
      link.send({ type: 'catalog', models: [{ model_id: modelIdOf(null, name), name, price, capabilities: ['chat'] }] });
      await stateWhen(customer.node, state => state.network_models.length > 0);
      // Has the node ask, refuses it with a quote, and resolves to the node's pending answer.
      const quoted = async (required, binding) => {
        const before = received(peer, 'request').length;
        const answer = request(customer.node, 'POST', '/v1/chat/completions', { ...CHAT, model: name });
        await peer.until(() => received(peer, 'request').length > before);
        const { job_id } = received(peer, 'request').at(-1);
        link.send({ type: 'payment_required', job_id, required, binding });
        link.send({ type: 'response', job_id, error: CREDIT_REFUSAL });
        return answer;
      };
      return { link, quoted };
    }
    const refusedFor = async (answer, reason) => {
      const reply = await answer;
      assert.equal(reply.status, 502, JSON.stringify(reply.body));
      assert.ok(reply.body.error.message.includes(`(${reason})`), reply.body.error.message);
    };

    const careful = await dealWith(checking);
    const bound = await wallet.bind(peer.identity);
    // A binding another peer made for that wallet, and an honest binding beside an address it does not cover.
    await refusedFor(careful.quoted(quoteFor(), await wallet.bind(stranger)), 'wrong_binding');
    await refusedFor(careful.quoted(quoteFor({ payTo: elsewhere.address }), bound), 'wrong_binding');
    await refusedFor(careful.quoted(quoteFor({ network: 'eip155:1' }), bound), 'network_not_allowed');
    await refusedFor(careful.quoted(quoteFor({ asset: elsewhere.address }), bound), 'asset_not_allowed');
    // A payment buys exactly its amount in credit, so a quote for more money than credit is not paid.
    await refusedFor(careful.quoted(quoteFor({ amount: '1001' }), bound), 'wrong_amount');
    assert.deepEqual([received(peer, 'payment'), await journalOf(checking.node)], [[], []]);

    // An honest quote is paid. The peer keeps the payment to itself and reports a transfer that never happened.
    const claim = (link, payment) => link.send({
      type: 'payment_response', nonce: payment.payload.payload.authorization.nonce,
      settlement: { success: true, transaction: toHex(randomBytes(32)), network: chain.network, payer: payment.payload.payload.authorization.from },
    });
    const requestsBefore = received(peer, 'request').length;
    const cheated = careful.quoted(quoteFor(), bound);
    await peer.until(() => received(peer, 'payment').length === 1);
    claim(careful.link, received(peer, 'payment')[0]);
    await refusedFor(cheated, 'not_on_chain');
    // The node did not ask again on the strength of that claim, and its journal does not call the payment settled.
    assert.equal(received(peer, 'request').length, requestsBefore + 1);
    assert.deepEqual((await journalOf(checking.node)).map(entry => [entry.status, entry.transaction]), [['signed', '']]);

    // With no RPC server to ask, the same claim is all a node has: it goes on, and records the payment as unconfirmed.
    const blind = await dealWith(trusting);
    const believed = blind.quoted(quoteFor(), bound);
    await peer.until(() => received(peer, 'payment').length === 2);
    const asked = received(peer, 'request').length;
    claim(blind.link, received(peer, 'payment')[1]);
    await peer.until(() => received(peer, 'request').length > asked);
    const again = received(peer, 'request').at(-1);
    blind.link.send({ type: 'fragment', job_id: again.job_id, text: 'Once upon a time there' });
    blind.link.send({ type: 'response', job_id: again.job_id, usage: { completion_tokens: 5, prompt_tokens: 6 } });
    assert.equal((await believed).status, 200);
    assert.deepEqual((await journalOf(trusting.node)).map(entry => entry.status), ['unconfirmed']);

    // The peer took that payment, as far as the node can tell, and now refuses again with a new quote.
    // The node does not pay twice in one request, and does not pay this peer again at all.
    const unserved = blind.quoted(quoteFor(), bound);
    await peer.until(() => received(peer, 'payment').length === 3);
    const paidFor = received(peer, 'request').length;
    claim(blind.link, received(peer, 'payment')[2]);
    await peer.until(() => received(peer, 'request').length > paidFor);
    const retried = received(peer, 'request').at(-1);
    blind.link.send({ type: 'payment_required', job_id: retried.job_id, required: quoteFor(), binding: bound });
    blind.link.send({ type: 'response', job_id: retried.job_id, error: CREDIT_REFUSAL });
    assert.equal((await unserved).status, 502);
    await refusedFor(blind.quoted(quoteFor(), bound), UNSERVED_REFUSAL);
    assert.equal(received(peer, 'payment').length, 3);

    // Whatever was claimed, no token moved.
    assert.deepEqual(await Promise.all([wallet.address, checking.wallet, trusting.wallet].map(m.balance)), [0n, BigInt(funds), BigInt(funds)]);
  });

  test('a provider takes no expired payment, settles a payment sent twice once, and answers for it afterwards from its journal', async t => {
    const m = await newMarket(t);
    const seller = await m.provider();
    // Two peers driven by hand play buyers: one that pays, and one that got hold of its payment.
    const [peer, thief] = [await joinAsPeer(t, m.relay.url), await joinAsPeer(t, m.relay.url)];
    const [link, thiefLink] = [await linkTo(peer, seller.node), await linkTo(thief, seller.node)];
    const payer = privateKeyToAccount(generatePrivateKey());
    const funds = BigInt(USDC);
    await chain.mint(m.asset.address, payer.address, funds);

    link.send({ type: 'request', job_id: 'job-1', model_id: m.modelId, price: m.price, nonce: 'nonce-1', request: chatRequest() });
    await peer.until(() => received(peer, 'response').length === 1);
    assert.equal(received(peer, 'response')[0].error, CREDIT_REFUSAL);
    const [{ required }] = received(peer, 'payment_required');
    const [accepted] = required.accepts;
    const credits = TOP_UP_REQUESTS * m.worstCase - 1;
    assert.deepEqual([accepted.amount, accepted.payTo, accepted.network, accepted.asset], [String(credits), seller.wallet, chain.network, m.asset.address]);

    // A payment as an x402 buyer signs it, valid until `validBefore`.
    const signedUntil = async validBefore => {
      const authorization = { from: payer.address, to: accepted.payTo, value: accepted.amount, validAfter: '0', validBefore: String(validBefore), nonce: toHex(randomBytes(32)) };
      const signature = await payer.signTypedData({
        domain: { name: m.asset.name, version: m.asset.version, chainId: chainIdOf(chain.network), verifyingContract: m.asset.address },
        types: authorizationTypes,
        primaryType: 'TransferWithAuthorization',
        message: { ...authorization, value: BigInt(authorization.value), validAfter: 0n, validBefore: BigInt(validBefore) },
      });
      return { x402Version: required.x402Version, resource: required.resource, accepted, payload: { authorization, signature } };
    };
    // Sends a message and resolves to the settlement in the provider's next answer.
    const answerTo = async (from, via, message) => {
      const before = received(from, 'payment_response').length;
      via.send(message);
      await from.until(() => received(from, 'payment_response').length > before);
      return received(from, 'payment_response').at(-1).settlement;
    };
    const now = Math.floor(Date.now() / 1000);

    const expired = await answerTo(peer, link, { type: 'payment', payload: await signedUntil(now - 1) });
    assert.deepEqual([expired.success, expired.errorReason], [false, 'expired']);
    assert.equal(await m.balance(seller.wallet), 0n);

    const payload = await signedUntil(now + 60);
    const settlement = await answerTo(peer, link, { type: 'payment', payload });
    assert.equal(settlement.success, true, JSON.stringify(settlement));
    // Sent again by its payer, it gets the same answer; sent by anyone else, none of the credit.
    assert.deepEqual(await answerTo(peer, link, { type: 'payment', payload }), settlement);
    const stolen = await answerTo(thief, thiefLink, { type: 'payment', payload });
    assert.deepEqual([stolen.success, stolen.errorReason], [false, 'replay']);
    const query = { type: 'payment_query', payer: payer.address, nonce: payload.payload.authorization.nonce };
    assert.deepEqual(await answerTo(peer, link, query), settlement);
    assert.deepEqual((await answerTo(thief, thiefLink, query)).errorReason, 'unknown_payment');

    assert.deepEqual([await m.balance(seller.wallet), await m.balance(payer.address)], [BigInt(accepted.amount), funds - BigInt(accepted.amount)]);
    assert.deepEqual((await journalOf(seller.node)).map(entry => [entry.peer_id, entry.amount, entry.transaction]), [[peer.identity.peerId, String(credits), settlement.transaction]]);
    const state = seller.node.sidecar.state();
    assert.deepEqual([peerRow(state, peer.identity.peerId).prepaid, peerRow(state, thief.identity.peerId).prepaid], [credits, 0]);
  });

  test('a provider killed after a payment settled and before it served credits the buyer once it is back, and is not paid again', async t => {
    const m = await newMarket(t);
    // A safety model that never finishes judging: the paid request is held before any engine reads it.
    const stalled = await startUsagelessEngine(t, TIMEOUT_MS);
    const providerDir = await m.dataDir();
    await writeFile(join(providerDir, 'settings.json'), JSON.stringify({
      ...m.onChain, ...NO_CREDIT, payment_facilitator: 'self', payment_min_sale: 1, price_floor: 1, price_ceiling: 1, ...tokenPriced(m.engine), sanctions_list_url: '',
    }));
    const reach = ['--share', m.engine.model, '--nostr-relays', m.relay.url, '--dht-bootstrap', '', '--iroh-relays', ''];
    const provider = await startNodeProcess(t, providerDir, ['--engine', m.engine.url, '--engine', stalled, '--moderation-model', 'unmetered-stories', ...reach]);
    const providerWallet = await withPayments(provider, { accept_payments: true });
    await chain.fundGas(providerWallet);
    const funds = 10 * USDC;
    // The buyer gives a silent provider two seconds, so the killed one is given up on soon.
    const customer = await m.buyer({ funds, timeouts: { replyInactivityMs: 2000 } });
    const sells = state => state.network_models.some(model => model.model_id === m.modelId);
    await stateWhen(customer.node, sells);

    // The journal says `settled` once the transfer has settled. The process is killed the moment the file says so.
    const journaled = new Promise<void>((resolve, reject) => {
      const watcher = watch(providerDir, (event, file) => {
        if (file !== 'payments.jsonl') return;
        readFile(join(providerDir, file), 'utf8').then(text => {
          if (!text.includes('"status":"settled"')) return;
          watcher.close();
          resolve();
        }, reject);
      });
    });
    const first = ask(customer.node, m.modelId);
    await journaled;
    await provider.kill();
    assert.equal((await first).status, 502);
    const credits = TOP_UP_REQUESTS * m.worstCase - 1;
    const amount = BigInt(credits);
    assert.deepEqual([await m.balance(providerWallet), await m.balance(customer.wallet)], [amount, BigInt(funds) - amount]);
    await stateWhen(customer.node, state => !sells(state));

    // Back on the same data directory, without the stalled safety model.
    const back = await startNodeProcess(t, providerDir, ['--engine', m.engine.url, '--moderation-model', '', ...reach]);
    assert.equal(back.peerId, provider.peerId);
    // Whether or not the first answer got out before the kill, the buyer now holds a confirmed payment.
    await stateWhen(customer.node, state => sells(state) && state.payments.awaiting === 0);
    const reply = await ask(customer.node, m.modelId);
    assert.equal(reply.status, 200, JSON.stringify(reply.body));

    assert.deepEqual([await m.balance(providerWallet), await m.balance(customer.wallet)], [amount, BigInt(funds) - amount]);
    const [[sold, ...moreSold], [bought, ...moreBought]] = await Promise.all([journalOf(back), journalOf(customer.node)]);
    assert.deepEqual([moreSold, moreBought], [[], []]);
    assert.deepEqual([sold.amount, sold.transaction, bought.amount, bought.status], [String(credits), bought.transaction, String(credits), 'confirmed']);
    const account = peerRow((await request(back, 'GET', '/api/state')).body, idOf(customer.node));
    assert.equal(account.prepaid, credits - reply.body.sidecar.cost);
  });

  // A real HTTP server between a provider and the chain. It passes every JSON-RPC request on,
  // and after it has passed on the transaction of a settlement it answers nothing more until
  // `resume()`: the transfer is on the chain, and the provider has not been told. `sent`
  // resolves at that moment.
  async function interruptibleRpc(t) {
    const passed = new EventEmitter();
    let silent = false;
    const server = createServer(async (incoming, outgoing) => {
      const body = Buffer.concat(await (Array as any).fromAsync(incoming)).toString();
      if (silent) return;
      const answer = await fetch(chain.rpcUrl, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body });
      const text = await answer.text();
      if (body.includes('eth_sendRawTransaction')) {
        silent = true;
        passed.emit('sent');
        return;
      }
      outgoing.writeHead(answer.status, { 'Content-Type': 'application/json' }).end(text);
    }).listen(0, '127.0.0.1');
    await once(server, 'listening');
    t.after(() => {
      server.closeAllConnections();
      server.close();
    });
    return { url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, sent: once(passed, 'sent'), resume: () => { silent = false; } };
  }

  test('a provider killed after the transfer settled and before its journal said so finds the transfer on the chain when it is back, and credits the buyer once', async t => {
    const m = await newMarket(t);
    const rpc = await interruptibleRpc(t);
    const providerDir = await m.dataDir();
    await writeFile(join(providerDir, 'settings.json'), JSON.stringify({
      ...m.onChain, ...NO_CREDIT, payment_rpc_url: rpc.url, payment_facilitator: 'self', payment_min_sale: 1,
      price_floor: 1, price_ceiling: 1, ...tokenPriced(m.engine), sanctions_list_url: '',
    }));
    const options = ['--engine', m.engine.url, '--share', m.engine.model, '--nostr-relays', m.relay.url, '--dht-bootstrap', '', '--iroh-relays', ''];
    const provider = await startNodeProcess(t, providerDir, options);
    const providerWallet = await withPayments(provider, { accept_payments: true });
    await chain.fundGas(providerWallet);
    const funds = 10 * USDC;
    const customer = await m.buyer({ funds, timeouts: { replyInactivityMs: 2000 } });
    const sells = state => state.network_models.some(model => model.model_id === m.modelId);
    await stateWhen(customer.node, sells);
    const journalOnDisk = async () => (await readFile(join(providerDir, 'payments.jsonl'), 'utf8')).trimEnd().split('\n').map(line => JSON.parse(line));

    // The transfer reaches the chain and the provider never hears: it is killed while it waits.
    const first = ask(customer.node, m.modelId);
    await rpc.sent;
    const credits = TOP_UP_REQUESTS * m.worstCase - 1;
    const amount = BigInt(credits);
    assert.deepEqual([await m.balance(providerWallet), await m.balance(customer.wallet)], [amount, BigInt(funds) - amount]);
    await provider.kill();
    // All its journal holds is that it began: no transaction, and no credit.
    assert.deepEqual((await journalOnDisk()).map(entry => [entry.status, entry.transaction, entry.amount]), [['settling', '', String(credits)]]);
    assert.equal((await first).status, 502);
    await stateWhen(customer.node, state => !sells(state));

    // Back, with the chain answering again, it looks the transfer up and holds the payment as settled.
    rpc.resume();
    const back = await startNodeProcess(t, providerDir, options);
    await stateWhen(customer.node, state => sells(state) && state.payments.awaiting === 0);
    const reply = await ask(customer.node, m.modelId);
    assert.equal(reply.status, 200, JSON.stringify(reply.body));

    assert.deepEqual([await m.balance(providerWallet), await m.balance(customer.wallet)], [amount, BigInt(funds) - amount]);
    const [[sold, ...moreSold], [bought, ...moreBought]] = await Promise.all([journalOf(back), journalOf(customer.node)]);
    assert.deepEqual([moreSold, moreBought], [[], []]);
    assert.deepEqual([sold.status, sold.amount, sold.transaction, bought.status], ['settled', String(credits), bought.transaction, 'confirmed']);
    assert.equal((await chain.reader.getTransactionReceipt({ hash: sold.transaction })).status, 'success');
    const account = peerRow((await request(back, 'GET', '/api/state')).body, idOf(customer.node));
    assert.equal(account.prepaid, credits - reply.body.sidecar.cost);
  });

  test('the sanctions list is fetched when payments come on and again on a timer, and a fetch that fails leaves the lists on the machine in force', async t => {
    const m = await newMarket(t);
    // A real HTTP server with a list in the publisher's format, which the test adds to.
    const listing = addresses => `<?xml version="1.0" standalone="yes"?><sdnList><sdnEntry><idList>${
      addresses.map(address => `<id><idType>Digital Currency Address - ETH</idType><idNumber>${address}</idNumber></id>`).join('')}</idList></sdnEntry></sdnList>`;
    const someone = privateKeyToAccount(generatePrivateKey()).address;
    let published = [someone];
    const publisher = createServer((incoming, outgoing) => {
      if (incoming.url !== '/sdn.xml') return outgoing.writeHead(404).end();
      return outgoing.writeHead(200, { 'Content-Type': 'text/xml' }).end(listing(published));
    }).listen(0, '127.0.0.1');
    await once(publisher, 'listening');
    t.after(() => publisher.close());
    const source = `http://127.0.0.1:${(publisher.address() as AddressInfo).port}`;
    const listed = state => state.payments.sanctions;

    // Before payments are on nothing is fetched: the list is the one that came with the node.
    const lone = await startNode(t, { ...ALONE, sanctions_list_url: `${source}/gone.xml` });
    const bundled = listed(lone.sidecar.state()).addresses;
    assert.ok(bundled > 0);
    assert.deepEqual([listed(lone.sidecar.state()).refreshed_at, listed(lone.sidecar.state()).error], [null, null]);
    // A source that does not answer with a list stops nothing: payments come on, and the bundled list stays.
    await withPayments(lone, { pay_automatically: true });
    const failed = listed(await stateWhen(lone, state => listed(state).error));
    assert.deepEqual([failed.addresses, failed.refreshed_at, lone.sidecar.state().payments.paying], [bundled, null, true]);

    // A provider fetches the list as payments come on, and again when its timer says so.
    const buyerDir = await scratchDir();
    const buyerWallet = (await loadOrCreateWallet(join(buyerDir, 'wallet.json'))).address;
    const seller = await m.provider({ settings: { sanctions_list_url: `${source}/sdn.xml` }, timeouts: { sanctionsRefreshMs: 100 } });
    const fetched = listed(await stateWhen(seller.node, state => listed(state).refreshed_at));
    assert.deepEqual([fetched.addresses, fetched.error], [bundled + 1, null]);
    published = [someone, buyerWallet];
    await stateWhen(seller.node, state => listed(state).addresses === bundled + 2);

    // The wallet that was added since is refused, as one on the owner's own list is.
    const customer = await m.buyer({ dir: buyerDir });
    await offering(customer.node, seller.node);
    const reply = await ask(customer.node, m.modelId);
    assert.equal(reply.status, 502);
    assert.ok(reply.body.error.message.includes(`(${SANCTIONED_REFUSAL})`), reply.body.error.message);
    assert.deepEqual([await m.balance(seller.wallet), await journalOf(seller.node)], [0n, []]);
  });

  test('payments stay off until the disclosure in force is accepted, however they are switched on', async t => {
    const dataDir = await scratchDir();
    const complete = { payment_facilitator: 'self', payment_rpc_url: chain.rpcUrl, payment_network: chain.network };
    const node = await startNode(t, { ...ALONE, ...complete }, dataDir);
    const missing = path => assert.rejects(stat(path), { code: 'ENOENT' });
    const { disclosure } = node.sidecar.state().payments;
    assert.ok(disclosure.statements.length > 0 && disclosure.accepted === null);

    for (const key of ['accept_payments', 'pay_automatically']) {
      const refused = await request(node, 'PUT', '/api/settings', { [key]: true, nickname: 'changed' });
      assert.equal(refused.status, 400);
      assert.deepEqual(Object.keys(refused.body.error.errors), [key]);
    }
    // Nor at the start, from the command line or a caller's settings.
    await assert.rejects(startApp({ dataDir: await scratchDir(), port: 0, settings: { ...ALONE, pay_automatically: true } }), InvalidSettingsError);
    // A text that is not the one in force cannot be accepted.
    assert.equal((await request(node, 'POST', '/api/payments/disclosure', { version: 'an earlier text' })).status, 409);
    const untouched = node.sidecar.state();
    assert.deepEqual([untouched.settings.nickname, untouched.payments.accepting, untouched.payments.paying, untouched.payments.wallet], ['', false, false, null]);
    // No wallet exists for an owner who never turned payments on.
    await missing(join(dataDir, 'wallet.json'));

    // Accepted, each switch works by itself, and the first one creates the wallet.
    const wallet = await withPayments(node, { pay_automatically: true });
    const paying = node.sidecar.state().payments;
    assert.deepEqual([paying.accepting, paying.paying, paying.wallet, paying.disclosure.accepted.version], [false, true, wallet, disclosure.version]);
    assert.ok(Date.parse(paying.disclosure.accepted.accepted_at) <= Date.now());
    if (process.platform !== 'win32') assert.equal((await stat(join(dataDir, 'wallet.json'))).mode & 0o777, 0o600);
    assert.equal((await request(node, 'PUT', '/api/settings', { accept_payments: true })).body.payments.accepting, true);

    // Switches left on in the settings file do nothing for an owner who has not accepted.
    const editedDir = await scratchDir();
    await writeFile(join(editedDir, 'settings.json'), JSON.stringify({ ...ALONE, ...complete, accept_payments: true, pay_automatically: true }));
    const edited = (await startNode(t, {}, editedDir)).sidecar.state().payments;
    assert.deepEqual([edited.accepting, edited.paying, edited.wallet], [false, false, null]);
    await missing(join(editedDir, 'wallet.json'));

    // The acceptance is on disk, with the wallet: after a restart payments are still on, from the same wallet.
    await node.close();
    const restarted = (await startNode(t, {}, dataDir)).sidecar.state().payments;
    assert.deepEqual([restarted.accepting, restarted.paying, restarted.wallet], [true, true, wallet]);
  });

  test('settings that would sell without a settler, take a token of other than six decimals, or pay to an address not bound to the node, are refused', async t => {
    const node = await startNode(t, ALONE);
    const { peer_id: peerId, payments: { disclosure } } = node.sidecar.state();
    await request(node, 'POST', '/api/payments/disclosure', { version: disclosure.version });
    const refuses = async (settings, ...blamed) => {
      const refused = await request(node, 'PUT', '/api/settings', settings);
      assert.equal(refused.status, 400, JSON.stringify(settings));
      assert.deepEqual(Object.keys(refused.body.error.errors).sort(), blamed.sort());
    };
    await refuses({ accept_payments: true }, 'payment_facilitator');
    await refuses({ payment_facilitator: 'self' }, 'payment_rpc_url');
    await refuses({ payment_facilitator: 'ftp://x' }, 'payment_facilitator');
    await refuses({ payment_max_per_payment: 10, payment_max_per_day: 9 }, 'payment_max_per_day');
    for (const bad of [{ payment_min_sale: 0 }, { payment_max_per_day: 1.5 }, { payment_min_sale: '1' }, { payment_network: 'base' }, { payment_rpc_url: 'ws://x' },
      { payment_asset: { address: '0x1' } }, { payment_asset: { ...TOKEN, symbol: 'USDC' } }, { payment_asset: { ...TOKEN, decimals: 18 } }, { payment_max_per_payment: -1 }, { payment_pay_to: 'me' }]) {
      await refuses(bad, ...Object.keys(bad));
    }

    // Paid at a wallet the node does not hold: that wallet must have signed for this node, and nobody else's signature will do.
    const cold = privateKeyToAccount(generatePrivateKey());
    const other = privateKeyToAccount(generatePrivateKey());
    const { statement } = (await request(node, 'GET', `/api/wallet/binding-statement?address=${cold.address}`)).body;
    assert.ok(statement.includes(peerId) && statement.includes(cold.address.toLowerCase()));
    await refuses({ payment_pay_to: cold.address }, 'payment_pay_to_signature');
    await refuses({ payment_pay_to: cold.address, payment_pay_to_signature: await other.signMessage({ message: statement }) }, 'payment_pay_to_signature');
    const saved = await request(node, 'PUT', '/api/settings', { payment_pay_to: cold.address, payment_pay_to_signature: await cold.signMessage({ message: statement }) });
    assert.equal(saved.status, 200, JSON.stringify(saved.body));
    assert.equal((await request(node, 'GET', '/api/wallet/binding-statement?address=mine')).status, 400);
  });

  test('a provider paid at a wallet it does not hold is paid there, and the buyer checks that wallet\'s own binding', async t => {
    const m = await newMarket(t);
    const cold = privateKeyToAccount(generatePrivateKey());
    const seller = await m.provider();
    const { statement } = (await request(seller.node, 'GET', `/api/wallet/binding-statement?address=${cold.address}`)).body;
    const saved = await request(seller.node, 'PUT', '/api/settings', { payment_pay_to: cold.address, payment_pay_to_signature: await cold.signMessage({ message: statement }) });
    assert.equal(saved.status, 200, JSON.stringify(saved.body));
    const customer = await m.buyer();
    await offering(customer.node, seller.node);

    const reply = await ask(customer.node, m.modelId);
    assert.equal(reply.status, 200, JSON.stringify(reply.body));
    const amount = BigInt(TOP_UP_REQUESTS * m.worstCase - 1);
    assert.deepEqual([await m.balance(cold.address), await m.balance(seller.wallet)], [amount, 0n]);
    assert.deepEqual((await journalOf(customer.node)).map(entry => [entry.wallet, entry.status]), [[cold.address, 'confirmed']]);
  });

  test('the page\'s payment API tells the wallet\'s state and records, keeps secrets back, and takes changes only from the node\'s own page', async t => {
    const m = await newMarket(t);
    const dataDir = await m.dataDir();
    const seller = await m.provider({ dir: dataDir, settings: { payment_rpc_url: `${chain.rpcUrl}/?apikey=not-for-the-page` } });
    const customer = await m.buyer();
    await offering(customer.node, seller.node);
    assert.equal((await ask(customer.node, m.modelId)).status, 200);
    const amount = BigInt(TOP_UP_REQUESTS * m.worstCase - 1);

    // The wallet as the page shows it: address, balance from the chain, totals and the latest payments.
    const { body: wallet } = await request(seller.node, 'GET', '/api/wallet');
    assert.deepEqual([wallet.address, wallet.balance, wallet.balance_error, wallet.earned_usd, wallet.spent_usd], [seller.wallet, amount.toString(), null, formatUnits(amount, m.asset.decimals), '0']);
    assert.deepEqual(wallet.payments, await journalOf(seller.node));
    assert.equal((await request(customer.node, 'GET', '/api/wallet')).body.spent_usd, formatUnits(amount, m.asset.decimals));

    // The export is the journal, row for row.
    const exported = await fetch(`${seller.node.url}/api/payments/export`);
    assert.match(exported.headers.get('content-type'), /^text\/csv/);
    const [header, ...rows] = (await exported.text()).trimEnd().split('\n').map(line => line.split(','));
    assert.deepEqual(
      rows.map(row => Object.fromEntries(row.map((value, i) => [header[i], value]))),
      (await journalOf(seller.node)).map(({ nonce, pay_to, from_block, valid_before, ...entry }) => entry));

    // The RPC URL's key reaches neither the page nor anything the page can fetch, and the settings file is the owner's alone.
    const pages = await Promise.all(['/api/state', '/api/wallet', '/api/payments'].map(async path => (await fetch(seller.node.url + path)).text()));
    assert.ok(pages.every(text => !text.includes('not-for-the-page')));
    assert.equal(seller.node.sidecar.state().settings.payment_rpc_url, 'http://…0.1');
    if (process.platform !== 'win32') assert.equal((await stat(join(dataDir, 'settings.json'))).mode & 0o777, 0o600);
    // A server that does not answer is reported without its address.
    await seller.node.sidecar.updateSettings({ payment_rpc_url: 'http://127.0.0.1:9/?apikey=not-for-the-page' });
    const unreachable = (await request(seller.node, 'GET', '/api/wallet')).body;
    assert.equal(unreachable.balance, null);
    assert.ok(unreachable.balance_error && !unreachable.balance_error.includes('127.0.0.1'), unreachable.balance_error);

    // The wallet's key is given only when asked for in so many words, and is the key of that wallet.
    assert.equal((await request(seller.node, 'POST', '/api/wallet/recovery-key', {})).status, 400);
    const { body: { recovery_key: key } } = await request(seller.node, 'POST', '/api/wallet/recovery-key', { confirm: true });
    assert.equal(privateKeyToAccount(key).address, seller.wallet);
    assert.ok(pages.every(text => !text.includes(key.slice(2))));

    // A page of another origin, a website or another port of this machine, changes nothing here; the node's own page does.
    const from = (origin, method, path, body) => request(seller.node, method, path, body, { 'Content-Type': 'application/json', Origin: origin } as any);
    for (const origin of ['https://evil.example', seller.node.url.replace(/\d+$/, '1'), 'null']) {
      assert.equal((await from(origin, 'PUT', '/api/settings', { payment_pay_to: '' })).status, 403, origin);
      assert.equal((await from(origin, 'POST', '/api/wallet/recovery-key', { confirm: true })).status, 403, origin);
      assert.equal((await from(origin, 'POST', '/api/payments/disclosure', { version: 'x' })).status, 403, origin);
      assert.equal((await from(origin, 'POST', '/v1/chat/completions', CHAT)).status, 403, origin);
    }
    assert.equal((await from(seller.node.url, 'PUT', '/api/settings', { payment_min_sale: 2 })).status, 200);
    // A name rebound to this machine is turned away before anything else is looked at.
    const rebound: any = await new Promise((resolve, reject) => {
      httpRequest(`${seller.node.url}/api/wallet`, { headers: { Host: 'evil.example' } }, resolve).on('error', reject).end();
    });
    rebound.resume();
    assert.equal(rebound.statusCode, 403);
  });

  test('payment values given on the command line in the payment token are saved as settings in its smallest parts, and the switches are not among them', async t => {
    const dataDir = await scratchDir();
    const options = ['--port', '0', '--data-dir', dataDir, '--nostr-relays', '', '--dht-bootstrap', '', '--iroh-relays', '',
      '--payment-facilitator', 'https://facilitator.example', '--payment-max-per-payment', '0.005', '--payment-max-per-day', '0.006'];
    await startUntil(t, process.execPath, [join(ROOT, 'src/server/cli.ts'), ...options], 'stdout', '"ready"');
    const saved = JSON.parse(await readFile(join(dataDir, 'settings.json'), 'utf8'));
    const expected = { payment_facilitator: 'https://facilitator.example', payment_max_per_payment: 5000, payment_max_per_day: 6000, accept_payments: false, pay_automatically: false };
    assert.deepEqual(Object.fromEntries(Object.keys(expected).map(key => [key, saved[key]])), expected);
  });
});
