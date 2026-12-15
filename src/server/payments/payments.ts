// Optional payments: a peer with no credit left can buy credit from a provider in a
// stablecoin, using the x402 protocol's `exact` scheme. The buyer signs a transfer
// authorization, a facilitator the provider chose submits it, and the provider grants the
// credit once the transfer has settled on chain.
//
// A payment buys one base unit of credit for each base unit of the token (a token of six decimals,
// src/server/config/settings-store.ts), so there is no exchange rate to agree on, and none to get wrong.
//
// The PaymentRequired, PaymentPayload and SettlementResponse objects here are the standard
// x402 v2 ones, unchanged, so they can travel inside peer messages or over plain HTTP.
//
// Shapes shared by both sides. Amounts are integers in the token's base units (USDC has six
// decimals, so 1 USDC is 1000000), given as a bigint or a decimal string.
//   asset:  { address, name, version, decimals }  name and version are the token's EIP-712 domain
//   terms:  { network, asset, payTo, maxTimeoutSeconds }                           what a provider asks
//   limits: { network, asset, maxPerPayment, maxPerDay, maxTimeoutSeconds, balance }  what a buyer allows
// `balance` is what the buyer's wallet holds, or null when that could not be read.
import { appendFile, readFile, rename, writeFile } from 'node:fs/promises';

import { x402Version } from '@x402/core';
import { x402Facilitator } from '@x402/core/facilitator';
import { HTTPFacilitatorClient } from '@x402/core/http';
import { isPaymentPayloadV2, isPaymentRequiredV2 } from '@x402/core/schemas';
import { SettleError, VerifyError } from '@x402/core/types';
import { toFacilitatorEvmSigner } from '@x402/evm';
import { ExactEvmScheme } from '@x402/evm/exact/facilitator';
import {
  WaitForTransactionReceiptTimeoutError, createPublicClient, createWalletClient, defineChain, formatUnits, http, isAddress,
  isAddressEqual, isHash, parseAbi, parseEventLogs, publicActions,
} from 'viem';

import { formatCredits } from '../../shared/economy/money.ts';
import { WrongChainError, chainIdOf } from './wallet.ts';

const OWNER_ONLY = 0o600;
const SCHEME = 'exact';
const DAY_MS = 24 * 60 * 60 * 1000;
// A transfer authorization must last long enough to avoid rapid expire-and-lapse abuse.
const MIN_TIMEOUT_SECONDS = 30;
const RESOURCE = /^sidecar:\/\/([0-9a-f]+)\/credits\/([1-9]\d*)$/;
const CSV_COLUMNS = ['timestamp', 'direction', 'peer_id', 'wallet', 'amount', 'network', 'asset', 'transaction', 'usd', 'status'];
// What a token's contract logs when a transfer authorization is used (EIP-3009) and when tokens move (ERC-20).
// Blocks searched for a settlement in one request to an RPC server.
const LOG_SEARCH_BLOCKS = 2000n;
const SETTLEMENT_EVENTS = parseAbi([
  'event AuthorizationUsed(address indexed authorizer, bytes32 indexed nonce)',
  'event Transfer(address indexed from, address indexed to, uint256 value)',
]);
const AUTHORIZATION_STATE_ABI = parseAbi([
  'function authorizationState(address authorizer, bytes32 nonce) view returns (bool)',
]);

// A payment that was refused. `reason` is a stable code; the message is for people.
export class PaymentError extends Error {
  declare reason: string;
  constructor(reason, message) {
    super(message);
    this.reason = reason;
  }
}

// The resource a payment is for names the provider and the number of credits, so a payload
// says by itself what was bought and from whom.
const resourceUrl = (peerId, credits) => `sidecar://${peerId}/credits/${credits}`;

function parseResource(resource) {
  const match = RESOURCE.exec(resource?.url ?? '');
  if (!match || !Number.isSafeInteger(Number(match[2]))) {
    throw new PaymentError('wrong_resource', 'The payment does not name a number of credits');
  }
  return { peerId: match[1], credits: Number(match[2]) };
}

const requirementsFor = (credits, terms) => ({
  scheme: SCHEME,
  network: terms.network,
  asset: terms.asset.address,
  amount: String(credits),
  payTo: terms.payTo,
  maxTimeoutSeconds: terms.maxTimeoutSeconds,
  extra: { name: terms.asset.name, version: terms.asset.version },
});

const sameAddress = (a, b) => isAddress(a) && isAddress(b) && isAddressEqual(a, b);

// A facilitator someone else runs, at a URL the owner chose. There is deliberately no default:
// x402's own client falls back to a public facilitator when it is given no URL.
export function remoteFacilitator(url) {
  if (!url) throw new Error('A facilitator URL is required');
  return new HTTPFacilitatorClient({ url });
}

// The owner's own facilitator, in this process: `account` is a viem account of the owner's
// that holds the chain's native coin and pays the gas for every settlement.
export function selfFacilitator({ network, rpcUrl, account }) {
  const chain = defineChain({
    id: chainIdOf(network),
    name: network,
    nativeCurrency: { name: 'Ether', symbol: 'ETH', decimals: 18 },
    rpcUrls: { default: { http: [rpcUrl] } },
  });
  const client = createWalletClient({ account, chain, transport: http(rpcUrl) }).extend(publicActions);
  // viem's client types need strictNullChecks to be read as an object.
  const signer = toFacilitatorEvmSigner({ ...(client as any), address: account.address });
  return new x402Facilitator().register(network, new ExactEvmScheme(signer));
}

// Whether the chain behind `rpcUrl` shows that `transaction` carried out the transfer
// authorization `nonce` of `from`, moving `value` of the token at `asset` to `to`. A provider's
// word that it settled is checked with this. Waits up to `timeoutMs` for a transaction the
// RPC server has not seen yet.
export async function seenOnChain({ rpcUrl, network, asset, from, to, value, nonce, transaction, timeoutMs }) {
  const client = await clientFor(rpcUrl, network);
  let receipt;
  try {
    receipt = await client.waitForTransactionReceipt({ hash: transaction, timeout: timeoutMs });
  } catch (e) {
    if (e instanceof WaitForTransactionReceiptTimeoutError) return false;
    throw e;
  }
  return carriedOut(receipt, { asset, from, to, value, nonce });
}

// Whether a transaction's receipt shows the token itself using that authorization and moving that amount.
function carriedOut(receipt, { asset, from, to, value, nonce }) {
  if (receipt.status !== 'success') return false;
  const logs = parseEventLogs({ abi: SETTLEMENT_EVENTS, logs: receipt.logs.filter(log => isAddressEqual(log.address, asset)) });
  // Both, from the token itself: the transfer alone could be an earlier payment of the same amount.
  const used = logs.some(({ eventName, args }) =>
    eventName === 'AuthorizationUsed' && isAddressEqual(args.authorizer, from) && args.nonce.toLowerCase() === nonce.toLowerCase());
  const moved = logs.some(({ eventName, args }) =>
    eventName === 'Transfer' && isAddressEqual(args.from, from) && isAddressEqual(args.to, to) && args.value === BigInt(value));
  return used && moved;
}

async function clientFor(rpcUrl, network) {
  const client = createPublicClient({ transport: http(rpcUrl) });
  const chainId = await client.getChainId();
  if (chainId !== chainIdOf(network)) throw new WrongChainError(chainId, network);
  return client;
}

// The number of the newest block of the chain behind `rpcUrl`, as a decimal string.
export const chainHead = async ({ rpcUrl, network }) => String(await (await clientFor(rpcUrl, network)).getBlockNumber());

// Looks on the chain, from block `fromBlock` on, for the transaction that carried out the
// transfer authorization `nonce` of `from`. Resolves to its hash, or to null when no block
// up to the newest holds one. A provider that began to settle a payment and never saw how
// that ended finds out with this. Blocks are searched a window at a time, because RPC
// servers refuse a search over too many at once.
export async function findSettlement({ rpcUrl, network, asset, from, to, value, nonce, fromBlock }) {
  const client = await clientFor(rpcUrl, network);
  const newest = await client.getBlockNumber();
  const [used] = SETTLEMENT_EVENTS;
  for (let start = BigInt(fromBlock); start <= newest; start += LOG_SEARCH_BLOCKS) {
    const end = start + LOG_SEARCH_BLOCKS - 1n < newest ? start + LOG_SEARCH_BLOCKS - 1n : newest;
    const logs = await client.getLogs({ address: asset, event: used, args: { authorizer: from, nonce }, fromBlock: start, toBlock: end });
    for (const { transactionHash } of logs) {
      const receipt = await client.getTransactionReceipt({ hash: transactionHash });
      if (carriedOut(receipt, { asset, from, to, value, nonce })) return transactionHash;
    }
  }
  return null;
}

// Whether the EIP-3009 transfer authorization `nonce` of `from` has already been used on chain.
export async function authorizationUsed({ rpcUrl, network, asset, from, nonce }) {
  const client = await clientFor(rpcUrl, network);
  // viem's parameter types need strictNullChecks: under strict: false they ask for authorizationList.
  return Boolean(await client.readContract({
    address: asset,
    abi: AUTHORIZATION_STATE_ABI,
    functionName: 'authorizationState',
    args: [from, nonce],
  } as any));
}

const journalKey = ({ direction, wallet, nonce, network = '', asset = '' }) =>
  [direction, network, asset.toLowerCase(), wallet.toLowerCase(), nonce.toLowerCase()].join(':');
const matchesScope = (entry, scope) =>
  !scope || (entry.network === scope.network && entry.asset.toLowerCase() === scope.asset.toLowerCase());

const isEarlierCredit = entry => Object.hasOwn(entry, 'credits');
// The credit a payment in the journal bought.
const creditOf = entry => (isEarlierCredit(entry) ? 0 : Number(entry.amount));

export const csvField = value => (/[",\n]/.test(String(value)) ? `"${String(value).replaceAll('"', '""')}"` : String(value));

// Every payment made or received, as JSON lines appended to a file only the owner can read.
// An entry is
//   { timestamp, direction, peer_id, wallet, amount, network, asset, transaction, usd, status, nonce }
// where `direction` is `paid` or `received`, `peer_id` and `wallet` are the other party's,
// `amount` is in the token's base units, which is also the credit it bought, and `nonce` is
// the transfer authorization's.
// A `received` entry also carries `pay_to`, `valid_before` and `from_block`, and is written twice:
//   settling     just before the transfer is handed to the facilitator, with an empty
//                `transaction` and, in `from_block`, the chain's newest block at that moment
//                (null when there was no RPC server to ask). A node that stops before the
//                next line is written knows from this what to look for on the chain.
//   settled      the transfer has settled; only now does the payment count as credit
//   not_settled  it never settled, and can no longer
// A `paid` entry also carries `valid_before`, the second the authorization expires, and is
// written more than once, the later line replacing the earlier when the file is read:
//   signed       when the payment is signed, with an empty `transaction`
//   confirmed    the provider reported the transaction and this node saw it on the chain
//   unconfirmed  the provider reported the transaction and no RPC server was there to check it
//   lapsed       the provider never collected it and it can no longer be collected
//
// Credits bought with money appear only here, never in the credit ledger, so the leaderboard,
// which is built from the ledger, counts served work alone.
//
// An entry from before credit was counted in base units of the token also names the `credits` it bought, at the
// price of the day, in credits of an earlier size. It stays in the journal as the record of a
// payment, and buys nothing now: the ledger that credit was spent against was dropped with it.
export class PaymentJournal {
  #path;
  #entries;
  #writing = Promise.resolve();
  // peer id -> credits bought in settled payments, kept as entries come in: the credit line reads it on every request.
  #credits = new Map();

  constructor(path, entries) {
    this.#path = path;
    this.#entries = new Map();
    for (const entry of entries) this.#keep(entry);
  }

  #keep(entry) {
    const key = journalKey(entry);
    const replaced = this.#entries.get(key);
    this.#entries.set(key, entry);
    const scopeKey = (e) => `${e.peer_id}:${e.network}:${e.asset.toLowerCase()}`;
    if (replaced?.transaction) {
      const k = scopeKey(replaced);
      const prev = this.#credits.get(k) ?? { paid: 0, received: 0 };
      prev[replaced.direction] -= creditOf(replaced);
      this.#credits.set(k, prev);
    }
    if (entry.transaction) {
      const k = scopeKey(entry);
      const totals = this.#credits.get(k) ?? { paid: 0, received: 0 };
      totals[entry.direction] += creditOf(entry);
      this.#credits.set(k, totals);
    }
  }

  static async open(path) {
    let text;
    try {
      text = await readFile(path, 'utf8');
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
      return new PaymentJournal(path, []);
    }
    const lines = text.split('\n').filter(Boolean);
    const entries = [];
    let torn = text.length > 0 && !text.endsWith('\n');
    for (let i = 0; i < lines.length; i++) {
      try {
        entries.push(JSON.parse(lines[i]));
      } catch (e) {
        if (i === lines.length - 1 && e instanceof SyntaxError) {
          console.warn(`[payments] ignored incomplete trailing line in ${path}: ${e.message}`);
          torn = true;
          break;
        }
        throw e;
      }
    }
    // Rewrite cleanly when a crash left a torn trailing line or missing newline, so the next append never joins onto it.
    if (torn) {
      const clean = entries.map(entry => JSON.stringify(entry)).join('\n') + (entries.length ? '\n' : '');
      await writeFile(`${path}.tmp`, clean, { mode: OWNER_ONLY, flush: true });
      await rename(`${path}.tmp`, path);
    }
    const earlier = new Set(entries.filter(isEarlierCredit).map(journalKey)).size;
    if (earlier) console.warn(`[payments] ${earlier} payments in ${path} bought credit of an earlier size: they stay on record and buy no credit now`);
    return new PaymentJournal(path, entries);
  }

  // Resolves once the entry is on disk. It is visible to the other methods at once.
  record(entry) {
    this.#keep(entry);
    // Appends are chained so lines never interleave, and flushed so a settled payment survives a crash.
    this.#writing = this.#writing.catch(() => {}).then(() =>
      appendFile(this.#path, `${JSON.stringify(entry)}\n`, { mode: OWNER_ONLY, flush: true }));
    return this.#writing;
  }

  close() {
    return this.#writing.catch(() => {});
  }

  // Total base units signed away in still-unsettled outbound authorizations.
  pendingPaid(scope = null) {
    return this.entries()
      .filter(entry => entry.direction === 'paid' && entry.status === 'signed' && matchesScope(entry, scope))
      .reduce((sum, entry) => sum + BigInt(entry.amount), 0n);
  }

  entries() {
    return [...this.#entries.values()];
  }

  find(direction, wallet, nonce, scope = null) {
    if (scope) return this.#entries.get(journalKey({ direction, wallet, nonce, ...scope }));
    const w = wallet.toLowerCase();
    const n = nonce.toLowerCase();
    return this.entries().find(entry => entry.direction === direction && entry.wallet.toLowerCase() === w && entry.nonce.toLowerCase() === n);
  }

  // The payment this node signed for `peerId` with the authorization `nonce`, if any.
  paidTo(peerId, nonce) {
    return this.entries().find(entry => entry.direction === 'paid' && entry.peer_id === peerId && entry.nonce.toLowerCase() === nonce.toLowerCase());
  }

  // Payments signed for `peerId` whose outcome this node never learned.
  unsettled(peerId) {
    return this.entries().filter(entry => entry.direction === 'paid' && entry.peer_id === peerId && entry.status === 'signed');
  }

  // Base units signed away since `time` (milliseconds), settled or not: a signed
  // authorization can still be collected, so it counts as spent until it has lapsed.
  paidSince(time, scope = null) {
    return this.entries()
      .filter(entry => entry.direction === 'paid' && entry.status !== 'lapsed' && matchesScope(entry, scope) && Date.parse(entry.timestamp) >= time)
      .reduce((sum, entry) => sum + BigInt(entry.amount), 0n);
  }

  // Credits bought in settled payments: `paid` is what we bought from the peer, `received` what it bought from us.
  creditsWith(peerId, scope = null) {
    if (scope) {
      return { paid: 0, received: 0, ...this.#credits.get(`${peerId}:${scope.network}:${scope.asset.toLowerCase()}`) };
    }
    let paid = 0;
    let received = 0;
    const prefix = `${peerId}:`;
    for (const [key, totals] of this.#credits) {
      if (!key.startsWith(prefix)) continue;
      paid += totals.paid;
      received += totals.received;
    }
    return { paid, received };
  }

  // The journal as CSV, one row per payment, for tax records.
  toCsv() {
    const rows = this.entries().map(entry => CSV_COLUMNS.map(column => csvField(entry[column])).join(','));
    return `${[CSV_COLUMNS.join(','), ...rows].join('\n')}\n`;
  }
}

// The fields every journal entry takes from the payment itself.
const journalEntry = (direction, peerId, wallet, requirements, asset, authorization) => ({
  timestamp: new Date().toISOString(),
  direction,
  peer_id: peerId,
  wallet,
  amount: requirements.amount,
  network: requirements.network,
  asset: requirements.asset,
  // The amount in whole tokens, as exact decimal text.
  usd: formatUnits(BigInt(requirements.amount), asset.decimals),
  nonce: authorization.nonce,
});

// The provider's side: asks for payment and turns a settled payment into credits.
export class PaymentProvider {
  #peerId;
  #facilitator;
  #journal;
  #denylist;
  #newestBlock;
  // Authorizations being settled right now, so the same one sent twice at once settles once.
  #settling = new Set();

  // `facilitator` comes from `remoteFacilitator` or `selfFacilitator`. `newestBlock()` resolves
  // to the chain's newest block number as a decimal string, or to null when there is no RPC
  // server to ask; it is noted with each payment about to be settled.
  constructor({ peerId, facilitator, journal, denylist, newestBlock = async () => null }) {
    this.#peerId = peerId;
    this.#facilitator = facilitator;
    this.#journal = journal;
    this.#denylist = denylist;
    this.#newestBlock = newestBlock;
  }

  // The PaymentRequired for `credits` base units of credit, which cost as many base units of the token.
  quote(credits, terms) {
    if (!Number.isSafeInteger(credits) || credits <= 0) throw new PaymentError('wrong_resource', 'Credits must be a positive integer');
    return {
      x402Version,
      resource: { url: resourceUrl(this.#peerId, credits), description: `${formatCredits(credits)} Sidecar credits, for service from this peer only` },
      accepts: [requirementsFor(credits, terms)],
    };
  }

  // Verifies and settles a PaymentPayload from the peer `payerPeerId`. Resolves, only after the
  // transfer has settled, to { credits, amount, transaction, payer, settlement }, where
  // `settlement` is the facilitator's SettlementResponse. Throws PaymentError or SanctionedAddressError.
  async settle(payload, terms, payerPeerId) {
    if (!isPaymentPayloadV2(payload)) throw new PaymentError('malformed', 'Not an x402 v2 payment payload');
    const { credits, peerId } = parseResource(payload.resource);
    if (peerId !== this.#peerId) throw new PaymentError('wrong_resource', 'The payment is for another provider');
    const authorization: any = payload.payload?.authorization;
    if (!authorization || !isAddress(authorization.from) || !isHash(authorization.nonce)
      || !/^\d+$/.test(authorization.value) || !/^\d+$/.test(authorization.validBefore)) {
      throw new PaymentError('malformed', 'The payment carries no transfer authorization');
    }

    // The payload is checked against what this provider asks now, never against what the payload claims was asked.
    const expected = requirementsFor(credits, terms);
    const { accepted } = payload;
    if (accepted.scheme !== SCHEME) throw new PaymentError('wrong_scheme', `Only the ${SCHEME} scheme is accepted`);
    if (accepted.network !== expected.network) throw new PaymentError('wrong_network', `Payment must be on ${expected.network}`);
    if (!sameAddress(accepted.asset, expected.asset)) throw new PaymentError('wrong_asset', `Payment must be in ${expected.asset}`);
    if (!sameAddress(accepted.payTo, expected.payTo) || !sameAddress(authorization.to, expected.payTo)) {
      throw new PaymentError('wrong_pay_to', `Payment must go to ${expected.payTo}`);
    }
    if (accepted.amount !== expected.amount || authorization.value !== expected.amount) {
      throw new PaymentError('wrong_amount', `${credits} base units of credit cost ${expected.amount} base units of the token`);
    }
    if (terms.minSale && credits < terms.minSale) {
      throw new PaymentError('below_minimum', `Payments must buy at least ${terms.minSale} base units of credit`);
    }
    const nowSec = Math.floor(Date.now() / 1000);
    if (BigInt(authorization.validBefore) * 1000n <= BigInt(Date.now())) {
      throw new PaymentError('expired', 'The transfer authorization has expired');
    }
    if (terms.maxTimeoutSeconds && BigInt(authorization.validBefore) > BigInt(nowSec + terms.maxTimeoutSeconds + 60)) {
      throw new PaymentError('timeout_too_long', `The authorization stays valid past the ${terms.maxTimeoutSeconds}s limit`);
    }
    this.#denylist.assertAllowed(authorization.from);

    const scope = { network: expected.network, asset: expected.asset };
    const key = journalKey({ direction: 'received', wallet: authorization.from, nonce: authorization.nonce, ...scope });
    const begun = this.#journal.find('received', authorization.from, authorization.nonce, scope);
    // One that was begun and never seen to settle may be tried again: the chain carries out an authorization once.
    if (this.#settling.has(key) || begun?.status === 'settled') {
      throw new PaymentError('replay', 'This payment has already been used');
    }
    this.#settling.add(key);
    try {
      const entry = {
        ...journalEntry('received', payerPeerId, authorization.from, expected, terms.asset, authorization),
        pay_to: expected.payTo,
        valid_before: Number(authorization.validBefore),
        // The first attempt's block stands: the transfer may have happened at any time since.
        from_block: begun?.from_block ?? await this.#newestBlock(),
      };
      // Written before the facilitator can move anything, so that a crash from here on leaves a trace to follow.
      const noteIntent = () => this.#journal.record({ ...entry, transaction: '', status: 'settling' });
      const settlement = await this.#settleThroughFacilitator(payload, expected, noteIntent);
      await this.#journal.record({ ...entry, transaction: settlement.transaction, status: 'settled' });
      return { credits, amount: expected.amount, transaction: settlement.transaction, payer: authorization.from, settlement };
    } finally {
      this.#settling.delete(key);
    }
  }

  async #settleThroughFacilitator(payload, requirements, noteIntent) {
    let verified;
    let settlement;
    try {
      verified = await this.#facilitator.verify(payload, requirements);
      if (verified.isValid) {
        await noteIntent();
        settlement = await this.#facilitator.settle(payload, requirements);
      }
    } catch (e) {
      // A remote facilitator answers a refusal with an HTTP error, which its client throws.
      if (e instanceof VerifyError || e instanceof SettleError) throw new PaymentError('facilitator_refused', e.message);
      throw e;
    }
    if (!verified.isValid) {
      throw new PaymentError('facilitator_refused', `The facilitator rejected the payment: ${verified.invalidReason}`);
    }
    if (!settlement.success || !isHash(settlement.transaction)) {
      throw new PaymentError('settlement_failed', `The payment did not settle: ${settlement.errorReason}`);
    }
    return settlement;
  }
}

// The buyer's side: pays what a provider asks when that is within the owner's limits.
export class PaymentBuyer {
  #wallet;
  #journal;
  #denylist;
  // One payment at a time, so two cannot both fit under the daily cap that only one fits under.
  #turn = Promise.resolve();

  constructor({ wallet, journal, denylist }) {
    this.#wallet = wallet;
    this.#journal = journal;
    this.#denylist = denylist;
  }

  // Signs a PaymentPayload for a PaymentRequired from the peer `providerPeerId` and journals
  // the spend. Throws PaymentError when the request is outside `limits`, SanctionedAddressError
  // when the recipient is denylisted.
  pay(paymentRequired, limits, providerPeerId) {
    const paying = this.#turn.then(() => this.#pay(paymentRequired, limits, providerPeerId));
    // The next payment waits for this one whether or not it succeeded; the caller gets the failure.
    this.#turn = paying.catch(() => {});
    return paying;
  }

  async #pay(paymentRequired, limits, providerPeerId) {
    if (!isPaymentRequiredV2(paymentRequired)) throw new PaymentError('malformed', 'Not an x402 v2 payment request');
    const { credits, peerId } = parseResource(paymentRequired.resource);
    if (peerId !== providerPeerId) throw new PaymentError('wrong_resource', 'The request is for credits with another peer');

    const onNetwork = paymentRequired.accepts.filter(option => option.scheme === SCHEME && option.network === limits.network);
    if (!onNetwork.length) throw new PaymentError('network_not_allowed', `Payments are only made on ${limits.network}`);
    const requirements = onNetwork.find(option => sameAddress(option.asset, limits.asset.address));
    if (!requirements) throw new PaymentError('asset_not_allowed', `Payments are only made in ${limits.asset.address}`);

    if (!/^[1-9]\d*$/.test(requirements.amount)) throw new PaymentError('malformed', 'The amount is not a positive integer');
    const amount = BigInt(requirements.amount);
    if (amount !== BigInt(credits)) {
      throw new PaymentError('wrong_amount', `${requirements.amount} base units of the token for ${credits} base units of credit: a payment buys exactly its amount in credit`);
    }
    if (amount > BigInt(limits.maxPerPayment)) throw new PaymentError('over_payment_cap', `${requirements.amount} is above the cap for one payment`);
    const scope = { network: limits.network, asset: limits.asset.address };
    if (requirements.extra?.name !== limits.asset.name || requirements.extra?.version !== limits.asset.version) {
      throw new PaymentError('asset_not_allowed', 'The payment domain parameters do not match the configured asset');
    }
    const rawBalance = typeof limits.readBalance === 'function' ? await limits.readBalance() : limits.balance;
    if (rawBalance !== null && rawBalance !== undefined) {
      const available = BigInt(rawBalance) - this.#journal.pendingPaid(scope);
      if (amount > available) throw new PaymentError('insufficient_funds', `The wallet holds less than ${requirements.amount}`);
    }
    if (this.#journal.paidSince(Date.now() - DAY_MS, scope) + amount > BigInt(limits.maxPerDay)) {
      throw new PaymentError('over_daily_cap', `${requirements.amount} would pass the daily spending cap`);
    }
    // The authorization must neither be too short (enabling rapid lapse abuse) nor longer than the owner allows.
    if (requirements.maxTimeoutSeconds < Math.min(MIN_TIMEOUT_SECONDS, limits.maxTimeoutSeconds)) {
      throw new PaymentError('timeout_too_short', `The payment timeout of ${requirements.maxTimeoutSeconds} seconds is too short`);
    }
    if (requirements.maxTimeoutSeconds > limits.maxTimeoutSeconds) {
      throw new PaymentError('timeout_too_long', `The payment would stay valid for ${requirements.maxTimeoutSeconds} seconds`);
    }
    if (!isAddress(requirements.payTo)) throw new PaymentError('malformed', 'The recipient is not an address');
    this.#denylist.assertAllowed(requirements.payTo);

    const payload = { ...await this.#wallet.signPayment(requirements), resource: paymentRequired.resource };
    await this.#journal.record({
      ...journalEntry('paid', providerPeerId, requirements.payTo, requirements, limits.asset, payload.payload.authorization),
      transaction: '',
      status: 'signed',
      valid_before: Number(payload.payload.authorization.validBefore),
    });
    return payload;
  }

  // Journals the provider's SettlementResponse for `entry`, a payment from `pay` as the journal
  // holds it, and resolves to the credits bought. The response is only the provider's word:
  // `onChain(transaction)` resolves to whether the chain shows the transfer, and a transfer it
  // does not show is refused. Without `onChain` the payment is journaled as `unconfirmed`.
  async confirm(entry, settlement, onChain) {
    if (!settlement?.success || !isHash(settlement.transaction)) {
      throw new PaymentError(settlement?.errorReason || 'settlement_failed', `The provider did not settle the payment: ${settlement?.errorReason}`);
    }
    if (onChain && !await onChain(settlement.transaction)) {
      throw new PaymentError('not_on_chain', 'The provider reported a transfer that the chain does not show');
    }
    await this.#journal.record({ ...entry, transaction: settlement.transaction, status: onChain ? 'confirmed' : 'unconfirmed' });
    return creditOf(entry);
  }
}
