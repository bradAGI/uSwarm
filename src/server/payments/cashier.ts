// The node's dealings in money, both ways, behind the owner's two switches: selling credit to
// peers that have none left (`accept_payments`) and buying it from providers that refuse for
// lack of it (`pay_automatically`). Either works only once the owner has accepted the payments
// disclosure as it stands today, whatever the settings file says.
//
// Money moves from the buyer's wallet straight to the address the provider named. This node
// holds its own wallet and nobody else's funds, and the only parties to a payment are the two
// peers and the facilitator the provider's owner chose.
import { EventEmitter } from 'node:events';
import { readFile, rename, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { BaseError, formatUnits, isAddressEqual, parseUnits } from 'viem';

import { TOKEN_DECIMALS } from '../../shared/economy/money.ts';
import { PAYMENT_DISCLOSURE } from './payment-disclosure.ts';
import { PAYMENT_NETWORKS } from './payment-networks.ts';
import { authorizationUsed, chainHead, findSettlement, seenOnChain } from './chain.ts';
import { PaymentBuyer } from './payment-buyer.ts';
import { PaymentError } from './payment-error.ts';
import { PaymentJournal } from './payment-journal.ts';
import { PaymentProvider, remoteFacilitator, selfFacilitator } from './payment-provider.ts';
import { BUNDLED_SNAPSHOT, Denylist, SanctionedAddressError, updateOfacList } from './denylist.ts';
import { SELF_FACILITATOR } from '../config/settings-store.ts';
import { WrongChainError, bindingFor, bindingStatement, loadOrCreateWallet, loadWallet, readWalletKey, verifyWalletBinding } from './wallet.ts';
import { log } from '../core/logger.ts';

// Reasons a payment is refused that the other side acts on, sent as a settlement's `errorReason`.
// A wallet on a sanctions list: the peer is not paid, or taken payment from, again while this node runs.
export const SANCTIONED_REFUSAL = 'sanctioned_address';
// The provider holds no record of the payment.
const UNKNOWN_PAYMENT = 'unknown_payment';
// The provider began to settle the payment and does not know yet how that ended.
const PENDING_SETTLEMENT = 'settlement_pending';
// The provider was paid and still refused for lack of credit. It is not paid again while this node runs.
export const UNSERVED_REFUSAL = 'paid_and_not_served';

// How long a provider gives a buyer's signed payment to settle, and the longest a buyer lets
// one stay collectable. Short, so an authorization nobody collected is soon worth nothing.
const PAYMENT_VALIDITY_SECONDS = 120;
const MAX_PAYMENT_VALIDITY_SECONDS = 300;
// A payment nobody collected is written off this long after it expired, not sooner: a
// transfer sent just in time can take a moment to show.
const LAPSE_GRACE_SECONDS = 60;
// How long a buyer waits for the chain to show a transaction its provider reported.
export const CONFIRMATION_TIMEOUT_MS = 30_000;
// How often the sanctions list is fetched afresh while payments are on. Its publisher adds to it on no schedule.
const SANCTIONS_REFRESH_MS = 24 * 60 * 60 * 1000;
// Payments asked about on one connection; the rest wait for the next.
const MAX_QUERIES_PER_CONNECTION = 16;
const RECENT_PAYMENTS = 20;
const OWNER_ONLY = 0o600;
const SWITCHES = ['accept_payments', 'pay_automatically'];

async function readAcceptance(path) {
  try {
    return JSON.parse(await readFile(path, 'utf8'));
  } catch (e) {
    if (e.code !== 'ENOENT') throw e;
    return null;
  }
}

const refused = (network, errorReason) => ({ success: false, transaction: '', network, errorReason });
const settled = entry => ({ success: true, transaction: entry.transaction, network: entry.network, payer: entry.wallet });

// Emits `sold` when a payment a peer made has settled, and `changed` when anything else the page shows about payments has.
// What a failed chain call may say to the page. viem's full message names the RPC URL, and an
// RPC URL often carries the provider's key in its path or query, so only its short form is
// passed on, and any URL in another error is cut down to its host.
export function publicMessage(e) {
  if (e instanceof BaseError) return e.shortMessage;
  return String(e?.message ?? e).replace(/\b[a-z][a-z0-9+.-]*:\/\/[^\s/?#"']+[^\s"']*/gi, url => URL.canParse(url) ? `${new URL(url).protocol}//${new URL(url).host}/…` : '…');
}
export class Cashier extends EventEmitter {
  #identity;
  #settings;
  #walletPath;
  #disclosurePath;
  #journal;
  #denylist;
  // The files the denylist is read from, and the one of them a refresh writes.
  #denylists;
  #fetchedList;
  #sanctionsRefreshMs;
  #refreshing = null;
  #sanctionsUrl = null;
  #sanctions = { refreshed_at: null, error: null };
  #wallet;
  #walletLoading = null;
  #accepted;
  #confirmationTimeoutMs;
  #provider;
  #listed;
  // Payments begun and being looked up on the chain right now, by nonce, so each is looked up once at a time.
  #reconciling = new Map();
  // Outbound payment resolutions in flight, by peer+nonce, so duplicate settlement frames resolve once.
  #resolving = new Map();
  // One buyer for the life of the node: it makes payments one at a time, so the daily cap holds.
  #payer = null;
  // peer id -> why it is not paid again while this node runs: a sanctions list refused a
  // payment with it, either way, or it took a payment and did not serve.
  #barred = new Map();

  constructor({ identity, settings, walletPath, disclosurePath, journal, denylist, denylists, fetchedList, wallet, accepted, confirmationTimeoutMs, sanctionsRefreshMs }) {
    super();
    this.#denylists = denylists;
    this.#fetchedList = fetchedList;
    this.#sanctionsRefreshMs = sanctionsRefreshMs;
    this.#identity = identity;
    this.#settings = settings;
    this.#walletPath = walletPath;
    this.#disclosurePath = disclosurePath;
    this.#journal = journal;
    this.#denylist = denylist;
    this.#wallet = wallet;
    this.#accepted = accepted;
    this.#confirmationTimeoutMs = confirmationTimeoutMs;
    // The facilitator is the owner's choice at the moment of each payment, not at start.
    const facilitator = {
      verify: (...args: [any, any]) => this.#facilitator().verify(...args),
      settle: (...args: [any, any]) => this.#facilitator().settle(...args),
    };
    // The list is replaced whole when it is refreshed, so it is asked through this object each time.
    const listed = { assertAllowed: address => this.#denylist.assertAllowed(address) };
    this.#listed = listed;
    const newestBlock = async () => {
      const rpcUrl = this.#settings.get('payment_rpc_url');
      return rpcUrl ? this.#asked(() => chainHead({ rpcUrl, network: this.#settings.get('payment_network') })) : null;
    };
    this.#provider = new PaymentProvider({ peerId: identity.peerId, facilitator, journal, denylist: listed, newestBlock });
  }

  // Reads what the data directory holds: the journal, the owner's sanctions lists beside the
  // bundled one, the wallet if one was ever created, and the disclosure the owner accepted.
  static async open({ identity, settings, dataDir, confirmationTimeoutMs = CONFIRMATION_TIMEOUT_MS, sanctionsRefreshMs = SANCTIONS_REFRESH_MS }) {
    const walletPath = join(dataDir, 'wallet.json');
    const disclosurePath = join(dataDir, 'payment-disclosure.json');
    const fetchedList = join(dataDir, 'sanctions-ofac.txt');
    // The bundled list is always read, so a node that never reached the publisher still has one.
    const denylists = [join(dataDir, 'sanctions.txt'), fetchedList, BUNDLED_SNAPSHOT];
    const cashier = new Cashier({
      identity, settings, walletPath, disclosurePath, confirmationTimeoutMs, sanctionsRefreshMs, denylists, fetchedList,
      journal: await PaymentJournal.open(join(dataDir, 'payments.jsonl')),
      denylist: await Denylist.load(denylists),
      wallet: await loadWallet(walletPath),
      accepted: await readAcceptance(disclosurePath),
    });
    await cashier.sync();
    return cashier;
  }

  get #agreed() {
    return this.#accepted?.version === PAYMENT_DISCLOSURE.version;
  }

  #on(key) {
    return this.#settings.get(key) && this.#agreed && Boolean(this.#wallet);
  }

  // Whether credit is sold to peers right now, and whether it is bought from them.
  get accepting() {
    return this.#on('accept_payments');
  }

  get paying() {
    return this.#on('pay_automatically');
  }

  // Call after the settings changed: the first time a switch is on, the wallet is created, the
  // sanctions list starts being kept fresh, and payments left half settled are looked into.
  // None of the last two is waited for: a node starts whether or not anyone answers.
  async sync() {
    if (!this.#agreed || !SWITCHES.some(key => this.#settings.get(key))) return;
    if (!this.#wallet) {
      this.#walletLoading ??= loadOrCreateWallet(this.#walletPath).finally(() => { this.#walletLoading = null; });
      this.#wallet = await this.#walletLoading;
    }
    const url = this.#settings.get('sanctions_list_url');
    if (this.#refreshing) {
      if (url !== this.#sanctionsUrl) this.#refreshSanctions();
      return;
    }
    this.#refreshing = setInterval(() => this.#refreshSanctions(), this.#sanctionsRefreshMs);
    this.#refreshing.unref();
    this.#refreshSanctions();
    this.#reconcileAll().catch(e => log.error('[payments] reconciling payments failed:', e));
  }

  async close() {
    clearInterval(this.#refreshing);
    this.#refreshing = null;
    await Promise.allSettled([...this.#reconciling.values(), ...this.#resolving.values(), this.#journal.close()]);
  }

  // Fetches the publisher's list anew and reads the denylist again. When that fails, for
  // whatever reason, the lists already on this machine stay in force and the owner is told.
  async #refreshSanctions() {
    const url = this.#settings.get('sanctions_list_url');
    this.#sanctionsUrl = url;
    if (!url || !SWITCHES.some(key => this.#settings.get(key))) return;
    try {
      await updateOfacList(this.#fetchedList, url);
      this.#denylist = await Denylist.load(this.#denylists);
      this.#sanctions = { refreshed_at: new Date().toISOString(), error: null };
    } catch (e) {
      log.warn('[payments] the sanctions list was not refreshed; the lists on this machine stay in force:', e.message);
      this.#sanctions = { ...this.#sanctions, error: e.message };
    }
    this.emit('changed');
  }

  // Looks into every payment this node began to settle and never saw the end of.
  async #reconcileAll() {
    for (const entry of this.#journal.entries().filter(({ status }) => status === 'settling')) {
      try {
        await this.#reconciled(entry);
      } catch (e) {
        if (!(e instanceof PaymentError)) throw e;
        log.warn(`[payments] a payment begun with ${entry.peer_id} could not be looked up on the chain: ${e.message}`);
      }
    }
  }

  // What the journal holds for a payment that was begun, after asking the chain how it ended:
  // `settled` with its transaction, `not_settled` once it can no longer happen, or the entry
  // as it was when the chain does not say yet or there is nothing to ask it with.
  #reconciled(entry) {
    const rpcUrl = this.#settings.get('payment_rpc_url');
    if (!rpcUrl || entry.from_block === null) return entry;
    const lookup = async () => {
      const transaction = await this.#asked(() => findSettlement({
        rpcUrl, network: entry.network, asset: entry.asset, from: entry.wallet, to: entry.pay_to,
        value: entry.amount, nonce: entry.nonce, fromBlock: entry.from_block,
      }));
      // Not on the chain: it still can be until the authorization has expired, and a moment longer.
      if (!transaction && Date.now() / 1000 <= entry.valid_before + LAPSE_GRACE_SECONDS) return entry;
      const resolved = { ...entry, transaction: transaction ?? '', status: transaction ? 'settled' : 'not_settled' };
      await this.#journal.record(resolved);
      this.emit(transaction ? 'sold' : 'changed');
      return resolved;
    };
    const reconcileKey = `${entry.wallet.toLowerCase()}:${entry.nonce.toLowerCase()}`;
    if (!this.#reconciling.has(reconcileKey)) {
      this.#reconciling.set(reconcileKey, lookup().finally(() => this.#reconciling.delete(reconcileKey)));
    }
    return this.#reconciling.get(reconcileKey);
  }

  // What stands in the way of the settings `next`, which are valid in themselves, as
  // { setting: reason }: a switch without the accepted disclosure, or an address to be paid
  // at that its own wallet has not bound to this node.
  async objections(next) {
    const errors: Record<string, string> = {};
    for (const key of SWITCHES) if (next[key] && !this.#agreed) errors[key] = 'Accept the payments disclosure first';
    if (next.payment_pay_to) {
      const binding = await bindingFor(this.#identity, next.payment_pay_to, next.payment_pay_to_signature);
      if (!await verifyWalletBinding(binding, this.#identity.publicKey)) {
        errors.payment_pay_to_signature = 'Must be that wallet\'s signature of the binding statement';
      }
    }
    return errors;
  }

  // Records that the owner accepted the disclosure, which must be the version in force.
  async acceptDisclosure(version) {
    if (version !== PAYMENT_DISCLOSURE.version) throw new PaymentError('wrong_disclosure', `The disclosure in force is version ${PAYMENT_DISCLOSURE.version}`);
    const accepted = { version, accepted_at: new Date().toISOString() };
    await writeFile(`${this.#disclosurePath}.tmp`, JSON.stringify(accepted, null, 2), { mode: OWNER_ONLY, flush: true });
    await rename(`${this.#disclosurePath}.tmp`, this.#disclosurePath);
    this.#accepted = accepted;
    await this.sync();
  }

  // What a wallet signs to be bound to this node, for an owner who is paid at one the node does not hold.
  bindingStatement(address) {
    return bindingStatement(this.#identity.peerId, address);
  }

  // The wallet's key, for the owner to keep somewhere safe. Null when there is no wallet.
  recoveryKey() {
    return readWalletKey(this.#walletPath);
  }

  // Withdraws `amount` (base units) of the active USDC asset from this node's own wallet to `to`.
  async withdraw({ to, amount }) {
    if (!this.#wallet) throw new PaymentError('no_wallet', 'No wallet has been created on this machine yet');
    const network = this.#settings.get('payment_network');
    const rpcUrl = this.#effectiveRpcUrl();
    if (!rpcUrl) throw new PaymentError('no_rpc', 'Set an RPC server in Advanced payment settings first');
    try {
      this.#listed.assertAllowed(to);
    } catch (e) {
      if (e instanceof SanctionedAddressError) throw new PaymentError(SANCTIONED_REFUSAL, 'That destination address is on the sanctions list');
      throw e;
    }
    const asset = this.#settings.get('payment_asset').address;
    try {
      const result = await this.#asked(() => this.#wallet.withdraw({ rpcUrl, network, asset, to, amount }));
      this.emit('changed');
      return result;
    } catch (e) {
      if (e instanceof PaymentError) throw e;
      throw new PaymentError('withdraw_failed', publicMessage(e));
    }
  }

  #scope() {
    return { network: this.#settings.get('payment_network'), asset: this.#settings.get('payment_asset').address };
  }

  // Credit `peerId` has bought from this node in settled payments on the active network and asset.
  boughtBy(peerId) {
    return this.#journal.creditsWith(peerId, this.#scope()).received;
  }

  entries() {
    return this.#journal.entries();
  }

  csv() {
    return this.#journal.toCsv();
  }

  // The part of the payments state that is known without asking anyone.
  state() {
    return {
      accepting: this.accepting,
      paying: this.paying,
      wallet: this.#wallet?.address ?? null,
      // Payments this node signed and has not heard the end of; each is asked about when its provider connects.
      awaiting: this.#journal.entries().filter(entry => entry.status === 'signed').length,
      // The sanctions list: how many addresses are on it, when it was last fetched since the
      // node started, and why the last fetch failed, if it did.
      sanctions: { ...this.#sanctions, addresses: this.#denylist.size },
      disclosure: { ...PAYMENT_DISCLOSURE, accepted: this.#accepted },
      networks: PAYMENT_NETWORKS,
      self_facilitator: SELF_FACILITATOR,
    };
  }

  // The wallet as the page shows it: its balance when an RPC server is set and answers
  // (`balance_error` says why not), what the journal adds up to in whole tokens, and the latest payments.
  async status() {
    const entries = this.#journal.entries();
    const { network, asset } = this.#scope();
    const activeEntries = entries.filter(entry => entry.network === network && entry.asset.toLowerCase() === asset.toLowerCase());
    const total = direction => formatUnits(
      activeEntries.filter(entry => entry.direction === direction && entry.transaction)
        .reduce((sum, entry) => sum + parseUnits(entry.usd, TOKEN_DECIMALS), 0n),
      TOKEN_DECIMALS);
    let balance = null;
    let ethBalance = null;
    let balanceError = null;
    try {
      balance = await this.#balance();
      ethBalance = await this.#ethBalance();
    } catch (e) {
      if (!(e instanceof PaymentError)) throw e;
      balanceError = e.message;
    }
    return {
      address: this.#wallet?.address ?? null,
      balance: balance?.toString() ?? null,
      eth_balance: ethBalance?.toString() ?? null,
      balance_error: balanceError,
      spent_usd: total('paid'),
      earned_usd: total('received'),
      payments: entries.slice(-RECENT_PAYMENTS).reverse(),
    };
  }

  // The provider's side.

  // What a peer is asked to pay for `credits` of credit, as `{ required, binding }`: the x402
  // PaymentRequired and the proof that the address to pay is this node's. Null when nothing is sold.
  async quote(credits) {
    if (!this.accepting || credits <= 0) return null;
    // No payment is asked for less than the owner's minimum, which is there to be worth a transaction fee.
    const bought = Math.max(credits, this.#settings.get('payment_min_sale'));
    return { required: this.#provider.quote(bought, this.#terms()), binding: await this.#binding() };
  }

  // Settles a peer's payment and resolves to its x402 SettlementResponse: successful only once
  // the transfer has settled and is in the journal. The same payment sent again, after a lost
  // answer or a restart, gets the answer it got before and is never settled twice.
  async settle(peerId, payload) {
    const { network } = payload.accepted;
    if (!this.accepting) return refused(network, 'payments_off');
    const { from, nonce } = payload.payload.authorization;
    try {
      const known = await this.#known(from, nonce);
      if (known?.status === 'settled') return known.peer_id === peerId ? settled(known) : refused(network, 'replay');
      const { settlement } = await this.#provider.settle(payload, this.#terms(), peerId);
      this.emit('sold');
      return settlement;
    } catch (e) {
      if (e instanceof SanctionedAddressError) return refused(network, SANCTIONED_REFUSAL);
      if (e instanceof PaymentError) return refused(network, e.reason);
      // The facilitator or the RPC server could not be reached. A viem error's full text can
      // hold the RPC URL, which may carry a key, so only its short form is logged.
      log.error('[payments] a payment could not be settled:', e instanceof BaseError ? e.shortMessage : e.message);
      return refused(network, 'settlement_unavailable');
    }
  }

  // What became of a payment `peerId` says it made from the wallet `payer`: from the journal,
  // and for one that was begun and not seen to end, from the chain.
  async lookup(peerId, payer, nonce) {
    const network = this.#settings.get('payment_network');
    const entry = this.#journal.find('received', payer, nonce);
    if (entry?.peer_id !== peerId) return refused(network, UNKNOWN_PAYMENT);
    let known = entry;
    if (entry.status === 'settling') {
      try {
        known = await this.#reconciled(entry);
      } catch (e) {
        if (!(e instanceof PaymentError)) throw e;
        return refused(network, PENDING_SETTLEMENT);
      }
    }
    if (known.status === 'not_settled') return refused(network, UNKNOWN_PAYMENT);
    return known.status === 'settled' ? settled(known) : refused(network, PENDING_SETTLEMENT);
  }

  // The journal's entry for a payment received, brought up to date with the chain when it was only begun.
  async #known(payer, nonce) {
    const entry = this.#journal.find('received', payer, nonce);
    return entry?.status === 'settling' ? this.#reconciled(entry) : entry;
  }

  // The buyer's side.

  // Signs the payment a provider asked for and resolves to the x402 PaymentPayload to send it.
  // Throws PaymentError, with the reason, when the owner's limits, the wallet's balance, the
  // sanctions list or the provider's wallet binding say no; nothing is signed then.
  async pay({ peerId, publicKey }, { required, binding }) {
    if (!this.paying) throw new PaymentError('payments_off', 'Paying automatically is off');
    if (this.#barred.has(peerId)) throw new PaymentError(this.#barred.get(peerId), 'This peer is not paid again until the node restarts');
    const bound = await verifyWalletBinding(binding, publicKey);
    if (!bound || !required.accepts.every(option => isAddressEqual(option.payTo, binding.address))) {
      throw new PaymentError('wrong_binding', 'The address to pay is not shown to belong to this peer');
    }
    const limits = {
      network: this.#settings.get('payment_network'),
      asset: this.#settings.get('payment_asset'),
      maxPerPayment: this.#settings.get('payment_max_per_payment'),
      maxPerDay: this.#settings.get('payment_max_per_day'),
      maxTimeoutSeconds: MAX_PAYMENT_VALIDITY_SECONDS,
      balance: null,
      readBalance: () => this.#balance(),
    };
    try {
      return await this.#buyer().pay(required, limits, peerId);
    } catch (e) {
      if (!(e instanceof SanctionedAddressError)) throw e;
      this.#barred.set(peerId, SANCTIONED_REFUSAL);
      throw new PaymentError(SANCTIONED_REFUSAL, e.message);
    }
  }

  // Call when a provider that was just paid refused the request again for lack of credit.
  // Whatever the reason, payments are final, so it gets no second one on this node's own decision.
  notServedBy(peerId) {
    this.#barred.set(peerId, UNSERVED_REFUSAL);
  }

  // Takes a provider's answer about the payment this node signed for it with `nonce`, and
  // resolves to the credits bought once the answer is believed: where an RPC server is set,
  // only if the chain shows the transfer. Throws PaymentError otherwise.
  resolve(peerId, nonce, settlement) {
    const key = `${peerId}:${nonce.toLowerCase()}`;
    if (!this.#resolving.has(key)) {
      this.#resolving.set(key, this.#resolve(peerId, nonce, settlement).finally(() => this.#resolving.delete(key)));
    }
    return this.#resolving.get(key);
  }

  async #resolve(peerId, nonce, settlement) {
    if (!this.#wallet) throw new PaymentError('payments_off', 'No wallet is loaded');
    const entry = this.#journal.paidTo(peerId, nonce);
    if (entry?.status !== 'signed') throw new PaymentError(UNKNOWN_PAYMENT, 'No payment of this node\'s is waiting for that answer');
    if (settlement.errorReason === SANCTIONED_REFUSAL) this.#barred.set(peerId, SANCTIONED_REFUSAL);
    const rpcUrl = this.#settings.get('payment_rpc_url');
    // Never mark a signed authorization `lapsed` on the provider's word alone: only after
    // expiry AND on-chain verification that the authorization nonce was never used.
    if (rpcUrl && settlement.errorReason === UNKNOWN_PAYMENT && Date.now() / 1000 > entry.valid_before + LAPSE_GRACE_SECONDS) {
      const used = await this.#asked(() => authorizationUsed({
        rpcUrl, network: entry.network, asset: entry.asset, from: this.#wallet.address, nonce: entry.nonce,
      }));
      if (!used) await this.#journal.record({ ...entry, status: 'lapsed' });
      else this.notServedBy(peerId);
    }
    const onChain = rpcUrl && (transaction => this.#asked(() => seenOnChain({
      rpcUrl, network: entry.network, asset: entry.asset, from: this.#wallet.address, to: entry.wallet,
      value: entry.amount, nonce: entry.nonce, transaction, timeoutMs: this.#confirmationTimeoutMs,
    })));
    return this.#buyer().confirm(entry, settlement, onChain || null);
  }

  // What to ask `peerId` about on connecting: payments signed for it whose answer never came.
  unsettled(peerId) {
    // A journal whose wallet file is gone has nobody to ask on behalf of.
    if (!this.#wallet) return [];
    return this.#journal.unsettled(peerId).slice(0, MAX_QUERIES_PER_CONNECTION)
      .map(entry => ({ payer: this.#wallet.address, nonce: entry.nonce }));
  }

  #buyer() {
    this.#payer ??= new PaymentBuyer({ wallet: this.#wallet, journal: this.#journal, denylist: this.#listed });
    return this.#payer;
  }

  #terms() {
    return {
      network: this.#settings.get('payment_network'),
      asset: this.#settings.get('payment_asset'),
      payTo: this.#settings.get('payment_pay_to') || this.#wallet.address,
      maxTimeoutSeconds: PAYMENT_VALIDITY_SECONDS,
      minSale: this.#settings.get('payment_min_sale'),
    };
  }

  #binding() {
    const payTo = this.#settings.get('payment_pay_to');
    return payTo ? bindingFor(this.#identity, payTo, this.#settings.get('payment_pay_to_signature')) : this.#wallet.bind(this.#identity);
  }

  #facilitator() {
    const choice = this.#settings.get('payment_facilitator');
    if (choice !== SELF_FACILITATOR) return remoteFacilitator(choice);
    return selfFacilitator({ network: this.#settings.get('payment_network'), rpcUrl: this.#settings.get('payment_rpc_url'), account: this.#wallet.account });
  }

  #effectiveRpcUrl() {
    const saved = this.#settings.get('payment_rpc_url');
    if (saved) return saved;
    const net = this.#settings.get('payment_network');
    return PAYMENT_NETWORKS[net]?.rpcUrl ?? '';
  }

  // The wallet's balance of the payment token, or null when there is no wallet or no RPC server to ask.
  #balance() {
    const rpcUrl = this.#effectiveRpcUrl();
    if (!this.#wallet || !rpcUrl) return null;
    return this.#asked(() => this.#wallet.balance({ rpcUrl, network: this.#settings.get('payment_network'), asset: this.#settings.get('payment_asset').address }));
  }

  #ethBalance() {
    const rpcUrl = this.#effectiveRpcUrl();
    if (!this.#wallet || !rpcUrl) return null;
    return this.#asked(() => this.#wallet.ethBalance({ rpcUrl, network: this.#settings.get('payment_network') }));
  }

  // Runs a question to the RPC server. One it could not answer becomes a PaymentError whose
  // message is safe to show and log: a viem error's full text can hold the server's URL.
  async #asked(question) {
    try {
      return await question();
    } catch (e) {
      if (e instanceof BaseError) throw new PaymentError('rpc_unavailable', `The RPC server did not answer: ${e.shortMessage}`);
      if (e instanceof WrongChainError) throw new PaymentError('rpc_unavailable', e.message);
      throw e;
    }
  }
}
