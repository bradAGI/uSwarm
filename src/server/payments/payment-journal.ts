// The payment journal: every payment this node made or received, kept as JSON lines in a file
// only the owner can read, and the one record of credit bought with money.
import { appendFile, readFile, rename, writeFile } from 'node:fs/promises';

import { formatUnits } from 'viem';
import { log } from '../core/logger.ts';

const OWNER_ONLY = 0o600;
const CSV_COLUMNS = ['timestamp', 'direction', 'peer_id', 'wallet', 'amount', 'network', 'asset', 'transaction', 'usd', 'status'];

export const journalKey = ({ direction, wallet, nonce, network = '', asset = '' }) =>
  [direction, network, asset.toLowerCase(), wallet.toLowerCase(), nonce.toLowerCase()].join(':');
const matchesScope = (entry, scope) =>
  !scope || (entry.network === scope.network && entry.asset.toLowerCase() === scope.asset.toLowerCase());

const isEarlierCredit = entry => Object.hasOwn(entry, 'credits');
// The credit a payment in the journal bought.
export const creditOf = entry => (isEarlierCredit(entry) ? 0 : Number(entry.amount));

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
          log.warn(`[payments] ignored incomplete trailing line in ${path}: ${e.message}`);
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
    if (earlier) log.warn(`[payments] ${earlier} payments in ${path} bought credit of an earlier size: they stay on record and buy no credit now`);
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
export const journalEntry = (direction, peerId, wallet, requirements, asset, authorization) => ({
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
