// What this node earned and spent, as the Activity view and its CSV export show it, worked out
// from its receipts and settled payments.
import { ACTIVITY_PERIODS, activityRows, dayOf, periodStart } from '../../../shared/economy/activity.ts';
import { CREDIT_DECIMALS, fromBaseUnits } from '../../../shared/economy/money.ts';
import { csvField } from '../../payments/payment-journal.ts';

// The activity rows, in the order the export writes them.
// Credit served and used is in credits, as a person reads it in a spreadsheet; what payments moved, in
// whole tokens of the payment token. Both are exact decimal text.
const ACTIVITY_COLUMNS = ['day', 'peer_id', 'model_id', 'served_credits', 'used_credits', 'received_usd', 'paid_usd'];

// What this node earned and spent, worked out from the receipts it is a party to and the
// settled payments (src/shared/economy/activity.ts), kept until the books change (`invalidate`).
export class ActivityService {
  #identity;
  #accounting;
  #cashier;
  // The activity rows as last worked out, for the day they were worked out on; dropped when the books change.
  #activity = null;

  constructor({ identity, accounting, cashier }) {
    this.#identity = identity;
    this.#accounting = accounting;
    this.#cashier = cashier;
  }

  // Drops the rows worked out so far, for the books changed.
  invalidate() {
    this.#activity = null;
  }

  // What this node earned and spent over the longest period the page offers, as rows by day,
  // peer and model (src/shared/economy/activity.ts). `today` is the day the rows end on; `ledger` is the ledger's
  // total and `receipted` the part of it on receipts held, which is all the rows can show.
  state() {
    const now = Date.now();
    const today = dayOf(now);
    if (this.#activity?.today !== today) {
      const receipts = this.#accounting.ownReceipts();
      const selfId = this.#identity.peerId;
      const sum = side => receipts.filter(receipt => receipt[side] === selfId).reduce((total, receipt) => total + receipt.credits, 0);
      this.#activity = {
        today,
        rows: activityRows({ selfId, receipts, payments: this.#cashier.entries(), since: periodStart(Math.max(...ACTIVITY_PERIODS), now) }),
        ledger: this.#accounting.totals(),
        receipted: { served: sum('provider'), used: sum('consumer') },
      };
    }
    return this.#activity;
  }

  // The activity of the `days` days up to today as CSV, one row per day, peer and model.
  csv(days) {
    const { rows } = this.state();
    const from = dayOf(periodStart(days, Date.now()));
    const lines = rows.filter(row => row.day >= from)
      .map(row => ({ ...row, served_credits: fromBaseUnits(row.served, CREDIT_DECIMALS), used_credits: fromBaseUnits(row.used, CREDIT_DECIMALS) }))
      .map(row => ACTIVITY_COLUMNS.map(column => csvField(row[column])).join(','));
    return `${[ACTIVITY_COLUMNS.join(','), ...lines].join('\n')}\n`;
  }
}
