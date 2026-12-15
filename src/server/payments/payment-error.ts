// The one error a payment is refused with, on either side: a stable `reason` the other side
// acts on, and a message for people. The HTTP layer answers it with 409, and `reason` beside it.
import { UswarmError } from '../core/uswarm-error.ts';

export class PaymentError extends UswarmError {
  static status = 409;
  static code = 'payment_refused' as const;

  declare reason: string;
  constructor(reason, message) {
    super(message, { details: { reason } });
    this.reason = reason;
  }
}
