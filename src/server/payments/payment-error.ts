// The one error a payment is refused with, on either side: a stable `reason` the other side
// acts on, and a message for people.
export class PaymentError extends Error {
  declare reason: string;
  constructor(reason, message) {
    super(message);
    this.reason = reason;
  }
}
