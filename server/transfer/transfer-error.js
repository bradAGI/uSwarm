// The error a model transfer refuses or fails with, carrying the HTTP status the API answers.
export class TransferError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}
