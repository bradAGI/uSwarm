// The error a model transfer refuses or fails with, carrying the HTTP status the API answers.
export class TransferError extends Error {
  declare status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}
