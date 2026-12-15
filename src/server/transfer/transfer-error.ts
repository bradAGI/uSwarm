// The error a model transfer refuses or fails with, carrying the HTTP status the API answers.
import { UswarmError } from '../core/uswarm-error.ts';

export class TransferError extends UswarmError {
  static code = 'transfer_refused' as const;

  constructor(status: number, message: string) {
    super(message, { status });
  }
}
