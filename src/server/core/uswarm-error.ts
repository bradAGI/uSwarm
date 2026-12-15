// The base of every error the node throws on purpose: a message for people, the HTTP `status`
// that says why, a stable `code` (src/server/core/error-codes.ts) and `details` a client can act
// on. A family names its own status and code as static fields, so a class that only takes a
// message (`new PeerUnavailableError(message)`) still carries both; any of them can be given per
// error. `name` stays `Error`, as before, so messages and logs read as they did. `Status` widens
// the status's type for the one error that reports another program's status (NodeClientError).
import { ERROR_CODES } from './error-codes.ts';
import type { ErrorCode } from './error-codes.ts';

export interface UswarmErrorOptions {
  status?: number;
  code?: ErrorCode;
  details?: Record<string, unknown>;
  cause?: unknown;
}

export class UswarmError<Status extends number | null = number> extends Error {
  static status = 500;
  static code: ErrorCode = 'internal_error';

  declare status: Status;
  declare code: ErrorCode;
  declare details: Record<string, any>;

  constructor(message: string, { status, code, details, cause }: UswarmErrorOptions = {}) {
    super(message, cause === undefined ? undefined : { cause });
    const family = new.target as unknown as typeof UswarmError;
    this.status = (status ?? family.status) as Status;
    this.code = code ?? family.code;
    this.details = details ?? {};
  }

  // Whether a client may see this error's status, code and message. One that may not is answered
  // as `internal_error`, 500, with nothing of what went wrong.
  get exposed(): boolean {
    return ERROR_CODES[this.code].exposed;
  }
}
