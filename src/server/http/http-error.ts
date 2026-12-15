// A request the HTTP layer refuses itself, before or instead of asking the node: a malformed body,
// a guard that does not let it in, a route that does not exist. Always shown to the client.
import type { ErrorCode } from '../core/error-codes.ts';
import { UswarmError } from '../core/uswarm-error.ts';

export class HttpError extends UswarmError {
  constructor(status: number, code: ErrorCode, message: string, details: Record<string, unknown> = {}) {
    super(message, { status, code, details });
  }
}
