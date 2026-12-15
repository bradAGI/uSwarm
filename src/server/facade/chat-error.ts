// A chat that could not be answered, with the HTTP status that says why and any `details` a client
// can act on. `details` go into the OpenAI and Anthropic error bodies as they are; the stable code
// is `details.code` when it names one (`insufficient_credit`), else the status's.
import { isErrorCode } from '../core/error-codes.ts';
import type { ErrorCode } from '../core/error-codes.ts';
import { UswarmError } from '../core/uswarm-error.ts';

const CODE_OF_STATUS: Record<number, ErrorCode> = { 400: 'invalid_request', 404: 'model_not_found', 422: 'content_declined', 502: 'upstream_failed', 503: 'peers_busy' };

export class ChatError extends UswarmError {
  constructor(status: number, message: string, details: Record<string, any> = {}) {
    super(message, { status, details, code: isErrorCode(details.code) ? details.code : CODE_OF_STATUS[status] ?? (status < 500 ? 'invalid_request' : 'upstream_failed') });
  }
}
