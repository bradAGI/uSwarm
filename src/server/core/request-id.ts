// The id of one HTTP request, returned as `x-request-id` on its answer, in the Problem Details of
// an error (`request_id`) and on every log line written while it is answered. A client may name
// its own (a proxy's or a tracer's): it is taken when it is 1 to 128 characters of letters,
// digits and `-_.:@/+=`, and replaced by a fresh UUID otherwise, so nothing a client sends can
// break a log line or a header.
import { randomUUID } from 'node:crypto';

export const REQUEST_ID_HEADER = 'x-request-id';
const SANE_REQUEST_ID = /^[A-Za-z0-9\-_.:@/+=]{1,128}$/;

export function requestIdOf(given: string | string[] | undefined): string {
  return typeof given === 'string' && SANE_REQUEST_ID.test(given) ? given : randomUUID();
}
