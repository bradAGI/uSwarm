// The body of an error from the node's own routes (`/api/*`, and every path that is not `/v1/*`):
// RFC 9457 Problem Details, sent as `application/problem+json`. `type` is
// `https://uswarm.dev/problems/<code>`, a name for the kind of problem that never changes (it is
// an identifier, not a page to fetch), `title` that kind in words, `detail` this occurrence in
// words, `code` the stable code alone (src/server/core/error-codes.ts), and `instance` the path
// asked. The error's own details are extension members beside them (`errors` for a refused
// settings change, `reason` for a refused payment). So that clients written before this keep
// working, the body also carries the OpenAI-style `error` object those clients read, with the
// same message and fields as before (`error.message`, `error.errors`...).
// `/v1/*` never uses this: it keeps OpenAI's and Anthropic's own error shapes.
import { ERROR_CODES } from '../core/error-codes.ts';
import type { ErrorCode } from '../core/error-codes.ts';
import * as openai from './openai-api.ts';

export const PROBLEM_TYPE_BASE = 'https://uswarm.dev/problems/';
export const PROBLEM_CONTENT_TYPE = 'application/problem+json';

export interface Problem {
  status: number;
  code: ErrorCode;
  detail: string;
  instance?: string;
  // The error's own details, as extension members.
  extensions?: Record<string, unknown>;
  // The fields the OpenAI-style `error` object carried before (only `errors` and a chat's details).
  legacy?: Record<string, unknown>;
}

export function problemBody({ status, code, detail, instance, extensions = {}, legacy = {} }: Problem) {
  return {
    ...extensions,
    type: `${PROBLEM_TYPE_BASE}${code}`,
    title: ERROR_CODES[code].title,
    status,
    detail,
    code,
    ...(instance !== undefined && { instance }),
    error: openai.errorBody(status, detail, legacy).error,
  };
}
