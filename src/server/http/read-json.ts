// Reads a request's body, which must be a JSON object. Requiring JSON keeps other websites from
// posting here: a cross-site JSON request needs a preflight, and this server grants none.
import type { IncomingMessage } from 'node:http';

import { HttpError } from './http-error.ts';

// Room for a request at its largest (MAX_REQUEST_BYTES in src/shared/protocol/inference-request.ts) in any client's wording.
export const MAX_BODY_BYTES = 8 * 1024 * 1024;

export async function readJson(request: IncomingMessage): Promise<Record<string, any>> {
  if ((request.headers['content-type'] ?? '').split(';')[0].trim().toLowerCase() !== 'application/json') {
    throw new HttpError(415, 'unsupported_media_type', 'Content-Type must be application/json');
  }
  const chunks = [];
  let size = 0;
  for await (const chunk of request) {
    size += chunk.length;
    if (size > MAX_BODY_BYTES) throw new HttpError(413, 'payload_too_large', 'Request body is too large');
    chunks.push(chunk);
  }
  let body;
  try {
    body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch (e) {
    if (e instanceof SyntaxError) throw new HttpError(400, 'invalid_json', 'Request body is not valid JSON');
    throw e;
  }
  // Every route reads fields of the body, and none of a null, a list or a number.
  if (body === null || typeof body !== 'object' || Array.isArray(body)) throw new HttpError(400, 'invalid_json', 'The body must be a JSON object');
  return body;
}
