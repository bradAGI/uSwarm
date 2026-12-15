// Every error class extends UswarmError and carries a status and a code from the one list.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { ERROR_CODES } from '../../../src/server/core/error-codes.ts';
import { UswarmError } from '../../../src/server/core/uswarm-error.ts';
import { ChatError } from '../../../src/server/facade/chat-error.ts';
import { FeatureUnavailableError } from '../../../src/server/facade/feature-unavailable-error.ts';
import { ApiKeyError } from '../../../src/server/http/api-keys.ts';
import { InvalidSettingsError } from '../../../src/server/config/settings-store.ts';
import { PaymentError } from '../../../src/server/payments/payment-error.ts';
import { PeerRepricedError, PeerShortOfCreditError, PeerUnavailableError } from '../../../src/server/network/peer-errors.ts';

test('a family names its status and code, and an error may name its own', () => {
  const repriced = new PeerRepricedError('moved');
  assert.ok(repriced instanceof PeerUnavailableError && repriced instanceof UswarmError);
  assert.equal(repriced.status, 503, 'inherited from its family');
  assert.equal(repriced.code, 'peer_repriced');
  assert.equal(repriced.exposed, false, 'a peer error never reaches a client as it is');
  assert.equal(new PeerShortOfCreditError('short', 40).retryMaxTokens, 40, 'its own fields are kept');
  assert.equal(new FeatureUnavailableError('no').status, 409);
  assert.equal(new ApiKeyError(429, 'slow down', 3).code, 'rate_limited');
  assert.equal(new ApiKeyError(429, 'slow down', 3).retryAfter, 3);
  assert.deepEqual(new InvalidSettingsError({ nickname: 'Too long' }).details, { errors: { nickname: 'Too long' } });
  assert.equal(new PaymentError('wrong_amount', 'no').reason, 'wrong_amount');
  assert.equal(new ChatError(502, 'out', { code: 'insufficient_credit' }).code, 'insufficient_credit');
  assert.equal(new ChatError(404, 'nobody').code, 'model_not_found');
});

test('every code an error carries is in the one list, and name and message stay as they were', () => {
  const error = new ChatError(503, 'busy');
  assert.ok(Object.hasOwn(ERROR_CODES, error.code));
  assert.equal(error.name, 'Error');
  assert.equal(error.message, 'busy');
});
