// A request's id: the client's own when it is sane, a fresh one otherwise.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { requestIdOf } from '../../../src/server/core/request-id.ts';

test('a sane x-request-id is taken as it is', () => {
  for (const id of ['abc', 'f3b1c0de-0000-4000-8000-000000000000', 'trace:1/span=2+x@y.z', 'a'.repeat(128)]) assert.equal(requestIdOf(id), id);
});

test('anything else is replaced by a fresh UUID', () => {
  const fresh = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
  for (const id of [undefined, '', 'a'.repeat(129), 'has space', 'line\nbreak', 'quote"', ['a', 'b']]) assert.match(requestIdOf(id as any), fresh);
  assert.notEqual(requestIdOf(undefined), requestIdOf(undefined));
});
