// The typed client (src/shared/protocol/api-client.ts) is generated from docs/openapi.yaml by
// scripts/generate-api-client.ts and committed. It must be exactly what the generator writes for
// the spec as it is, so that the spec and the client cannot drift: after changing the spec, run
// `npm run api:client` and commit both.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { load } from 'js-yaml';

import { CLIENT_FILE, SPEC_FILE, generateApiClient } from '../../scripts/generate-api-client.ts';
import { OPERATIONS } from '../../src/shared/protocol/api-client.ts';
import { ROOT } from '../support/helpers.ts';

const read = (file: string) => readFileSync(join(ROOT, file), 'utf8').replace(/\r\n/g, '\n');

test('the committed client is what the generator writes for docs/openapi.yaml (run `npm run api:client`)', () => {
  assert.ok(read(CLIENT_FILE) === generateApiClient(read(SPEC_FILE)), `${CLIENT_FILE} differs from the generator's output: run \`npm run api:client\` and commit it`);
});

test('the client has one operation for each operation of the spec, by its operationId', () => {
  const spec: any = load(read(SPEC_FILE));
  const inSpec = Object.entries(spec.paths).flatMap(([path, item]: [string, any]) =>
    ['get', 'put', 'post', 'delete', 'patch'].filter(method => item[method]).map(method => `${item[method].operationId} ${method.toUpperCase()} ${path}`));
  assert.deepEqual(Object.entries(OPERATIONS).map(([id, { method, path }]) => `${id} ${method} ${path}`).sort(), inSpec.sort());
});
