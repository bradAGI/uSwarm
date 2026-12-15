// NodeState (src/shared/protocol/node-state.ts), the type the node, the page and the typed client
// share for `GET /api/state`, names the same top-level properties as the `State` schema in
// docs/openapi.yaml. tests/server/http/api-contract.test.ts holds a real node's state to the schema.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { load } from 'js-yaml';

import { ROOT } from '../support/helpers.ts';

// The properties `export interface NodeState { ... }` declares, read from its source: each line of
// its body that starts a property at the body's own depth.
function nodeStateKeys(): string[] {
  const source = readFileSync(join(ROOT, 'src/shared/protocol/node-state.ts'), 'utf8').replace(/\r\n/g, '\n');
  const start = source.indexOf('export interface NodeState {');
  assert.ok(start >= 0, 'node-state.ts declares `export interface NodeState`');
  const keys = [];
  let depth = 0;
  for (const line of source.slice(start).split('\n').slice(1)) {
    if (depth === 0 && /^}/.test(line)) break;
    const match = depth === 0 && line.match(/^\s+([A-Za-z_$][\w$]*)\??:/);
    if (match) keys.push(match[1]);
    depth += (line.match(/[{(<[]/g) ?? []).length - (line.match(/[})>\]]/g) ?? []).length;
  }
  return keys;
}

test('NodeState names exactly the properties of the State schema in docs/openapi.yaml', () => {
  const spec: any = load(readFileSync(join(ROOT, 'docs/openapi.yaml'), 'utf8'));
  const inSpec = Object.keys(spec.components.schemas.State.properties);
  const inType = nodeStateKeys();
  assert.ok(inType.length > 20, `read ${inType.length} properties of NodeState`);
  assert.deepEqual(inType.filter(key => !inSpec.includes(key)), [], 'in NodeState but not in the State schema');
  assert.deepEqual(inSpec.filter(key => !inType.includes(key)), [], 'in the State schema but not in NodeState');
});
