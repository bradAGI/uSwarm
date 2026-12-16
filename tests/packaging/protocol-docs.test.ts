// docs/17-protocol.md lists every frame and message the protocol defines, and nothing else.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { EXTENSION_NAME, MESSAGE_TYPES } from '../../src/shared/protocol/protocol.ts';

const doc = readFileSync(join(import.meta.dirname, '../../docs/17-protocol.md'), 'utf8');
// The first column of each table row: `| \`name\` | ...`.
const listed = section => [...doc.split(`## ${section}`)[1].split('\n## ')[0].matchAll(/^\| `([a-z_]+)` \|/gm)].map(match => match[1]);

test('every message type is documented once, and nothing more', () => {
  assert.deepEqual([...listed('Messages')].sort(), [...MESSAGE_TYPES].sort());
});

test('the frames and the ALPN are the ones the code uses', () => {
  assert.deepEqual(listed('Frames'), ['hello', 'signed']);
  assert.ok(doc.includes(`\`${EXTENSION_NAME}\``));
});
