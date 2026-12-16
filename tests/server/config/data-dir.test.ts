// The default data directory, and the one-time move of the one kept under the earlier name.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import { defaultDataDir, earlierDataDir, moveDataDir } from '../../../src/server/config/data-dir.ts';
import { scratchDir } from '../../support/helpers.ts';

// A data directory as a node leaves it, holding the given identity.
function dataDirAt(path, identity) {
  mkdirSync(join(path, 'nested'), { recursive: true });
  writeFileSync(join(path, 'identity.json'), identity);
  writeFileSync(join(path, 'nested', 'receipts.jsonl'), 'kept\n');
}

test('the data directory is ~/.uswarm, and the earlier name is looked for beside it', () => {
  assert.equal(defaultDataDir('/home/kim'), join('/home/kim', '.uswarm'));
  assert.equal(earlierDataDir('/home/kim'), join('/home/kim', '.sidecar'));
});

test('the directory of the earlier name moves whole when the new one does not exist yet', async () => {
  const home = await scratchDir();
  dataDirAt(earlierDataDir(home), 'the identity');
  assert.equal(moveDataDir(earlierDataDir(home), defaultDataDir(home)), true);
  assert.ok(!existsSync(earlierDataDir(home)));
  assert.equal(readFileSync(join(defaultDataDir(home), 'identity.json'), 'utf8'), 'the identity');
  assert.equal(readFileSync(join(defaultDataDir(home), 'nested', 'receipts.jsonl'), 'utf8'), 'kept\n');
  // Once moved, there is nothing left to move.
  assert.equal(moveDataDir(earlierDataDir(home), defaultDataDir(home)), false);
});

test('a new directory that already holds a node is never replaced, and an empty one is set aside', async () => {
  const home = await scratchDir();
  dataDirAt(earlierDataDir(home), 'old');
  dataDirAt(defaultDataDir(home), 'new');
  assert.equal(moveDataDir(earlierDataDir(home), defaultDataDir(home)), false);
  assert.equal(readFileSync(join(defaultDataDir(home), 'identity.json'), 'utf8'), 'new');
  assert.equal(readFileSync(join(earlierDataDir(home), 'identity.json'), 'utf8'), 'old');

  const other = await scratchDir();
  dataDirAt(earlierDataDir(other), 'old');
  mkdirSync(defaultDataDir(other));
  writeFileSync(join(defaultDataDir(other), 'stray'), '');
  assert.equal(moveDataDir(earlierDataDir(other), defaultDataDir(other)), true);
  assert.equal(readFileSync(join(defaultDataDir(other), 'identity.json'), 'utf8'), 'old');
  const [setAside] = readdirSync(other).filter(name => name.startsWith('.uswarm.set-aside-'));
  assert.ok(existsSync(join(other, setAside, 'stray')));
});
