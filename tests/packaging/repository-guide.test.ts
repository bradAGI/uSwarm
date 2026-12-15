// docs/25-repository-guide.md describes every file in the repository. Its tables hold one row per
// file (`| \`path\` | what it is |`), or one row for a set of files written as a glob (`*` within a
// path segment, `**` across segments). Every tracked file is covered by exactly one row, every row
// covers at least one tracked file, and no row leaves its description empty.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { ROOT } from '../support/helpers.ts';

const GUIDE = 'docs/25-repository-guide.md';

const tracked = execFileSync('git', ['ls-files'], { cwd: ROOT, encoding: 'utf8' }).trim().split('\n');

// The rows of the guide's file tables: a path or glob in backticks, then its description.
const rows = [...readFileSync(join(ROOT, GUIDE), 'utf8').matchAll(/^\| `([^`]+)` \|(.*)\|\s*$/gm)]
  .map(([, pattern, description]) => ({ pattern, description: description.trim() }));

function matcherOf(pattern: string): RegExp {
  let source = '';
  for (let i = 0; i < pattern.length; i++) {
    const char = pattern[i];
    if (char === '*' && pattern[i + 1] === '*') {
      const slash = pattern[i + 2] === '/';
      source += slash ? '(?:.*/)?' : '.*';
      i += slash ? 2 : 1;
    } else if (char === '*') source += '[^/]*';
    else source += char.replace(/[.+?^${}()|[\]\\]/g, '\\$&');
  }
  return new RegExp(`^${source}$`);
}

const matchers = rows.map(row => ({ ...row, matches: matcherOf(row.pattern) }));

test('the repository guide has file rows to check', () => {
  assert.ok(rows.length > 100, `${rows.length} rows found in ${GUIDE}`);
});

test('every tracked file is described by exactly one row of the repository guide', () => {
  const problems = tracked.flatMap(file => {
    const covering = matchers.filter(row => row.matches.test(file)).map(row => row.pattern);
    if (covering.length === 1) return [];
    return [covering.length === 0 ? `${file}: no row` : `${file}: ${covering.length} rows (${covering.join(', ')})`];
  });
  assert.deepEqual(problems, [], `add, move or remove these files' rows in ${GUIDE}`);
});

test('every row of the repository guide describes a tracked file', () => {
  const stale = matchers.filter(row => !tracked.some(file => row.matches.test(file))).map(row => row.pattern);
  assert.deepEqual(stale, [], `remove or correct these rows in ${GUIDE}`);
});

test('every row of the repository guide says what its file is', () => {
  const empty = rows.filter(row => row.description === '').map(row => row.pattern);
  assert.deepEqual(empty, []);
});
