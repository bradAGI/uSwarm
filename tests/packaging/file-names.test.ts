// The naming rules of AGENTS.md ("Structure and naming"), held for every file under src/ and tests/:
// kebab-case names, no catch-all names, no loose file at the top of src/page/views/, and a test
// named after a module sits where that module sits.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

import { ROOT } from '../support/helpers.ts';

// Kept by their own rules: fixtures as their sources name them, the extensionless launchers, and
// the bundled fonts as their package names them (Geist-Variable.woff2, with its OFL.txt), so that
// each can be checked against the published files by name. Nothing in them is code.
const SKIPPED_DIRS = ['tests/fixtures', 'tests/support/cluster/bin', 'src/page/fonts'];
// Named by convention rather than by what they export.
const CONVENTIONAL = new Set(['README.md', 'Dockerfile']);
// Catch-all names, which say nothing about what a file holds.
const CATCH_ALL = new Set(['utils', 'helpers', 'types', 'common', 'misc', 'index', 'constants']);
// The one catch-all left, used by nearly every test; its parts get their own files in a later pass.
const CATCH_ALL_LEFT = new Set(['tests/support/helpers.ts']);
// Moves to tests/desktop/lifecycle/ once `npm test` globs that folder (package.json is being changed elsewhere).
const NOT_YET_MOVED = new Set(['tests/desktop/environment.test.ts']);

function filesUnder(dir: string): string[] {
  if (SKIPPED_DIRS.includes(dir)) return [];
  return readdirSync(join(ROOT, dir), { withFileTypes: true }).flatMap(entry => {
    const path = `${dir}/${entry.name}`;
    // Dotfiles (.DS_Store, editor files) and caches are not part of the code.
    if (entry.name.startsWith('.') || entry.name === 'node_modules' || entry.name === '__pycache__') return [];
    return entry.isDirectory() ? filesUnder(path) : [path];
  });
}
const FILES = [...filesUnder('src'), ...filesUnder('tests')];
const nameOf = (path: string) => path.slice(path.lastIndexOf('/') + 1);
const stemOf = (path: string) => nameOf(path).split('.')[0];

test('every file and folder under src/ and tests/ is named in kebab-case', () => {
  assert.ok(FILES.length > 300, `found ${FILES.length} files`);
  const offenders = [];
  for (const path of FILES) {
    if (CONVENTIONAL.has(nameOf(path))) continue;
    for (const part of path.split('/')) {
      if (!/^[a-z0-9]+(-[a-z0-9]+)*(\.[a-z0-9]+)*$/.test(part)) offenders.push(path);
    }
  }
  assert.deepEqual([...new Set(offenders)], []);
});

test('no code file has a catch-all name (utils, helpers, types, common, misc, index, constants)', () => {
  const offenders = FILES.filter(path => /\.(ts|mts)$/.test(path) && CATCH_ALL.has(stemOf(path)) && !CATCH_ALL_LEFT.has(path));
  assert.deepEqual(offenders, []);
});

test('src/page/views/ holds one folder per screen and no loose file', () => {
  const loose = readdirSync(join(ROOT, 'src/page/views'), { withFileTypes: true }).filter(entry => !entry.isDirectory());
  assert.deepEqual(loose.map(entry => entry.name), []);
});

test('a test named after a module of its area sits where that module sits', () => {
  const offenders = [];
  for (const path of FILES) {
    const match = path.match(/^tests\/(shared|server|desktop|page)\/(.+)\.test\.ts$/);
    if (!match || NOT_YET_MOVED.has(path)) continue;
    const [, area, rest] = match;
    if (existsSync(join(ROOT, `src/${area}/${rest}.ts`))) continue;
    const name = `${nameOf(rest)}.ts`;
    const modules = FILES.filter(file => file.startsWith(`src/${area}/`) && nameOf(file) === name);
    if (modules.length) offenders.push(`${path} -> ${modules.join(', ')}`);
  }
  assert.deepEqual(offenders, []);
});
