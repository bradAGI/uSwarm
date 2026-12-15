// `npm run test:doctor`: which of the pieces some tests need (tests/support/requirements.ts) this
// machine has, and which test files skip tests for each one it lacks. Changes nothing; exits 0.
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { REQUIREMENTS, requirement } from '../tests/support/requirements.ts';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const SUITES = ['tests/shared', 'tests/server', 'tests/desktop', 'tests/regressions', 'tests/fuzz', 'tests/packaging'];

function testFiles(dir: string): string[] {
  return readdirSync(join(ROOT, dir), { withFileTypes: true }).flatMap(entry => {
    const path = `${dir}/${entry.name}`;
    if (entry.isDirectory()) return testFiles(path);
    return entry.name.endsWith('.test.ts') ? [path] : [];
  });
}

// The files that skip tests for want of a requirement (`skip: await absent('llama-server', ...)`).
const named = new Map<string, Set<string>>(Object.keys(REQUIREMENTS).map(name => [name, new Set()]));
for (const file of SUITES.flatMap(testFiles)) {
  const text = readFileSync(join(ROOT, file), 'utf8');
  for (const call of text.matchAll(/absent\(([^)]*)\)/g)) {
    for (const [, name] of call[1].matchAll(/'([^']+)'/g)) named.get(name)?.add(file);
  }
}
// Tests that use llama-server where it is and the stand-in engine where it is not.
const standIn = SUITES.flatMap(testFiles).filter(file => readFileSync(join(ROOT, file), 'utf8').includes('llamaServerOrStandIn('));

console.log('Optional pieces for npm test (how to install each: docs/21-development.md, "Running Tests")\n');
let lacking = 0;
for (const [name, { what, unlocks, install }] of Object.entries(REQUIREMENTS)) {
  const found = await requirement(name);
  const files = [...named.get(name)].sort();
  console.log(`${found ? 'ok     ' : 'missing'} ${name}: ${what}${typeof found === 'string' ? ` (${found})` : ''}`);
  if (found) continue;
  lacking++;
  console.log(`        unlocks: ${unlocks}`);
  console.log(`        install: ${install}`);
  if (files.length) console.log(`        skipped in: ${files.join(', ')}`);
}
if (!await requirement('llama-server')) {
  console.log(`\nWithout llama-server these run against the stand-in engine (tests/support/engines/gguf-engine.ts): ${standIn.sort().join(', ')}`);
}
console.log(lacking ? `\n${lacking} piece(s) missing: their tests are skipped with the reason, never failed.` : '\nEverything is here: no test is skipped for want of a piece.');
console.log('Tests that need a real model file or a service (SIDECAR_TOOL_MODEL, SIDECAR_OLLAMA_DOCKER, ...) are skipped unless their variable is set; see "Real-Model Tests".');
