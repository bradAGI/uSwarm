// docs/06-api.md lists every route of the OpenAPI spec, and the spec covers every route the
// control listener answers (src/server/http/routes/ and health-routes.ts), its page aside.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { readFile, readdir } from 'node:fs/promises';
import { join } from 'node:path';

import { load } from 'js-yaml';

import { ERROR_CODES } from '../../src/server/core/error-codes.ts';
import { ROOT } from '../support/helpers.ts';

const METHODS = ['get', 'put', 'post', 'delete', 'patch', 'head', 'options', 'trace'];

// Every `METHOD /path` the spec documents.
async function specOperations() {
  const spec = load(await readFile(join(ROOT, 'docs/openapi.yaml'), 'utf8')) as { paths: Record<string, Record<string, unknown>> };
  return Object.entries(spec.paths as Record<string, Record<string, unknown>>)
    .flatMap(([path, item]) => Object.keys(item).filter(key => METHODS.includes(key)).map(method => `${method.toUpperCase()} ${path}`));
}

// The `METHOD /path` of each row of 06-api.md's "Every route" section.
async function documentedRoutes() {
  const doc = await readFile(join(ROOT, 'docs/06-api.md'), 'utf8');
  const section = doc.split(/^## Every route$/m)[1]?.split(/^## /m)[0];
  assert.ok(section, 'docs/06-api.md has an "## Every route" section');
  return new Set([...section.matchAll(/^\| `([A-Z]+ \/[^`?\s]*)` \|/gm)].map(match => match[1]));
}

// What the control listener answers besides its page: the `'METHOD /path':` keys of every file
// of routes (src/server/http/routes/, one per tag) and of the health routes.
async function controlRoutes() {
  const dir = join(ROOT, 'src/server/http/routes');
  const files = [...(await readdir(dir)).filter(name => name.endsWith('-routes.ts')).map(name => join(dir, name))];
  const health = join(ROOT, 'src/server/http/health-routes.ts');
  if (existsSync(health)) files.push(health);
  const sources = await Promise.all(files.map(file => readFile(file, 'utf8')));
  assert.ok(sources.length > 10, 'src/server/http/routes holds the route files');
  return sources.flatMap(source => [...source.matchAll(/^ {2,4}'([A-Z]+ \/[^']*)':/gm)].map(match => match[1]));
}

test('docs/06-api.md lists every operation of docs/openapi.yaml', async () => {
  const operations = await specOperations();
  assert.ok(operations.length > 50, `the spec parsed to ${operations.length} operations`);
  const documented = await documentedRoutes();
  assert.deepEqual(operations.filter(operation => !documented.has(operation)), [], 'missing from "Every route" in docs/06-api.md');
});

test('docs/06-api.md lists no route docs/openapi.yaml does not have', async () => {
  const operations = new Set(await specOperations());
  assert.deepEqual([...await documentedRoutes()].filter(route => !operations.has(route)), [], 'in docs/06-api.md but not in docs/openapi.yaml');
});

test('docs/openapi.yaml documents every route of the control listener', async () => {
  const routes = await controlRoutes();
  assert.ok(routes.length > 50, `the route files parsed to ${routes.length} routes`);
  const operations = new Set(await specOperations());
  assert.deepEqual(routes.filter(route => !operations.has(route)), [], 'missing from docs/openapi.yaml');
});

test('docs/openapi.yaml documents no route the node does not answer', async () => {
  const routes = new Set(await controlRoutes());
  assert.deepEqual((await specOperations()).filter(operation => !routes.has(operation)), [], 'in docs/openapi.yaml but answered by no route');
});

test('docs/openapi.yaml lists every error code the node has, and no other', async () => {
  const spec = load(await readFile(join(ROOT, 'docs/openapi.yaml'), 'utf8')) as any;
  const schema = spec.components.schemas.ErrorCode;
  assert.deepEqual([...schema.enum].sort(), Object.keys(ERROR_CODES).sort(), 'ErrorCode.enum matches src/server/core/error-codes.ts');
  assert.deepEqual(Object.keys(ERROR_CODES).filter(code => !schema.description.includes(`\`${code}\``)), [], 'every code is described in ErrorCode');
});
