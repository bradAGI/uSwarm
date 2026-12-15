// docs/14-api.md lists every route of the OpenAPI spec, and the spec covers every route the
// control listener in src/server/http/http-server.ts answers, its page aside.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';

import { load } from 'js-yaml';

import { ROOT } from '../support/helpers.ts';

const METHODS = ['get', 'put', 'post', 'delete', 'patch', 'head', 'options', 'trace'];

// Every `METHOD /path` the spec documents.
async function specOperations() {
  const spec = load(await readFile(join(ROOT, 'docs/openapi.yaml'), 'utf8')) as { paths: Record<string, Record<string, unknown>> };
  return Object.entries(spec.paths as Record<string, Record<string, unknown>>)
    .flatMap(([path, item]) => Object.keys(item).filter(key => METHODS.includes(key)).map(method => `${method.toUpperCase()} ${path}`));
}

// The `METHOD /path` of each row of 14-api.md's "Every route" section.
async function documentedRoutes() {
  const doc = await readFile(join(ROOT, 'docs/14-api.md'), 'utf8');
  const section = doc.split(/^## Every route$/m)[1]?.split(/^## /m)[0];
  assert.ok(section, 'docs/14-api.md has an "## Every route" section');
  return new Set([...section.matchAll(/^\| `([A-Z]+ \/[^`?\s]*)` \|/gm)].map(match => match[1]));
}

// What the control listener answers besides its page: the keys of the `routes` table in
// createHttpServer, the routes `handle()` answers itself, and the inference routes.
async function controlRoutes() {
  const source = await readFile(join(ROOT, 'src/server/http/http-server.ts'), 'utf8');
  const table = source.match(/^ {2}const routes = \{\n([\s\S]*?)\n {2}\};$/m)?.[1];
  assert.ok(table, 'http-server.ts has its routes table');
  const server = source.split('export function createHttpServer')[1]?.split('export function createKeyServer')[0];
  const inference = source.match(/^const INFERENCE_ROUTES = \{\n([\s\S]*?)\n\};$/m)?.[1];
  assert.ok(server && inference, 'http-server.ts has createHttpServer and INFERENCE_ROUTES');
  return [
    ...[...table.matchAll(/^ {4}'([A-Z]+ \/[^']*)':/gm)].map(match => match[1]),
    ...[...server.matchAll(/request\.method === '([A-Z]+)' && pathname === '(\/[^']+)'/g)].map(match => `${match[1]} ${match[2]}`),
    ...[...inference.matchAll(/^ {2}'(\/[^']+)':/gm)].map(match => `POST ${match[1]}`),
  ];
}

test('docs/14-api.md lists every operation of docs/openapi.yaml', async () => {
  const operations = await specOperations();
  assert.ok(operations.length > 50, `the spec parsed to ${operations.length} operations`);
  const documented = await documentedRoutes();
  assert.deepEqual(operations.filter(operation => !documented.has(operation)), [], 'missing from "Every route" in docs/14-api.md');
});

test('docs/14-api.md lists no route docs/openapi.yaml does not have', async () => {
  const operations = new Set(await specOperations());
  assert.deepEqual([...await documentedRoutes()].filter(route => !operations.has(route)), [], 'in docs/14-api.md but not in docs/openapi.yaml');
});

test('docs/openapi.yaml documents every route of the control listener', async () => {
  const routes = await controlRoutes();
  assert.ok(routes.length > 50, `http-server.ts parsed to ${routes.length} routes`);
  const operations = new Set(await specOperations());
  assert.deepEqual(routes.filter(route => !operations.has(route)), [], 'missing from docs/openapi.yaml');
});

test('docs/openapi.yaml documents no route the node does not answer', async () => {
  const routes = new Set(await controlRoutes());
  assert.deepEqual((await specOperations()).filter(operation => !routes.has(operation)), [], 'in docs/openapi.yaml but answered by no route');
});
