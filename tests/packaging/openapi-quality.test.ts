// docs/openapi.yaml is read by people and by agents choosing a route and filling its fields, so
// every operation, parameter, field and schema in it says what it is. These checks hold the spec
// to that; `npm run docs:api:lint` checks that it is valid OpenAPI.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import yaml from 'js-yaml';

import { ROOT } from '../support/helpers.ts';

const spec: any = yaml.load(readFileSync(join(ROOT, 'docs/openapi.yaml'), 'utf8'));

const METHODS = ['get', 'put', 'post', 'delete', 'patch'];
const operations = Object.entries(spec.paths).flatMap(([path, item]: [string, any]) =>
  METHODS.filter(method => item[method]).map(method => ({ name: `${method.toUpperCase()} ${path}`, op: item[method] })));
// Follows a local `$ref` such as '#/components/schemas/Usage'.
const resolve = node => (node?.$ref ? node.$ref.slice(2).split('/').reduce((at, key) => at?.[key], spec) : node);
const described = node => typeof resolve(node)?.description === 'string' && resolve(node).description.trim().length >= 12;
// A schema's own properties and those of every part of its `allOf`, as one map.
const propertiesOf = schema => Object.assign({}, ...(resolve(schema).allOf ?? []).map(propertiesOf), resolve(schema).properties);
const missing = (what, names) => assert.deepEqual(names, [], `${what}:\n  ${names.join('\n  ')}`);

// Every schema reachable from the spec, by the path that reaches it, with the properties it names.
function* schemas() {
  for (const [name, schema] of Object.entries(spec.components.schemas)) yield [`schema ${name}`, schema];
  for (const { name, op } of operations) {
    const body = resolve(op.requestBody)?.content?.['application/json']?.schema;
    if (body && !body.$ref) yield [`${name} request body`, body];
  }
}

test('every operation has a short summary, a description, one declared tag and a camelCase id', () => {
  const tags = new Set(spec.tags.map(tag => tag.name));
  const ids = operations.map(({ op }) => op.operationId);
  missing('operations without a description of at least a sentence', operations.filter(({ op }) => !described(op)).map(o => o.name));
  missing('summaries that are not a short label (capitalised, at most 60 characters, no full stop)',
    operations.filter(({ op }) => !/^[A-Z][^]{2,58}[^.]$/.test(op.summary ?? '')).map(o => `${o.name}: ${o.op.summary}`));
  missing('operations without exactly one declared tag', operations.filter(({ op }) => op.tags?.length !== 1 || !tags.has(op.tags[0])).map(o => o.name));
  missing('operationIds that are not camelCase', operations.filter(({ op }) => !/^[a-z][a-zA-Z0-9]+$/.test(op.operationId ?? '')).map(o => o.name));
  assert.equal(new Set(ids).size, ids.length, 'operationIds are unique');
});

test('every operation says how it fails', () => {
  missing('operations with no 4xx response', operations.filter(({ op }) => !Object.keys(op.responses).some(code => /^4\d\d$/.test(code))).map(o => o.name));
  missing('responses without a description', operations.flatMap(({ name, op }) =>
    Object.entries(op.responses).filter(([, response]) => !resolve(response)?.description).map(([code]) => `${name} ${code}`)));
});

test('every tag, parameter, schema and field is described', () => {
  missing('tags without a description', spec.tags.filter(tag => !described(tag)).map(tag => tag.name));
  missing('parameters without a description', operations.flatMap(({ name, op }) =>
    (op.parameters ?? []).filter(parameter => !described(parameter)).map(parameter => `${name} ${resolve(parameter).name}`)));
  const fields = [];
  for (const [where, schema] of schemas()) {
    for (const [field, property] of Object.entries(propertiesOf(schema)) as [string, any][]) {
      // A field that is a reference takes its description from the schema it names.
      if (!described(property) && !(property.$ref && described(property))) fields.push(`${where}.${field}`);
    }
  }
  missing('component schemas without a description', Object.entries(spec.components.schemas).filter(([, schema]) => !described(schema)).map(([name]) => name));
  missing('fields without a description', fields);
});

test('every reference resolves and every component is used', () => {
  const text = readFileSync(join(ROOT, 'docs/openapi.yaml'), 'utf8');
  const refs = [...text.matchAll(/\$ref: '(#\/[^']+)'/g)].map(match => match[1]);
  missing('references to nothing', [...new Set(refs)].filter(ref => resolve({ $ref: ref }) === undefined));
  const used = new Set(refs);
  missing('components nothing refers to', Object.entries(spec.components).flatMap(([kind, entries]: [string, any]) =>
    kind === 'securitySchemes' ? [] : Object.keys(entries).map(name => `#/components/${kind}/${name}`)).filter(ref => !used.has(ref)));
});
