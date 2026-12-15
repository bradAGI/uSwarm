// Writes src/shared/protocol/api-client.ts, the one typed client of the node's HTTP API, from
// docs/openapi.yaml: a type for each schema, each operation's query, body and answer, and an
// `ApiClient` with one method per operation over a small fetch wrapper. Run it after every change
// to the spec (`npm run api:client`) and commit both; tests/packaging/api-client.test.ts fails while
// the committed file differs from what this writes. Nothing is built at run time: the client is a
// plain TypeScript file the node, the CLI and the page import as it is.
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { load } from 'js-yaml';

const ROOT = new URL('..', import.meta.url);
export const SPEC_FILE = 'docs/openapi.yaml';
export const CLIENT_FILE = 'src/shared/protocol/api-client.ts';

// Schemas whose type is written by hand elsewhere, which the client names instead of the spec's
// looser schema: the state is NodeState (src/shared/protocol/node-state.ts), which
// tests/packaging/node-state.test.ts holds to the spec's `State`.
const NAMED_TYPES: Record<string, { type: string; from: string }> = {
  State: { type: 'NodeState', from: './node-state.ts' },
};

const METHODS = ['get', 'put', 'post', 'delete', 'patch'];
const IDENTIFIER = /^[A-Za-z_$][A-Za-z0-9_$]*$/;

type Schema = Record<string, any>;

const pascal = (name: string) => name[0].toUpperCase() + name.slice(1);
const key = (name: string) => (IDENTIFIER.test(name) ? name : JSON.stringify(name));
// The first sentence of a description, on one line, for a comment.
const firstSentence = (text: unknown) => (typeof text === 'string' ? text.trim().replace(/\s+/g, ' ').replace(/^(.*?\.)\s[A-Z`(].*$/, '$1').replace(/\*\//g, '* /') : '');

function generator(spec: Schema) {
  const resolve = (node: Schema | undefined): Schema | undefined => (node?.$ref ? node.$ref.slice(2).split('/').reduce((at: Schema, part: string) => at?.[part], spec) : node);

  // The TypeScript type of a JSON Schema, as one expression.
  function typeOf(schema: Schema | boolean | undefined, indent = ''): string {
    if (schema === undefined || schema === true) return 'any';
    if (schema === false) return 'never';
    if (schema.$ref) {
      const name = schema.$ref.split('/').pop();
      return schema.$ref.startsWith('#/components/schemas/') ? name : typeOf(resolve(schema), indent);
    }
    if ('const' in schema) return JSON.stringify(schema.const);
    if (Array.isArray(schema.enum)) return schema.enum.map(value => JSON.stringify(value)).join(' | ');
    if (schema.oneOf || schema.anyOf) return [...new Set((schema.oneOf ?? schema.anyOf).map(part => typeOf(part, indent)))].map(parenthesized).join(' | ');
    if (schema.allOf) return schema.allOf.map(part => parenthesized(typeOf(part, indent))).join(' & ');
    const types: string[] = Array.isArray(schema.type) ? schema.type : schema.type ? [schema.type] : schema.properties ? ['object'] : [];
    if (!types.length) return 'any';
    return types.map(type => parenthesized(typeOfKind(type, schema, indent))).join(' | ');
  }

  function typeOfKind(type: string, schema: Schema, indent: string): string {
    switch (type) {
      case 'string': return 'string';
      case 'integer':
      case 'number': return 'number';
      case 'boolean': return 'boolean';
      case 'null': return 'null';
      case 'array': return `${parenthesized(typeOf(schema.items, indent))}[]`;
      case 'object': return objectType(schema, indent);
      default: return 'any';
    }
  }

  function objectType(schema: Schema, indent: string): string {
    const properties = Object.entries(schema.properties ?? {});
    const required = new Set(schema.required ?? []);
    const extra = schema.additionalProperties;
    if (!properties.length) {
      if (schema.maxProperties === 0) return 'Record<string, never>';
      return extra && extra !== true ? `{ [key: string]: ${typeOf(extra, indent)} }` : '{ [key: string]: any }';
    }
    const inner = `${indent}  `;
    const lines = properties.map(([name, property]) => {
      const comment = firstSentence((property as Schema).description);
      return `${comment ? `${inner}/** ${comment} */\n` : ''}${inner}${key(name)}${required.has(name) ? '' : '?'}: ${typeOf(property as Schema, inner)};`;
    });
    // Named properties beside others: any value, so that each named one still fits the index.
    if (extra !== undefined && extra !== false) lines.push(`${inner}[key: string]: any;`);
    return `{\n${lines.join('\n')}\n${indent}}`;
  }

  function parenthesized(type: string) {
    return /^[\w.$"'[\]<>, ]+$/.test(type) || type.startsWith('{') ? type : `(${type})`;
  }

  // An operation's JSON answer: the schema of its first 2xx answer in application/json, or null
  // when it answers only in another type (a stream, text, CSV).
  function answerOf(op: Schema): Schema | null {
    const [, answer] = Object.entries(op.responses ?? {}).find(([status]) => /^2/.test(status)) ?? [];
    const content = resolve(answer as Schema)?.content ?? {};
    return content['application/json']?.schema ?? null;
  }

  return { resolve, typeOf, answerOf };
}

// The whole of src/shared/protocol/api-client.ts for the spec's text.
export function generateApiClient(specText: string): string {
  const spec = load(specText) as Schema;
  const { resolve, typeOf, answerOf } = generator(spec);
  const out: string[] = [];
  out.push(`// The node's HTTP API as one typed client, for the CLI, the page and any script. GENERATED by
// scripts/generate-api-client.ts from ${SPEC_FILE} (version ${spec.info.version}): do not edit it by hand.
// Change the spec, run \`npm run api:client\` and commit both (tests/packaging/api-client.test.ts).
//
//   const api = new ApiClient({ baseUrl: 'http://localhost:8000' });
//   const state = await api.getState();
//   await api.updateSettings({ nickname: 'alice' });
//
// Each method sends one request and resolves to its parsed JSON answer; a route that answers with a
// stream or a file resolves to the \`Response\`, as does \`send\` for any operation. A refusal or a
// failure throws ApiError, with the node's own message (Problem Details' \`detail\`, which the
// OpenAI-style \`error.message\` repeats) and its \`code\`.`);
  for (const [name, named] of Object.entries(NAMED_TYPES)) {
    if (spec.components.schemas[name]) out.push(`import type { ${named.type} } from '${named.from}';`);
  }

  out.push('\n// --- Schemas (components.schemas) ---');
  for (const [name, schema] of Object.entries(spec.components.schemas as Record<string, Schema>)) {
    const comment = firstSentence(schema.description);
    out.push(`\n${comment ? `// ${comment}\n` : ''}export type ${name} = ${NAMED_TYPES[name]?.type ?? typeOf(schema)};`);
  }

  const operations = Object.entries(spec.paths as Record<string, Schema>).flatMap(([path, item]) =>
    METHODS.filter(method => item[method]).map(method => ({ path, method: method.toUpperCase(), op: item[method] as Schema })));

  out.push('\n// --- Operations: each one\'s query, body and JSON answer ---');
  const table: string[] = [];
  const methods: string[] = [];
  for (const { path, method, op } of operations) {
    const id = op.operationId;
    const Name = pascal(id);
    const query = (op.parameters ?? []).map(resolve).filter(parameter => parameter.in === 'query');
    const requestBody = resolve(op.requestBody);
    const bodySchema = requestBody?.content?.['application/json']?.schema;
    const empty = bodySchema && resolve(bodySchema)?.maxProperties === 0;
    const answer = answerOf(op);
    out.push(`\n// ${method} ${path}: ${firstSentence(op.summary)}`);
    if (query.length) {
      out.push(`export interface ${Name}Query {\n${query.map(parameter => `${firstSentence(parameter.description) ? `  /** ${firstSentence(parameter.description)} */\n` : ''}  ${key(parameter.name)}${parameter.required ? '' : '?'}: ${typeOf(parameter.schema, '  ')};`).join('\n')}\n}`);
    }
    if (bodySchema && !empty) out.push(`export type ${Name}Body = ${typeOf(bodySchema)};`);
    if (answer) out.push(`export type ${Name}Answer = ${typeOf(answer)};`);
    table.push(`  ${id}: { method: '${method}', path: '${path}' },`);

    const params: string[] = [];
    if (bodySchema && !empty) params.push(`body: ${Name}Body`);
    if (query.length) params.push(`query${query.some(parameter => parameter.required) ? '' : '?'}: ${Name}Query`);
    params.push('options?: CallOptions');
    const sent = [
      bodySchema ? `body: ${empty ? '{}' : 'body'}` : null,
      query.length ? 'query' : null,
      '...options',
    ].filter(Boolean).join(', ');
    const comment = `  // ${method} ${path}${op.deprecated ? ' (deprecated)' : ''}: ${firstSentence(op.summary)}`;
    methods.push(answer
      ? `${comment}\n  ${id}(${params.join(', ')}): Promise<${Name}Answer> {\n    return this.#json('${id}', { ${sent} });\n  }`
      : `${comment}\n  ${id}(${params.join(', ')}): Promise<Response> {\n    return this.send('${id}', { ${sent} });\n  }`);
  }

  out.push(`
// --- The client ---

// Every operation's method and path, by operationId.
export const OPERATIONS = {
${table.join('\n')}
} as const;

export type OperationId = keyof typeof OPERATIONS;

// What any call may add: an AbortSignal, and headers for this request alone.
export interface CallOptions {
  signal?: AbortSignal;
  headers?: Record<string, string>;
}

// One request: its query (values left out when undefined or null) and JSON body.
export interface SendOptions extends CallOptions {
  query?: object;
  body?: unknown;
}

export interface ApiClientOptions {
  // Where the node answers, such as 'http://localhost:8000'; '' for the page's own origin.
  baseUrl?: string;
  // Sent with every request, such as \`Authorization: Bearer <control token>\`.
  headers?: Record<string, string>;
  fetch?: typeof fetch;
}

// A request the node refused or failed. \`detail\` is the node's own message (null when the answer
// carried none), \`code\` the stable code of a Problem Details answer, and \`errors\` the settings at
// fault in a refused settings change. \`body\` is the answer as parsed, or null.
export class ApiError extends Error {
  readonly status: number;
  readonly path: string;
  readonly detail: string | null;
  readonly code: string | null;
  readonly errors: Record<string, string> | null;
  readonly body: any;

  constructor(status: number, path: string, body: any) {
    const detail = body?.error?.message ?? body?.detail ?? null;
    super(detail ?? \`Request failed (\${status})\`);
    this.status = status;
    this.path = path;
    this.detail = detail;
    this.code = body?.code ?? null;
    const errors = body?.errors ?? body?.error?.errors;
    this.errors = errors && typeof errors === 'object' ? errors : null;
    this.body = body;
  }
}

export class ApiClient {
  readonly baseUrl: string;
  #headers: Record<string, string>;
  #fetch: typeof fetch;

  constructor({ baseUrl = '', headers = {}, fetch: fetchImpl = (input, init) => fetch(input, init) }: ApiClientOptions = {}) {
    this.baseUrl = baseUrl.replace(/\\/+$/, '');
    this.#headers = headers;
    this.#fetch = fetchImpl;
  }

  // The URL of an operation with its query, for a link (a CSV to download) as much as a request.
  url(operation: OperationId, query?: object): string {
    const pairs = Object.entries(query ?? {}).filter(([, value]) => value !== undefined && value !== null);
    const search = new URLSearchParams(pairs.map(([name, value]) => [name, String(value)])).toString();
    return \`\${this.baseUrl}\${OPERATIONS[operation].path}\${search ? \`?\${search}\` : ''}\`;
  }

  // Sends one request and resolves to the node's answer when it is a success; throws ApiError
  // when it is not. Whatever \`fetch\` throws (no node answers) is thrown as it is.
  async send(operation: OperationId, { query, body, signal, headers }: SendOptions = {}): Promise<Response> {
    const response = await this.#fetch(this.url(operation, query), {
      method: OPERATIONS[operation].method,
      headers: { ...this.#headers, ...(body !== undefined && { 'Content-Type': 'application/json' }), ...headers },
      ...(body !== undefined && { body: JSON.stringify(body) }),
      ...(signal && { signal }),
    });
    if (response.ok) return response;
    throw new ApiError(response.status, OPERATIONS[operation].path, await response.json().catch(() => null));
  }

  // An answer's JSON, or null when a success carried none.
  async #json(operation: OperationId, options: SendOptions): Promise<any> {
    return (await this.send(operation, options)).json().catch(() => null);
  }

${methods.join('\n\n')}
}
`);
  return `${out.join('\n')}`;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const source = generateApiClient(readFileSync(new URL(SPEC_FILE, ROOT), 'utf8'));
  writeFileSync(new URL(CLIENT_FILE, ROOT), source);
  process.stdout.write(`Wrote ${CLIENT_FILE}\n`);
}
