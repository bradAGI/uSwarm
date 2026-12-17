// The node's real answers hold to docs/openapi.yaml: for each request below, the status is one
// the spec lists for that route, and the body fits the schema the spec gives for that status.
// Every request here is one a node with no engine and no peers can answer, so this runs anywhere;
// the answers that need a model are held to the spec by tests/server/http/api.test.ts.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { load } from 'js-yaml';

import { ALONE, ROOT, startNode } from '../../support/helpers.ts';
import { schemaProblems } from '../../support/schema-check.ts';

const spec: any = load(readFileSync(join(ROOT, 'docs/openapi.yaml'), 'utf8'));
const resolve = node => (node?.$ref ? node.$ref.slice(2).split('/').reduce((at, key) => at?.[key], spec) : node);
const ANTHROPIC = { 'anthropic-version': '2023-06-01' };
const CHAT = { messages: [{ role: 'user', content: 'Hello' }], max_tokens: 8 };

// [what it shows, method, path with its query, body, headers]
const REQUESTS: [string, string, string, unknown?, Record<string, string>?][] = [
  ['the node is alive', 'GET', '/healthz'],
  ['the node is ready: it joined the swarm, alone by choice, and lists no engine', 'GET', '/readyz'],
  ['the metrics', 'GET', '/metrics'],
  ['the whole state', 'GET', '/api/state'],
  ['the model list in OpenAI\'s shape', 'GET', '/v1/models'],
  ['the model list in Anthropic\'s shape', 'GET', '/v1/models', undefined, ANTHROPIC],
  ['a chat for a model nobody serves', 'POST', '/v1/chat/completions', { ...CHAT, model: 'nobody-serves-this' }],
  ['a chat with no messages', 'POST', '/v1/chat/completions', { model: 'm', messages: [] }],
  ['a completion for a model nobody serves', 'POST', '/v1/completions', { model: 'nobody-serves-this', prompt: 'Hi', max_tokens: 4 }],
  ['an embedding for a model nobody serves', 'POST', '/v1/embeddings', { model: 'nobody-serves-this', input: 'Hi' }],
  ['an Anthropic message for a model nobody serves', 'POST', '/v1/messages', { ...CHAT, model: 'nobody-serves-this' }, ANTHROPIC],
  ['a setting that is valid', 'PUT', '/api/settings', { nickname: 'contract' }],
  ['a setting that is not', 'PUT', '/api/settings', { nickname: 'x'.repeat(40) }],
  ['every setting\'s default', 'GET', '/api/settings/defaults'],
  ['the starter\'s status', 'GET', '/api/starter'],
  ['the models on disk', 'GET', '/api/local-models'],
  ['a group made', 'POST', '/api/groups', { name: 'contract' }],
  ['an API key made', 'POST', '/api/keys', { name: 'contract' }],
  ['an API key revoked that does not exist', 'POST', '/api/keys/revoke', { id: 'nope' }],
  ['a download cancelled that does not exist', 'POST', '/api/models/download/cancel', { model_id: 'nope' }],
  ['an update check outside the desktop app', 'POST', '/api/updates/check', {}],
  ['the activity export for a period it does not offer', 'GET', '/api/activity/export?days=3'],
  ['the requests of a period', 'GET', '/api/activity/requests?days=7'],
  ['the recent log lines', 'GET', '/api/logs?level=info&limit=50'],
  ['the log lines at a level that does not exist', 'GET', '/api/logs?level=loud'],
  ['the requests of a period it does not offer', 'GET', '/api/activity/requests?days=3'],
  ['a group invite with a body that is not JSON', 'POST', '/api/groups/invite', 'not json'],
  ['a state request from another site\'s page', 'GET', '/api/state', undefined, { 'sec-fetch-site': 'cross-site' }],
  ['a refresh posted by another site\'s page', 'POST', '/api/refresh', {}, { origin: 'http://example.com' }],
  ['the model list asked by another site\'s page', 'GET', '/v1/models', undefined, { origin: 'http://example.com' }],
  ['an API key made with a body that is not JSON', 'POST', '/api/keys', { name: 'contract' }, { 'content-type': 'text/plain' }],
  ['a completion with a body that is not JSON', 'POST', '/v1/completions', { model: 'm', prompt: 'Hi' }, { 'content-type': 'text/plain' }],
  ['an Anthropic message with a body that is not JSON', 'POST', '/v1/messages', { ...CHAT, model: 'm' }, { ...ANTHROPIC, 'content-type': 'text/plain' }],
  ['the managed engine started on a path that is not a string', 'POST', '/api/managed-engine/start', { model_path: 7 }],
  ['a cluster pairing with no code', 'POST', '/api/cluster/pair', { peer_id: 'nope' }],
  ['a peer added by something that is no address', 'POST', '/api/peers/add', { address: 'not an address' }],
  ['a peer blocked by an id that is none', 'PUT', '/api/settings', { blocked_peers: ['nope'] }],
  ['the GPU Pool\'s log', 'GET', '/api/pipeline/log'],
  ['the GPU Pool\'s shard cache cleared', 'POST', '/api/pipeline/shards/clear', {}],
];

// Where the answer is certain, its exact status: a status the spec lists for the route is not
// enough here, since a refusal that became a 200 would still be one it lists.
const EXPECTED_STATUS: Record<string, number> = {
  'a completion for a model nobody serves': 404,
  'an embedding for a model nobody serves': 404,
  'an Anthropic message for a model nobody serves': 404,
  'a setting that is valid': 200,
  'a setting that is not': 400,
  'an API key made': 200,
  'a state request from another site\'s page': 403,
  'a refresh posted by another site\'s page': 403,
  'the model list asked by another site\'s page': 403,
  'the log lines at a level that does not exist': 400,
};

test('the node answers as its OpenAPI spec says, status and body', async t => {
  const node = await startNode(t, ALONE);
  const problems = [];
  for (const [what, method, target, body, headers] of REQUESTS) {
    const path = target.split('?')[0];
    const operation = spec.paths[path]?.[method.toLowerCase()];
    assert.ok(operation, `${method} ${path} is in the spec`);
    const response = await fetch(`${node.url}${target}`, {
      method,
      headers: { ...(body !== undefined && { 'Content-Type': 'application/json' }), ...headers },
      ...(body !== undefined && { body: body === 'not json' ? body : JSON.stringify(body) }),
    });
    if (Object.hasOwn(EXPECTED_STATUS, what) && response.status !== EXPECTED_STATUS[what]) {
      problems.push(`${what} (${method} ${target}): answered ${response.status}, not ${EXPECTED_STATUS[what]}`);
    }
    const declared = resolve(operation.responses[String(response.status)]);
    if (!declared) {
      problems.push(`${what} (${method} ${target}): answered ${response.status}, which the spec does not list (${Object.keys(operation.responses).join(', ')})`);
      continue;
    }
    // The body is held to the schema the spec gives for the media type the node answered with.
    const type = (response.headers.get('content-type') ?? '').split(';')[0].trim();
    const declaredTypes = Object.keys(declared.content ?? {});
    if (!type.endsWith('json')) continue;
    if (!declaredTypes.includes(type)) {
      problems.push(`${what} (${method} ${target}) ${response.status}: answered ${type}, which the spec does not list (${declaredTypes.join(', ')})`);
      continue;
    }
    const answer = await response.json();
    // Every error of the node's own routes names a code the spec lists.
    if (type === 'application/problem+json' && !spec.components.schemas.ErrorCode.enum.includes(answer.code)) {
      problems.push(`${what} (${method} ${target}) ${response.status}: code ${answer.code} is not in ErrorCode`);
    }
    const found = schemaProblems(spec, declared.content[type].schema, answer);
    if (found.length) problems.push(`${what} (${method} ${target}) ${response.status}:\n    ${found.slice(0, 5).join('\n    ')}`);
  }
  assert.deepEqual(problems, []);
  for (const what of Object.keys(EXPECTED_STATUS)) assert.ok(REQUESTS.some(([named]) => named === what), `${what} is one of the requests`);
});

// The State schema, and NodeState with it (tests/packaging/node-state.test.ts), names every
// property a real node's state has, and no other.
test('the state has exactly the properties the State schema names', async t => {
  const node = await startNode(t, ALONE);
  const state = await (await fetch(`${node.url}/api/state`)).json();
  assert.deepEqual(Object.keys(state).sort(), Object.keys(spec.components.schemas.State.properties).sort());
});
