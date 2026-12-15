// The typed client (src/shared/protocol/api-client.ts) against a stand-in fetch: what it sends for
// each kind of operation, and how a refusal reaches its caller, in Problem Details and in the
// OpenAI-style shape alike.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { ApiClient, ApiError } from '../../../src/shared/protocol/api-client.ts';

// A fetch that records each request and answers with `answer(url, init)`.
function recording(answer: (url: string, init: RequestInit) => Response) {
  const sent: { url: string; method: string; headers: Record<string, string>; body: unknown }[] = [];
  const fetchImpl = (async (url: string, init: RequestInit) => {
    sent.push({ url, method: init.method, headers: init.headers as Record<string, string>, body: init.body === undefined ? undefined : JSON.parse(init.body as string) });
    return answer(url, init);
  }) as typeof fetch;
  return { sent, fetchImpl };
}
const json = (status: number, body: unknown, type = 'application/json') => new Response(JSON.stringify(body), { status, headers: { 'content-type': type } });

test('each operation is sent with its method, path, query and JSON body, and the client\'s headers', async () => {
  const { sent, fetchImpl } = recording(() => json(200, { ok: true }));
  const api = new ApiClient({ baseUrl: 'http://node.test:8000/', headers: { Authorization: 'Bearer t' }, fetch: fetchImpl });
  await api.getState();
  await api.refreshEngines();
  await api.updateSettings({ nickname: 'alice' });
  await api.discoverModels({ q: 'qwen', limit: 5, offset: undefined });
  await api.clearExternalLink({ id: 'a b' });
  assert.deepEqual(sent.map(({ url, method, body }) => [method, url, body]), [
    ['GET', 'http://node.test:8000/api/state', undefined],
    // A route that takes an empty object is sent one, which is what keeps other sites from posting.
    ['POST', 'http://node.test:8000/api/refresh', {}],
    ['PUT', 'http://node.test:8000/api/settings', { nickname: 'alice' }],
    ['GET', 'http://node.test:8000/api/models/discover?q=qwen&limit=5', undefined],
    ['DELETE', 'http://node.test:8000/api/external-link?id=a+b', undefined],
  ]);
  assert.deepEqual(sent[2].headers, { Authorization: 'Bearer t', 'Content-Type': 'application/json' });
  assert.deepEqual(sent[0].headers, { Authorization: 'Bearer t' });
  assert.equal(api.url('exportActivity', { days: 30 }), 'http://node.test:8000/api/activity/export?days=30');
});

test('a Problem Details refusal throws ApiError with the node\'s message, code and the settings at fault', async () => {
  const problem = {
    type: 'https://uswarm.dev/problems/invalid_settings', title: 'Invalid settings', status: 400, detail: 'Invalid settings: nickname: Must be text',
    code: 'invalid_settings', errors: { nickname: 'Must be text' },
    error: { message: 'Invalid settings: nickname: Must be text', type: 'invalid_request_error', errors: { nickname: 'Must be text' } },
  };
  const { fetchImpl } = recording(() => json(400, problem, 'application/problem+json'));
  const error = await new ApiClient({ fetch: fetchImpl }).updateSettings({ nickname: 'x'.repeat(40) }).catch(e => e);
  assert.ok(error instanceof ApiError);
  assert.equal(error.message, 'Invalid settings: nickname: Must be text');
  assert.equal(error.detail, error.message);
  assert.deepEqual([error.status, error.code, error.path, error.errors], [400, 'invalid_settings', '/api/settings', { nickname: 'Must be text' }]);
});

test('an OpenAI-style refusal, and one with no JSON body, still say what happened', async () => {
  const openai = recording(() => json(404, { error: { message: 'No API key has that id', type: 'invalid_request_error' } }));
  const refused = await new ApiClient({ fetch: openai.fetchImpl }).revokeApiKey({ id: 'x' }).catch(e => e);
  assert.deepEqual([refused.message, refused.status, refused.code, refused.errors], ['No API key has that id', 404, null, null]);
  const bare = recording(() => new Response('gateway down', { status: 502 }));
  const failed = await new ApiClient({ fetch: bare.fetchImpl }).getState().catch(e => e);
  assert.deepEqual([failed.message, failed.detail, failed.body], ['Request failed (502)', null, null]);
});

test('a success with no JSON resolves to null, and a stream or a file to the Response itself', async () => {
  const empty = recording(() => new Response(null, { status: 200 }));
  assert.equal(await new ApiClient({ fetch: empty.fetchImpl }).toggleSharing(), null);
  const csv = recording(() => new Response('day,peer\n', { status: 200, headers: { 'content-type': 'text/csv' } }));
  const response = await new ApiClient({ fetch: csv.fetchImpl }).exportActivity({ days: 7 });
  assert.equal(await response.text(), 'day,peer\n');
});

test('a fetch that fails is thrown as it is, for the caller to say no node answers', async () => {
  const fetchImpl = (async () => { throw new TypeError('fetch failed'); }) as typeof fetch;
  await assert.rejects(new ApiClient({ fetch: fetchImpl }).getState(), TypeError);
});
