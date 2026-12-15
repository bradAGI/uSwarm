// How the control listener words an error, whichever API the client speaks.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import type { AddressInfo } from 'node:net';
import { ChatError } from '../../../src/server/facade/node-facade.ts';
import { FeatureUnavailableError } from '../../../src/server/facade/feature-unavailable-error.ts';
import { createHttpServer } from '../../../src/server/http/http-server.ts';
import { PipelineEnvError } from '../../../src/server/pipeline/pipeline-env.ts';

async function withServer(sidecar, run) {
  const server = createHttpServer({ on() {}, off() {}, ...sidecar });
  await new Promise<void>(r => server.listen(0, '127.0.0.1', r));
  try {
    await run(`http://127.0.0.1:${(server.address() as AddressInfo).port}`);
  } finally {
    await new Promise(r => server.close(r));
  }
}
const post = (url, body, headers = {}) => fetch(url, { method: 'POST', headers: { 'content-type': 'application/json', ...headers }, body: JSON.stringify(body) });

test('a pipeline environment error keeps its own status instead of becoming a 500', async () => {
  await withServer({ installPipelineEnv: async () => { throw new PipelineEnvError(502, 'Too many redirects while downloading uv'); } }, async base => {
    const res = await post(`${base}/api/pipeline/env/install`, {});
    assert.equal(res.status, 502);
    assert.equal((await res.json()).error.message, 'Too many redirects while downloading uv');
  });
});

test('Anthropic-style errors carry the same details as OpenAI-style ones', async () => {
  const details = { code: 'insufficient_credit', retry_max_tokens: 120 };
  await withServer({ infer: async () => { throw new ChatError(502, 'Every peer refused for lack of credit', details); } }, async base => {
    const anthropic = await post(`${base}/v1/messages`, { model: 'm', max_tokens: 500, messages: [{ role: 'user', content: 'hi' }] }, { 'anthropic-version': '2023-06-01' });
    assert.equal(anthropic.status, 502);
    const { type, error } = await anthropic.json();
    assert.equal(type, 'error');
    assert.equal(error.code, 'insufficient_credit');
    assert.equal(error.retry_max_tokens, 120);

    const openai = await post(`${base}/v1/chat/completions`, { model: 'm', max_tokens: 500, messages: [{ role: 'user', content: 'hi' }] });
    const body = await openai.json();
    assert.equal(body.error.code, 'insufficient_credit');
    assert.equal(body.error.retry_max_tokens, 120);
  });
});

test('a feature this node does not offer is a 409, with its reason', async () => {
  await withServer({ checkForUpdates: () => { throw new FeatureUnavailableError('Auto-updates are only available in the packaged desktop app'); } }, async base => {
    const res = await post(`${base}/api/updates/check`, {});
    assert.equal(res.status, 409);
    assert.equal((await res.json()).error.message, 'Auto-updates are only available in the packaged desktop app');
  });
});

test('readiness is 503 with a not_ready problem that says which check failed, and liveness is 200 regardless', async () => {
  const checks = { network: { ok: true, detail: 'Joined the swarm' }, engines: { ok: false, detail: '0 of 1 engines answer' } };
  await withServer({ readiness: () => ({ ready: false, checks }) }, async base => {
    const ready = await fetch(`${base}/readyz`);
    assert.equal(ready.status, 503);
    assert.equal(ready.headers.get('content-type'), 'application/problem+json');
    const body = await ready.json();
    assert.equal(body.code, 'not_ready');
    assert.equal(body.type, 'https://uswarm.dev/problems/not_ready');
    assert.deepEqual(body.checks, checks);
    assert.equal((await fetch(`${base}/healthz`)).status, 200);
  });
});

test('an /api error is a Problem Details body that still carries the OpenAI-style error older clients read', async () => {
  await withServer({ checkForUpdates: () => { throw new FeatureUnavailableError('Auto-updates are only available in the packaged desktop app'); }, installUpdate: () => { throw new Error('a path the owner would rather not see'); } }, async base => {
    const res = await post(`${base}/api/updates/check`, {});
    assert.equal(res.headers.get('content-type'), 'application/problem+json');
    const body = await res.json();
    assert.equal(body.status, 409);
    assert.equal(body.code, 'feature_unavailable');
    assert.equal(body.detail, 'Auto-updates are only available in the packaged desktop app');
    assert.equal(body.instance, '/api/updates/check');
    assert.equal(body.error.message, body.detail);
    const unknown = await fetch(`${base}/api/nothing-here`);
    assert.equal((await unknown.json()).code, 'not_found');
    const internal = await withThrow(base);
    assert.equal(internal, 'internal_error');
  });
});

// A failure the node did not mean to show answers as internal_error, with nothing of what went wrong.
async function withThrow(base) {
  const res = await post(`${base}/api/updates/install`, {});
  const body = await res.json();
  assert.equal(res.status, 500);
  assert.equal(body.detail, 'Internal error');
  return body.code;
}

test('every answer carries its request id, the client\'s own when it is sane, and an error\'s body names it', async () => {
  await withServer({ state: () => ({}) }, async base => {
    const own = await fetch(`${base}/api/state`, { headers: { 'x-request-id': 'trace-42' } });
    assert.equal(own.headers.get('x-request-id'), 'trace-42');
    const made = await fetch(`${base}/api/state`, { headers: { 'x-request-id': 'not sane' } });
    assert.match(made.headers.get('x-request-id'), /^[0-9a-f-]{36}$/);
    const missing = await fetch(`${base}/api/nothing`, { headers: { 'x-request-id': 'trace-43' } });
    assert.equal((await missing.json()).request_id, 'trace-43');
    const chat = await fetch(`${base}/v1/nothing`, { headers: { 'x-request-id': 'trace-44' } });
    assert.equal(chat.headers.get('x-request-id'), 'trace-44');
    assert.deepEqual(Object.keys(await chat.json()), ['error'], 'OpenAI\'s shape gains nothing');
  });
});
