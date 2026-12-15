import { test } from 'node:test';
import assert from 'node:assert/strict';
import { shownSettings, typedValue } from '../../../../src/server/cli/commands/config-command.ts';
import { runCommand, withFakeNode } from '../../../support/fake-node.ts';

const STATE = {
  settings: { nickname: 'kim', max_concurrent: 4, shared_models: ['qwen3:8b'], payment_rpc_url: 'https://…alchemy.com' },
  engines: [{ url: 'http://localhost:11434/v1', has_key: false, models: [] }, { url: 'https://engine.example/v1', has_key: true, models: [] }],
};

// Answers like a node: the state, and a settings change checked as the settings store would.
function node({ method, url, body }) {
  if (method === 'GET' && url === '/api/state') return { body: STATE };
  if (method === 'PUT' && url === '/api/settings') {
    if (body.nickname === 123) return { status: 400, body: { error: { message: 'Invalid settings: nickname: Must be text', type: 'invalid_request_error', errors: { nickname: 'Must be text' } } } };
    return { body: { ...STATE, settings: { ...STATE.settings, ...body } } };
  }
  return undefined;
}

test('a typed value is JSON when it is JSON, and text otherwise', () => {
  assert.equal(typedValue('5'), 5);
  assert.equal(typedValue('true'), true);
  assert.deepEqual(typedValue('["a","b"]'), ['a', 'b']);
  assert.deepEqual(typedValue('{"x":1}'), { x: 1 });
  assert.equal(typedValue('"123"'), '123');
  assert.equal(typedValue('kim'), 'kim');
  assert.equal(typedValue('http://localhost:8080/v1'), 'http://localhost:8080/v1');
});

test('engine keys are shown only as being set, and the RPC URL as the state masks it', () => {
  const shown = shownSettings(STATE);
  assert.deepEqual(shown.engine_keys, { 'https://engine.example/v1': '(set)' });
  assert.equal(shown.payment_rpc_url, 'https://…alchemy.com');
});

test('config list prints every setting as aligned columns, or the settings as JSON', async () => {
  await withFakeNode(node, async (url, asked) => {
    const { code, out } = await runCommand(['config', 'list', '--url', url]);
    assert.equal(code, 0);
    assert.match(out, /^SETTING\s+VALUE$/m);
    assert.match(out, /^max_concurrent\s+4$/m);
    assert.match(out, /^nickname\s+"kim"$/m);
    assert.match(out, /^engine_keys\s+\{"https:\/\/engine\.example\/v1":"\(set\)"\}$/m);
    assert.deepEqual(asked.at(-1), { method: 'GET', url: '/api/state', auth: null, body: null });
    assert.deepEqual(JSON.parse((await runCommand(['config', 'list', '--url', url, '--json'])).out), shownSettings(STATE));
  });
});

test('config get prints one value: text as it is, anything else as JSON', async () => {
  await withFakeNode(node, async url => {
    assert.deepEqual(await runCommand(['config', 'get', 'nickname', '--url', url]), { code: 0, out: 'kim\n', err: '' });
    assert.equal((await runCommand(['config', 'get', 'shared_models', '--url', url])).out, '["qwen3:8b"]\n');
    assert.equal((await runCommand(['config', 'get', 'nickname', '--url', url, '--json'])).out, '"kim"\n');
    const missing = await runCommand(['config', 'get', 'nope', '--url', url]);
    assert.equal(missing.code, 1);
    assert.match(missing.err, /no setting "nope"/);
  });
});

test('config set sends one setting with its value read as JSON, and prints what the node now holds', async () => {
  await withFakeNode(node, async (url, asked) => {
    const { code, out } = await runCommand(['config', 'set', 'max_concurrent', '8', '--url', url]);
    assert.equal(code, 0);
    assert.equal(out, 'max_concurrent = 8\n');
    assert.deepEqual(asked.at(-1), { method: 'PUT', url: '/api/settings', auth: null, body: { max_concurrent: 8 } });
    await runCommand(['config', 'set', 'nickname', 'alice', '--url', url]);
    assert.deepEqual(asked.at(-1).body, { nickname: 'alice' });
    assert.deepEqual(JSON.parse((await runCommand(['config', 'set', 'shared_models', '["a","b"]', '--url', url, '--json'])).out), { shared_models: ['a', 'b'] });
  });
});

test('a refused change prints each setting at fault and exits with 1', async () => {
  await withFakeNode(node, async url => {
    const { code, out, err } = await runCommand(['config', 'set', 'nickname', '123', '--url', url]);
    assert.equal(code, 1);
    assert.equal(out, '');
    assert.equal(err, 'The node refused the change (HTTP 400):\n  nickname  Must be text\n');
  });
});

test('a secret is set only from stdin, never from an argument', async () => {
  await withFakeNode(node, async (url, asked) => {
    const refused = await runCommand(['config', 'set', 'payment_rpc_url', 'https://rpc.example/KEY', '--url', url]);
    assert.equal(refused.code, 1);
    assert.match(refused.err, /on stdin/);
    assert.equal(asked.length, 0, 'nothing was sent');
    const piped = await runCommand(['config', 'set', 'engine_keys', '-', '--url', url], { stdin: ['{"https://engine.example/v1":"sk-1"}\n'] });
    assert.equal(piped.code, 0);
    assert.deepEqual(asked.at(-1).body, { engine_keys: { 'https://engine.example/v1': 'sk-1' } });
    assert.doesNotMatch(piped.out, /sk-1/);
  });
});

test('config without a known action, or with the wrong arguments, is a usage error', async () => {
  for (const argv of [['config'], ['config', 'frob'], ['config', 'get'], ['config', 'set', 'nickname'], ['config', 'list', 'extra']]) {
    const { code, err } = await runCommand(argv);
    assert.equal(code, 1, argv.join(' '));
    assert.match(err, /uswarm help config/);
  }
});
