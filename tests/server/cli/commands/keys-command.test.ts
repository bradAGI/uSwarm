import { test } from 'node:test';
import assert from 'node:assert/strict';
import { describeLimits, limitsFrom } from '../../../../src/server/cli/commands/keys-command.ts';
import { runCommand, withFakeNode } from '../../../support/fake-node.ts';

const KEY_ID = '0b9e7a52-3c1d-4f61-9a0e-5d2f8c7b6a41';
const SECRET = 'sk-uswarm-0123456789abcdef';
const KEYS = [
  { id: KEY_ID, name: 'alice', prefix: 'sk-uswarm-0123…', revoked: false, limits: { requests_per_minute: 20, tokens_per_day: 200000, max_price_per_million: null, models: null }, today: { requests: 3, prompt_tokens: 100, completion_tokens: 50, credits: 0 } },
  { id: 'old', name: 'bob', prefix: 'sk-uswarm-9999…', revoked: true, limits: {}, today: { requests: 0, prompt_tokens: 0, completion_tokens: 0, credits: 0 } },
];

function node({ method, url, body }) {
  if (method === 'GET' && url === '/api/state') return { body: { api_keys: { listener: null, keys: KEYS } } };
  if (method === 'POST' && url === '/api/keys') return { body: { id: KEY_ID, key: SECRET } };
  if (method === 'POST' && url === '/api/keys/revoke') return body.id === KEY_ID ? { body: {} } : { status: 404, body: { error: { message: 'No API key has that id' } } };
  return undefined;
}

test('keys list shows each key\'s id, state, limits and use today', async () => {
  await withFakeNode(node, async (url, asked) => {
    const { code, out } = await runCommand(['keys', 'list', '--url', url]);
    assert.equal(code, 0);
    assert.match(out, /^ID\s+NAME\s+KEY\s+STATE\s+LIMITS\s+TODAY$/m);
    assert.match(out, new RegExp(`^${KEY_ID}\\s+alice\\s+sk-uswarm-0123…\\s+active\\s+20 rpm, 200,000 tokens a day\\s+3 requests, 150 tokens$`, 'm'));
    assert.match(out, /^old\s+bob\s+sk-uswarm-9999…\s+revoked\s+none\s+0 requests, 0 tokens$/m);
    assert.deepEqual(asked.at(-1), { method: 'GET', url: '/api/state', auth: null, body: null });
    assert.deepEqual(JSON.parse((await runCommand(['keys', 'list', '--url', url, '--json'])).out), KEYS);
  });
});

test('keys create sends the limits given and prints the key once, alone on stdout', async () => {
  await withFakeNode(node, async (url, asked) => {
    const { code, out, err } = await runCommand(['keys', 'create', 'alice', '--models', 'qwen3:8b, llama', '--rpm', '20', '--tokens-per-day', '200k', '--max-price-per-million', '200', '--url', url]);
    assert.equal(code, 0);
    assert.deepEqual(asked.at(-1), { method: 'POST', url: '/api/keys', auth: null, body: { name: 'alice', limits: { requests_per_minute: 20, tokens_per_day: 200000, max_price_per_million: 2_000_000, models: ['qwen3:8b', 'llama'] } } });
    assert.equal(out, `${SECRET}\n`);
    assert.equal(out.split(SECRET).length, 2, 'shown once');
    assert.match(err, /only time key "alice" \(id 0b9e7a52-3c1d-4f61-9a0e-5d2f8c7b6a41\) is shown: store it now/);
    assert.doesNotMatch(err, /sk-uswarm-0123456789abcdef/);

    await runCommand(['keys', 'create', 'bare', '--url', url]);
    assert.deepEqual(asked.at(-1).body, { name: 'bare', limits: {} });
    assert.deepEqual(JSON.parse((await runCommand(['keys', 'create', 'x', '--url', url, '--json'])).out), { id: KEY_ID, key: SECRET });
  });
});

test('keys revoke names the key, and an unknown id is the node\'s 404', async () => {
  await withFakeNode(node, async (url, asked) => {
    assert.deepEqual(await runCommand(['keys', 'revoke', KEY_ID, '--url', url]), { code: 0, out: `Revoked key ${KEY_ID}. It opens nothing from now on.\n`, err: '' });
    assert.deepEqual(asked.at(-1), { method: 'POST', url: '/api/keys/revoke', auth: null, body: { id: KEY_ID } });
    const missing = await runCommand(['keys', 'revoke', 'nope', '--url', url]);
    assert.equal(missing.code, 1);
    assert.equal(missing.err, 'No API key has that id (HTTP 404)\n');
  });
});

test('limits are read as a person types them, and a bad one is a usage error', async () => {
  assert.deepEqual(limitsFrom({ rpm: '1,000', 'max-price-per-million': '0.5' }), { requests_per_minute: 1000, max_price_per_million: 5000 });
  assert.equal(describeLimits({ max_price_per_million: 2_000_000, models: ['a'] }), 'at most 200 credits per million, only a');
  for (const argv of [['keys', 'create', 'a', '--rpm', '0'], ['keys', 'create', 'a', '--tokens-per-day', 'lots'], ['keys', 'create', 'a', '--max-price-per-million', '0.00001'], ['keys', 'list', '--rpm', '5'], ['keys'], ['keys', 'create'], ['keys', 'revoke']]) {
    const { code, err } = await runCommand(argv);
    assert.equal(code, 1, argv.join(' '));
    assert.match(err, /uswarm help keys/);
  }
});
