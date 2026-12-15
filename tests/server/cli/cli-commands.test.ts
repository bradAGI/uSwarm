import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { BANNER_ART } from '../../../src/server/cli/banner.ts';
import { COMMANDS, renderAnsweredBy, renderModels, renderStatus, runCli } from '../../../src/server/cli/cli-commands.ts';
import { NodeClient, NodeClientError } from '../../../src/server/cli/node-client.ts';
import { terminalStyle } from '../../../src/server/cli/terminal-style.ts';
import { APP_VERSION } from '../../../src/server/system/app-version.ts';

const plain = terminalStyle();

// A command line run against strings instead of the process's own streams.
async function run(argv, { env = {}, stdin = [] as string[], isTTY = false } = {}) {
  const out = { text: '', isTTY, write(s) { this.text += s; } };
  const err = { text: '', isTTY, write(s) { this.text += s; } };
  const input = Object.assign((async function* () { yield* stdin; })(), { isTTY: stdin.length === 0 });
  const code = await runCli(argv, { stdout: out, stderr: err, stdin: input, env });
  return { code, out: out.text, err: err.text };
}

// A stand-in for a running node's HTTP API: what the commands read, and what they were sent.
async function withNode(run, { token = null } = {}) {
  const asked = [];
  const server = createServer((req, res) => {
    let body = '';
    req.on('data', d => { body += d; });
    req.on('end', () => {
      asked.push({ method: req.method, url: req.url, auth: req.headers.authorization ?? null, body: body && JSON.parse(body) });
      if (token && req.headers.authorization !== `Bearer ${token}`) return res.writeHead(401, { 'Content-Type': 'application/json' }).end('{"error":{"message":"no"}}');
      const json = o => res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(o));
      if (req.url === '/api/state') return json(STATE);
      if (req.url === '/v1/models') return json({ object: 'list', data: [{ id: 'qwen3:8b', owned_by: 'local', sidecar: { capabilities: ['chat', 'tools'] } }, { id: 'hf:Org/Big', owned_by: 'network', sidecar: { capabilities: null } }] });
      if (req.url === '/v1/chat/completions') {
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        for (const text of ['Hello', ', ', 'world']) res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\n`);
        res.write(`data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }], sidecar: { mode: 'p2p', peer: 'abcdef0123456789', nickname: 'kim', model_id: 'm0123456789', cost: 25000, tokens_per_second: 41.6 } })}\n\n`);
        return res.end('data: [DONE]\n\n');
      }
      res.writeHead(404).end();
    });
  });
  await new Promise<void>(r => server.listen(0, '127.0.0.1', r));
  try {
    await run(`http://127.0.0.1:${(server.address() as AddressInfo).port}`, asked);
  } finally {
    await new Promise(r => server.close(r));
  }
}

const STATE = {
  peer_id: 'a'.repeat(32),
  version: '3.2.0',
  shell: null,
  settings: { nickname: 'kim', public_network: true },
  sharing: { status: 'active' },
  engines: [
    { url: 'http://localhost:11434/v1', error: null, models: [{ name: 'qwen3:8b', shared: true }, { name: 'nomic', shared: false }] },
    { url: 'http://localhost:8080/v1', error: 'connection refused', models: [] },
  ],
  network_models: [{}, {}, {}],
  peers: [{}, {}],
  totals: { served: 12000, used: 3000 },
  pipeline: { status: 'stopped' },
};

test('the banner draws µSwarm, its µ with a descender, and help shows it with every command', async () => {
  assert.equal(BANNER_ART.length, 6);
  assert.equal(BANNER_ART.at(-1).trim(), '|_|', 'the µ\'s descender');
  assert.match(BANNER_ART.join('\n'), /\/ _` \|/, 'the a is drawn with its backtick');
  const { code, out } = await run(['help']);
  assert.equal(code, 0);
  assert.ok(out.includes(BANNER_ART[1]));
  assert.match(out, /µSwarm/);
  for (const name of Object.keys(COMMANDS)) assert.match(out, new RegExp(`^  ${name} `, 'm'), name);
  assert.deepEqual(await run(['--help']), { code: 0, out, err: '' });
});

test('help names each command\'s own options, and a command that does not exist is an error', async () => {
  assert.match((await run(['help', 'start'])).out, /^Usage: uswarm start/);
  assert.match((await run(['status', '--help'])).out, /^Usage: uswarm status/);
  const missing = await run(['frobnicate']);
  assert.equal(missing.code, 1);
  assert.match(missing.err, /no command "frobnicate"/);
});

test('version prints the version in package.json', async () => {
  for (const argv of [['version'], ['--version'], ['-v']]) assert.deepEqual(await run(argv), { code: 0, out: `${APP_VERSION}\n`, err: '' });
});

test('a bad option is a usage error that points at the command\'s help', async () => {
  const bad = await run(['status', '--bogus']);
  assert.equal(bad.code, 1);
  assert.match(bad.err, /uswarm help status/);
  assert.equal((await run(['--max-tokens', '0x10'])).code, 1, 'options alone still mean start');
});

test('colour is used only on a terminal, and never with NO_COLOR', () => {
  assert.equal(terminalStyle({ isTTY: false }).enabled, false);
  assert.equal(terminalStyle({ isTTY: true, env: {} }).enabled, true);
  assert.equal(terminalStyle({ isTTY: true, env: { NO_COLOR: '1' } }).enabled, false);
  assert.equal(terminalStyle({ isTTY: true, env: { TERM: 'dumb' } }).enabled, false);
});

test('status summarizes a node: engines up and failing, models, peers, credit', async () => {
  await withNode(async url => {
    const { code, out } = await run(['status', '--url', url]);
    assert.equal(code, 0);
    assert.equal(out.trimEnd(), renderStatus(STATE, url, plain));
    assert.match(out, /Engines\s+1 answering, 1 failing/);
    assert.match(out, /connection refused/);
    assert.match(out, /Models\s+2 here \(1 shared\), 3 from peers/);
    assert.match(out, /Peers\s+2 connected/);
    assert.match(out, /served 1.2, used 0.3/);
    assert.deepEqual(JSON.parse((await run(['status', '--url', url, '--json'])).out), STATE);
  });
});

test('models lists what a client can put in "model", and where it runs', async () => {
  await withNode(async url => {
    const { out } = await run(['models', '--url', url]);
    assert.match(out, /^MODEL\s+FROM\s+CAN DO$/m);
    assert.match(out, /^qwen3:8b\s+this machine\s+chat, tools$/m);
    assert.match(out, /^hf:Org\/Big\s+peers\s+not asked yet$/m);
  });
  assert.match(renderModels([], plain), /No models yet/);
});

test('chat streams the answer to stdout and says who answered on stderr', async () => {
  await withNode(async (url, asked) => {
    const { code, out, err } = await run(['chat', '--url', url, '--model', 'qwen3:8b', '--system', 'Be brief', '--max-tokens', '64', 'Say', 'hello']);
    assert.equal(code, 0);
    assert.equal(out, 'Hello, world\n');
    assert.equal(err, 'answered by peer kim · m0123456… · 2.5 credits · 42 tok/s\n');
    assert.deepEqual(asked.at(-1).body, { model: 'qwen3:8b', messages: [{ role: 'system', content: 'Be brief' }, { role: 'user', content: 'Say hello' }], stream: true, max_tokens: 64 });

    await run(['chat', '--url', url], { stdin: ['from ', 'a pipe\n'] });
    assert.deepEqual(asked.at(-1).body.messages, [{ role: 'user', content: 'from a pipe' }]);
  });
  assert.equal((await run(['chat'])).code, 1, 'nothing asked');
  assert.equal(renderAnsweredBy({ mode: 'local', peer: null, nickname: null, model_id: null, cost: 0, tokens_per_second: null }, plain), 'answered by this machine');
});

test('a node that is down, or that wants its token, is told plainly; the token comes from the environment', async () => {
  const down = await run(['status', '--url', 'http://127.0.0.1:1']);
  assert.equal(down.code, 1);
  assert.match(down.err, /No node answers at http:\/\/127\.0\.0\.1:1/);
  await withNode(async (url, asked) => {
    const refused = await run(['status', '--url', url]);
    assert.equal(refused.code, 1);
    assert.match(refused.err, /USWARM_CONTROL_TOKEN/);
    assert.equal((await run(['status', '--url', url], { env: { USWARM_CONTROL_TOKEN: 'sesame' } })).code, 0);
    assert.equal(asked.at(-1).auth, 'Bearer sesame');
  }, { token: 'sesame' });
  assert.throws(() => new NodeClient('ftp://example.com'), NodeClientError);
});
