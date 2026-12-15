import { test } from 'node:test';
import assert from 'node:assert/strict';
import { formatBytes, renderDownload } from '../../../../src/server/cli/commands/models-command.ts';
import { runCommand, withFakeNode } from '../../../support/fake-node.ts';

const MODEL_ID = 'f'.repeat(64);

function stateWith(shared: string[]) {
  return {
    settings: { shared_models: shared },
    engines: [{ url: 'http://localhost:11434/v1', models: [{ name: 'qwen3:8b', shared: shared.includes('qwen3:8b') }, { name: 'nomic', shared: false }] }],
    downloads: [],
  };
}

// A node whose settings change as they are sent.
function sharingNode() {
  let shared = ['nomic'];
  return ({ method, url, body }) => {
    if (method === 'GET' && url === '/api/state') return { body: stateWith(shared) };
    if (method === 'PUT' && url === '/api/settings') {
      shared = body.shared_models;
      return { body: stateWith(shared) };
    }
    return undefined;
  };
}

test('models share and unshare change shared_models by one name', async () => {
  await withFakeNode(sharingNode(), async (url, asked) => {
    const shared = await runCommand(['models', 'share', 'qwen3:8b', '--url', url]);
    assert.deepEqual(shared, { code: 0, out: 'qwen3:8b is shared.\n', err: '' });
    assert.deepEqual(asked.at(-1), { method: 'PUT', url: '/api/settings', auth: null, body: { shared_models: ['nomic', 'qwen3:8b'] } });

    const unshared = await runCommand(['models', 'unshare', 'nomic', '--url', url]);
    assert.equal(unshared.out, 'nomic is not shared.\n');
    assert.deepEqual(asked.at(-1).body, { shared_models: ['qwen3:8b'] });

    const count = asked.length;
    await runCommand(['models', 'share', 'qwen3:8b', '--url', url]);
    assert.equal(asked.length, count + 1, 'already shared: the state is read and nothing is sent');

    const unknown = await runCommand(['models', 'share', 'ghost', '--url', url, '--json']);
    assert.deepEqual(JSON.parse(unknown.out), { name: 'ghost', share_requested: true, shared: false, listed: false });
  });
});

test('models pull starts the download and follows it, one line per change, until it is done', async () => {
  let polls = 0;
  const node = ({ method, url }) => {
    if (method === 'POST' && url === '/api/models/pull-hf') return { body: { source: 'huggingface', model_id: MODEL_ID, state: {} } };
    if (method === 'GET' && url === '/api/state') {
      polls += 1;
      const done = polls >= 2;
      return { body: { downloads: [{ model_id: 'other', status: 'downloading' }, { model_id: MODEL_ID, name: 'Qwen3-0.6B', status: done ? 'completed' : 'downloading', downloaded_bytes: done ? 1_500_000_000 : 750_000_000, total_bytes: 1_500_000_000, bytes_per_second: 12_000_000, peers: 0, path: done ? '/models/Qwen3-0.6B' : null }] } };
    }
    return undefined;
  };
  await withFakeNode(node, async (url, asked) => {
    const { code, out } = await runCommand(['models', 'pull', 'Qwen/Qwen3-0.6B', '--file', 'q4.gguf', '--revision', 'main', '--url', url]);
    assert.equal(code, 0);
    assert.deepEqual(asked[0], { method: 'POST', url: '/api/models/pull-hf', auth: null, body: { repo: 'Qwen/Qwen3-0.6B', file: 'q4.gguf', revision: 'main' } });
    assert.equal(out, [
      'Pulling Qwen/Qwen3-0.6B from Hugging Face…',
      'Qwen3-0.6B  downloading  50%  750 MB of 1.5 GB  12 MB/s',
      'Qwen3-0.6B  completed  100%  1.5 GB of 1.5 GB',
      'Done: /models/Qwen3-0.6B',
      '',
    ].join('\n'));
  });
});

test('models pull on a terminal redraws one line, and a failed download exits with 1', async () => {
  const node = ({ method, url }) => {
    if (method === 'POST' && url === '/api/models/pull-hf') return { body: { source: 'p2p', model_id: MODEL_ID } };
    if (method === 'GET' && url === '/api/state') return { body: { downloads: [{ model_id: MODEL_ID, name: 'm', status: 'failed', error: 'disk full', downloaded_bytes: 0, total_bytes: 0 }] } };
    return undefined;
  };
  await withFakeNode(node, async url => {
    const { code, out, err } = await runCommand(['models', 'pull', 'Org/m', '--url', url], { isTTY: true, env: { NO_COLOR: '1' } });
    assert.equal(code, 1);
    assert.equal(out, 'Pulling Org/m from peers…\n\rm  failed\u001b[K\n');
    assert.equal(err, 'The download failed: disk full\n');
  });
  const bad = await runCommand(['models', 'pull', 'not-a-repo']);
  assert.equal(bad.code, 1);
  assert.match(bad.err, /org\/name/);
});

test('models delete needs --yes, or a yes on a terminal; piped stdin is refused', async () => {
  const node = ({ method, url, body }) => (method === 'POST' && url === '/api/models/delete' ? { body: { deleted: true, path: `/models/${body.model_id}.gguf`, state: {} } } : undefined);
  await withFakeNode(node, async (url, asked) => {
    const refused = await runCommand(['models', 'delete', MODEL_ID, '--url', url]);
    assert.equal(refused.code, 1);
    assert.match(refused.err, /--yes/);
    assert.equal(asked.length, 0);

    const declined = await runCommand(['models', 'delete', MODEL_ID, '--url', url], { stdinIsTTY: true, stdin: ['n\n'] });
    assert.equal(declined.code, 1);
    assert.match(declined.err, /for good\? \[y\/N\] Nothing was deleted/);
    assert.equal(asked.length, 0);

    const agreed = await runCommand(['models', 'delete', MODEL_ID, '--url', url], { stdinIsTTY: true, stdin: ['y\n'] });
    assert.equal(agreed.code, 0);
    assert.equal(agreed.out, `Deleted /models/${MODEL_ID}.gguf.\n`);
    assert.deepEqual(asked.at(-1), { method: 'POST', url: '/api/models/delete', auth: null, body: { model_id: MODEL_ID } });

    const forced = await runCommand(['models', 'delete', MODEL_ID, '--yes', '--url', url, '--json']);
    assert.deepEqual(JSON.parse(forced.out), { deleted: true, path: `/models/${MODEL_ID}.gguf` });
  });
});

test('models with an unknown action or a missing argument is a usage error', async () => {
  for (const argv of [['models', 'frob'], ['models', 'share'], ['models', 'share', 'a', 'b'], ['models', 'share', 'a', '--file', 'x']]) {
    const { code, err } = await runCommand(argv);
    assert.equal(code, 1, argv.join(' '));
    assert.match(err, /uswarm help models/);
  }
});

test('downloads and sizes read as a person reads them', () => {
  assert.equal(formatBytes(0), '0 B');
  assert.equal(formatBytes(812_000_000), '812 MB');
  assert.equal(formatBytes(4_700_000_000), '4.7 GB');
  assert.equal(renderDownload({ model_id: 'x', status: 'downloading', downloaded_bytes: 5_000, total_bytes: 0, peers: 2 }), 'x  downloading  5.0 kB  2 peers');
});
