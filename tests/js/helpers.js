// Real pieces for the tests: a Nostr relay, inference servers, and nodes on scratch directories.
import { spawn } from 'node:child_process';
import { EventEmitter, once } from 'node:events';
import { mkdtemp } from 'node:fs/promises';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

import { generateKeyPair, identityFrom } from '../../lib/identity.js';
import { sseEvents } from '../../lib/sse.js';
import { startSidecar } from '../../server/app.js';
import { joinSwarm } from '../../server/swarm.js';

export const ROOT = fileURLToPath(new URL('../..', import.meta.url));
export const MODEL = join(ROOT, 'tests/fixtures/stories260K.gguf');
export const MLX_MODEL = 'mlx-community/SmolLM-135M-Instruct-4bit';
export const ON_APPLE_SILICON = process.platform === 'darwin' && process.arch === 'arm64';
export const CHAT = { messages: [{ role: 'user', content: 'Once upon a time' }], max_tokens: 12 };

export const scratchDir = () => mkdtemp(join(tmpdir(), 'sidecar-test-'));

export async function freePort() {
  const server = createServer().listen(0, '127.0.0.1');
  await once(server, 'listening');
  const { port } = server.address();
  server.close();
  return port;
}

// Starts a process and resolves once a line of `stream` contains `readyText`.
export async function startUntil(t, command, args, stream, readyText) {
  const child = spawn(command, args, { stdio: ['ignore', 'pipe', 'pipe'] });
  t.after(() => child.kill());
  const lines = createInterface({ input: child[stream] });
  child[stream === 'stdout' ? 'stderr' : 'stdout'].resume();
  for await (const line of lines) {
    if (line.includes(readyText)) {
      lines.on('line', () => {});
      return line;
    }
  }
  throw new Error(`${command} exited before it was ready`);
}

// A private Nostr relay, so tests never depend on public ones. Listens on `port` when given, else on a free one.
export async function startRelay(t, port = 0) {
  const listening = await startUntil(t, 'node', [join(ROOT, 'tests/relay.js'), String(port)], 'stdout', '');
  return `ws://127.0.0.1:${listening.trim()}`;
}

// Engines a user might run. Each resolves to { url, model }: its OpenAI base URL and the model name it serves.
export const ENGINES = {
  'llama-server': async (t, model = MODEL) => {
    const port = await freePort();
    // Its metrics let a test tell whether a request ever reached the engine.
    await startUntil(t, 'llama-server', ['-m', model, '--host', '127.0.0.1', '--port', String(port), '--metrics'], 'stderr', 'listening on');
    return { url: `http://127.0.0.1:${port}/v1`, model };
  },
  mlx: async t => {
    const port = await freePort();
    await startUntil(t, 'uvx', ['--from', 'mlx-lm', 'mlx_lm.server', '--model', MLX_MODEL, '--host', '127.0.0.1', '--port', String(port)], 'stderr', 'Starting httpd');
    return { url: `http://127.0.0.1:${port}/v1`, model: MLX_MODEL };
  },
};

// A node on its own scratch directory, listening on a free port.
export async function startNode(t, settings, dataDir) {
  const node = await startSidecar({ dataDir: dataDir ?? await scratchDir(), port: 0, settings });
  t.after(() => node.close());
  return node;
}

// A peer driven by hand: it joins the swarm as a node does, with a key of its own, and says
// only what a test makes it say. `links` are its connections, `inbox` what peers sent it,
// and `until(accept)` resolves once `accept()` holds.
export async function joinAsPeer(t, relay) {
  const identity = await identityFrom(await generateKeyPair({ extractable: true }));
  const changed = new EventEmitter();
  const links = new Set();
  const inbox = [];
  const swarm = await joinSwarm({
    identity,
    nostrRelays: [relay],
    irohRelays: [],
    onPeer: link => changed.emit('changed', links.add(link)),
    onMessage: (link, message) => changed.emit('changed', inbox.push(message)),
    onPeerGone: link => changed.emit('changed', links.delete(link)),
  });
  t.after(() => swarm.leave());
  const until = async accept => {
    while (!accept()) await once(changed, 'changed');
  };
  return { links, inbox, until };
}

export async function request(node, method, path, body, headers = { 'Content-Type': 'application/json' }) {
  const response = await fetch(node.url + path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  return { status: response.status, body: await response.json() };
}

// Asks for a streamed chat. `chunks` yields each chunk as the node sends it; `signal` hangs up.
export async function openStream(node, body, signal) {
  const response = await fetch(`${node.url}/v1/chat/completions`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...body, stream: true }), signal,
  });
  return { status: response.status, chunks: sseEvents(response.body) };
}

// Resolves with the node's state once `accept(state)` holds, checking again on every change.
export function stateWhen(node, accept) {
  return new Promise(resolve => {
    const check = () => {
      const state = node.sidecar.state();
      if (!accept(state)) return;
      node.sidecar.off('changed', check);
      resolve(state);
    };
    node.sidecar.on('changed', check);
    check();
  });
}
