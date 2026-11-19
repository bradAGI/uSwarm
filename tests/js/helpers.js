// Real pieces for the tests: a Nostr relay, inference servers, and nodes on scratch directories.
import { spawn } from 'node:child_process';
import { EventEmitter, once } from 'node:events';
import { mkdtemp } from 'node:fs/promises';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

import DHT from 'bittorrent-dht';

import { generateKeyPair, identityFrom } from '../../lib/identity.js';
import { sseEvents } from '../../lib/sse.js';
import { startSidecar } from '../../server/app.js';
import { RememberedPeers } from '../../server/remembered-peers.js';
import { joinSwarm } from '../../server/swarm.js';

export const ROOT = fileURLToPath(new URL('../..', import.meta.url));
export const MODEL = join(ROOT, 'tests/fixtures/stories260K.gguf');
// What llama.cpp's own gguf-dump counts in MODEL's tensor table.
export const MODEL_PARAMETERS = 292_800;
// MODEL as llama.cpp's gguf-convert-endian writes it for big-endian machines.
export const BIG_ENDIAN_MODEL = join(ROOT, 'tests/fixtures/stories260K-be.gguf');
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

// Starts a process and resolves once a line of `stream` contains `readyText`, to { line, child }.
export async function startUntil(t, command, args, stream, readyText) {
  const child = spawn(command, args, { stdio: ['ignore', 'pipe', 'pipe'] });
  t.after(() => child.kill());
  const lines = createInterface({ input: child[stream] });
  child[stream === 'stdout' ? 'stderr' : 'stdout'].resume();
  for await (const line of lines) {
    if (line.includes(readyText)) {
      lines.on('line', () => {});
      return { line, child };
    }
  }
  throw new Error(`${command} exited before it was ready`);
}

// A private Nostr relay, so tests never depend on public ones. Listens on `port` when given, else on a free one.
// Resolves to { url, stop() }; a stopped relay has dropped its connections and answers no more.
export async function startRelay(t, port = 0) {
  const { line, child } = await startUntil(t, 'node', [join(ROOT, 'tests/relay.js'), String(port)], 'stdout', '');
  return {
    url: `ws://127.0.0.1:${line.trim()}`,
    async stop() {
      child.kill();
      await once(child, 'exit');
    },
  };
}

// A private DHT of real nodes on this machine, so tests never reach the public one.
// Resolves to its entry points, each as host:port.
export async function startDht(t, size = 3) {
  const entries = [];
  for (let i = 0; i < size; i++) {
    const dht = new DHT({ bootstrap: entries.length ? [...entries] : false });
    t.after(() => new Promise(resolve => dht.destroy(resolve)));
    dht.listen(0, '127.0.0.1');
    await once(dht, 'listening');
    entries.push(`127.0.0.1:${dht.address().port}`);
  }
  return entries;
}

// Engines a user might run. Each resolves to { url, model }: its OpenAI base URL and the model name it serves.
export const ENGINES = {
  'llama-server': async (t, model = MODEL) => {
    const port = await freePort();
    // --metrics: tests read from it how many tokens the engine has written.
    await startUntil(t, 'llama-server', ['-m', model, '--metrics', '--host', '127.0.0.1', '--port', String(port)], 'stderr', 'listening on');
    return { url: `http://127.0.0.1:${port}/v1`, model };
  },
  mlx: async t => {
    const port = await freePort();
    await startUntil(t, 'uvx', ['--from', 'mlx-lm', 'mlx_lm.server', '--model', MLX_MODEL, '--host', '127.0.0.1', '--port', String(port)], 'stderr', 'Starting httpd');
    return { url: `http://127.0.0.1:${port}/v1`, model: MLX_MODEL };
  },
};

// An engine that streams replies without ever reporting token usage (tests/usageless-engine.js),
// waiting `pauseMs` between the pieces of a reply. Resolves to its OpenAI base URL.
export async function startUsagelessEngine(t, pauseMs = 0) {
  const { line } = await startUntil(t, 'node', [join(ROOT, 'tests/usageless-engine.js'), String(pauseMs)], 'stdout', '');
  return `http://127.0.0.1:${line.trim()}/v1`;
}

// A node on its own scratch directory, listening on a free port. `timeouts` shortens the waits
// a node has for a peer that stays silent (`replyInactivityMs`, `countersignTimeoutMs`).
export async function startNode(t, settings, dataDir, timeouts) {
  const node = await startSidecar({ dataDir: dataDir ?? await scratchDir(), port: 0, settings, ...timeouts });
  t.after(() => node.close());
  return node;
}

// A node as its owner runs it: a process of its own, started from the command line on `dataDir`.
// Resolves to { url, peerId, stop(), kill() }; a stopped node has left its peers and saved what
// it knows, and a killed one was given no chance to do either.
export async function startNodeProcess(t, dataDir, options) {
  const { line, child } = await startUntil(t, process.execPath, [join(ROOT, 'server/node.js'), '--port', '0', '--data-dir', dataDir, ...options], 'stdout', '"ready"');
  const { url, peer_id: peerId } = JSON.parse(line);
  return {
    url,
    peerId,
    async stop() {
      child.kill();
      await once(child, 'exit');
    },
    async kill() {
      child.kill('SIGKILL');
      await once(child, 'exit');
    },
  };
}

// Resolves with the state a node pushes to its page once `accept(state)` holds.
export async function pushedStateWhen(node, accept) {
  const response = await fetch(`${node.url}/api/events`);
  let pending = '';
  // Returning from the loop ends the request.
  for await (const chunk of response.body.pipeThrough(new TextDecoderStream())) {
    const events = (pending + chunk).split('\n\n');
    pending = events.pop();
    for (const event of events) {
      const state = JSON.parse(event.slice('data: '.length));
      if (accept(state)) return state;
    }
  }
  throw new Error('the node stopped before its state was as expected');
}

// A peer driven by hand: it joins the swarm as a node does, with a key of its own, and says
// only what a test makes it say. `identity` is that key, `links` are its connections, `inbox`
// what peers sent it, and `until(accept)` resolves once `accept()` holds.
export async function joinAsPeer(t, relay) {
  const identity = await identityFrom(await generateKeyPair({ extractable: true }));
  const changed = new EventEmitter();
  const links = new Set();
  const inbox = [];
  const swarm = await joinSwarm({
    identity,
    nostrRelays: [relay],
    dhtBootstrap: [],
    irohRelays: [],
    remembered: await RememberedPeers.open(join(await scratchDir(), 'peers.json')),
    onPeer: link => changed.emit('changed', links.add(link)),
    onMessage: (link, message) => changed.emit('changed', inbox.push(message)),
    onPeerGone: link => changed.emit('changed', links.delete(link)),
  });
  t.after(() => swarm.leave());
  const until = async accept => {
    while (!accept()) await once(changed, 'changed');
  };
  return { identity, links, inbox, until };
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
