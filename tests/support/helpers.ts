// Real pieces for the tests: a Nostr relay, inference servers, and nodes on scratch directories.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { EventEmitter, once } from 'node:events';
import { createHash } from 'node:crypto';
import { createReadStream, statSync } from 'node:fs';
import { mkdtemp, readFile, writeFile } from 'node:fs/promises';
import { createServer } from 'node:net';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

import type { Page } from 'playwright';
import DHT from 'bittorrent-dht';

import { generateKeyPair, identityFrom } from '../../src/shared/protocol/identity.ts';
import { suggestedPrice } from '../../src/shared/economy/pricing.ts';
import { Reply } from '../../src/shared/protocol/protocol.ts';
import { sseEvents } from '../../src/shared/protocol/sse-events.ts';
import { startApp } from '../../src/server/app.ts';
import { modelIdOf } from '../../src/server/engines/engine-registry.ts';
import { RememberedPeers } from '../../src/server/network/remembered-peers.ts';
import { DEFAULT_SETTINGS } from '../../src/server/config/settings-store.ts';
import { joinSwarm } from '../../src/server/network/swarm.ts';
import { perToken } from './receipt-fixtures.ts';
import { requirement } from './requirements.ts';
import './test-engines.ts';

// The repository's root, without a trailing separator: Windows would read a trailing backslash
// before a closing quote as an escaped quote, and run the next argument into this one.
export const ROOT = resolve(fileURLToPath(new URL('../..', import.meta.url)));
export const MODEL = join(ROOT, 'tests/fixtures/stories260K.gguf');
export async function sha256OfFile(path) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest('hex');
}
// What every node that holds MODEL knows it by, whatever name its engine gives it.
export const MODEL_FINGERPRINT = { kind: 'sha256', value: await sha256OfFile(MODEL) };
export const MODEL_ID = modelIdOf(MODEL_FINGERPRINT);
// What llama.cpp's own gguf-dump counts in MODEL's tensor table.
export const MODEL_PARAMETERS = 292_800;
// MODEL as llama.cpp's gguf-convert-endian writes it for big-endian machines.
export const BIG_ENDIAN_MODEL = join(ROOT, 'tests/fixtures/stories260K-be.gguf');
export const MLX_MODEL = 'mlx-community/SmolLM-135M-Instruct-4bit';
export const ON_APPLE_SILICON = process.platform === 'darwin' && process.arch === 'arm64';
// At temperature 0, so the same request gets the same reply.
export const CHAT = { messages: [{ role: 'user', content: 'Once upon a time' }], max_tokens: 12, temperature: 0 };
// CHAT as the node reads it (src/shared/protocol/inference-request.ts), at another length when given one.
export const chatRequest = (maxTokens = CHAT.max_tokens) => ({ kind: 'chat' as const, messages: CHAT.messages, max_tokens: maxTokens });
// A reply of nothing but `text`, as either side holds it after delivery.
export function replyOf(text) {
  const reply = new Reply();
  reply.add({ text });
  return reply;
}

export const scratchDir = () => mkdtemp(join(tmpdir(), 'uswarm-test-'));

export async function freePort() {
  const server = createServer().listen(0, '127.0.0.1');
  await once(server, 'listening');
  const { port } = server.address() as AddressInfo;
  server.close();
  return port;
}

// Prompt tokens a llama-server has read since it started: unchanged means no chat reached it in between.
export async function promptTokensRead(engine) {
  const metrics = await (await fetch(new URL('/metrics', engine.url))).text();
  return Number(/^llamacpp:prompt_tokens_total (\d+)$/m.exec(metrics)[1]);
}

// Starts a process and resolves once a line of `stream` contains `readyText`, to { line, child }.
export async function startUntil(t, command, args, stream, readyText, env = process.env) {
  const child = spawn(command, args, { env, stdio: ['ignore', 'pipe', 'pipe'] });
  t.after(() => child.kill());
  const lines = createInterface({ input: child[stream] });
  // What the process said on its other stream, kept so that a start that fails says why.
  const said = [];
  child[stream === 'stdout' ? 'stderr' : 'stdout'].on('data', chunk => said.push(String(chunk)));
  for await (const line of lines) {
    if (line.includes(readyText)) {
      lines.on('line', () => {});
      return { line, child };
    }
  }
  const tail = said.join('').trim().split('\n').slice(-6).join('\n');
  throw new Error(`${command} exited before it was ready${tail ? `:\n${tail}` : ''}`);
}

// A private Nostr relay, so tests never depend on public ones. Listens on `port` when given, else on a free one.
// Resolves to { url, stop() }; a stopped relay has dropped its connections and answers no more.
export async function startRelay(t, port = 0) {
  const { line, child } = await startUntil(t, 'node', [join(ROOT, 'tests/support/relay.ts'), String(port)], 'stdout', '');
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

const GGUF_UINT32 = 4;
const GGUF_STRING = 8;
const GGUF_ARRAY = 9;
const GGUF_FLOAT32_TENSOR = 0;
const GGUF_VERSION = 3;
const GGUF_ALIGNMENT = 32;
const FLOAT32_BYTES = 4;
// The width in bytes of each fixed-size GGUF value type.
const GGUF_WIDTHS = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

const ggufUint32 = value => {
  const bytes = Buffer.alloc(4);
  bytes.writeUInt32LE(value);
  return bytes;
};
const ggufUint64 = value => {
  const bytes = Buffer.alloc(8);
  bytes.writeBigUInt64LE(BigInt(value));
  return bytes;
};
const ggufString = text => Buffer.concat([ggufUint64(Buffer.byteLength(text)), Buffer.from(text)]);
const ggufAligned = length => Math.ceil(length / GGUF_ALIGNMENT) * GGUF_ALIGNMENT;
// A metadata value with its type before it: a string, a whole number, or a list of whole numbers.
function ggufValue(value) {
  if (typeof value === 'string') return [ggufUint32(GGUF_STRING), ggufString(value)];
  if (Array.isArray(value)) return [ggufUint32(GGUF_ARRAY), ggufUint32(GGUF_UINT32), ggufUint64(value.length), ...value.map(ggufUint32)];
  return [ggufUint32(GGUF_UINT32), ggufUint32(value)];
}

// Writes at `target` a little-endian GGUF file with the `metadata` given (each value a
// string, a whole number or a list of whole numbers) and `tensors`, each `[name, elements]`:
// a row of that many 32-bit floats, all zero. No engine could run it, but it is laid out
// as any GGUF file is, and llama.cpp's own tools read it. Resolves to the bytes of each
// tensor's data as the file holds them, by name.
export async function writtenGguf(target, { metadata, tensors }) {
  const pairs = Object.entries(metadata).flatMap(([key, value]) => [ggufString(key), ...ggufValue(value)]);
  const sizes = new Map(tensors.map(([name, elements]) => [name, ggufAligned(elements * FLOAT32_BYTES)]));
  let offset = 0;
  const table = tensors.flatMap(([name, elements]) => {
    const info = [ggufString(name), ggufUint32(1), ggufUint64(elements), ggufUint32(GGUF_FLOAT32_TENSOR), ggufUint64(offset)];
    offset += sizes.get(name) as number;
    return info;
  });
  const header = Buffer.concat([Buffer.from('GGUF'), ggufUint32(GGUF_VERSION), ggufUint64(tensors.length), ggufUint64(Object.keys(metadata).length), ...pairs, ...table]);
  await writeFile(target, Buffer.concat([header, Buffer.alloc(ggufAligned(header.length) - header.length + offset)]));
  return sizes;
}

// Writes at `target` the model in the little-endian GGUF file `source` with other
// metadata: the same tensors under a header in which each key of `metadata` (a string
// value each) replaces the pair of that name or is added, and a key given null is taken
// out. It is another file, with other bytes and another hash, that loads and answers like the first.
export async function rewrittenGguf(source, target, metadata) {
  const bytes = await readFile(source);
  let at = 8;
  const count = () => Number(bytes.readBigUInt64LE((at += 8) - 8));
  const string = () => {
    const length = count();
    return bytes.toString('utf8', at, at += length);
  };
  const skip = type => {
    if (type === GGUF_STRING) return void string();
    if (type !== GGUF_ARRAY) return void (at += GGUF_WIDTHS[type]);
    const itemType = bytes.readUInt32LE((at += 4) - 4);
    for (let items = count(); items > 0; items--) skip(itemType);
  };
  const [tensors, pairs] = [count(), count()];
  const kept = [];
  for (let i = 0; i < pairs; i++) {
    const start = at;
    const key = string();
    skip(bytes.readUInt32LE((at += 4) - 4));
    if (!Object.hasOwn(metadata, key)) kept.push(bytes.subarray(start, at));
  }
  const tableStart = at;
  for (let i = 0; i < tensors; i++) {
    string();
    at += 4 + 8 * bytes.readUInt32LE(at) + 4 + 8;
  }
  const given = Object.entries(metadata).filter(([, value]) => value !== null);
  const added = given.flatMap(([key, value]) => [ggufString(key), ...ggufValue(value)]);
  const counts = [ggufUint64(tensors), ggufUint64(kept.length + given.length)];
  const header = Buffer.concat([bytes.subarray(0, 8), ...counts, ...kept, ...added, bytes.subarray(tableStart, at)]);
  await writeFile(target, Buffer.concat([header, Buffer.alloc(ggufAligned(header.length) - header.length), bytes.subarray(ggufAligned(at))]));
  return target;
}

// Engines a user might run. Each resolves to { url, model }: its OpenAI base URL and the model name it serves.
export const ENGINES = {
  // `alias` is the name the model is served under, in place of its path; `options` are passed on to llama-server.
  'llama-server': async (t, model = MODEL, { alias, options = [] }: { alias?: string, options?: string[] } = {}) => {
    const port = await freePort();
    // --metrics: tests read from it how many tokens the engine has written.
    const named = alias ? ['--alias', alias] : [];
    await startUntil(t, 'llama-server', ['-m', model, ...named, ...options, '--metrics', '--host', '127.0.0.1', '--port', String(port)], 'stderr', 'listening on');
    return { url: `http://127.0.0.1:${port}/v1`, model: alias ?? model };
  },
  mlx: async (t, model = MLX_MODEL) => {
    const port = await freePort();
    await startUntil(t, 'uvx', ['--from', 'mlx-lm', 'mlx_lm.server', '--model', model, '--host', '127.0.0.1', '--port', String(port)], 'stderr', 'Starting httpd');
    return { url: `http://127.0.0.1:${port}/v1`, model };
  },
};

// An engine that serves a GGUF file the way llama-server presents it, without running it
// (tests/support/engines/gguf-engine.ts). Takes what ENGINES['llama-server'] takes, of whose
// `options` it reads only `--embedding`, and resolves to the same { url, model }.
export async function startGgufEngine(t, model = MODEL, { alias, options = [] }: { alias?: string, options?: string[] } = {}) {
  const { line } = await startUntil(t, process.execPath, [join(ROOT, 'tests/support/engines/gguf-engine.ts'), model, alias ?? '', ...options], 'stdout', '');
  return { url: `http://127.0.0.1:${line.trim()}/v1`, model: alias ?? model };
}

// llama-server where it is installed, else the engine above, for a test that needs an engine
// serving a GGUF file and nothing particular to llama.cpp: where llama-server is there, the test
// runs against it as it always did.
export async function llamaServerOrStandIn(t, model = MODEL, options: { alias?: string, options?: string[] } = {}) {
  return await requirement('llama-server') ? ENGINES['llama-server'](t, model, options) : startGgufEngine(t, model, options);
}

// llama-server as a router over the GGUF files in `modelsDir` (an absolute path): it loads a
// model at its first request and can be told to unload it. Resolves to { url, model, unload() },
// `model` being the name it lists the first file under.
export async function startLlamaRouter(t, modelsDir) {
  const port = await freePort();
  await startUntil(t, 'llama-server', ['--models-dir', modelsDir, '--host', '127.0.0.1', '--port', String(port)], 'stderr', 'listening on');
  const url = `http://127.0.0.1:${port}/v1`;
  const [{ id: model }] = (await (await fetch(`${url}/models`)).json()).data;
  const unload = async () => {
    const response = await fetch(`http://127.0.0.1:${port}/models/unload`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model }) });
    if (!response.ok) throw new Error(`the router did not unload ${model}: ${response.status}`);
    // The router answers before the model's process has ended, and announces nothing when it has.
    for (;;) {
      const [{ status }] = (await (await fetch(`${url}/models`)).json()).data;
      if (status.value === 'unloaded') return;
    }
  };
  return { url, model, unload };
}

// An engine that streams replies without ever reporting token usage (tests/support/engines/usageless-engine.ts),
// waiting `pauseMs` between the pieces of a reply. Resolves to its OpenAI base URL.
export async function startUsagelessEngine(t, pauseMs = 0) {
  const { line } = await startUntil(t, 'node', [join(ROOT, 'tests/support/engines/usageless-engine.ts'), String(pauseMs)], 'stdout', '');
  return `http://127.0.0.1:${line.trim()}/v1`;
}

// Whether a node has found out what it was going to about its models: no fingerprint is
// still being worked out, and every model its owner shares publicly has been asked whether it
// can chat. One whose license keeps it to groups, with no override, is asked only for a group.
const reachesPublic = model => model.license.sharing === 'allowed' || model.public_override;
export const settled = state => state.engines.every(engine => engine.models.every(model =>
  !model.hashing && !(model.share_requested && model.shareable && reachesPublic(model) && model.capabilities === null)));

// An engine whose one model, `model`, refuses every chat (tests/support/engines/chatless-engine.ts). Resolves to { url, model }.
export async function startChatlessEngine(t) {
  const { line } = await startUntil(t, 'node', [join(ROOT, 'tests/support/engines/chatless-engine.ts')], 'stdout', '');
  return { url: `http://127.0.0.1:${line.trim()}/v1`, model: 'reads-aloud' };
}

// An engine that answers one request at a time and drops connections that arrive meanwhile
// (tests/support/engines/one-at-a-time-engine.ts). Resolves to its OpenAI base URL.
export async function startOneAtATimeEngine(t) {
  const { line } = await startUntil(t, 'node', [join(ROOT, 'tests/support/engines/one-at-a-time-engine.ts')], 'stdout', '');
  return `http://127.0.0.1:${line.trim()}/v1`;
}

// An engine whose one model, `model`, chats once the engine has dropped one request and
// answered 503 to the next (tests/support/engines/unsteady-engine.ts). Resolves to { url, model }.
export async function startUnsteadyEngine(t) {
  const { line } = await startUntil(t, 'node', [join(ROOT, 'tests/support/engines/unsteady-engine.ts')], 'stdout', '');
  return { url: `http://127.0.0.1:${line.trim()}/v1`, model: 'warming-up' };
}

// An engine that answers only requests carrying `key` (tests/support/engines/keyed-engine.ts), or everyone when
// `key` is empty, and says nothing of its model `model` but its name, so the model's size is
// unknown, unless it is given the `file` it is to name as the one it loaded, or the `root` it lists
// its model with as radiance does. `firstPauseMs` and `piecePauseMs` slow its replies: before the
// first piece, and between pieces. `model` may be several names, separated by commas. Resolves to
// { url, model, authorizations() }, the last resolving to every distinct Authorization header
// the engine was sent, a missing one as null.
export async function startKeyedEngine(t, key, model, file = '', { firstPauseMs = 0, piecePauseMs = 0, root = '' } = {}) {
  const { line } = await startUntil(t, 'node', [join(ROOT, 'tests/support/engines/keyed-engine.ts'), key, model, file, String(firstPauseMs), String(piecePauseMs), root], 'stdout', '');
  const address = `http://127.0.0.1:${line.trim()}`;
  return { url: `${address}/v1`, model, authorizations: async () => (await fetch(`${address}/authorizations`)).json() };
}

// What the tests have a node ask for MODEL: a credit for each token written and a quarter of one
// for each read, a million per million written. At the price its own megabyte
// suggests, every request a test makes would cost one credit, and no test could tell a right
// bill from a wrong one.
export const TOKEN_PRICE = perToken(1);
export const tokenPriced = engine => ({ model_base_prices: { [engine.model]: TOKEN_PRICE } });
// The `max_price` at which a buyer pays TOKEN_PRICE, and what demand may make of it, for a
// model as small as MODEL from a provider that is alone with it: the default limit, counted
// from TOKEN_PRICE instead of from what MODEL's size suggests.
export const TOKEN_MAX_PRICE = DEFAULT_SETTINGS.max_price * TOKEN_PRICE.output / suggestedPrice(statSync(MODEL).size).output;

// The settings of a node that uses an engine and offers its model to peers, at TOKEN_PRICE: models start private.
// The fixtures declare no license, so reaching the public network takes the owner's override.
export const publicly = engine => ({ shared_models: [engine.model], public_override: [engine.model] });
export const sharing = engine => ({ engines: [engine.url], ...publicly(engine), ...tokenPriced(engine) });

// Who answered a reply (its `uswarm` object) without what changes from one reply to the next:
// which exact model answered and how fast. Those are checked for their kind here, so a test can
// compare the rest whole.
export function untimed({ model_id, first_token_ms, tokens_per_second, ...answer }) {
  assert.match(model_id, /^[0-9a-f]{64}$/);
  assert.ok(first_token_ms === null || (Number.isInteger(first_token_ms) && first_token_ms >= 0), `first_token_ms ${first_token_ms}`);
  assert.ok(tokens_per_second === null || tokens_per_second > 0, `tokens_per_second ${tokens_per_second}`);
  // What a reply cost is in credits alone: no figure of it is money.
  assert.deepEqual(Object.keys(answer).filter(key => key.startsWith('cost')), ['cost']);
  return answer;
}

// A node that announces itself nowhere and uses no iroh relay reaches no public server.
export const ALONE = { nostr_relays: [], dht_bootstrap: [], iroh_relays: [] };
// Nodes that share one engine and one relay, at a pinned price so that credit figures are exact.
// Spot checks are off: a probe is billed and receipted like any request, and one drawn at random
// after a chat would add to the figures and receipts these tests count (tests/server/economy/spot-checks.test.ts covers them).
export const pinned = relay => ({ ...ALONE, nostr_relays: [relay.url], price_floor: 1, price_ceiling: 1, spot_check_every: 0 });
export const idOf = node => node.facade.peerId;
// Resolves once the peers `node` sees offering a model are exactly `providers`.
export const offering = (node, ...providers) => stateWhen(node, state =>
  state.peers.filter(peer => peer.models.length > 0).map(peer => peer.peer_id).sort().join() === providers.map(idOf).sort().join());

// A node on its own scratch directory, listening on a free port, once it has settled. `timeouts`
// shortens the waits a node has for a peer that stays silent (`replyInactivityMs`, `countersignTimeoutMs`).
// An address nothing listens on, given to test nodes as the hub's.
export const NO_HUB = 'http://127.0.0.1:1';

export async function startNode(t, settings?, dataDir?, timeouts?) {
  // A test node asks no public server anything, so licenses are not looked up on Hugging Face,
  // and the hub's address is one that refuses at once (a test that needs a hub passes `hubUrl`, a
  // tests/support/hub-replay.ts server). It buys at the price the tests' providers ask unless a
  // test sets its own limit.
  const node = await startApp({ dataDir: dataDir ?? await scratchDir(), port: 0, settings: { license_lookup: false, max_price: TOKEN_MAX_PRICE, ...settings }, hubUrl: NO_HUB, ...timeouts });
  t.after(() => node.close());
  await stateWhen(node, settled);
  return node;
}

// A node as its owner runs it: a process of its own, started from the command line on `dataDir`
// with the environment `env`. Resolves to { url, peerId, pid, stop(), kill() }; a stopped node has
// left its peers and saved what it knows, and a killed one was given no chance to do either. Windows
// has no signal a node can catch, so there `stop()` ends the process as `kill()` does.
export async function startNodeProcess(t, dataDir, options?, env?) {
  const { line, child } = await startUntil(t, process.execPath, [join(ROOT, 'src/server/cli.ts'), '--port', '0', '--data-dir', dataDir, ...options], 'stdout', '"ready"', env);
  const { url, peer_id: peerId } = JSON.parse(line);
  return {
    url,
    peerId,
    pid: child.pid,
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
      // The state comes as unnamed events; a named one (`event: peer.connected`) is something that happened.
      if (!event.startsWith('data: ')) continue;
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
  const links = new Set<any>();
  const inbox = [];
  const swarm = await joinSwarm({
    identity,
    nostrRelays: [relay],
    dhtBootstrap: [],
    irohRelays: [],
    remembered: await RememberedPeers.open(join(await scratchDir(), 'peers.json')),
    onPeer: link => changed.emit('changed', links.add(link)),
    onMessage: (link, message) => changed.emit('changed', inbox.push(message)),
    onPathChanged: () => changed.emit('changed'),
    onPeerGone: link => changed.emit('changed', links.delete(link)),
  });
  t.after(() => swarm.leave());
  const until = async accept => {
    while (!accept()) await once(changed, 'changed');
  };
  return { identity, links, inbox, until };
}

export async function request(node, method, path, body?, headers: Record<string, string> = { 'Content-Type': 'application/json' }) {
  const response = await fetch(node.url + path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  return { status: response.status, body: await response.json() };
}

// Asks for a streamed chat. `chunks` yields each chunk as the node sends it; `signal` hangs up.
export async function openStream(node, body, signal?) {
  const response = await fetch(`${node.url}/v1/chat/completions`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...body, stream: true }), signal,
  });
  return { status: response.status, chunks: sseEvents(response.body) };
}

// Resolves with the node's state once `accept(state)` holds, checking again on every change.
export function stateWhen(node, accept): Promise<any> {
  return new Promise(resolve => {
    const check = () => {
      const state = node.facade.state();
      if (!accept(state)) return;
      node.facade.off('changed', check);
      resolve(state);
    };
    node.facade.on('changed', check);
    check();
  });
}

// The first-run notice is kept per page address, and a free port gives each launch a new one,
// so it may or may not be showing. The page decides that in the same turn in which it first
// draws the sidebar's entries, so those are what is waited for: the empty sidebar is there
// before the page has run at all.
// Once shown, the welcome is left by its own steps: Accept, then Skip on the step that slides in
// after it, and the screen is gone only once it has faded out. Each is waited for, since a check
// made while the next step is still coming in would find nothing and leave the screen over the page.
export async function acceptNotice(page: Page) {
  await page.locator('#nav button').first().waitFor();
  const screen = page.locator('#welcome-screen');
  if (!(await screen.isVisible())) return;
  await page.locator('#disclaimer-accept-btn').click();
  await page.locator('#welcome-skip-btn').click();
  await screen.waitFor({ state: 'hidden' });
}
