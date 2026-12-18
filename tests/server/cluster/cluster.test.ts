// Lending one machine's memory to a model another machine of the same owner runs: the
// pieces on their own, then real nodes, real programs and a real llama-server end to end.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { homedir } from 'node:os';
import { chmod, writeFile } from 'node:fs/promises';
import { delimiter, join } from 'node:path';
import { promisify } from 'node:util';

import { _electron as electron } from 'playwright';

import { parseMessage as parsePeerMessage } from '../../../src/shared/protocol/protocol.ts';
import { MAX_PAIRING_ATTEMPTS, Pairing } from '../../../src/server/cluster/cluster.ts';
import { findProgram } from '../../../src/server/cluster/cluster-programs.ts';
import { InvalidSettingsError, SettingsStore } from '../../../src/server/config/settings-store.ts';
import { CHAT, MODEL, MODEL_FINGERPRINT, MODEL_ID, ROOT, joinAsPeer, pushedStateWhen, request, scratchDir, startNodeProcess, startRelay } from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';
// The parser as these tests probe it: any input, and its fields read back whatever its type,
// so typed loosely on purpose. The node itself works with the typed PeerMessage.
const parseMessage = (json: string): any => parsePeerMessage(json);

const TIMEOUT_MS = 300_000;
const run = promisify(execFile);

const PEER_A = 'a'.repeat(32);
const PEER_B = 'b'.repeat(32);
const TOKEN = 'c'.repeat(64);

test('cluster messages cross the wire whole, and anything else is refused', () => {
  const parsed = message => parseMessage(JSON.stringify(message));
  for (const message of [
    { type: 'cluster', request_id: 'r1', action: 'pair', nonce: PEER_A, proof: TOKEN },
    { type: 'cluster', request_id: 'r1', action: 'start', token: TOKEN },
    { type: 'cluster', request_id: 'r1', action: 'stop' },
    { type: 'cluster_reply', request_id: 'r1', error: 'Not one of this owner\'s machines' },
    { type: 'cluster_reply', request_id: 'r1', address: '192.168.1.20:50052', memory: { total_mib: 16384, free_mib: 12000 } },
    { type: 'cluster_reply', request_id: 'r1', address: '[fe80::1]:50052', memory: null },
    { type: 'cluster_reply', request_id: 'r1', address: null, memory: null },
    { type: 'cluster_reply', request_id: 'r1', address: null, memory: null, confirm: TOKEN },
  ]) assert.deepEqual(parsed(message), message);

  for (const message of [
    { type: 'cluster', request_id: 'r1', action: 'shutdown' },
    { type: 'cluster', action: 'stop' },
    { type: 'cluster', request_id: 'r1', action: 'pair' },
    // A token too short to be guessed no faster than the link it travels on is no token.
    { type: 'cluster', request_id: 'r1', action: 'start', token: 'c'.repeat(16) },
    { type: 'cluster', request_id: 'r1', action: 'start', token: 'C'.repeat(64) },
    { type: 'cluster_reply', request_id: 'r1', error: 42 },
  ]) assert.equal(parsed(message), null, JSON.stringify(message));

  // An address that is not host:port is dropped, never passed on to be dialed.
  assert.equal(parsed({ type: 'cluster_reply', request_id: 'r1', address: 'evil.example:80/path', memory: null }).address, null);
  assert.equal(parsed({ type: 'cluster_reply', request_id: 'r1', address: '10.0.0.2:1', memory: { total_mib: -1, free_mib: 1 } }).memory, null);
});

test('cluster settings start off, accept only what is safe to act on, and hold together', async () => {
  const settings = await SettingsStore.open(join(await scratchDir(), 'settings.json'));
  const cluster = () => ['own_machines', 'cluster_helper', 'cluster_interface', 'cluster_network_trusted', 'cluster_helpers', 'cluster_model'].map(key => settings.get(key));
  assert.deepEqual(cluster(), [[], false, '', false, [], '']);

  const refusedFor = key => e => e instanceof InvalidSettingsError && Object.keys(e.errors).join() === key;
  for (const [key, bad] of [
    ['own_machines', ['not a peer id']], ['own_machines', PEER_A],
    // Every interface at once is never a choice: the owner names the one network that is trusted.
    ['cluster_interface', '0.0.0.0'], ['cluster_interface', '::'], ['cluster_interface', 'my-laptop.local'],
    ['cluster_model', 'relative/model.gguf'], ['cluster_model', 42],
    ['cluster_helper', 'yes'],
  ] as [string, unknown][]) await assert.rejects(settings.update({ [key]: bad }), refusedFor(key), `${key}: ${JSON.stringify(bad)}`);

  // Helping needs a chosen interface and the owner's word that the network is trusted.
  await assert.rejects(settings.update({ cluster_helper: true }), refusedFor('cluster_interface,cluster_network_trusted'));
  await assert.rejects(settings.update({ cluster_helper: true, cluster_interface: '192.168.1.20' }), refusedFor('cluster_network_trusted'));
  await settings.update({ cluster_helper: true, cluster_interface: '192.168.1.20', cluster_network_trusted: true });

  // Only the owner's own machines can be helpers, and a helper in use cannot be dropped from that list.
  await assert.rejects(settings.update({ cluster_helpers: [PEER_A] }), refusedFor('cluster_helpers'));
  await settings.update({ own_machines: [PEER_A, PEER_B], cluster_helpers: [PEER_A], cluster_model: '/models/big.gguf' });
  await assert.rejects(settings.update({ own_machines: [PEER_B] }), refusedFor('cluster_helpers'));
  assert.deepEqual(cluster(), [[PEER_A, PEER_B], true, '192.168.1.20', true, [PEER_A], '/models/big.gguf']);
});

test('a pairing code is single-use, expires, and closes after a few wrong guesses', () => {
  let now = 0;
  const pairing = new Pairing({ now: () => now });
  assert.equal(pairing.state(), null);
  assert.equal(pairing.accept('ABCD-EFGH'), false, 'nothing is accepted while no code is shown');

  const { code } = pairing.open();
  // Typed by hand, the code is read without regard to case, spaces or dashes.
  assert.equal(pairing.accept(code.toLowerCase().replace('-', ' ')), true);
  assert.equal(pairing.accept(code), false, 'a code pairs one machine');
  assert.equal(pairing.state(), null);

  const expiring = pairing.open();
  now = expiring.expires_at;
  assert.equal(pairing.accept(expiring.code), false, 'an expired code pairs nothing');

  const guessed = pairing.open();
  for (let i = 0; i < MAX_PAIRING_ATTEMPTS; i++) assert.equal(pairing.accept('ZZZZ-ZZZZ'), false);
  assert.equal(pairing.accept(guessed.code), false, 'too many wrong guesses close the window');

  // Codes are drawn afresh each time, from an alphabet without look-alike characters.
  const codes = new Set(Array.from({ length: 200 }, () => pairing.open().code));
  assert.equal(codes.size, 200);
  for (const each of codes) assert.match(each, /^[0-9A-HJKMNP-TV-Z]{4}-[0-9A-HJKMNP-TV-Z]{4}$/);
});

// Whether llama.cpp here can really spread a model: an rpc-server is installed and
// llama-server was built with RPC. Where it cannot, the nodes find the real programs in
// tests/support/cluster/bin first (launchers of tests/support/cluster/stand-ins/*.ts), which stand where rpc-server would and check that llama-server's
// connections reach it, and a real llama-server still serves the model, all of it at home.
async function realRpc() {
  if (!(await findProgram(['ggml-rpc-server', 'rpc-server'], { platform: process.platform, env: process.env, homeDir: homedir() }))) return false;
  const { stdout, stderr } = await run('llama-server', ['--rpc', '127.0.0.1:1', '--version']).catch(e => e);
  return !`${stdout}${stderr}`.includes('RPC not supported');
}
const REAL_RPC = await realRpc();
const NODE_ENV = REAL_RPC ? process.env : { ...process.env, PATH: [join(ROOT, 'tests/support/cluster/bin'), process.env.PATH].join(delimiter) };
// A node process that meets others only through `relay`, and asks no public server anything.
const startMachine = async (t, relay, env = NODE_ENV) => startNodeProcess(t, await scratchDir(), ['--nostr-relays', relay.url, '--dht-bootstrap', '', '--iroh-relays', '', '--no-license-lookup'], env);
const HELPING = { cluster_helper: true, cluster_interface: '127.0.0.1', cluster_network_trusted: true };
const stateOf = async node => (await request(node, 'GET', '/api/state')).body;
const meets = (node, other) => pushedStateWhen(node, state => state.peers.some(peer => peer.peer_id === other.peerId));

// Every process descended from `pid`.
async function descendants(pid) {
  // Windows has no `ps` of its own (Git's is not POSIX ps), so it is asked through CIM.
  const { stdout } = process.platform === 'win32'
    ? await run('powershell.exe', ['-NoProfile', '-Command', 'Get-CimInstance Win32_Process | ForEach-Object { "$($_.ProcessId) $($_.ParentProcessId)" }'])
    : await run('ps', ['-A', '-o', 'pid=,ppid=']);
  const children = new Map();
  for (const line of stdout.trim().split('\n')) {
    const [child, parent] = line.trim().split(/\s+/).map(Number);
    children.set(parent, [...(children.get(parent) ?? []), child]);
  }
  const found = [];
  const visit = parent => {
    for (const child of children.get(parent) ?? []) visit(found.push(child) && child);
  };
  visit(pid);
  return found;
}

function alive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    if (e.code === 'ESRCH') return false;
    throw e;
  }
}

test('two of the owner\'s machines pair by code, run one model across both, answer a chat through it, and leave no process behind', { timeout: TIMEOUT_MS, skip: await absent('llama-server', 'posix') }, async t => {
  t.diagnostic(REAL_RPC ? 'with llama.cpp\'s own rpc-server' : 'llama.cpp here was built without RPC: the stand-ins in tests/support/cluster/bin take its place');
  const relay = await startRelay(t);
  const [helper, main] = [await startMachine(t, relay), await startMachine(t, relay)];
  await Promise.all([meets(main, helper), meets(helper, main)]);

  // The code shown on one machine pairs the other, once; a wrong one pairs nothing.
  const { code } = (await request(helper, 'POST', '/api/cluster/pairing', {})).body.cluster.pairing;
  assert.equal((await request(main, 'POST', '/api/cluster/pair', { peer_id: helper.peerId, code: 'ZZZZ-ZZZZ' })).status, 403);
  const paired = await request(main, 'POST', '/api/cluster/pair', { peer_id: helper.peerId, code });
  assert.equal(paired.status, 200, JSON.stringify(paired.body));
  assert.deepEqual(paired.body.settings.own_machines, [helper.peerId]);
  const helperState = await stateOf(helper);
  assert.deepEqual([helperState.settings.own_machines, helperState.cluster.pairing], [[main.peerId], null]);

  assert.equal((await request(helper, 'PUT', '/api/settings', HELPING)).status, 200);
  assert.equal((await request(main, 'PUT', '/api/settings', { cluster_helpers: [helper.peerId], cluster_model: MODEL, cluster_network_trusted: true })).status, 200);
  const started = await request(main, 'POST', '/api/cluster/start', {});
  assert.equal(started.status, 200, JSON.stringify(started.body));
  const { engine } = started.body.cluster;
  assert.deepEqual([engine.status, engine.model, engine.helpers.map(h => h.peer_id)], ['running', MODEL, [helper.peerId]]);
  assert.ok(engine.helpers[0].memory.total_mib > 0);
  const lent = (await stateOf(helper)).cluster.helping;
  assert.deepEqual([lent.main, lent.address], [main.peerId, engine.helpers[0].address]);
  assert.ok(alive(lent.pid) && alive(engine.pid));

  // The cluster's model is a local model like any other, known by its exact file, with its helpers beside it.
  const listed = await pushedStateWhen(main, state => state.engines.some(e => e.url === engine.url && e.models.some(model => model.fingerprint)));
  const clusterEngine = listed.engines.find(e => e.url === engine.url);
  assert.deepEqual(clusterEngine.cluster.helpers.map(h => h.peer_id), [helper.peerId]);
  assert.deepEqual(clusterEngine.models.map(model => [model.model_id, model.fingerprint]), [[MODEL_ID, MODEL_FINGERPRINT]]);
  const reply = await request(main, 'POST', '/v1/chat/completions', { ...CHAT, model: MODEL_ID, mode: 'local' });
  assert.equal(reply.status, 200, JSON.stringify(reply.body));
  assert.ok(reply.body.usage.completion_tokens > 0);

  // Stopping the cluster stops llama-server here and rpc-server on the helper, and the model is gone from the list.
  const stopped = await request(main, 'POST', '/api/cluster/stop', {});
  assert.equal(stopped.body.cluster.engine.status, 'stopped');
  assert.equal((await stateOf(helper)).cluster.helping, null);
  assert.ok(!alive(lent.pid) && !alive(engine.pid));
  await pushedStateWhen(main, state => !state.engines.some(e => e.url === engine.url));

  // Started again, every program either node ran ends with the nodes.
  assert.equal((await request(main, 'POST', '/api/cluster/start', {})).status, 200);
  const programs = [...await descendants(main.pid), ...await descendants(helper.pid)];
  assert.ok(programs.length >= 2, `${programs.length} programs`);
  await main.stop();
  await helper.stop();
  assert.deepEqual(programs.filter(alive), []);
});

// Two of the owner's machines connected and paired, the first set to help the second run MODEL.
async function pairedMachines(t, mainEnv) {
  const relay = await startRelay(t);
  const [helper, main] = [await startMachine(t, relay), await startMachine(t, relay, mainEnv)];
  await Promise.all([meets(main, helper), meets(helper, main)]);
  const { code } = (await request(helper, 'POST', '/api/cluster/pairing', {})).body.cluster.pairing;
  assert.equal((await request(main, 'POST', '/api/cluster/pair', { peer_id: helper.peerId, code })).status, 200);
  assert.equal((await request(helper, 'PUT', '/api/settings', HELPING)).status, 200);
  assert.equal((await request(main, 'PUT', '/api/settings', { cluster_helpers: [helper.peerId], cluster_model: MODEL, cluster_network_trusted: true })).status, 200);
  return { helper, main };
}

test('a cluster stopped while llama-server is still loading gives up at once, and releases its helper', { timeout: TIMEOUT_MS, skip: await absent('llama-server', 'posix') }, async t => {
  // A real program by llama-server's name that never says it is ready, as one loading a very large model would not for a long time.
  const slow = await scratchDir();
  await writeFile(join(slow, 'llama-server'), '#!/bin/sh\nexec sleep 600\n');
  await chmod(join(slow, 'llama-server'), 0o755);
  const { helper, main } = await pairedMachines(t, { ...NODE_ENV, PATH: [slow, NODE_ENV.PATH].join(delimiter) });

  const starting = request(main, 'POST', '/api/cluster/start', {});
  const loading = await pushedStateWhen(main, state => state.cluster.engine.pid !== null);
  assert.equal(loading.cluster.engine.status, 'starting');
  assert.ok((await stateOf(helper)).cluster.helping);
  const stopped = await request(main, 'POST', '/api/cluster/stop', {});
  assert.equal(stopped.body.cluster.engine.status, 'stopped');
  assert.equal((await starting).status, 409);
  assert.equal((await stateOf(helper)).cluster.helping, null);
  assert.ok(!alive(loading.cluster.engine.pid));
  assert.deepEqual([...await descendants(main.pid), ...await descendants(helper.pid)], []);
});

test('a peer that is not one of the owner\'s machines is refused, cannot pair without the code, and starts nothing', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  const helper = await startMachine(t, relay);
  assert.equal((await request(helper, 'PUT', '/api/settings', HELPING)).status, 200);
  const stranger = await joinAsPeer(t, relay.url);
  await stranger.until(() => [...stranger.links as Set<any>].some(link => link.remotePeerId === helper.peerId));
  const link = [...stranger.links as Set<any>].find(each => each.remotePeerId === helper.peerId);
  const answer = async message => {
    link.send({ type: 'cluster', ...message });
    await stranger.until(() => stranger.inbox.some(m => m.type === 'cluster_reply' && m.request_id === message.request_id));
    return stranger.inbox.find(m => m.type === 'cluster_reply' && m.request_id === message.request_id);
  };

  const refused = await answer({ request_id: 'start', action: 'start', token: randomBytes(32).toString('hex') });
  assert.match(refused.error, /paired/);
  // Nor does a proof it guesses pair it, whether or not a code is being shown.
  assert.match((await answer({ request_id: 'guess', action: 'pair', nonce: randomBytes(16).toString('hex'), proof: randomBytes(32).toString('hex') })).error, /code/);
  await request(helper, 'POST', '/api/cluster/pairing', {});
  assert.match((await answer({ request_id: 'guess-again', action: 'pair', nonce: randomBytes(16).toString('hex'), proof: randomBytes(32).toString('hex') })).error, /code/);
  assert.match((await answer({ request_id: 'start-again', action: 'start', token: randomBytes(32).toString('hex') })).error, /paired/);

  const state = await stateOf(helper);
  assert.deepEqual([state.settings.own_machines, state.cluster.helping], [[], null]);
  assert.deepEqual(await descendants(helper.pid), []);
});

// The page of a node, in an Electron window, opened on Settings, Cluster.
async function openClusterSettings(t, node) {
  const app = await electron.launch({ args: [join(ROOT, 'tests/support/page-window.ts'), node.url] });
  t.after(() => app.close());
  const page = await app.firstWindow();
  await page.locator('#disclaimer-accept-btn').click();
  const skip = page.locator('#welcome-skip-btn');
  if (await skip.isVisible()) await skip.click();
  await page.locator('#nav [data-view="swarms"]').click();
  await page.locator('#swarms-tb-connect').click();
  await page.locator('#nav [data-view="pool"]').click();
  await page.locator('#pool-tabs [data-pool-tab="advanced"]').click();
  await page.locator('#legacy-rpc-details > summary').click();
  return page;
}

// Resolves once the node has answered the request to `path` that `action` sends. `action` is a
// function, called only once the wait is in place, so a fast answer is never missed.
async function answered(page, path, action: () => Promise<unknown>) {
  const response = page.waitForResponse(response => new URL(response.url()).pathname === path);
  await action();
  await response;
}

test('the owner pairs two machines, lends one, and starts and stops the cluster from the page', { timeout: TIMEOUT_MS, skip: await absent('llama-server', 'posix') }, async t => {
  const relay = await startRelay(t);
  const [helper, main] = [await startMachine(t, relay), await startMachine(t, relay)];
  await Promise.all([meets(main, helper), meets(helper, main)]);
  const [helperPage, mainPage] = [await openClusterSettings(t, helper), await openClusterSettings(t, main)];

  // Helping is refused until an interface is chosen and the network is vouched for, and then taken.
  // A click, not check(): the refused tick is taken back, which check() would report as a failure.
  await answered(helperPage, '/api/settings', () => helperPage.locator('#c-cluster_helper').click());
  assert.equal((await stateOf(helper)).settings.cluster_helper, false);
  await helperPage.locator('#c-cluster_helper:not(:checked)').waitFor();
  await answered(helperPage, '/api/settings', () => helperPage.locator('#c-cluster_network_trusted').check());
  await answered(helperPage, '/api/settings', () => helperPage.locator('#c-cluster_interface').selectOption('127.0.0.1'));
  await answered(helperPage, '/api/settings', () => helperPage.locator('#c-cluster_helper').check());
  const { settings } = await stateOf(helper);
  assert.deepEqual([settings.cluster_helper, settings.cluster_interface, settings.cluster_network_trusted], [true, '127.0.0.1', true]);

  // The code one page shows pairs the machine the other page names (under Swarms → My Devices).
  await helperPage.locator('#nav [data-view="swarms"]').click();
  await mainPage.locator('#nav [data-view="swarms"]').click();
  await answered(helperPage, '/api/cluster/pairing', () => helperPage.locator('#cluster-show-code').click());
  const { code } = (await stateOf(helper)).cluster.pairing;
  await mainPage.locator('#cluster-pair-peer').selectOption(helper.peerId);
  await mainPage.locator('#cluster-pair-code').fill(code.toLowerCase());
  await answered(mainPage, '/api/cluster/pair', () => mainPage.locator('#cluster-pair-code').press('Enter'));
  assert.deepEqual([(await stateOf(main)).settings.own_machines, (await stateOf(helper)).settings.own_machines], [[helper.peerId], [main.peerId]]);
  await mainPage.locator('#nav [data-view="pool"]').click();

  await answered(mainPage, '/api/settings', () => mainPage.locator('#c-cluster_network_trusted').check());
  await answered(mainPage, '/api/settings', () => mainPage.locator(`[data-cluster-helper="${helper.peerId}"]`).check());
  await mainPage.route('**/api/dialog/pick', route => route.fulfill({
    status: 200,
    contentType: 'application/json',
    body: JSON.stringify({ path: MODEL, canceled: false }),
  }));
  await answered(mainPage, '/api/settings', () => mainPage.locator('[data-pick-target="c-cluster_model"]').click());
  await answered(mainPage, '/api/cluster/start', () => mainPage.locator('#cluster-start').click());
  const running = (await stateOf(main)).cluster.engine;
  assert.deepEqual([running.status, running.helpers.map(h => h.peer_id)], ['running', [helper.peerId]]);
  assert.equal((await stateOf(helper)).cluster.helping.main, main.peerId);
  // Choosing engines while the cluster runs never saves the cluster's own engine as one of them.
  await pushedStateWhen(main, state => state.engines.some(engine => engine.url === running.url));
  const added = 'http://127.0.0.1:9/v1';
  await mainPage.locator('#nav [data-view="settings"]').click();
  const engTab = mainPage.locator('#settings-tabs [data-section="engines"]');
  if (await engTab.isVisible()) await engTab.click();
  else await mainPage.locator('#settings-tabs [data-section="general"]').click();
  await mainPage.locator('#engine-address').fill(added);
  await answered(mainPage, '/api/settings', () => mainPage.locator('#engine-add').click());
  assert.deepEqual((await stateOf(main)).settings.engines, [added]);

  await mainPage.locator('#nav [data-view="pool"]').click();
  await answered(mainPage, '/api/cluster/stop', () => mainPage.locator('#cluster-stop').click());
  assert.equal((await stateOf(main)).cluster.engine.status, 'stopped');
  assert.equal((await stateOf(helper)).cluster.helping, null);
  assert.ok(!alive(running.pid));
});
