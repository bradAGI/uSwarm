import { test } from 'node:test';
import assert from 'node:assert/strict';
import { atLeast, controlTokenCheck, nodeVersionCheck, stateChecks } from '../../../../src/server/cli/commands/doctor-command.ts';
import { APP_VERSION } from '../../../../src/server/system/app-version.ts';
import { runCommand, withFakeNode } from '../../../support/fake-node.ts';

const HEALTHY = {
  version: APP_VERSION,
  settings: { nickname: 'kim', public_network: true, nostr_relays: ['wss://relay.example'], dht_bootstrap: [], iroh_relays: [], privacy_relay_only: false },
  engines: [{ url: 'http://localhost:11434/v1', error: null, models: [{ name: 'qwen3:8b' }] }],
};

const byName = (checks, name) => checks.find(c => c.name === name);

test('Node.js older than 22.18 fails', () => {
  assert.ok(atLeast('22.18.0', '22.18.0'));
  assert.ok(atLeast('v24.1.0', '22.18.0'));
  assert.ok(!atLeast('22.17.9', '22.18.0'));
  assert.equal(nodeVersionCheck('22.18.0').status, 'ok');
  assert.equal(nodeVersionCheck('20.11.1').status, 'fail');
  assert.match(nodeVersionCheck('20.11.1').advice, /22\.18\.0 or newer/);
});

test('the state\'s checks: engines, discovery, privacy and version', () => {
  assert.deepEqual(stateChecks(HEALTHY).map(c => c.status), ['ok', 'ok', 'ok', 'ok']);
  assert.equal(byName(stateChecks({ ...HEALTHY, engines: [] }), 'Engines').status, 'warn');
  assert.equal(byName(stateChecks({ ...HEALTHY, engines: [{ url: 'http://x', error: 'connection refused' }] }), 'Engines').status, 'fail');
  assert.equal(byName(stateChecks({ ...HEALTHY, engines: [...HEALTHY.engines, { url: 'http://x', error: 'timed out' }] }), 'Engines').status, 'warn');
  const unreachable = { ...HEALTHY.settings, nostr_relays: [], dht_bootstrap: [], iroh_relays: [] };
  assert.equal(byName(stateChecks({ ...HEALTHY, settings: unreachable }), 'Discovery').status, 'warn');
  assert.equal(byName(stateChecks({ ...HEALTHY, settings: { ...unreachable, public_network: false } }), 'Discovery').status, 'ok');
  assert.match(byName(stateChecks({ ...HEALTHY, settings: { ...HEALTHY.settings, privacy_relay_only: true } }), 'Privacy').detail, /relay-only/);
  const old = byName(stateChecks({ ...HEALTHY, version: '0.1.0' }), 'Version');
  assert.equal(old.status, 'warn');
  assert.match(old.detail, new RegExp(`runs 0\\.1\\.0, this command is ${APP_VERSION.replace(/\./g, '\\.')}`));
});

test('doctor prints ok, warn and fail lines with advice, and exits with 1 only when a check fails', async () => {
  let state: any = { ...HEALTHY, engines: [] };
  await withFakeNode(({ url }) => (url === '/api/state' ? { body: state } : undefined), async url => {
    const warned = await runCommand(['doctor', '--url', url]);
    assert.equal(warned.code, 0);
    assert.match(warned.out, /^ok\s+Node\.js\s+\d+\.\d+\.\d+$/m);
    assert.match(warned.out, /^ok\s+Control token\s+not needed on this machine$/m);
    assert.match(warned.out, /^ok\s+Port\s+127\.0\.0\.1:\d+ accepts connections$/m);
    assert.match(warned.out, /^ok\s+Node\s+kim answers at/m);
    assert.match(warned.out, /^warn\s+Engines\s+none: this node can only ask its peers$/m);
    assert.match(warned.out, /^\s+→ Add one: uswarm start --engine/m);
    assert.match(warned.out, /1 to look at$/m);

    state = { ...HEALTHY, engines: [{ url: 'http://localhost:8080/v1', error: 'connection refused', models: [] }] };
    const failed = await runCommand(['doctor', '--url', url]);
    assert.equal(failed.code, 1);
    assert.match(failed.out, /^fail\s+Engines\s+none of 1 answers: http:\/\/localhost:8080\/v1 \(connection refused\)$/m);
    assert.match(failed.out, /1 failed$/m);

    const json = JSON.parse((await runCommand(['doctor', '--url', url, '--json'])).out);
    assert.equal(json.ok, false);
    assert.deepEqual(json.checks.map(c => c.name), ['Node.js', 'Control token', 'Port', 'Node', 'Engines', 'Discovery', 'Privacy', 'Version']);
  });
});

test('doctor fails a closed port, and a node elsewhere without its control token', async () => {
  const closed = await runCommand(['doctor', '--url', 'http://127.0.0.1:1']);
  assert.equal(closed.code, 1);
  assert.match(closed.out, /^fail\s+Port\s+nothing accepts connections at 127\.0\.0\.1:1/m);
  assert.doesNotMatch(closed.out, /Engines/, 'what needs the node is left out');

  assert.equal(controlTokenCheck('192.0.2.1', {}).status, 'fail');
  assert.match(controlTokenCheck('192.0.2.1', {}).advice, /USWARM_CONTROL_TOKEN/);
  assert.equal(controlTokenCheck('192.0.2.1', { USWARM_CONTROL_TOKEN: 't' }).status, 'ok');
  assert.equal(controlTokenCheck('localhost', {}).status, 'ok');
});
