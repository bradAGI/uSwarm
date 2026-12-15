// The rules that decide whether peers are served, given what a desktop app reports about its machine.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { join } from 'node:path';

import { InvalidSettingsError, SettingsStore } from '../../../src/server/config/settings-store.ts';
import { SHARING, SharingGate } from '../../../src/server/network/sharing-gate.ts';
import { request, scratchDir, startNode } from '../../support/helpers.ts';

const SECONDS_PER_MINUTE = 60;

// A gate over real stored settings. `machine` holds what the shell would report, and can be
// changed between questions; without it the gate belongs to a node that runs on its own.
async function gateFor(t, settings, machine?) {
  const store = await SettingsStore.open(join(await scratchDir(), 'settings.json'));
  await store.update(settings);
  const gate = new SharingGate(store, machine && { idleSeconds: () => machine.idleSeconds, onBattery: () => machine.onBattery });
  t.after(() => gate.stop());
  const changes = [];
  gate.on('changed', () => changes.push(gate.state()));
  return { gate, store, changes };
}

test('with the idle rule on, peers are admitted exactly from the threshold on', async t => {
  for (const idle_minutes of [0, 1, 10, 90]) {
    const machine = { idleSeconds: 0, onBattery: false };
    const { gate } = await gateFor(t, { share_when_idle: true, idle_minutes }, machine);
    const threshold = idle_minutes * SECONDS_PER_MINUTE;
    for (const idleSeconds of [0, threshold - 1, threshold, threshold + 1, Infinity]) {
      machine.idleSeconds = idleSeconds;
      assert.equal(gate.admits(), idleSeconds >= threshold, `${idleSeconds}s idle, ${idle_minutes} min asked`);
      assert.equal(gate.state().status, idleSeconds >= threshold ? SHARING.ACTIVE : SHARING.WAITING_FOR_IDLE);
    }
  }
});

test('the power rule holds peers off on battery whatever the idle time, and each rule applies only when it is on', async t => {
  const machine = { idleSeconds: 0, onBattery: true };
  const off = await gateFor(t, { idle_minutes: 10 }, machine);
  assert.equal(off.gate.admits(), true);

  const { gate } = await gateFor(t, { share_on_ac_only: true, share_when_idle: true, idle_minutes: 10 }, machine);
  machine.idleSeconds = Infinity;
  assert.deepEqual([gate.admits(), gate.state().status], [false, SHARING.WAITING_FOR_POWER]);
  machine.onBattery = false;
  assert.deepEqual([gate.admits(), gate.state().status], [true, SHARING.ACTIVE]);
  machine.idleSeconds = 0;
  assert.deepEqual([gate.admits(), gate.state().status], [false, SHARING.WAITING_FOR_IDLE]);
});

test('the owner\'s switch outranks the rules until it is switched back, and says so each time', async t => {
  const machine = { idleSeconds: 0, onBattery: false };
  const { gate, store, changes } = await gateFor(t, { share_when_idle: true, idle_minutes: 10 }, machine);
  // Held off by the rule, the switch shares anyway, and the machine no longer matters.
  gate.toggle();
  assert.deepEqual([gate.admits(), gate.state()], [true, { status: SHARING.ACTIVE, override: SHARING.ACTIVE }]);
  gate.toggle();
  assert.deepEqual([gate.admits(), gate.state()], [false, { status: SHARING.WAITING_FOR_IDLE, override: null }]);
  // Allowed by the rule, the switch pauses, and stays paused however long the owner is away.
  machine.idleSeconds = Infinity;
  assert.equal(gate.admits(), true);
  gate.toggle();
  assert.deepEqual([gate.admits(), gate.state()], [false, { status: SHARING.PAUSED, override: SHARING.PAUSED }]);
  gate.toggle();
  assert.deepEqual(gate.state(), { status: SHARING.ACTIVE, override: null });
  assert.deepEqual(changes.map(change => change.status),
    [SHARING.ACTIVE, SHARING.WAITING_FOR_IDLE, SHARING.ACTIVE, SHARING.PAUSED, SHARING.ACTIVE]);

  // Sharing against the rules ends with the rules, so the next switch pauses.
  machine.idleSeconds = 0;
  gate.refresh();
  gate.toggle();
  assert.equal(gate.state().override, SHARING.ACTIVE);
  await store.update({ share_when_idle: false });
  gate.refresh();
  assert.deepEqual(gate.state(), { status: SHARING.ACTIVE, override: null });
  gate.toggle();
  assert.equal(gate.state().status, SHARING.PAUSED);
});

test('a node on its own ignores the rules it cannot follow, and can still be paused', async t => {
  const { gate } = await gateFor(t, { share_when_idle: true, share_on_ac_only: true, idle_minutes: 10 });
  assert.equal(gate.admits(), true);
  gate.toggle();
  assert.deepEqual([gate.admits(), gate.state().status], [false, SHARING.PAUSED]);
});

test('the settings behind the rules accept only what the rules can use', async () => {
  const store = await SettingsStore.open(join(await scratchDir(), 'settings.json'));
  for (const patch of [{ idle_minutes: -1 }, { idle_minutes: 1.5 }, { share_when_idle: 'yes' }, { share_on_ac_only: 1 }, { start_at_login: null }, { auto_update: 0 }]) {
    await assert.rejects(store.update(patch), InvalidSettingsError, JSON.stringify(patch));
  }
  assert.deepEqual(
    [store.get('share_when_idle'), store.get('share_on_ac_only'), store.get('start_at_login'), store.get('auto_update')],
    [false, false, false, false],
  );
});

test('a node started on its own tells the page it has no shell, shares, and stores the desktop settings without acting on them', async t => {
  const node = await startNode(t, { nostr_relays: [], dht_bootstrap: [], iroh_relays: [] });
  const { body } = await request(node, 'PUT', '/api/settings', { start_at_login: true, share_when_idle: true, idle_minutes: 5 });
  assert.equal(body.shell, null);
  assert.deepEqual(body.sharing, { status: SHARING.ACTIVE, override: null });
  assert.deepEqual([body.settings.start_at_login, body.settings.share_when_idle, body.settings.idle_minutes], [true, true, 5]);
});
