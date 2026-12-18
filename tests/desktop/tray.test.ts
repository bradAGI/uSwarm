// The desktop app outside its window (src/desktop/menus/app-menus.ts, src/desktop/main.ts and
// src/desktop/system/desktop-notifications.ts), driven in the real Electron app: the tray's
// commands, chosen from the application menu that carries the same items, open the view they
// name and copy the node's peer id; and a peer connecting makes a desktop notification only while
// the owner's `desktop_notifications` setting is on.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { _electron as electron } from 'playwright';

import { acceptNotice, ALONE, idOf, pushedStateWhen, request, ROOT, scratchDir, startNode, startRelay } from '../support/helpers.ts';

const TIMEOUT_MS = 120_000;
// Port 0: a free port, so the test never collides with a desktop app that is already open.
// The app's windows open behind the owner's work without taking the focus while the suite runs.
const APP_ENV = { ...process.env, USWARM_PORT: '0', USWARM_IN_BACKGROUND: '1' };

// Starts the app on a profile that holds `settings`, stored before first launch so the app never
// reaches for the public relays. Resolves to the app, its page and the node inside it.
async function launchApp(t, settings) {
  const profile = await scratchDir();
  await writeFile(join(profile, 'settings.json'), JSON.stringify(settings));
  let app: Awaited<ReturnType<typeof electron.launch>>;
  for (let attempt = 0; attempt < 4; attempt++) {
    try {
      app = await electron.launch({ args: [ROOT, `--user-data-dir=${profile}`], env: APP_ENV });
      break;
    } catch (e: any) {
      if (e?.code !== 'ETXTBSY' || attempt === 3) throw e;
      await new Promise(r => setTimeout(r, 250 * (attempt + 1)));
    }
  }
  t.after(() => app.close());
  const page = await app.firstWindow();
  return { app, page, node: { url: new URL(page.url()).origin } };
}

// Chooses a command from the application menu, which carries the same items as the tray menu.
const choose = (app, id) => app.evaluate(({ Menu }, itemId) => Menu.getApplicationMenu().getMenuItemById(itemId).click(), id);
// The ids of the views the page shows: exactly one at a time.
const visibleViews = page => page.evaluate(() => [...document.querySelectorAll<HTMLElement>('.view')].filter(view => !view.hidden).map(view => view.id));

// Resolves once the page shows `view` alone, after the window was given the route `hash`.
async function showing(page, hash: string, view: string) {
  await page.waitForURL(url => url.hash === hash);
  await page.waitForFunction(id => {
    const shown = [...document.querySelectorAll<HTMLElement>('.view')].filter(element => !element.hidden);
    return shown.length === 1 && shown[0].id === id;
  }, view);
}

test('Open Chat and Open Settings show that view alone, and Copy my peer ID puts exactly the node\'s peer id on the clipboard', { timeout: TIMEOUT_MS }, async t => {
  const { app, page, node } = await launchApp(t, { ...ALONE, auto_update: false });
  await acceptNotice(page);
  // Away from both views first, so that each command is seen to change the view.
  await page.locator('#nav button[data-view="swarms"]').click();
  await page.locator('button[data-net-view="peers"]').click();
  assert.deepEqual(await visibleViews(page), ['view-peers']);

  await choose(app, 'open-settings');
  await showing(page, '#settings', 'view-settings');
  assert.equal(await page.locator('#view-title').textContent(), 'Settings');

  await choose(app, 'open-chat');
  await showing(page, '#chat', 'view-chat');
  assert.equal(await page.locator('#view-title').textContent(), 'Chat');
  assert.deepEqual(await visibleViews(page), ['view-chat']);

  const { peer_id: peerId } = (await request(node, 'GET', '/api/state')).body;
  assert.match(peerId, /^[0-9a-f]{32}$/);
  const previous = await app.evaluate(({ clipboard }) => clipboard.readText());
  t.after(() => app.evaluate(({ clipboard }, text) => clipboard.writeText(text), previous).catch(() => {}));
  await app.evaluate(({ clipboard }) => clipboard.writeText('not the peer id'));
  await choose(app, 'copy-peer-id');
  assert.equal(await app.evaluate(({ clipboard }) => clipboard.readText()), peerId);
});

// Records, in the app's main process, every desktop notification shown (its title and body; the
// system is not shown them), and each run of the notifier's timer (`show` in
// desktop-notifications.ts, which it sets three seconds after an event) so that a test can tell
// when the events before a moment have been dealt with.
const watchNotifications = app => app.evaluate(({ Notification }) => {
  const watch = globalThis as any;
  watch.shownNotes = [];
  watch.notifierRuns = [];
  Notification.isSupported = () => true;
  Notification.prototype.show = function () {
    watch.shownNotes.push({ title: this.title, body: this.body });
  };
  const setTimer = globalThis.setTimeout;
  globalThis.setTimeout = Object.assign((callback, ms, ...rest) => {
    if (typeof callback !== 'function' || callback.name !== 'show') return setTimer(callback, ms, ...rest);
    return setTimer((...args) => {
      callback(...args);
      for (const ran of watch.notifierRuns.splice(0)) ran();
    }, ms, ...rest);
  }, setTimer);
});

// Resolves once the notifier has run after this moment, and so has dealt with every event before
// it. A change of the nickname makes the node report a change, which sets the notifier's timer if
// none is waiting; one set before the watch began is not seen, so the change is made again if no
// run is seen within a few seconds.
async function notifierRan(app, node) {
  for (let kick = 0; ; kick++) {
    const ran = app.evaluate(() => new Promise(resolve => {
      (globalThis as any).notifierRuns.push(() => resolve(true));
      setTimeout(() => resolve(false), 5_000);
    }));
    assert.equal((await request(node, 'PUT', '/api/settings', { nickname: `desk-${kick}` })).status, 200);
    if (await ran) return;
  }
}

const shownNotes = app => app.evaluate(() => (globalThis as any).shownNotes);

test('with desktop notifications off a peer connecting makes no notification, and once they are on the next peer makes exactly one', { timeout: TIMEOUT_MS }, async t => {
  const relay = await startRelay(t);
  const network = { ...ALONE, nostr_relays: [relay.url], public_network: true };
  const { app, page, node } = await launchApp(t, { ...network, auto_update: false });
  await acceptNotice(page);
  await watchNotifications(app);
  assert.equal((await request(node, 'GET', '/api/state')).body.settings.desktop_notifications, false);

  const first = await startNode(t, network);
  await pushedStateWhen(node, state => state.peers.some(peer => peer.peer_id === idOf(first)));
  await notifierRan(app, node);
  assert.deepEqual(await shownNotes(app), []);

  assert.equal((await request(node, 'PUT', '/api/settings', { desktop_notifications: true })).status, 200);
  const second = await startNode(t, network);
  await pushedStateWhen(node, state => state.peers.some(peer => peer.peer_id === idOf(second)));
  await notifierRan(app, node);
  // The peer that connected while they were off is not told now: only the second, by its short id.
  assert.deepEqual(await shownNotes(app), [{ title: 'Peer connected', body: idOf(second).slice(0, 8) }]);
});
