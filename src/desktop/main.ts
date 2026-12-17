// Desktop shell: runs a node inside the app, shows its page in a window, and keeps the node
// running from the menu bar or tray while no window is open.
//
// This file is the composition root: it only puts the parts together, in the order they must start.
//   lifecycle/   environment.ts (paths, port, launch options), process-setup.ts (stdio guard,
//                renderer switches, data folder; before the app is ready), shutdown.ts (the one
//                way out, closing the node first)
//   window/      main-window.ts (the window), window-security.ts (what it may do)
//   system/      external-links.ts (uswarm: links), shell-bridge.ts (what the node
//                may ask of the desktop), desktop-notifications.ts and event-notices.ts
//                (notifications for what the node does, when the owner turned them on)
//   menus/       app-menus.ts (tray and application menu), tray-status.ts (its activity line)
//   updates/     app-updates.ts (the app's own updates), mac-updater.ts
//
// No top-level await here: Playwright's Electron loader deadlocks on it.

import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { app, clipboard, powerMonitor, powerSaveBlocker, shell } from 'electron';

import { startApp } from '../server/app.ts';
import { APP_USER_MODEL_ID, ICON, IN_BACKGROUND, PORT, POWER_EVENTS, startsHidden } from './lifecycle/environment.ts';
import { guardBrokenStdio, moveEarlierDataFolder, keepRendererAwake } from './lifecycle/process-setup.ts';
import { Shutdown } from './lifecycle/shutdown.ts';
import { createAppMenus } from './menus/app-menus.ts';
import { ExternalLinks, extractProtocolUrl, registerProtocolClient } from './system/external-links.ts';
import { notifyNodeEvents } from './system/desktop-notifications.ts';
import { createShellBridge } from './system/shell-bridge.ts';
import { AppUpdates } from './updates/app-updates.ts';
import { MainWindow } from './window/main-window.ts';
import { log } from '../server/core/logger.ts';

// Where Help › Documentation and the About panel point: the project's front page.
const DOCS_URL = 'https://github.com/bradAGI/uswarm#readme';

guardBrokenStdio();
keepRendererAwake(app);
moveEarlierDataFolder(app);
// Before any window: Windows groups the taskbar button and names the notifications by it. The
// app's own id resolves to its icon only through the shortcut its installer makes; run from source
// there is none, and Windows would draw a blank icon, so the window keeps Electron's id and shows
// its own icon.
if (process.platform === 'win32') app.setAppUserModelId(app.isPackaged ? APP_USER_MODEL_ID : process.execPath);

// Listening from the start: macOS sends the link that launched the app before it is ready.
const links = new ExternalLinks(process.argv);
app.on('open-url', (event, url) => {
  event.preventDefault();
  links.dispatch(url);
});

// Kept for the life of the app: a tray whose object is collected disappears.
let tray = null;

async function run() {
  await app.whenReady();
  const appNapBlockerId = powerSaveBlocker.start('prevent-app-suspension');
  const mainWindow = new MainWindow({ icon: ICON, inBackground: IN_BACKGROUND });
  let openWindow = (_route?: string) => {};
  let shutdown = null;
  const updates = new AppUpdates({ onNotifyClick: () => openWindow() });

  const dataDir = app.getPath('userData');
  // Brand-new desktop profiles start local-first (no Nostr/DHT or Hugging Face calls until the
  // user opts in during Welcome or Settings). Atomic 'wx' leaves existing profiles untouched.
  try {
    mkdirSync(dataDir, { recursive: true });
    writeFileSync(
      join(dataDir, 'settings.json'),
      JSON.stringify({ public_network: false, license_lookup: false }, null, 2),
      { flag: 'wx', mode: 0o600 },
    );
  } catch (e: any) {
    if (e?.code !== 'EEXIST') log.warn('[desktop] could not write initial local-first settings:', e?.message ?? e);
  }

  const node = await startApp({
    dataDir,
    port: PORT,
    shell: createShellBridge({
      updates,
      mainWindow,
      checkForUpdates: () => updates.check(),
      installUpdate: () => shutdown?.installUpdate(),
    }),
  });
  const { facade } = node;
  // Each is one of powerMonitor's events; its typings take one event name per overload, not a union.
  for (const event of POWER_EVENTS) powerMonitor.on(event as any, () => facade.shellChanged());
  updates.on('changed', () => facade.shellChanged());

  shutdown = new Shutdown({ node, updates, mainWindow, appNapBlockerId });
  openWindow = (route = '') => mainWindow.show(node.url, route);

  registerProtocolClient(app);
  links.handleWith(url => {
    try {
      facade.receiveExternalLink(url);
    } catch (err) {
      log.warn('[desktop] ignored external link:', err.message);
    }
    openWindow();
  });

  app.setAboutPanelOptions({ applicationName: 'µSwarm', applicationVersion: app.getVersion(), website: DOCS_URL, iconPath: ICON });
  tray = createAppMenus(facade, {
    openWindow: () => openWindow(),
    openChat: () => openWindow('chat'),
    openSettings: () => openWindow('settings'),
    copyPeerId: () => clipboard.writeText(facade.state().peer_id),
    toggleSharing: () => facade.toggleSharing(),
    checkForUpdates: () => updates.check(),
    restartToUpdate: () => shutdown.installUpdate(),
    quit: () => app.quit(),
    openDocs: () => shell.openExternal(DOCS_URL),
    showShortcuts: () => openWindow('shortcuts'),
    showAbout: () => app.showAboutPanel(),
  });
  notifyNodeEvents(facade, { icon: ICON, onClick: () => openWindow() });
  // A packaged app carries its icon; run from source, macOS would show Electron's.
  if (process.platform === 'darwin' && IN_BACKGROUND) app.setActivationPolicy('accessory');
  else if (process.platform === 'darwin' && !app.isPackaged) app.dock.setIcon(ICON);
  app.on('activate', () => openWindow());
  app.on('second-instance', (_event, argv) => {
    const url = extractProtocolUrl(argv);
    if (url) links.dispatch(url);
    else openWindow();
  });
  if (!startsHidden(app)) openWindow();
  updates.startSchedule(() => facade.state().settings.auto_update);
  if (facade.state().settings.auto_update) updates.check();
}

// One node per profile: a second launch hands over to the first, which shows its window.
if (app.requestSingleInstanceLock()) {
  run().catch(e => {
    log.error(e);
    app.exit(1);
  });
} else {
  app.quit();
}
