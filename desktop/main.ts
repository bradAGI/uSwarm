// Desktop shell: runs a node inside the app, shows its page in a window, and keeps the node
// running from the menu bar or tray while no window is open.
//
// This file is the composition root: it only puts the parts together, in the order they must start.
//   lifecycle/   environment.js (paths, port, launch options), process-setup.js (stdio guard,
//                renderer switches, data folder; before the app is ready), shutdown.js (the one
//                way out, closing the node first)
//   window/      main-window.js (the window), window-security.js (what it may do)
//   system/      external-links.js (magnet: and uswarm: links), shell-bridge.js (what the node
//                may ask of the desktop)
//   menus/       app-menus.js (tray and application menu)
//   updates/     app-updates.js (the app's own updates), mac-updater.js
//
// No top-level await here: Playwright's Electron loader deadlocks on it.

import { app, powerMonitor, powerSaveBlocker } from 'electron';

import { startApp } from '../server/app.ts';
import { APP_ROOT, ICON, IN_BACKGROUND, PORT, POWER_EVENTS, startsHidden } from './lifecycle/environment.ts';
import { guardBrokenStdio, keepLegacyDataFolder, keepRendererAwake } from './lifecycle/process-setup.ts';
import { Shutdown } from './lifecycle/shutdown.ts';
import { createAppMenus } from './menus/app-menus.ts';
import { ExternalLinks, extractProtocolUrl, registerProtocolClient } from './system/external-links.ts';
import { createShellBridge } from './system/shell-bridge.ts';
import { AppUpdates } from './updates/app-updates.ts';
import { MainWindow } from './window/main-window.ts';

guardBrokenStdio();
keepRendererAwake(app);
keepLegacyDataFolder(app);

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
  let openWindow = () => {};
  let shutdown = null;
  const updates = new AppUpdates({ onNotifyClick: () => openWindow() });

  const node = await startApp({
    dataDir: app.getPath('userData'),
    port: PORT,
    shell: createShellBridge({
      updates,
      mainWindow,
      checkForUpdates: () => updates.check(),
      installUpdate: () => shutdown?.installUpdate(),
    }),
    // startApp's options that only tests set (timeouts, caches) are typed as required there.
  } as Parameters<typeof startApp>[0]);
  const { sidecar: facade } = node;
  // Each is one of powerMonitor's events; its typings take one event name per overload, not a union.
  for (const event of POWER_EVENTS) powerMonitor.on(event as any, () => facade.shellChanged());
  updates.on('changed', () => facade.shellChanged());

  shutdown = new Shutdown({ node, updates, mainWindow, appNapBlockerId });
  openWindow = () => mainWindow.show(node.url);

  registerProtocolClient(app);
  links.handleWith(url => {
    try {
      facade.receiveExternalLink(url);
    } catch (err) {
      console.warn('[desktop] ignored external link:', err.message);
    }
    openWindow();
  });

  tray = createAppMenus(facade, APP_ROOT, {
    openWindow,
    toggleSharing: () => facade.toggleSharing(),
    checkForUpdates: () => updates.check(),
    restartToUpdate: () => shutdown.installUpdate(),
    quit: () => app.quit(),
  });
  // A packaged app carries its icon; run from source, macOS would show Electron's.
  if (process.platform === 'darwin' && IN_BACKGROUND) app.setActivationPolicy('accessory');
  else if (process.platform === 'darwin' && !app.isPackaged) app.dock.setIcon(ICON);
  app.on('activate', openWindow);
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
    console.error(e);
    app.exit(1);
  });
} else {
  app.quit();
}
