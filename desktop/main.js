// Desktop shell: runs a node inside the app, shows its page in a window, and keeps the
// node running from the menu bar or tray while no window is open.
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

// When launched detached on macOS (Spotlight, Dock, or `open` after a terminal PTY closes),
// writing to stdout/stderr can raise EIO/EPIPE/EBADF. Ignore broken-pipe console errors so
// background log lines never pop an "Uncaught Exception" dialog in Electron's main process.
const isBrokenStdio = err => ['EIO', 'EPIPE', 'EBADF'].includes(err?.code);
for (const stream of [process.stdout, process.stderr]) {
  stream?.on?.('error', err => {
    if (!isBrokenStdio(err)) throw err;
  });
}
for (const method of ['log', 'info', 'warn', 'error', 'debug']) {
  const orig = console[method]?.bind(console);
  if (!orig) continue;
  console[method] = (...args) => {
    try { orig(...args); } catch (err) { if (!isBrokenStdio(err)) throw err; }
  };
}

import { app, BrowserWindow, dialog, powerMonitor, powerSaveBlocker, safeStorage, shell } from 'electron';

// Prevent macOS App Nap / Chromium background throttling from suspending iroh QUIC sockets
// and causing ~25s stalls between chat turns when the window is behind another app.
app.commandLine.appendSwitch('disable-renderer-backgrounding');
app.commandLine.appendSwitch('disable-background-timer-throttling');

// Electron names the app's default data folder after package.json's `name`, which was `sidecar`
// before it became `uswarm`. When using the default data folder (not an explicit `--user-data-dir`),
// keep using the existing `sidecar` folder so upgrades never lose identity, settings, ledger, or chats.
if (!process.argv.some(arg => arg === '--user-data-dir' || arg.startsWith('--user-data-dir='))) {
  const before = path.join(app.getPath('appData'), 'sidecar');
  const current = app.getPath('userData');
  if (before !== current && existsSync(before) && !existsSync(path.join(current, 'identity.json'))) {
    app.setPath('userData', before);
  }
}

import { startApp } from '../server/app.js';
import { createSecretBox } from '../server/config/secret-box.ts';
import { createMenus } from './menus.js';
import { Updates } from './updates.js';

const APP_ROOT = fileURLToPath(new URL('..', import.meta.url));
const ICON = path.join(APP_ROOT, 'build/icon.png');
const WINDOW_SIZE = { width: 1240, height: 860, minWidth: 380, minHeight: 560 };

// A fixed port keeps the page's origin, and with it the chat history, the same from one
// launch to the next. SIDECAR_PORT overrides it; 0 picks a free port.
const DEFAULT_PORT = 47600;
const port = Number(process.env.SIDECAR_PORT ?? DEFAULT_PORT);

// Windows starts the app at login with this argument, so that it opens in the tray.
// macOS takes no arguments for a login item and says instead how the app was opened.
const HIDDEN_FLAG = '--hidden';
const startsHidden = () =>
  process.argv.includes(HIDDEN_FLAG) || (process.platform === 'darwin' && app.getLoginItemSettings().wasOpenedAtLogin);
// Run from source, the login item would be the bare Electron binary, which is not this app.
// Electron cannot register a login item on Linux.
const CAN_START_AT_LOGIN = app.isPackaged && ['darwin', 'win32'].includes(process.platform);
// What the system reports that can change whether peers are served. Linux reports only the last two.
const POWER_EVENTS = ['lock-screen', 'unlock-screen', 'on-ac', 'on-battery', 'suspend', 'resume'];

// Set for a scripted launch (the test suite): the window opens behind whatever the owner is
// working in and never takes the focus, and on macOS the app keeps out of the Dock.
const IN_BACKGROUND = process.env.SIDECAR_IN_BACKGROUND === '1';

let window = null;
let tray = null;
// Set once the app is on its way out, when closing the window stops meaning "hide it".
let quitting = false;

// Capture OS-level magnet: and uswarm: links (cold macOS open-url, Windows/Linux argv, or second-instance)
// and hand them to the local node as soon as it is ready.
const isSupportedProtocolUrl = v => typeof v === 'string' && /^(?:magnet:|uswarm:)/i.test(v.trim());
const extractProtocolUrl = argv => (Array.isArray(argv) ? argv.find(isSupportedProtocolUrl) ?? null : null);
let queuedExternalUrl = extractProtocolUrl(process.argv);
let onExternalUrl = null;
function dispatchExternalUrl(rawUrl) {
  if (!isSupportedProtocolUrl(rawUrl)) return;
  const clean = rawUrl.trim();
  if (onExternalUrl) onExternalUrl(clean);
  else queuedExternalUrl = clean;
}
app.on('open-url', (event, url) => {
  event.preventDefault();
  dispatchExternalUrl(url);
});

function showWindow(appUrl) {
  if (window) {
    if (window.isMinimized()) window.restore();
    if (IN_BACKGROUND) return window.showInactive();
    window.show();
    window.focus();
    return;
  }
  window = new BrowserWindow({
    ...WINDOW_SIZE,
    show: !IN_BACKGROUND,
    title: 'µSwarm',
    icon: ICON,
    webPreferences: { contextIsolation: true, sandbox: true, nodeIntegration: false },
  });
  // The window only ever shows the app; other links open in the browser.
  const appOrigin = new URL(appUrl).origin;
  const isOwnOrigin = url => URL.canParse(url) && new URL(url).origin === appOrigin;
  window.webContents.setWindowOpenHandler(({ url }) => {
    if (URL.canParse(url) && new URL(url).protocol === 'https:') {
      shell.openExternal(url).catch(e => console.error('[desktop] could not open link:', e));
    }
    return { action: 'deny' };
  });
  window.webContents.on('will-navigate', (event, url) => {
    if (!isOwnOrigin(url)) event.preventDefault();
  });
  // Deny all browser permissions except user-triggered clipboard writes from Sidecar's own origin.
  window.webContents.session.setPermissionCheckHandler((wc, permission, origin) =>
    permission === 'clipboard-sanitized-write' && isOwnOrigin(origin || wc?.getURL?.() || ''));
  window.webContents.session.setPermissionRequestHandler((wc, permission, callback, details) =>
    callback(permission === 'clipboard-sanitized-write' && isOwnOrigin(details?.requestingUrl || wc?.getURL?.() || '')));
  // Closing the window leaves the node serving peers; the page stays loaded for the next time.
  window.on('close', event => {
    if (quitting) return;
    event.preventDefault();
    window.hide();
  });
  window.on('closed', () => {
    window = null;
  });
  window.loadURL(appUrl);
  if (IN_BACKGROUND) window.showInactive();
}

// What the node may ask of the app around it, see `startApp`.
function shellFor(updates, { checkForUpdates, installUpdate }) {
  // A locked screen means the owner is away, however recently a key was pressed to lock it.
  let locked = false;
  powerMonitor.on('lock-screen', () => {
    locked = true;
  });
  powerMonitor.on('unlock-screen', () => {
    locked = false;
  });
  return {
    version: app.getVersion(),
    idleSeconds: () => (locked ? Infinity : powerMonitor.getSystemIdleTime()),
    onBattery: () => powerMonitor.isOnBatteryPower(),
    updates: () => updates.state(),
    secretBox: createSecretBox(safeStorage),
    checkForUpdates,
    installUpdate,
    pickPath: async ({ kind, title, defaultPath, extensions }) => {
      const properties = kind === 'file' ? ['openFile'] : ['openDirectory', 'createDirectory'];
      const filters = kind === 'file' && extensions?.length
        ? [{ name: extensions.map(e => `.${e}`).join(', '), extensions }, { name: 'All files', extensions: ['*'] }]
        : undefined;
      const opts = { title, properties, ...(defaultPath ? { defaultPath } : {}), ...(filters ? { filters } : {}) };
      const result = window && !window.isDestroyed()
        ? await dialog.showOpenDialog(window, opts)
        : await dialog.showOpenDialog(opts);
      return { path: result.canceled ? null : (result.filePaths?.[0] ?? null), canceled: Boolean(result.canceled) };
    },
    ...(CAN_START_AT_LOGIN && {
      setLoginItem: openAtLogin => app.setLoginItemSettings({ openAtLogin, args: [HIDDEN_FLAG] }),
    }),
  };
}

async function run() {
  await app.whenReady();
  const appNapBlockerId = powerSaveBlocker.start('prevent-app-suspension');
  let openMainWindow = () => {};
  const updates = new Updates({ onNotifyClick: () => openMainWindow() });
  let triggerInstall = () => {};
  const node = await startApp({
    dataDir: app.getPath('userData'),
    port,
    shell: shellFor(updates, {
      checkForUpdates: () => updates.check(),
      installUpdate: () => triggerInstall(),
    }),
  });
  const { sidecar } = node;
  for (const event of POWER_EVENTS) powerMonitor.on(event, () => sidecar.shellChanged());
  updates.on('changed', () => sidecar.shellChanged());

  // The connection library aborts the process if it is torn down while still running, so every
  // way out goes through here: the node is closed first, and only then does `leave` end the app.
  let closing = null;
  let nodeClosed = false;
  const shutDown = leave => {
    quitting = true;
    if (powerSaveBlocker.isStarted(appNapBlockerId)) powerSaveBlocker.stop(appNapBlockerId);
    updates.stopSchedule();
    closing ??= node.close()
      .catch(e => console.error('[desktop] node close failed:', e))
      .finally(() => {
        nodeClosed = true;
        leave();
      });
  };
  triggerInstall = () => shutDown(() => updates.install());
  app.on('before-quit', event => {
    if (nodeClosed) return;
    event.preventDefault();
    shutDown(() => updates.installOnQuit().finally(() => app.quit()));
  });

  const openWindow = () => showWindow(node.url);
  openMainWindow = openWindow;
  if (app.isPackaged) {
    for (const scheme of ['magnet', 'uswarm']) {
      try { app.setAsDefaultProtocolClient(scheme); } catch {}
    }
  }
  onExternalUrl = url => {
    try {
      sidecar.receiveExternalLink(url);
    } catch (err) {
      console.warn('[desktop] ignored external link:', err.message);
    }
    openWindow();
  };
  if (queuedExternalUrl) {
    const first = queuedExternalUrl;
    queuedExternalUrl = null;
    onExternalUrl(first);
  }
  tray = createMenus(sidecar, APP_ROOT, {
    openWindow,
    toggleSharing: () => sidecar.toggleSharing(),
    checkForUpdates: () => updates.check(),
    restartToUpdate: () => triggerInstall(),
    quit: () => app.quit(),
  });
  // A packaged app carries its icon; run from source, macOS would show Electron's.
  if (process.platform === 'darwin' && IN_BACKGROUND) app.setActivationPolicy('accessory');
  else if (process.platform === 'darwin' && !app.isPackaged) app.dock.setIcon(ICON);
  app.on('activate', openWindow);
  app.on('second-instance', (_event, argv) => {
    const url = extractProtocolUrl(argv);
    if (url) dispatchExternalUrl(url);
    else openWindow();
  });
  if (!startsHidden()) openWindow();
  updates.startSchedule(() => sidecar.state().settings.auto_update);
  if (sidecar.state().settings.auto_update) updates.check();
}

// One node per profile: a second launch hands over to the first, which shows its window.
// No top-level await here: Playwright's Electron loader deadlocks on it.
if (app.requestSingleInstanceLock()) {
  run().catch(e => {
    console.error(e);
    app.exit(1);
  });
} else {
  app.quit();
}
