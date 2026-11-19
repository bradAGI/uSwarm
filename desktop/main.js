// Desktop shell: runs a Sidecar node inside the app and shows its page in a window.
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { app, BrowserWindow, shell } from 'electron';

import { startSidecar } from '../server/app.js';

const APP_ROOT = fileURLToPath(new URL('..', import.meta.url));
const ICON = path.join(APP_ROOT, 'build/icon.png');
const WINDOW_SIZE = { width: 1240, height: 860, minWidth: 380, minHeight: 560 };

function openWindow(appUrl) {
  const window = new BrowserWindow({
    ...WINDOW_SIZE,
    title: app.name,
    icon: ICON,
    webPreferences: { contextIsolation: true, sandbox: true, nodeIntegration: false },
  });
  // The window only ever shows the app; other links open in the browser.
  window.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith('https://')) shell.openExternal(url);
    return { action: 'deny' };
  });
  window.webContents.on('will-navigate', (event, url) => {
    if (!url.startsWith(appUrl)) event.preventDefault();
  });
  window.loadURL(appUrl);
}

// A fixed port keeps the page's origin, and with it the chat history, the same from one
// launch to the next. SIDECAR_PORT overrides it; 0 picks a free port.
const DEFAULT_PORT = 47600;
const port = Number(process.env.SIDECAR_PORT ?? DEFAULT_PORT);

// No top-level await here: Playwright's Electron loader deadlocks on it.
app.whenReady()
  .then(() => startSidecar({ dataDir: app.getPath('userData'), port, apiKey: process.env.SIDECAR_ENGINE_API_KEY }))
  .then(node => {
    // A packaged app carries its icon; run from source, macOS would show Electron's.
    if (process.platform === 'darwin' && !app.isPackaged) app.dock.setIcon(ICON);
    openWindow(node.url);
    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) openWindow(node.url);
    });
    // The connection library aborts the process if it is torn down while still running,
    // so the node is closed first and the app exits only once that is done.
    let closing = null;
    app.on('before-quit', event => {
      if (closing) return;
      event.preventDefault();
      closing = node.close().finally(() => app.exit(0));
    });
  })
  .catch(e => {
    console.error(e);
    app.exit(1);
  });

// On macOS an app stays in the Dock after its last window closes.
app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});
