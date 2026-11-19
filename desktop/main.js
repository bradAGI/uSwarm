// Desktop shell: the same app as the browser version, in its own window, with
// no local server to start. Chromium's WebGPU gives models the Mac's GPU.
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { app, BrowserWindow, net, protocol, shell } from 'electron';

import { resolvePublicFile } from './public-files.js';

const APP_ROOT = fileURLToPath(new URL('..', import.meta.url));
const SCHEME = 'sidecar';
const APP_URL = `${SCHEME}://app/`;
const WINDOW_SIZE = { width: 1240, height: 860, minWidth: 380, minHeight: 560 };

// A standard, secure scheme gets what the app relies on: module scripts,
// IndexedDB, OPFS, Web Crypto and WebRTC.
protocol.registerSchemesAsPrivileged([{
  scheme: SCHEME,
  privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true, codeCache: true },
}]);

async function servePublicFile(request) {
  const file = resolvePublicFile(APP_ROOT, request.url);
  if (!file) return new Response('Not found', { status: 404 });
  const response = await net.fetch(pathToFileURL(file).toString());
  const headers = new Headers(response.headers);
  // Cross-origin isolation is what lets the inference engine use threads.
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
  return new Response(response.body, { status: response.status, headers });
}

function openWindow() {
  const window = new BrowserWindow({
    ...WINDOW_SIZE,
    title: app.name,
    icon: path.join(APP_ROOT, 'sidecar.png'),
    webPreferences: { contextIsolation: true, sandbox: true, nodeIntegration: false },
  });
  // The window only ever shows the app; links to model pages and licenses open in the browser.
  window.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith('https://')) shell.openExternal(url);
    return { action: 'deny' };
  });
  window.webContents.on('will-navigate', (event, url) => {
    if (!url.startsWith(APP_URL)) event.preventDefault();
  });
  window.loadURL(APP_URL);
}

app.whenReady().then(() => {
  protocol.handle(SCHEME, servePublicFile);
  openWindow();
});

app.on('activate', () => {
  if (BrowserWindow.getAllWindows().length === 0) openWindow();
});
// On macOS an app stays in the Dock after its last window closes.
app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});
