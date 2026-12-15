// What the Electron process needs before anything else runs: these must happen before the app
// is ready, and the stdio guard before anything logs.

import { existsSync } from 'node:fs';
import path from 'node:path';

// When launched detached on macOS (Spotlight, Dock, or `open` after a terminal PTY closes),
// writing to stdout/stderr can raise EIO/EPIPE/EBADF. Ignore broken-pipe console errors so
// background log lines never pop an "Uncaught Exception" dialog in Electron's main process.
const isBrokenStdio = err => ['EIO', 'EPIPE', 'EBADF'].includes(err?.code);

export function guardBrokenStdio() {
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
}

// Prevent macOS App Nap / Chromium background throttling from suspending iroh QUIC sockets
// and causing ~25s stalls between chat turns when the window is behind another app.
export function keepRendererAwake(app) {
  app.commandLine.appendSwitch('disable-renderer-backgrounding');
  app.commandLine.appendSwitch('disable-background-timer-throttling');
}

// Electron names the app's default data folder after package.json's `name`, which was `sidecar`
// before it became `uswarm` (including in packaged macOS builds where app.asar's package.json had
// `"name": "sidecar"`). Where that folder exists (and the new folder does not already hold an
// identity), keep using it so upgrades never lose identity, settings, ledger, or chats.
// A profile named on the command line (`--user-data-dir`, as the tests give) always wins.
export function keepLegacyDataFolder(app) {
  if (app.commandLine.hasSwitch('user-data-dir')) return;
  const before = path.join(app.getPath('appData'), 'sidecar');
  const current = app.getPath('userData');
  if (before !== current && existsSync(before) && !existsSync(path.join(current, 'identity.json'))) {
    app.setPath('userData', before);
  }
}
