// What the Electron process needs before anything else runs: these must happen before the app
// is ready, and the stdio guard before anything logs.

import { closeSync, existsSync, mkdirSync, openSync, statSync, unlinkSync } from 'node:fs';
import path from 'node:path';

import { moveDataDir } from '../../server/config/data-dir.ts';
import { log } from '../../server/core/logger.ts';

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

// Migration only: Electron named the app's data folder after package.json's `name`, which was
// `sidecar` before µSwarm took its name (packaged builds included). That folder is moved to the
// current one, once and by one rename, so no identity, ledger, setting or chat is lost; a current
// folder that already holds an identity is never replaced (moveDataDir). Should the move fail (a
// file held open), the old folder is used where it is for this run and the move is tried again at
// the next start. A profile named on the command line (`--user-data-dir`, as the tests give) always wins.
const MIGRATION_LOCK_STALE_MS = 30_000;

function acquireMigrationLock(lockPath: string): boolean {
  mkdirSync(path.dirname(lockPath), { recursive: true });
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const fd = openSync(lockPath, 'wx');
      closeSync(fd);
      return true;
    } catch (e) {
      if (e?.code !== 'EEXIST') return false;
      try {
        if (Date.now() - statSync(lockPath).mtimeMs > MIGRATION_LOCK_STALE_MS) {
          unlinkSync(lockPath);
          continue;
        }
      } catch {
        continue;
      }
      return false;
    }
  }
  return false;
}

export function moveEarlierDataFolder(app) {
  if (app.commandLine.hasSwitch('user-data-dir')) return;
  const appData = app.getPath('appData');
  const before = path.join(appData, 'sidecar');
  const current = app.getPath('userData');
  if (before === current || !existsSync(before) || existsSync(path.join(current, 'identity.json'))) return;
  const lockPath = path.join(appData, '.uswarm-data-migration.lock');
  if (!acquireMigrationLock(lockPath)) {
    log.warn(`[data] skipping concurrent data folder migration while another launch holds ${lockPath}`);
    return;
  }
  try {
    if (moveDataDir(before, current)) log.warn(`[data] moved ${before} to ${current}`);
  } catch (e) {
    log.warn(`[data] could not move ${before} to ${current}, so it is used where it is for now:`, e.message);
    app.setPath('userData', before);
  } finally {
    try { unlinkSync(lockPath); } catch {}
  }
}
