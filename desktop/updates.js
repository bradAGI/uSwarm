// The app's own auto-updates from GitHub Releases.
//
// - Windows & Linux: uses `electron-updater` directly (automatic background download + install on restart).
// - macOS (unsigned GitHub Releases): uses `mac-updater.js` with strict SHA-512 verification against
//   `latest-mac.yml` and atomic `.app` swap on restart (working around Squirrel.Mac's Developer ID requirement).
//
// Only a packaged app can be replaced, so when run from source this stays `disabled`.
// Emits `changed` whenever `state()` changes.
import { EventEmitter } from 'node:events';
import path from 'node:path';

import { app, shell } from 'electron';
import electronUpdater from 'electron-updater';

import {
  GITHUB_RELEASES_PAGE,
  applyMacUpdateAndRelaunch,
  bundlePathOf,
  checkAndDownloadMacUpdate,
  isWritableAppBundle,
} from './mac-updater.js';

export const UPDATES = {
  DISABLED: 'disabled', IDLE: 'idle', CHECKING: 'checking', DOWNLOADING: 'downloading', READY: 'ready', FAILED: 'failed',
};

const PERIODIC_CHECK_MS = 4 * 60 * 60 * 1000;

export class Updates extends EventEmitter {
  #status = app.isPackaged ? UPDATES.IDLE : UPDATES.DISABLED;
  #version = null;
  #progress = null;
  #macZipPath = null;
  #timer = null;

  constructor() {
    super();
    if (!app.isPackaged || process.platform === 'darwin') return;
    // Read from the default export: the package is CommonJS and its `autoUpdater` is a getter
    // that Node cannot see as a named export.
    const { autoUpdater } = electronUpdater;
    autoUpdater.autoDownload = true;
    autoUpdater.autoInstallOnAppQuit = true;
    autoUpdater.on('checking-for-update', () => this.#set(UPDATES.CHECKING));
    autoUpdater.on('update-not-available', () => this.#set(UPDATES.IDLE));
    autoUpdater.on('update-available', ({ version }) => this.#set(UPDATES.DOWNLOADING, version, 0));
    autoUpdater.on('download-progress', ({ percent }) => {
      if (this.#status === UPDATES.DOWNLOADING) this.#set(UPDATES.DOWNLOADING, this.#version, Math.round(percent ?? 0));
    });
    autoUpdater.on('update-downloaded', ({ version }) => this.#set(UPDATES.READY, version));
    autoUpdater.on('error', () => this.#set(UPDATES.FAILED));
  }

  // `version` is the release being downloaded or waiting to be installed, else null.
  // Keeps exact `{ status, version }` shape when idle/ready/failed (and adds `progress` while downloading).
  state() {
    return this.#progress === null
      ? { status: this.#status, version: this.#version }
      : { status: this.#status, version: this.#version, progress: this.#progress };
  }

  startSchedule(enabled) {
    if (!app.isPackaged || this.#timer) return;
    this.#timer = setInterval(() => {
      if (enabled()) this.check();
    }, PERIODIC_CHECK_MS);
    this.#timer.unref();
  }

  stopSchedule() {
    if (!this.#timer) return;
    clearInterval(this.#timer);
    this.#timer = null;
  }

  check() {
    if (![UPDATES.IDLE, UPDATES.FAILED].includes(this.#status)) return;
    if (process.platform === 'darwin') {
      this.#checkMac();
      return;
    }
    electronUpdater.autoUpdater.checkForUpdates().catch(() => this.#set(UPDATES.FAILED));
  }

  async #checkMac() {
    try {
      const cacheDir = path.join(app.getPath('userData'), 'updates');
      const result = await checkAndDownloadMacUpdate({
        currentVersion: app.getVersion(),
        arch: process.arch,
        cacheDir,
        onChecking: () => this.#set(UPDATES.CHECKING),
        onDownloading: version => this.#set(UPDATES.DOWNLOADING, version, 0),
        onProgress: pct => this.#set(UPDATES.DOWNLOADING, this.#version, pct),
      });
      if (!result.available) {
        this.#macZipPath = null;
        this.#set(UPDATES.IDLE);
        return;
      }
      this.#macZipPath = result.zipPath;
      this.#set(UPDATES.READY, result.version);
    } catch (e) {
      console.error('[updates] macOS update check failed:', e.message);
      this.#set(UPDATES.FAILED);
    }
  }

  // Quits the app and starts the downloaded version. The node must be closed before this.
  async install() {
    if (this.#status !== UPDATES.READY) return;
    if (process.platform === 'darwin') {
      const appPath = bundlePathOf(process.execPath);
      if (this.#macZipPath && await isWritableAppBundle(appPath)) {
        try {
          await applyMacUpdateAndRelaunch({ zipPath: this.#macZipPath, appPath, pid: process.pid });
          app.quit();
          return;
        } catch (e) {
          console.error('[updates] macOS swap failed, opening release page:', e.message);
        }
      }
      shell.openExternal(GITHUB_RELEASES_PAGE).catch(() => {});
      return;
    }
    electronUpdater.autoUpdater.quitAndInstall();
  }

  #set(status, version = null, progress = null) {
    if (this.#status === status && this.#version === version && this.#progress === progress) return;
    this.#status = status;
    this.#version = version;
    this.#progress = progress;
    this.emit('changed');
  }
}
