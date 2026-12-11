// The app's own updates: electron-updater reading the release feed the build was configured with.
import { EventEmitter } from 'node:events';

import { app } from 'electron';
import electronUpdater from 'electron-updater';

export const UPDATES = {
  DISABLED: 'disabled', IDLE: 'idle', CHECKING: 'checking', DOWNLOADING: 'downloading', READY: 'ready', FAILED: 'failed',
};

// Finds a newer release, downloads it in the background and installs it when the app quits.
// Only a packaged app can be replaced, so run from source this does nothing at all.
// Emits `changed` when `state()` does.
export class Updates extends EventEmitter {
  #status = app.isPackaged ? UPDATES.IDLE : UPDATES.DISABLED;
  #version = null;

  constructor() {
    super();
    if (!app.isPackaged) return;
    // Read from the default export: the package is CommonJS and its `autoUpdater` is a getter
    // that Node cannot see as a named export.
    const { autoUpdater } = electronUpdater;
    // Release builds are unsigned today, so never download or install updates silently in the background.
    autoUpdater.autoDownload = false;
    autoUpdater.autoInstallOnAppQuit = false;
    autoUpdater.on('checking-for-update', () => this.#set(UPDATES.CHECKING));
    autoUpdater.on('update-not-available', () => this.#set(UPDATES.IDLE));
    autoUpdater.on('update-available', ({ version }) => this.#set(UPDATES.READY, version));
    autoUpdater.on('update-downloaded', ({ version }) => this.#set(UPDATES.READY, version));
    autoUpdater.on('error', () => this.#set(UPDATES.FAILED));
  }

  // `version` is the release being downloaded or waiting to be installed, else null.
  state() {
    return { status: this.#status, version: this.#version };
  }

  check() {
    if (![UPDATES.IDLE, UPDATES.FAILED].includes(this.#status)) return;
    // The updater logs the failure itself; here it only has to show.
    electronUpdater.autoUpdater.checkForUpdates().catch(() => this.#set(UPDATES.FAILED));
  }

  // Quits the app and starts the downloaded version. The node must be closed before this.
  install() {
    electronUpdater.autoUpdater.quitAndInstall();
  }

  #set(status, version = null) {
    this.#status = status;
    this.#version = version;
    this.emit('changed');
  }
}
