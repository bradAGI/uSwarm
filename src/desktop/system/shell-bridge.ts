// What the node may ask of the app around it (`shell` in `startApp`, src/server/app.ts): how long
// the owner has been away, what powers the machine, the app's updates, a keychain for secrets,
// a native file picker, showing a model's files in the file manager and, where it can be done,
// starting at login. The page sees it as
// `state.shell` and never talks to Electron itself.

import { app, dialog, powerMonitor, safeStorage, shell } from 'electron';
import type { OpenDialogOptions } from 'electron';

import { createSecretBox } from '../../server/config/secret-box.ts';
import type { NodeShell } from '../../server/system/node-shell.ts';
import { HIDDEN_FLAG, canStartAtLogin } from '../lifecycle/environment.ts';

// `mainWindow` is what dialogs attach to; `checkForUpdates` and `installUpdate` are the app's.
export function createShellBridge({ updates, mainWindow, checkForUpdates, installUpdate }): NodeShell {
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
      const properties: OpenDialogOptions['properties'] = kind === 'file' ? ['openFile'] : ['openDirectory', 'createDirectory'];
      const filters = kind === 'file' && extensions?.length
        ? [{ name: extensions.map(e => `.${e}`).join(', '), extensions }, { name: 'All files', extensions: ['*'] }]
        : undefined;
      const opts: OpenDialogOptions = { title, properties, ...(defaultPath ? { defaultPath } : {}), ...(filters ? { filters } : {}) };
      const window = mainWindow.browserWindow;
      const result = window ? await dialog.showOpenDialog(window, opts) : await dialog.showOpenDialog(opts);
      return { path: result.canceled ? null : (result.filePaths?.[0] ?? null), canceled: Boolean(result.canceled) };
    },
    revealPath: path => shell.showItemInFolder(path),
    ...(canStartAtLogin(app) && {
      setLoginItem: openAtLogin => app.setLoginItemSettings({ openAtLogin, args: [HIDDEN_FLAG] }),
    }),
  };
}
