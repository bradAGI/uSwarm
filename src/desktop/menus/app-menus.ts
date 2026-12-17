// The app outside its window: an icon in the menu bar or tray, and the same commands in the
// application menu for desktops that show no tray.
import { Menu, Tray } from 'electron';
import type { MenuItemConstructorOptions } from 'electron';

import { SHARING } from '../../server/network/sharing-gate.ts';
import { UPDATES } from '../updates/app-updates.ts';
import { TRAY_ICON } from '../lifecycle/environment.ts';
import { nodeActivityLabel } from './tray-status.ts';

// The name people know the app by. `app.name` is the package name, which also names the profile folder.
const APP_TITLE = 'µSwarm';
const SHARING_LABELS = {
  [SHARING.ACTIVE]: 'Sharing with peers',
  [SHARING.PAUSED]: 'Sharing paused',
  [SHARING.WAITING_FOR_IDLE]: 'Sharing once you are away',
  [SHARING.WAITING_FOR_POWER]: 'Sharing once on AC power',
};

// What the owner's switch would do next, see SharingGate.toggle.
function toggleLabel({ status, override }) {
  if (override === SHARING.PAUSED) return 'Resume sharing';
  if (override === SHARING.ACTIVE) return 'Follow the sharing rules again';
  return status === SHARING.ACTIVE ? 'Pause sharing' : 'Share now';
}

function updateItem({ status, version, progress }, { checkForUpdates, restartToUpdate }): MenuItemConstructorOptions {
  if (status === UPDATES.READY) return { label: `Restart to update to ${version}`, click: restartToUpdate };
  if (status === UPDATES.DOWNLOADING) {
    const pct = typeof progress === 'number' ? ` (${progress}%)` : '';
    return { label: `Downloading version ${version}${pct}`, enabled: false };
  }
  if (status === UPDATES.CHECKING) return { label: 'Checking for updates', enabled: false };
  const label = status === UPDATES.FAILED ? 'Update check failed. Check again' : 'Check for updates';
  return { label, enabled: status !== UPDATES.DISABLED, click: checkForUpdates };
}

// Windows and Linux have no app menu, so the version and the docs are in a Help menu there, as
// those desktops expect; macOS keeps About in the app menu.
function helpMenu(commands): MenuItemConstructorOptions {
  return {
    role: 'help',
    submenu: [
      { id: 'docs', label: `${APP_TITLE} documentation`, click: commands.openDocs },
      { id: 'shortcuts', label: 'Keyboard shortcuts', click: commands.showShortcuts },
      { type: 'separator' },
      { id: 'about', label: `About ${APP_TITLE}`, click: commands.showAbout },
    ],
  };
}

// Shows the tray icon and keeps both menus in step with the node. `commands` are what the
// items do: openWindow, openChat, openSettings, copyPeerId, toggleSharing, checkForUpdates,
// restartToUpdate, quit, and for the Help menu openDocs, showShortcuts and showAbout.
// Returns the tray, which the caller must keep: an icon whose object is collected disappears.
export function createAppMenus(node, commands) {
  const tray = new Tray(TRAY_ICON);
  // Where the icon has no menu on the primary click, that click opens the window.
  tray.on('click', commands.openWindow);

  let drawn = null;
  const draw = () => {
    const state = node.state();
    const { sharing, shell } = state;
    const activity = nodeActivityLabel(state);
    // The node reports every change; the menus are rebuilt only when what they show changes,
    // since replacing a menu closes it under the owner's pointer.
    const facts = JSON.stringify([activity, sharing, shell.updates]);
    if (facts === drawn) return;
    drawn = facts;
    const items: MenuItemConstructorOptions[] = [
      { label: activity, enabled: false },
      { label: SHARING_LABELS[sharing.status], enabled: false },
      { type: 'separator' },
      { id: 'open', label: `Open ${APP_TITLE}`, click: commands.openWindow },
      { id: 'open-chat', label: 'Open Chat', click: commands.openChat },
      { id: 'open-settings', label: 'Open Settings', click: commands.openSettings },
      { id: 'copy-peer-id', label: 'Copy my peer ID', click: commands.copyPeerId },
      { type: 'separator' },
      { id: 'toggle-sharing', label: toggleLabel(sharing), click: commands.toggleSharing },
      { id: 'update', ...updateItem(shell.updates, commands) },
      { type: 'separator' },
      { id: 'quit', label: `Quit ${APP_TITLE}`, click: commands.quit },
    ];
    tray.setToolTip(`${APP_TITLE}: ${SHARING_LABELS[sharing.status]} · ${activity}`);
    tray.setContextMenu(Menu.buildFromTemplate(items));
    Menu.setApplicationMenu(Menu.buildFromTemplate([
      ...(process.platform === 'darwin' ? [{ role: 'appMenu' as const }] : []),
      { label: 'Node', submenu: items },
      { role: 'editMenu' },
      { role: 'viewMenu' },
      { role: 'windowMenu' },
      ...(process.platform === 'darwin' ? [] : [helpMenu(commands)]),
    ]));
  };
  node.on('changed', draw);
  draw();
  return tray;
}
