// How this launch of the desktop app is configured: where its files are, which port the node
// takes, and what the platform and the way it was started allow.

import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { envOf } from '../../server/config/env.ts';

export const APP_ROOT = fileURLToPath(new URL('../../..', import.meta.url));
// The app's icon: the window's and the notifications' where the system asks for one, and the
// Dock's when run from source. A packaged app also carries it in its bundle or executable.
export const ICON = path.join(APP_ROOT, 'build/icon.png');

// The tray icon for each platform. macOS tints a template image to suit the menu bar, and the
// file name's `Template` is what marks it as one. Windows picks the size for the display's scale
// from an .ico. Elsewhere Electron takes `tray@2x.png` beside `tray.png` on a high-density screen.
export const TRAY_ICON = path.join(APP_ROOT, { darwin: 'build/trayTemplate.png', win32: 'build/tray.ico' }[process.platform] ?? 'build/tray.png');

// Who the app is to Windows: its taskbar button, its notifications and its pinned shortcut. It
// must be electron-builder's `appId` in package.json, or notifications name Electron instead.
export const APP_USER_MODEL_ID = 'io.uswarm.desktop';

// A fixed port keeps the page's origin, and with it the chat history, the same from one
// launch to the next. USWARM_PORT overrides it; 0 picks a free port.
const DEFAULT_PORT = 47600;
export const PORT = Number(envOf('PORT') ?? DEFAULT_PORT);

// Set for a scripted launch (the test suite): the window opens behind whatever the owner is
// working in and never takes the focus, and on macOS the app keeps out of the Dock.
export const IN_BACKGROUND = envOf('IN_BACKGROUND') === '1';

// Windows starts the app at login with this argument, so that it opens in the tray.
// macOS takes no arguments for a login item and says instead how the app was opened.
export const HIDDEN_FLAG = '--hidden';
export const startsHidden = app =>
  process.argv.includes(HIDDEN_FLAG) || (process.platform === 'darwin' && app.getLoginItemSettings().wasOpenedAtLogin);

// Run from source, the login item would be the bare Electron binary, which is not this app.
// Electron cannot register a login item on Linux.
export const canStartAtLogin = app => app.isPackaged && ['darwin', 'win32'].includes(process.platform);

// What the system reports that can change whether peers are served. Linux reports only the last two.
export const POWER_EVENTS = ['lock-screen', 'unlock-screen', 'on-ac', 'on-battery', 'suspend', 'resume'] as const;
