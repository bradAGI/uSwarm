// How this launch of the desktop app is configured: where its files are, which port the node
// takes, and what the platform and the way it was started allow.

import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const APP_ROOT = fileURLToPath(new URL('../../..', import.meta.url));
export const ICON = path.join(APP_ROOT, 'build/icon.png');

// A fixed port keeps the page's origin, and with it the chat history, the same from one
// launch to the next. SIDECAR_PORT overrides it; 0 picks a free port.
const DEFAULT_PORT = 47600;
export const PORT = Number(process.env.SIDECAR_PORT ?? DEFAULT_PORT);

// Set for a scripted launch (the test suite): the window opens behind whatever the owner is
// working in and never takes the focus, and on macOS the app keeps out of the Dock.
export const IN_BACKGROUND = process.env.SIDECAR_IN_BACKGROUND === '1';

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
