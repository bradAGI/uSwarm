// The app's one window. Closing it only hides it, so the node keeps serving peers and the page
// stays loaded for next time, until the app is on its way out (`allowClose`).

import { BrowserWindow, nativeTheme, shell } from 'electron';

import { restrictToApp } from './window-security.ts';

const WINDOW_SIZE = { width: 1240, height: 860, minWidth: 380, minHeight: 560 };
// The page's base background in each theme (`--bg-base` in src/page/styles/tokens.css), painted
// before the page loads so that a window opened in the dark does not flash white.
const WINDOW_BACKGROUND = { dark: '#1f2225', light: '#f0f0f0' };
const windowBackground = (dark: boolean) => (dark ? WINDOW_BACKGROUND.dark : WINDOW_BACKGROUND.light);

// The app's address with `route` as its fragment.
function withRoute(appUrl: string, route: string) {
  const url = new URL(appUrl);
  url.hash = route;
  return url.href;
}

export class MainWindow {
  #icon;
  #inBackground;
  #window = null;
  #quitting = false;

  // `inBackground`: open behind other windows and never take the focus (scripted launches).
  constructor({ icon, inBackground }) {
    this.#icon = icon;
    this.#inBackground = inBackground;
  }

  // The window, or null while none is open: what dialogs attach to.
  get browserWindow() {
    return this.#window && !this.#window.isDestroyed() ? this.#window : null;
  }

  // From now on closing the window closes it.
  allowClose() {
    this.#quitting = true;
  }

  // Shows the window on `appUrl`, opening it the first time. `route` names a view or dialog for
  // the page to show (src/shared/ui/page-route.ts): the window is given the address with it as its
  // fragment, which the page follows without reloading.
  show(appUrl, route = '') {
    const window = this.#window;
    if (window && route) window.loadURL(withRoute(appUrl, route));
    if (window) {
      if (window.isMinimized()) window.restore();
      if (this.#inBackground) return window.showInactive();
      window.show();
      window.focus();
      return;
    }
    this.#open(appUrl, route);
  }

  #open(appUrl, route = '') {
    const window = new BrowserWindow({
      ...WINDOW_SIZE,
      show: !this.#inBackground,
      title: 'µSwarm',
      icon: this.#icon,
      backgroundColor: windowBackground(nativeTheme.shouldUseDarkColors),
      webPreferences: { contextIsolation: true, sandbox: true, nodeIntegration: false },
    });
    this.#window = window;
    const repaint = () => window.setBackgroundColor(windowBackground(nativeTheme.shouldUseDarkColors));
    nativeTheme.on('updated', repaint);
    window.on('closed', () => nativeTheme.off('updated', repaint));
    restrictToApp(window.webContents, appUrl, url => shell.openExternal(url));
    window.on('close', event => {
      if (this.#quitting) return;
      event.preventDefault();
      window.hide();
    });
    window.on('closed', () => {
      this.#window = null;
    });
    window.loadURL(route ? withRoute(appUrl, route) : appUrl);
    if (this.#inBackground) window.showInactive();
  }
}
