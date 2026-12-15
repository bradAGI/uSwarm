// What the app's window may do: it only ever shows the app, opens other https links in the
// browser, and grants no browser permission but a user-triggered clipboard write from the app.
import { log } from '../../server/core/logger.ts';

export function restrictToApp(webContents, appUrl, openExternal) {
  const appOrigin = new URL(appUrl).origin;
  const isOwnOrigin = url => URL.canParse(url) && new URL(url).origin === appOrigin;
  webContents.setWindowOpenHandler(({ url }) => {
    if (URL.canParse(url) && new URL(url).protocol === 'https:') {
      openExternal(url).catch(e => log.error('[desktop] could not open link:', e));
    }
    return { action: 'deny' };
  });
  webContents.on('will-navigate', (event, url) => {
    if (!isOwnOrigin(url)) event.preventDefault();
  });
  webContents.session.setPermissionCheckHandler((wc, permission, origin) =>
    permission === 'clipboard-sanitized-write' && isOwnOrigin(origin || wc?.getURL?.() || ''));
  webContents.session.setPermissionRequestHandler((wc, permission, callback, details) =>
    callback(permission === 'clipboard-sanitized-write' && isOwnOrigin(details?.requestingUrl || wc?.getURL?.() || '')));
}
