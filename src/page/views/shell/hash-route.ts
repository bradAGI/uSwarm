// Shows what the page's address fragment names (src/shared/ui/page-route.ts): a view, a Settings
// section, or a dialog. The desktop app opens a view this way, by loading the window's address with
// a fragment (its tray's Open Settings), which needs no channel into the page. Once shown, the
// fragment is taken off the address, so that the same one can be sent again.
import { routeOf } from '../../shared/ui/page-route.ts';
import { getState } from '../../store/store.ts';
import { openNodeLogs } from '../settings/node-logs.ts';
import { showSettingsSection } from '../settings/settings-form.ts';
import { openShortcuts } from './shortcuts.ts';
import { switchView } from './sidebar.ts';

const DIALOGS = { shortcuts: openShortcuts, logs: openNodeLogs };

// Shows the route the address names, if any, and reports whether there was one.
export function followHashRoute() {
  const route = routeOf(location.hash);
  if (location.hash) history.replaceState(null, '', location.pathname + location.search);
  if (!route) return false;
  if ('dialog' in route) DIALOGS[route.dialog]?.();
  else {
    switchView(route.view, route.filter ?? getState().modelFilter);
    if (route.section) showSettingsSection(route.section);
  }
  return true;
}

// Follows every fragment the address is given from now on; app.ts calls it once, in page order.
export function mountHashRoute() {
  addEventListener('hashchange', followHashRoute);
}
