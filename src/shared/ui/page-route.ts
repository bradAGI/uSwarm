// The page's address fragment as a route: what the desktop app (its tray menu) or a link puts after
// `#` to have the page show a view, a Settings section or a dialog, without any channel into the
// page but its own address. Pure, so the page and the desktop app name routes the same way.

// The views a fragment can name, by the word it uses, as the page's switchView takes them.
export const ROUTE_VIEWS: Record<string, { view: string; filter?: string }> = {
  chat: { view: 'chat' },
  library: { view: 'models', filter: 'all' },
  device: { view: 'models', filter: 'local' },
  network: { view: 'models', filter: 'network' },
  'get-models': { view: 'discover' },
  pool: { view: 'pool' },
  groups: { view: 'swarms' },
  peers: { view: 'peers' },
  activity: { view: 'credits' },
  settings: { view: 'settings' },
};
// The dialogs a fragment can open.
export const ROUTE_DIALOGS = ['shortcuts', 'logs'];

export type PageRoute = { view: string; filter?: string; section?: string } | { dialog: string } | null;

// The route a fragment (`#settings/keys`, `#chat`, `#shortcuts`) names, or null for none it knows.
export function routeOf(hash: string): PageRoute {
  let text: string;
  try {
    text = decodeURIComponent(hash.replace(/^#/, ''));
  } catch {
    return null;
  }
  const [name, section] = text.toLowerCase().split('/');
  if (ROUTE_DIALOGS.includes(name)) return { dialog: name };
  if (!Object.hasOwn(ROUTE_VIEWS, name)) return null;
  const view = ROUTE_VIEWS[name];
  return section && view.view === 'settings' ? { ...view, section } : { ...view };
}
