// Everything the page keeps in localStorage goes through `storage`, under one of these keys.
// A value that cannot be read gives the fallback; one that cannot be written is left unwritten.
export const storage = {
  keysStartingWith(prefix: string) {
    try {
      return Object.keys(localStorage).filter(key => key.startsWith(prefix));
    } catch (error) {
      console.warn('[storage] could not list saved changes:', error);
      return [];
    }
  },
  read(key, fallback, unreadable = fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw === null ? fallback : JSON.parse(raw);
    } catch (e) {
      console.warn(`[storage] could not read ${key}:`, e);
      return unreadable;
    }
  },
  write(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
      return true;
    } catch (e) {
      console.warn(`[storage] could not write ${key}:`, e);
      return false;
    }
  },
  remove(key) {
    try {
      localStorage.removeItem(key);
    } catch (e) {
      console.warn(`[storage] could not remove ${key}:`, e);
    }
  },
};

export const CONVERSATIONS_KEY = 'uswarm_conversations';
export const LEGACY_HISTORY_KEY = 'mt_chat_history';
// Which columns this viewer shows and how the list is sorted: kept in this browser only.
export const MODEL_VIEW_KEY = 'uswarm_models_view_v2';
export const DISCOVER_VIEW_KEY = 'uswarm_discover_view';
export const PEER_VIEW_KEY = 'uswarm_peers_view';
// Set once the owner has confirmed what to share, even nothing, so that the choice is not asked for again.
export const SHARE_CHOSEN_KEY = 'uswarm_share_chosen';
export const POOL_MODELS_STORAGE_KEY = 'uswarm_pool_models_v2';
export const DISMISSED_POOL_MODELS_KEY = 'uswarm_dismissed_pool_models';
export const THEME_KEY = 'uswarm_theme';
export const DISCLAIMER_KEY = 'uswarm_welcome_v3_2';
// The sort chosen for each table that sorts through components/data-table.ts, by the table's id.
export const TABLE_SORTS_KEY = 'uswarm_tables_view';
// Widths of resized table columns.
export const COL_WIDTHS_KEY = 'uswarm_col_widths';
// Height and collapsed state of each view's detail pane under its list.
export const MODELS_PANE_KEY = 'uswarm_models_pane';
export const DISCOVER_PANE_KEY = 'uswarm_discover_pane';
export const PEERS_PANE_KEY = 'uswarm_peers_pane';
export const POOL_PANE_KEY = 'uswarm_pool_pane';
export const GROUPS_PANE_KEY = 'uswarm_swarms_pane';

// Migration only: the prefix the keys above had before µSwarm took its name. Each key under it is
// moved to its uswarm_ name once, as this module first loads and so before any key is read, so
// that conversations (and their closed-tab copies), the theme, the views and the welcome flag
// survive. A key already under the new name is kept, and the old one dropped; one that cannot be
// written is left under its old name for the next load.
const EARLIER_PREFIX = 'sidecar_';
const PREFIX = 'uswarm_';

export function moveEarlierKeys(store?: Storage) {
  try {
    const saved = store ?? localStorage;
    for (const key of Object.keys(saved).filter(name => name.startsWith(EARLIER_PREFIX))) {
      const value = saved.getItem(key);
      const current = PREFIX + key.slice(EARLIER_PREFIX.length);
      if (value !== null && saved.getItem(current) === null) saved.setItem(current, value);
      saved.removeItem(key);
    }
  } catch (e) {
    console.warn('[storage] could not move saved keys to their new names:', e);
  }
}

moveEarlierKeys();
