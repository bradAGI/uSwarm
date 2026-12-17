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
// Migration only: the earlier conversation key and recovery prefix, preserved on conflict or quota failure
// until conversations.ts merges or recovers them under the Web Lock.
export const EARLIER_CONVERSATIONS_KEY = 'sidecar_conversations';
export const EARLIER_RECOVERY_PREFIX = 'sidecar_conversations:closing:';
export const LEGACY_HISTORY_KEY = 'mt_chat_history';
// The chat's named system prompts (src/shared/ui/system-presets.ts).
export const SYSTEM_PRESETS_KEY = 'uswarm_system_presets';
// Which columns this viewer shows and how the list is sorted: kept in this browser only.
export const MODEL_VIEW_KEY = 'uswarm_models_view_v2';
export const DISCOVER_VIEW_KEY = 'uswarm_discover_view';
export const PEER_VIEW_KEY = 'uswarm_peers_view';
// Set once the owner has confirmed what to share, even nothing, so that the choice is not asked for again.
export const SHARE_CHOSEN_KEY = 'uswarm_share_chosen';
export const POOL_MODELS_STORAGE_KEY = 'uswarm_pool_models_v2';
export const DISMISSED_POOL_MODELS_KEY = 'uswarm_dismissed_pool_models';
export const THEME_KEY = 'uswarm_theme';
// The page's design, Classic or Studio (views/shell/design.ts); boot.ts reads it under this name too.
export const DESIGN_KEY = 'uswarm_design';
// Whether Studio's sidebar is narrowed to its icon rail (views/shell/sidebar.ts); boot.ts reads it too.
export const SIDEBAR_KEY = 'uswarm_sidebar';
// The width the owner dragged Studio's view panel to (views/shell/sidebar.ts), in pixels.
export const PANEL_WIDTH_KEY = 'uswarm_panel_width';
export const DISCLAIMER_KEY = 'uswarm_welcome_v3_2';
// The sort chosen for each table that sorts through components/data-table.ts, by the table's id.
export const TABLE_SORTS_KEY = 'uswarm_tables_view';
// Widths of resized table columns.
export const COL_WIDTHS_KEY = 'uswarm_col_widths';
// Height, width and collapsed state of each view's detail pane, under its list or beside it.
export const MODELS_PANE_KEY = 'uswarm_models_pane';
export const DISCOVER_PANE_KEY = 'uswarm_discover_pane';
export const PEERS_PANE_KEY = 'uswarm_peers_pane';
export const POOL_PANE_KEY = 'uswarm_pool_pane';
export const GROUPS_PANE_KEY = 'uswarm_swarms_pane';

// Migration only: the prefix the keys above had before µSwarm took its name. Each key under it is
// moved to its uswarm_ name once, as this module first loads and so before any key is read, so
// that conversations (and their closed-tab copies), the theme, the views and the welcome flag
// survive. For conversation keys, a conflict with a different existing value under the new name
// (or a write failure such as QuotaExceededError) leaves the old key intact so conversations.ts
// can merge or recover it under the Web Lock without losing history.
const EARLIER_PREFIX = 'sidecar_';
const PREFIX = 'uswarm_';

const isConversationKey = (key: string) => key === EARLIER_CONVERSATIONS_KEY || key.startsWith(EARLIER_RECOVERY_PREFIX);

export function moveEarlierKeys(store?: Storage) {
  if (!store && typeof localStorage === 'undefined') return;
  let saved: Storage;
  let keys: string[];
  try {
    saved = store ?? localStorage;
    keys = Object.keys(saved).filter(name => name.startsWith(EARLIER_PREFIX));
  } catch (e) {
    console.warn('[storage] could not list saved keys for migration:', e);
    return;
  }
  for (const key of keys) {
    try {
      const value = saved.getItem(key);
      if (value === null) continue;
      const current = PREFIX + key.slice(EARLIER_PREFIX.length);
      const existing = saved.getItem(current);
      if (existing === null) {
        saved.setItem(current, value);
        saved.removeItem(key);
      } else if (!isConversationKey(key) || existing === value) {
        saved.removeItem(key);
      }
      // Conflicting conversation history or recovery journal: leave intact for locked merge in conversations.ts.
    } catch (e) {
      console.warn(`[storage] could not move ${key} to its new name:`, e);
    }
  }
}

moveEarlierKeys();
