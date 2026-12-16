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

export const CONVERSATIONS_KEY = 'sidecar_conversations';
export const LEGACY_HISTORY_KEY = 'mt_chat_history';
// Which columns this viewer shows and how the list is sorted: kept in this browser only.
export const MODEL_VIEW_KEY = 'sidecar_models_view_v2';
export const DISCOVER_VIEW_KEY = 'sidecar_discover_view';
export const PEER_VIEW_KEY = 'sidecar_peers_view';
// Set once the owner has confirmed what to share, even nothing, so that the choice is not asked for again.
export const SHARE_CHOSEN_KEY = 'sidecar_share_chosen';
export const POOL_MODELS_STORAGE_KEY = 'sidecar_pool_models_v2';
export const DISMISSED_POOL_MODELS_KEY = 'sidecar_dismissed_pool_models';
export const THEME_KEY = 'sidecar_theme';
// The page's design, Classic or Studio (views/shell/design.ts); boot.ts reads it under this name too.
export const DESIGN_KEY = 'sidecar_design';
// Whether Studio's sidebar is narrowed to its icon rail (views/shell/sidebar.ts); boot.ts reads it too.
export const SIDEBAR_KEY = 'sidecar_sidebar';
// The width the owner dragged Studio's view panel to (views/shell/sidebar.ts), in pixels.
export const PANEL_WIDTH_KEY = 'sidecar_panel_width';
export const DISCLAIMER_KEY = 'sidecar_welcome_v3_2';
// The sort chosen for each table that sorts through components/data-table.ts, by the table's id.
export const TABLE_SORTS_KEY = 'sidecar_tables_view';
// Widths of resized table columns.
export const COL_WIDTHS_KEY = 'sidecar_col_widths';
// Height, width and collapsed state of each view's detail pane, under its list or beside it.
export const MODELS_PANE_KEY = 'sidecar_models_pane';
export const DISCOVER_PANE_KEY = 'sidecar_discover_pane';
export const PEERS_PANE_KEY = 'sidecar_peers_pane';
export const POOL_PANE_KEY = 'sidecar_pool_pane';
export const GROUPS_PANE_KEY = 'sidecar_swarms_pane';
