// Ties every tab list of the static page to the panel or panels it controls (components/tabs.ts):
// ids on both, `aria-controls` on each tab, `role="tabpanel"` and `aria-labelledby` on each panel.
// A list whose tabs redraw one panel (a details pane) has every tab control that panel.
import { $ } from '../../components/dom.ts';
import { linkTabs } from '../../components/tabs.ts';

// Each tab list, and the panel of one of its tabs.
const PANELS: Record<string, (tab: HTMLElement) => HTMLElement | null> = {
  'peers-top-tabs': tab => $(`peers-${tab.dataset.peersView === 'leaderboard' ? 'leaderboard' : 'list'}-panel`),
  'model-tabs': () => $('model-pane'),
  'discover-tabs': () => $('discover-detail'),
  'swarms-pane-tabs': () => $('swarms-detail'),
  'pool-tabs': tab => $({ general: 'pool-general-panel', details: 'pool-detail-panel', memory: 'pool-memory-panel', advanced: 'pool-advanced-panel', logger: 'pool-logger-panel' }[tab.dataset.poolTab]),
  'peer-tabs': () => $('peer-pane'),
  'activity-tabs': () => $('activity-table'),
  'settings-tabs': tab => (tab.dataset.section === 'payments' ? $('wallet-form') : $(`settings-panel-${tab.dataset.section}`)),
};

export function linkPageTabs() {
  for (const [listId, panelOf] of Object.entries(PANELS)) {
    const list = $(listId);
    if (list) linkTabs(list, panelOf);
  }
}
