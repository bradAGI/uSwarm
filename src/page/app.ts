// The page is a view of the local µSwarm node: it draws the state the node
// pushes and sends chats and settings back. All inference and peer traffic
// happen in the node.
//
// This is the composition root: the store holds the page's state (store/), the node is reached
// only through node-api/, and the views (views/) draw the state and wire the page's controls to
// actions. See src/page/README.md.
import { connectNodeEvents } from './node-api/events.ts';
import { receiveNodeState } from './store/actions/node.ts';
import { subscribe } from './store/store.ts';
import { mountActivity } from './views/activity/activity-view.ts';
import { mountComposer } from './views/chat/composer.ts';
import { mountConversationList } from './views/chat/conversation-list.ts';
import { renderChat } from './views/chat/messages.ts';
import { mountModelPicker } from './views/chat/model-picker.ts';
import { mountPairing } from './views/cluster/pairing.ts';
import { mountPoolControls } from './views/gpu-pool/pool-controls.ts';
import { mountPoolModels } from './views/gpu-pool/pool-models.ts';
import { watchComputedStyles } from './components/computed-styles.ts';
import { hydrateIcons } from './components/icon.ts';
import { mountTooltips } from './components/tooltip.ts';
import { linkPageTabs } from './views/shell/page-tabs.ts';
import { initResizableTables, mountSortControls } from './components/data-table.ts';
import { mountDialogs } from './views/shell/dialogs.ts';
import { mountDiscoverControls } from './views/discover/discover-controls.ts';
import { mountWelcomeScreen, showDisclaimer } from './views/welcome/welcome-screen.ts';
import { mountModelTable } from './views/models/model-table.ts';
import { mountModelsView, renderModels } from './views/models/models-view.ts';
import { mountRowMenu } from './views/models/row-menu.ts';
import { mountNetworkFilters } from './views/models/network-filters.ts';
import { renderNodeState, showNodeOffline } from './views/shell/node-state.ts';
import { mountPeers } from './views/peers/peers-view.ts';
import { mountApiKeys } from './views/settings/api-keys.ts';
import { mountDesktop } from './views/settings/desktop.ts';
import { mountEngines } from './views/settings/engines.ts';
import { mountPathPickers } from './views/settings/path-pickers.ts';
import { mountSettingsForm } from './views/settings/settings-form.ts';
import { mountSettingsFile } from './views/settings/settings-file.ts';
import { mountSettingsSearch } from './views/settings/settings-search.ts';
import { mountSidebar, switchView } from './views/shell/sidebar.ts';
import { mountStatusBar } from './views/shell/status-bar.ts';
import { mountGroups, renderGroups } from './views/groups/groups-view.ts';
import { mountTheme } from './views/shell/theme.ts';
import { mountDesign } from './views/shell/design.ts';
import { followHashRoute, mountHashRoute } from './views/shell/hash-route.ts';
import { mountShortcuts } from './views/shell/shortcuts.ts';
import { mountNodeLogs } from './views/settings/node-logs.ts';

// Sizes computed from data are set through the CSSOM (components/computed-styles.ts) from the first draw on.
watchComputedStyles();
// The static page's icons, and every tab list tied to its panels, before anything is wired.
hydrateIcons();
linkPageTabs();

// Every state the node pushes is drawn, the first one in full.
let firstNodeState = true;
subscribe((state, patch) => {
  if ('sharingBusy' in patch) {
    if (state.currentView === 'models') renderModels();
    if (state.currentView === 'swarms') renderGroups();
  }
  if (!('node' in patch)) return;
  const first = firstNodeState;
  firstNodeState = false;
  renderNodeState(first);
});

// The views wire their controls, in page order.
mountTooltips();
mountStatusBar();
mountSidebar();
mountModelTable();
mountRowMenu();
mountDiscoverControls();
mountModelsView();
mountNetworkFilters();
mountPeers();
mountActivity();
mountConversationList();
mountModelPicker();
mountComposer();
mountSettingsForm();
mountSettingsSearch();
mountSettingsFile();
mountNodeLogs();
mountEngines();
mountPoolModels();
mountPoolControls();
mountPairing();
mountPathPickers();
mountGroups();
mountApiKeys();
mountDesktop();
mountDialogs();
mountTheme();
mountDesign();
mountShortcuts();
mountHashRoute();
mountWelcomeScreen();

// The node pushes its state from now on.
connectNodeEvents({ onState: receiveNodeState, onError: showNodeOffline });

initResizableTables();
mountSortControls();
// The page starts on the chat, unless its address names another view (views/shell/hash-route.ts).
switchView('chat');
followHashRoute();
renderChat();
showDisclaimer();
