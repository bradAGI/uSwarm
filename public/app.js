// The page is a view of the local Sidecar node: it draws the state the node
// pushes and sends chats and settings back. All inference and peer traffic
// happen in the node.
//
// This is the composition root: the store holds the page's state (store/), the node is reached
// only through api/, and the views (views/) draw the state and wire the page's controls to
// actions. See public/README.md.
import { connectNodeEvents } from './api/events.js';
import { receiveNodeState } from './store/actions/node.js';
import { subscribe } from './store/store.js';
import { mountActivity } from './views/activity.js';
import { mountComposer } from './views/chat/composer.js';
import { mountConversationList } from './views/chat/conversation-list.js';
import { renderChat } from './views/chat/messages.js';
import { mountModelPicker } from './views/chat/model-picker.js';
import { mountPairing } from './views/cluster/pairing.js';
import { mountPoolControls } from './views/cluster/pool-controls.js';
import { mountPoolModels } from './views/cluster/pool-models.js';
import { initResizableTables } from './views/components/resizable-tables.js';
import { mountDialogs } from './views/dialogs.js';
import { mountDiscoverControls } from './views/discover/discover-controls.js';
import { mountFirstRun, showDisclaimer } from './views/first-run.js';
import { mountModelTable } from './views/models/model-table.js';
import { mountModelsView } from './views/models/models-view.js';
import { mountRowMenu } from './views/models/row-menu.js';
import { mountWanted } from './views/models/wanted.js';
import { mountNetworkFilters } from './views/network-filters.js';
import { renderNodeState, showNodeOffline } from './views/page.js';
import { mountPeers } from './views/peers.js';
import { mountApiKeys } from './views/settings/api-keys.js';
import { mountDesktop } from './views/settings/desktop.js';
import { mountEngines } from './views/settings/engines.js';
import { mountPathPickers } from './views/settings/path-pickers.js';
import { mountPayments } from './views/settings/payments.js';
import { mountSettingsForm } from './views/settings/settings-form.js';
import { mountSidebar, switchView } from './views/sidebar.js';
import { mountStatusBar } from './views/status-bar.js';
import { mountSwarms } from './views/swarms.js';
import { mountTheme } from './views/theme.js';

// Every state the node pushes is drawn, the first one in full.
let firstNodeState = true;
subscribe((_, patch) => {
  if (!('node' in patch)) return;
  const first = firstNodeState;
  firstNodeState = false;
  renderNodeState(first);
});

// The views wire their controls, in page order.
mountStatusBar();
mountSidebar();
mountModelTable();
mountRowMenu();
mountWanted();
mountDiscoverControls();
mountModelsView();
mountNetworkFilters();
mountPeers();
mountActivity();
mountConversationList();
mountModelPicker();
mountComposer();
mountSettingsForm();
mountEngines();
mountPoolModels();
mountPoolControls();
mountPairing();
mountPathPickers();
mountSwarms();
mountApiKeys();
mountDesktop();
mountPayments();
mountDialogs();
mountTheme();
mountFirstRun();

// The node pushes its state from now on, and the page starts on the chat.
connectNodeEvents({ onState: receiveNodeState, onError: showNodeOffline });

initResizableTables();
switchView('chat');
renderChat();
showDisclaimer();
