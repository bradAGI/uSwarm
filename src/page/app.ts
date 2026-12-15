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
import { mountActivity } from './views/activity.ts';
import { mountComposer } from './views/chat/composer.ts';
import { mountConversationList } from './views/chat/conversation-list.ts';
import { renderChat } from './views/chat/messages.ts';
import { mountModelPicker } from './views/chat/model-picker.ts';
import { mountPairing } from './views/cluster/pairing.ts';
import { mountPoolControls } from './views/cluster/pool-controls.ts';
import { mountPoolModels } from './views/cluster/pool-models.ts';
import { initResizableTables } from './views/components/resizable-tables.ts';
import { mountDialogs } from './views/dialogs.ts';
import { mountDiscoverControls } from './views/discover/discover-controls.ts';
import { mountFirstRun, showDisclaimer } from './views/first-run.ts';
import { mountModelTable } from './views/models/model-table.ts';
import { mountModelsView } from './views/models/models-view.ts';
import { mountRowMenu } from './views/models/row-menu.ts';
import { mountWanted } from './views/models/wanted.ts';
import { mountNetworkFilters } from './views/models/network-filters.ts';
import { renderNodeState, showNodeOffline } from './views/page.ts';
import { mountPeers } from './views/peers.ts';
import { mountApiKeys } from './views/settings/api-keys.ts';
import { mountDesktop } from './views/settings/desktop.ts';
import { mountEngines } from './views/settings/engines.ts';
import { mountPathPickers } from './views/settings/path-pickers.ts';
import { mountPayments } from './views/settings/payments.ts';
import { mountSettingsForm } from './views/settings/settings-form.ts';
import { mountSidebar, switchView } from './views/sidebar.ts';
import { mountStatusBar } from './views/status-bar.ts';
import { mountSwarms } from './views/swarms.ts';
import { mountTheme } from './views/theme.ts';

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
