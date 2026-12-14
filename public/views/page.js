// What the page draws whenever the node pushes its state, and what it shows while the node is gone.
import { getState, update } from '../store/store.js';
import { renderActivity } from './activity.js';
import { renderSetup } from './chat/messages.js';
import { renderModelPicker, selectChatModel } from './chat/model-picker.js';
import { findPooledChatModel } from './cluster/pool-controls.js';
import { renderCluster } from './cluster/render-cluster.js';
import { $ } from './components/dom.js';
import { handlePendingLink } from './dialogs.js';
import { renderDiscover } from './discover/discover-list.js';
import { fillWelcomeToggles, renderWelcomeEngine } from './first-run.js';
import { renderModels } from './models/models-view.js';
import { renderLeaderboard, renderModeration, renderPeers } from './peers.js';
import { renderApiKeys } from './settings/api-keys.js';
import { renderDesktopSettings } from './settings/desktop.js';
import { renderEngineChoices, renderEngineFolders, renderManagedEngine, renderPrivacyUi } from './settings/engines.js';
import { fillPayments, renderPayments, renderPaymentsStatus } from './settings/payments.js';
import { fillSettings } from './settings/settings-form.js';
import { renderCreditsKpi, renderNav } from './sidebar.js';
import { renderSharingControl, renderStatusBar } from './status-bar.js';
import { renderGroups } from './swarms.js';

// Draws what the node pushed (store/actions/node.js), `first` the first time.
export function renderNodeState(first) {
  renderNav();
  renderStatusBar();
  renderSharingControl();
  const appVer = getState().node.shell?.version || getState().node.version;
  if (appVer && $('welcome-version')) $('welcome-version').textContent = `Version ${appVer}`;
  // TODO(framework): drawing the state also acts on it: a link handed to the page is opened, and a
  // chat waiting for the pipeline gets its model, here. Those are reactions to a new state, which a
  // framework would run as effects beside the drawing.
  handlePendingLink();
  if (getState().pendingChatPoolRepo && getState().node?.pipeline?.status === 'running') {
    const target = findPooledChatModel(getState().pendingChatPoolRepo);
    if (target) {
      update({ pendingChatPoolRepo: '' });
      selectChatModel(target.model_id);
      if (getState().currentView === 'chat') $('chat-prompt')?.focus();
    }
  }
  if (getState().currentView === 'chat') {
    renderModelPicker();
    renderSetup();
  } else if (getState().currentView === 'models') {
    renderModels();
  } else if (getState().currentView === 'discover') {
    renderDiscover();
  } else if (getState().currentView === 'swarms') {
    renderGroups();
  } else if (getState().currentView === 'pool') {
    renderCluster();
  } else if (getState().currentView === 'peers') {
    renderPeers();
    renderModeration();
    renderLeaderboard();
  } else if (getState().currentView === 'credits') {
    renderCreditsKpi();
    renderActivity();
    renderPayments();
  } else if (getState().currentView === 'settings') {
    renderManagedEngine();
    renderEngineChoices();
    renderEngineFolders();
    renderDesktopSettings();
    renderApiKeys();
    renderPrivacyUi();
  }
  renderPaymentsStatus();
  if (!$('welcome-screen').hidden && getState().welcomeStep === 3) renderWelcomeEngine();
  if (first && !$('welcome-screen').hidden && getState().welcomeStep === 4) fillWelcomeToggles();
  if (first) {
    renderModelPicker();
    renderManagedEngine();
    renderDesktopSettings();
    fillSettings();
    renderPrivacyUi();
    fillPayments();
    renderPayments();
    $('loading-overlay').remove();
  }
}

// The browser reconnects on its own; until then the status bar says the node is gone.
export function showNodeOffline() {
  $('peer-count').textContent = 'Node not running';
  $('peer-count').dataset.state = 'offline';
}
