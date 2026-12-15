// What the page draws whenever the node pushes its state, and what it shows while the node is gone.
import { getState, update } from '../../store/store.ts';
import { renderActivity } from '../activity/activity-view.ts';
import { renderSetup } from '../chat/messages.ts';
import { renderModelPicker, selectChatModel } from '../chat/model-picker.ts';
import { findPooledChatModel } from '../gpu-pool/pool-controls.ts';
import { renderGpuPool } from '../gpu-pool/gpu-pool-view.ts';
import { $ } from '../../components/dom.ts';
import { handlePendingLink } from './dialogs.ts';
import { renderDiscover } from '../discover/discover-list.ts';
import { fillWelcomeToggles, renderWelcomeEngine } from '../welcome/welcome-screen.ts';
import { renderModels } from '../models/models-view.ts';
import { renderLeaderboard, renderModeration, renderPeers } from '../peers/peers-view.ts';
import { renderApiKeys } from '../settings/api-keys.ts';
import { renderDesktopSettings } from '../settings/desktop.ts';
import { renderEngineChoices, renderEngineFolders, renderManagedEngine, renderPrivacyUi } from '../settings/engines.ts';
import { fillPayments, renderPayments, renderPaymentsStatus } from '../settings/payments.ts';
import { fillSettings } from '../settings/settings-form.ts';
import { renderCreditsKpi, renderNav } from './sidebar.ts';
import { renderSharingControl, renderStatusBar } from './status-bar.ts';
import { renderGroups } from '../groups/groups-view.ts';

// Draws what the node pushed (src/page/store/actions/node.ts), `first` the first time.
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
    renderGpuPool();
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
