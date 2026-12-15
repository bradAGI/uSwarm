// The status bar: sharing switch, peers, privacy, transfers, credit, engines, updates and this node's id.
import { formatCredits } from '../../shared/economy/money.ts';
import { fmtSize, peerName, plural } from '../../lib/format.ts';
import { toggleNodeSharing } from '../../store/actions/node.ts';
import { getState, update } from '../../store/store.ts';
import { copyText } from '../../components/copy-button.ts';
import { $ } from '../../components/dom.ts';
import { renderDiscoverDetail } from '../discover/discover-detail.ts';
import { triggerInstallUpdate } from '../settings/desktop.ts';
import { showSettingsSection } from '../settings/settings-form.ts';
import { discoverPaneControl, showCreditsTab, switchView } from './sidebar.ts';

const SHARING_LABELS = {
  active: 'Sharing',
  paused: 'Sharing paused',
  waiting_for_idle: 'Sharing once you are away',
  waiting_for_power: 'Sharing once on AC power',
};

export function renderSharingControl() {
  const button = $('toggle-sharing') as HTMLButtonElement;
  const label = $('toggle-sharing-label');
  if (getState().node.moderation.error) {
    button.className = 'btn btn-warn';
    button.firstChild.textContent = '⚠ ';
    label.textContent = 'Serving halted';
    button.setAttribute('aria-label', 'Serving halted — open sharing settings');
    button.title = getState().node.moderation.error;
    return;
  }
  button.className = 'btn';
  const { status, override } = getState().node.sharing;
  if (override === 'paused') {
    button.firstChild.textContent = '▶ ';
    label.textContent = 'Resume sharing';
    button.setAttribute('aria-label', 'Resume sharing');
    button.title = 'Resume serving peers';
  } else if (override === 'active') {
    button.firstChild.textContent = '⏸ ';
    label.textContent = 'Follow rules';
    button.setAttribute('aria-label', 'Follow sharing rules');
    button.title = 'Follow the sharing rules again';
  } else if (status === 'active') {
    button.firstChild.textContent = '⏸ ';
    label.textContent = 'Pause sharing';
    button.setAttribute('aria-label', 'Pause sharing');
    button.title = 'Pause serving peers (your own chats keep working)';
  } else {
    button.firstChild.textContent = '▶ ';
    label.textContent = 'Share now';
    button.setAttribute('aria-label', 'Share now');
    button.title = 'Serve peers now, overriding the sharing rules';
  }
}

async function toggleSharingAction() {
  if (!getState().node) return;
  if (getState().node.moderation.error) {
    switchView('settings');
    showSettingsSection('sharing');
    $('s-moderation_model').focus();
    return;
  }
  const button = $('toggle-sharing') as HTMLButtonElement;
  button.disabled = true;
  try {
    await toggleNodeSharing();
  } catch (err) {
    console.error('[sharing] could not toggle sharing:', err.message);
  } finally {
    button.disabled = false;
  }
}

export function renderStatusBar() {
  const count = getState().node.peers.length;
  $('peer-count').textContent = plural(count, 'peer');
  $('peer-count').dataset.state = count ? 'ok' : 'idle';
  const transfers = getState().node.transfers ?? [];
  const serving = transfers.filter(item => item.direction === 'serving');
  const asking = transfers.filter(item => item.direction === 'asking');
  const rateText = list => {
    const rate = list.reduce((sum, item) => sum + (item.tokens_per_second ?? 0), 0);
    return rate ? ` · ${rate} tok/s` : '';
  };
  const activeDownloads = (getState().node.downloads ?? []).filter(d => d.status === 'downloading' || d.status === 'verifying');
  const dlRate = activeDownloads.reduce((sum, d) => sum + (d.bytes_per_second ?? 0), 0);
  const liveParts = [
    serving.length && `↑ ${serving.length} serving${rateText(serving)}`,
    asking.length && `↓ ${asking.length} asking${rateText(asking)}`,
    activeDownloads.length && `↓ ${plural(activeDownloads.length, 'file')}${dlRate ? ` · ${fmtSize(dlRate)}/s` : ''}`,
  ].filter(Boolean);
  $('live-transfers').hidden = !liveParts.length;
  $('live-transfers').textContent = liveParts.join(' · ');
  // Swarm ratio pill: credits shared against credits used (full breakdown in the tooltip and Activity).
  const told = getState().node.peers.filter(peer => typeof peer.credit_to_spend === 'number' && Number.isFinite(peer.credit_to_spend));
  const spendable = told.reduce((sum, peer) => sum + peer.credit_to_spend, 0);
  const { served, used } = getState().node.totals;
  const sharedCount = getState().node.engines.flatMap(e => e.models).filter(m => m.shared).length;
  const btSeeds = getState().node.pirateface?.seeding_count ?? 0;
  const lendingGpu = Boolean(getState().node.settings?.pipeline_helper);
  const isContributing = sharedCount > 0 || btSeeds > 0 || lendingGpu;
  const newcomerGrace = used < 50_000;
  const ratioTag = used > 0
    ? (isContributing && served < used ? `Shared ${(served / used).toFixed(2)}× used · Seeding` : `Shared ${(served / used).toFixed(2)}× used`)
    : (served > 0 ? 'Shared, none used' : 'No credit used');
  $('ratio').textContent = ratioTag;
  $('ratio').dataset.spent = formatCredits(used);
  if (told.length) $('ratio').dataset.spendable = spendable;
  else delete $('ratio').dataset.spendable;
  $('ratio').title = `Swarm ratio — credits shared ${formatCredits(served)} · used ${formatCredits(used)}`
    + (told.length ? ` · priority balance ${formatCredits(spendable)}` : '')
    + '. Sharing models or lending your GPU always works at any ratio and unchokes you across the public swarm; idle peers are free for newcomers. Click to open Activity.';
  $('ratio').dataset.state = (used === 0 || served >= used || isContributing || newcomerGrace) ? 'ok' : 'low';
  if (getState().node.moderation.error) {
    $('sharing-state').textContent = 'Sharing halted';
    $('sharing-state').dataset.state = 'halted';
    $('sharing-state').title = `${getState().node.moderation.error}. Click to fix in Network & sharing settings.`;
  } else {
    const btTag = btSeeds > 0 ? ` · ${btSeeds} seeded` : '';
    $('sharing-state').textContent = getState().node.sharing.status === 'active'
      ? (sharedCount || btSeeds ? `${sharedCount ? `Seeding ${sharedCount}` : 'Seeding'}${btTag}` : 'Nothing shared yet')
      : SHARING_LABELS[getState().node.sharing.status];
    $('sharing-state').dataset.state = getState().node.sharing.status;
    $('sharing-state').title = 'Sharing and seeding status. Click to open Network & sharing settings (use Pause sharing in the toolbar to pause).';
  }
  const reachable = getState().node.engines.filter(engine => !engine.error).length;
  const managed = getState().node.managed_engine;
  $('engine-count').textContent = managed?.status === 'running'
    ? 'Engine: Ready'
    : managed?.status === 'installing'
      ? `Installing engine${typeof managed.progress === 'number' ? ` ${managed.progress}%` : '…'}`
      : managed?.installed && reachable === 0
        ? 'Engine: Ready'
        : `Engines ${reachable}/${getState().node.engines.length}`;
  $('engine-count').title = managed?.installed && reachable === 0
    ? 'llama-server is installed and ready — download or start a model to serve it. Click to open Engines settings.'
    : 'Connected inference engines. Click to open Engines settings.';
  $('privacy-state').hidden = !getState().node.settings.privacy_relay_only;
  const selfLabel = getState().node.settings.nickname
    ? peerName({ nickname: getState().node.settings.nickname, peer_id: getState().node.peer_id })
    : `You: ${getState().node.peer_id.slice(0, 8)}`;
  if (!$('self-id').dataset.copying) $('self-id').textContent = `${selfLabel} ⧉`;
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountStatusBar() {
  $('toggle-sharing').addEventListener('click', toggleSharingAction);

  // Clickable status bar actions.
  $('peer-count').addEventListener('click', () => switchView('peers'));
  $('privacy-state').addEventListener('click', () => {
    switchView('settings');
    showSettingsSection('sharing');
  });
  $('live-transfers').addEventListener('click', () => {
    update({ discoverTab: 'transfers' });
    switchView('discover');
    discoverPaneControl.expand();
    renderDiscoverDetail();
  });
  $('ratio').addEventListener('click', () => {
    showCreditsTab('activity');
    switchView('credits');
  });
  $('sharing-state').addEventListener('click', () => {
    switchView('settings');
    showSettingsSection('sharing');
  });
  $('payments-state').addEventListener('click', () => {
    const walletTab = $('credits-wallet-tab');
    if (walletTab) walletTab.hidden = false;
    showCreditsTab('wallet');
    switchView('credits');
  });
  $('open-optional-usdc')?.addEventListener('click', () => {
    const walletTab = $('credits-wallet-tab');
    if (walletTab) walletTab.hidden = false;
    showCreditsTab('wallet');
    switchView('credits');
  });
  $('engine-count').addEventListener('click', () => {
    switchView('settings');
    showSettingsSection('engines');
  });
  $('update-status').addEventListener('click', async () => {
    const upd = getState().node?.shell?.updates;
    if (!upd) return;
    if (upd.status === 'ready') {
      await triggerInstallUpdate();
      return;
    }
    switchView('settings');
    showSettingsSection('general');
  });
  // The button keeps this node's name while it says the id was copied, and the status bar draws it again after.
  $('self-id').addEventListener('click', e => {
    const button = e.currentTarget as HTMLElement;
    if (!getState().node) return;
    copyText(button, getState().node.peer_id, {
      copiedLabel: `${button.textContent.replace(/\s*⧉$/, '')} ✓`,
      onRestored: () => getState().node && renderStatusBar(),
    });
  });
}
