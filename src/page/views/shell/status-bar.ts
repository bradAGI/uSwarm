// The status bar: sharing switch, peers, privacy, transfers, credit, engines, updates and this node's id.
import { formatCredits } from '../../shared/economy/money.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { fmtSize, peerName, plural } from '../../lib/format.ts';
import { toggleNodeSharing } from '../../store/actions/node.ts';
import { getState, update } from '../../store/store.ts';
import { copyText } from '../../components/copy-button.ts';
import { $, part } from '../../components/dom.ts';
import { icon } from '../../components/icon.ts';
import type { IconName } from '../../components/icon.ts';
import { renderDiscoverDetail } from '../discover/discover-detail.ts';
import { triggerInstallUpdate } from '../settings/desktop.ts';
import { showSettingsSection } from '../settings/settings-form.ts';
import { discoverPaneControl, switchView } from './sidebar.ts';

const SHARING_LABELS = {
  active: 'Sharing',
  paused: 'Sharing paused',
  waiting_for_idle: 'Sharing once you are away',
  waiting_for_power: 'Sharing once on AC power',
};

export function renderSharingControl() {
  const button = $('toggle-sharing') as HTMLButtonElement;
  const label = $('toggle-sharing-label');
  const setIcon = (name: IconName) => part('toggle-sharing-icon').html = icon(name);
  const tip = (text: string) => { button.dataset.tip = text; };
  if (getState().node.moderation.error) {
    button.className = 'btn btn-warn';
    setIcon('alert');
    label.textContent = 'Serving halted';
    button.setAttribute('aria-label', 'Serving halted — open sharing settings');
    tip(getState().node.moderation.error);
    return;
  }
  button.className = 'btn';
  const { status, override } = getState().node.sharing;
  if (override === 'paused') {
    setIcon('play');
    label.textContent = 'Resume sharing';
    button.setAttribute('aria-label', 'Resume sharing');
    tip('Resume serving peers');
  } else if (override === 'active') {
    setIcon('pause');
    label.textContent = 'Follow rules';
    button.setAttribute('aria-label', 'Follow sharing rules');
    tip('Follow the sharing rules again');
  } else if (status === 'active') {
    setIcon('pause');
    label.textContent = 'Pause sharing';
    button.setAttribute('aria-label', 'Pause sharing');
    tip('Pause serving peers (your own chats keep working)');
  } else {
    setIcon('play');
    label.textContent = 'Share now';
    button.setAttribute('aria-label', 'Share now');
    tip('Serve peers now, overriding the sharing rules');
  }
}

async function toggleSharingAction() {
  if (!getState().node) return;
  if (getState().node.moderation.error) {
    switchView('settings');
    showSettingsSection('limits');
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
  // The figures Studio's system card shows as label and value rows; the words stay the buttons' names.
  const direct = getState().node.peers.filter(peer => peer.connection?.kind === 'direct').length;
  const relayed = getState().node.peers.filter(peer => peer.connection && peer.connection.kind !== 'direct').length;
  $('peer-count').dataset.value = !count ? '0'
    : direct === count ? `${count} direct`
      : relayed === count ? `${count} relayed`
        : [String(count), direct ? `${direct} direct` : '', relayed ? `${relayed} relayed` : ''].filter(Boolean).join(' · ');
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
    serving.length && `${serving.length} serving${rateText(serving)}`,
    asking.length && `${asking.length} asking${rateText(asking)}`,
    activeDownloads.length && `${plural(activeDownloads.length, 'file')} downloading${dlRate ? ` · ${fmtSize(dlRate)}/s` : ''}`,
  ].filter(Boolean);
  $('live-transfers').hidden = !liveParts.length;
  $('live-transfers').textContent = liveParts.join(' · ');
  // Swarm ratio pill: Swarm Points earned sharing against points used (full breakdown in the tooltip and Activity).
  const told = getState().node.peers.filter(peer => typeof peer.credit_to_spend === 'number' && Number.isFinite(peer.credit_to_spend));
  const spendable = told.reduce((sum, peer) => sum + peer.credit_to_spend, 0);
  const { served, used } = getState().node.totals;
  const sharedCount = getState().node.engines.flatMap(e => e.models).filter(m => m.shared).length;
  const seededCount = (getState().node.seeded_models ?? []).filter(m => m.seeding_publicly).length;
  const lendingGpu = Boolean(getState().node.settings?.pipeline_helper || getState().node.settings?.pipeline_public_helper);
  const isContributing = sharedCount > 0 || seededCount > 0 || lendingGpu;
  const newcomerGrace = used < 50_000;
  const ratioTag = used > 0
    ? (isContributing && served < used ? `Ratio ${(served / used).toFixed(2)}× · Seeding` : `Ratio ${(served / used).toFixed(2)}×`)
    : (served > 0 ? 'Ratio ∞' : 'Ratio 1.00×');
  // The words, then (shown by Studio only) a meter of the share you shared and what you may spend.
  const sharedPct = served + used ? Math.round((served / (served + used)) * 100) : 0;
  const spend = told.length ? `<span class="status-extra__row"><span>can spend</span><span><strong>${esc(formatCredits(spendable))}</strong> pts</span></span>` : '';
  part('ratio').html = `${esc(ratioTag)}<span class="status-extra" aria-hidden="true"><i class="status-extra__meter"><b data-fill="${esc(sharedPct)}"></b></i>${spend}</span>`;
  $('ratio').dataset.value = used > 0 ? `${(served / used).toFixed(2)}×` : served > 0 ? '∞' : '1.00×';
  $('ratio').dataset.spent = formatCredits(used);
  if (told.length) $('ratio').dataset.spendable = String(spendable);
  else delete $('ratio').dataset.spendable;
  $('ratio').dataset.tip = `Swarm ratio — Swarm Points shared ${formatCredits(served)} · used ${formatCredits(used)}`
    + (told.length ? ` · priority balance ${formatCredits(spendable)}` : '')
    + '. Sharing models or lending your GPU always works at any ratio and unchokes you across the public swarm; idle peers are free for newcomers. Click to open Activity.';
  $('ratio').dataset.state = (used === 0 || served >= used || isContributing || newcomerGrace) ? 'ok' : 'low';
  if (getState().node.moderation.error) {
    $('sharing-state').textContent = 'Sharing halted';
    $('sharing-state').dataset.state = 'halted';
    $('sharing-state').dataset.tip = `${getState().node.moderation.error}. Click to fix in Sharing & seeding settings.`;
  } else {
    const seedTag = seededCount > 0 ? ` · ${seededCount} seeded` : '';
    $('sharing-state').textContent = getState().node.sharing.status === 'active'
      ? (sharedCount || seededCount ? `${sharedCount ? `Seeding ${sharedCount}` : 'Seeding'}${seedTag}` : 'Nothing shared yet')
      : SHARING_LABELS[getState().node.sharing.status];
    $('sharing-state').dataset.state = getState().node.sharing.status;
    $('sharing-state').dataset.tip = 'Sharing and seeding status. Click to open Sharing & seeding settings (use Pause sharing in the toolbar to pause).';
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
  $('engine-count').dataset.value = `${reachable}/${getState().node.engines.length}`;
  $('engine-count').dataset.tip = managed?.installed && reachable === 0
    ? 'llama-server is installed and ready — download or start a model to serve it. Click to open Engines settings.'
    : 'Connected inference engines. Click to open Engines settings.';
  $('privacy-state').hidden = !getState().node.settings.privacy_relay_only;
  const selfLabel = getState().node.settings.nickname
    ? peerName({ nickname: getState().node.settings.nickname, peer_id: getState().node.peer_id })
    : `You: ${getState().node.peer_id.slice(0, 8)}`;
  if (!$('self-id-label').dataset.copying) $('self-id-label').textContent = selfLabel;
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountStatusBar() {
  $('toggle-sharing').addEventListener('click', toggleSharingAction);

  // Clickable status bar actions.
  $('peer-count').addEventListener('click', () => switchView('peers'));
  $('privacy-state').addEventListener('click', () => {
    switchView('settings');
    showSettingsSection('privacy');
  });
  $('live-transfers').addEventListener('click', () => {
    update({ discoverTab: 'transfers' });
    switchView('discover');
    discoverPaneControl.expand();
    renderDiscoverDetail();
  });
  $('ratio').addEventListener('click', () => switchView('credits'));
  $('sharing-state').addEventListener('click', () => {
    switchView('settings');
    showSettingsSection('sharing');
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
  $('self-id').addEventListener('click', () => {
    const label = $('self-id-label');
    if (!getState().node) return;
    copyText(label, getState().node.peer_id, {
      copiedLabel: 'Peer ID copied',
      onRestored: () => getState().node && renderStatusBar(),
    });
  });
}
