// Connecting the owner's machines into a Cluster: pairing codes, and starting and stopping the cluster.
import { pairCluster, startCluster, startClusterPairing, stopCluster } from '../../store/actions/gpu-pool.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { getState, update } from '../../store/store.ts';
import { $, part } from '../../components/dom.ts';
import { switchView } from '../shell/sidebar.ts';
import { renderGroups } from '../groups/groups-view.ts';
import { clusterAction, saveCluster, showStatusMessage } from '../gpu-pool/pool-controls.ts';
import { renderGpuPool } from '../gpu-pool/gpu-pool-view.ts';

let groupsConnectMode = 'pair';

export function openGroupsConnect(mode = 'pair', toggle = false) {
  const bar = $('swarms-connect-bar');
  $('swarms-create-bar').hidden = true;
  if (toggle && !bar.hidden && groupsConnectMode === mode) {
    bar.hidden = true;
    update({ pairDrawerOpen: false });
    update({ pairDismissedCode: getState().node?.cluster?.pairing?.code ?? null });
    return;
  }
  groupsConnectMode = mode;
  bar.hidden = false;
  update({ pairDrawerOpen: mode === 'pair' });
  if (mode === 'pair') update({ pairDismissedCode: null });
  else update({ pairDismissedCode: getState().node?.cluster?.pairing?.code ?? null });
  $('cluster-pair-drawer').hidden = mode !== 'pair';
  $('swarms-join-bar').hidden = mode !== 'invite';
  for (const b of $('swarms-connect-mode').querySelectorAll<HTMLElement>('[data-connect-mode]')) {
    b.setAttribute('aria-pressed', String(b.dataset.connectMode === mode));
  }
  if (mode === 'pair') {
    update({ selectedSwarmId: 'devices' });
    renderGroups();
    renderGpuPool();
    $('cluster-pair-code')?.focus();
  } else {
    $('g-invite-in')?.focus();
  }
}
async function pairMachine() {
  const peerId = $<HTMLSelectElement>('cluster-pair-peer').value;
  const code = $<HTMLInputElement>('cluster-pair-code').value.trim();
  if (!peerId || !code) return showStatusMessage('Choose a connected machine and type the code it shows', 'err');
  await clusterAction(pairCluster, { peer_id: peerId, code }, 'Paired');
  if (getState().node.settings.own_machines.includes(peerId)) {
    $<HTMLInputElement>('cluster-pair-code').value = '';
    update({ pairDrawerOpen: false });
    renderGpuPool();
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountPairing() {
  $('swarms-tb-connect').addEventListener('click', () => openGroupsConnect(groupsConnectMode, true));
  $('peers-tb-connect').addEventListener('click', () => {
    switchView('swarms');
    openGroupsConnect('pair', false);
  });
  $('swarms-connect-mode').addEventListener('click', e => {
    const mode = (e.target as HTMLElement).closest<HTMLElement>('[data-connect-mode]')?.dataset.connectMode;
    if (mode) openGroupsConnect(mode, false);
  });
  $('cluster-pair-close').addEventListener('click', () => {
    update({ pairDrawerOpen: false });
    update({ pairDismissedCode: getState().node?.cluster?.pairing?.code ?? null });
    $('swarms-connect-bar').hidden = true;
    $('swarms-join-bar').hidden = true;
    renderGpuPool();
  });
  $('cluster-show-code').addEventListener('click', async () => {
    update({ pairDrawerOpen: true });
    update({ pairDismissedCode: null });
    await clusterAction(startClusterPairing, {});
    const st = getState().node?.settings;
    if (st && !st.pipeline_own_helper && !st.pipeline_helper && !st.pipeline_public_helper) {
      await saveCluster({ pipeline_own_helper: true });
    }
  });
  $('cluster-pair').addEventListener('click', pairMachine);
  $('cluster-pair-code').addEventListener('keydown', e => {
    if (e.key !== 'Enter') return;
    e.preventDefault();
    pairMachine();
  });
  $('cluster-start').addEventListener('click', () => clusterAction(startCluster, {}, 'Cluster started'));
  $('cluster-stop').addEventListener('click', () => clusterAction(stopCluster, {}, 'Cluster stopped'));
}

// The pairing half of Friends & Devices' Connect bar: the machines that may be paired, this
// machine's code while it is shown, and the bar opened while a pairing is under way.
export function renderPairingBar() {
  const { cluster, settings } = getState().node;
  const strangers = getState().node.peers.filter(peer => !settings.own_machines.includes(peer.peer_id));
  const selectedPeer = $<HTMLSelectElement>('cluster-pair-peer').value;
  part('cluster-pair-peer').html = strangers.length
    ? `<option value="">Choose a connected machine</option>${strangers.map(peer => `<option value="${esc(peer.peer_id)}">${esc(peer.nickname ? `${peer.nickname} (${peer.peer_id.slice(0, 12)})` : peer.peer_id.slice(0, 16))}</option>`).join('')}`
    : '<option value="">No other machine is connected</option>';
  if (selectedPeer && strangers.some(peer => peer.peer_id === selectedPeer)) $<HTMLSelectElement>('cluster-pair-peer').value = selectedPeer;
  $('cluster-code').textContent = cluster.pairing ? `${cluster.pairing.code} (expires ${new Date(cluster.pairing.expires_at).toLocaleTimeString()})` : '';
  if (!cluster.pairing) update({ pairDismissedCode: null });
  const activePairing = Boolean(cluster.pairing && cluster.pairing.code !== getState().pairDismissedCode);
  const showPair = getState().pairDrawerOpen || activePairing;
  const connectBar = $('swarms-connect-bar');
  if (connectBar && showPair) {
    connectBar.hidden = false;
    $('cluster-pair-drawer').hidden = false;
    $('swarms-join-bar').hidden = true;
    for (const b of $('swarms-connect-mode').querySelectorAll<HTMLElement>('[data-connect-mode]')) {
      b.setAttribute('aria-pressed', String(b.dataset.connectMode === 'pair'));
    }
  } else if (connectBar && $('swarms-join-bar').hidden) {
    connectBar.hidden = true;
  }

}
