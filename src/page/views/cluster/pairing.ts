// Connecting the owner's machines into a Cluster: pairing codes, and starting and stopping the cluster.
import * as client from '../../node-api/client.ts';
import { getState, update } from '../../store/store.ts';
import { $ } from '../../components/dom.ts';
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
  await clusterAction(client.pairCluster, { peer_id: peerId, code }, 'Paired');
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
    await clusterAction(client.startClusterPairing, {});
    if (getState().node && !getState().node.settings.pipeline_helper) {
      await saveCluster({ pipeline_helper: true });
    }
  });
  $('cluster-pair').addEventListener('click', pairMachine);
  $('cluster-pair-code').addEventListener('keydown', e => {
    if (e.key !== 'Enter') return;
    e.preventDefault();
    pairMachine();
  });
  $('cluster-start').addEventListener('click', () => clusterAction(client.startCluster, {}, 'Cluster started'));
  $('cluster-stop').addEventListener('click', () => clusterAction(client.stopCluster, {}, 'Cluster stopped'));
}
