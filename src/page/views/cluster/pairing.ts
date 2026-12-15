// Connecting machines: pairing codes, and starting and stopping the cluster and the pipeline.
import { addPoolModel } from '../../store/actions/pool-models.ts';
import * as client from '../../node-api/client.ts';
import { loadPoolModels } from '../../store/pool-models.ts';
import { getState, update } from '../../store/store.ts';
import { $ } from '../components/dom.ts';
import { switchView } from '../sidebar.ts';
import { renderGroups } from '../swarms.ts';
import { clusterAction, saveCluster, showSwarmsStatus } from './pool-controls.ts';
import { renderCluster } from './render-cluster.ts';

let swarmsConnectMode = 'pair';

export function openSwarmsConnect(mode = 'pair', toggle = false) {
  const bar = $('swarms-connect-bar');
  $('swarms-create-bar').hidden = true;
  if (toggle && !bar.hidden && swarmsConnectMode === mode) {
    bar.hidden = true;
    update({ pairDrawerOpen: false });
    update({ pairDismissedCode: getState().node?.cluster?.pairing?.code ?? null });
    return;
  }
  swarmsConnectMode = mode;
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
    renderCluster();
    $('cluster-pair-code')?.focus();
  } else {
    $('g-invite-in')?.focus();
  }
}
async function pairMachine() {
  const peerId = $<HTMLSelectElement>('cluster-pair-peer').value;
  const code = $<HTMLInputElement>('cluster-pair-code').value.trim();
  if (!peerId || !code) return showSwarmsStatus('Choose a connected machine and type the code it shows', 'err');
  await clusterAction(client.pairCluster, { peer_id: peerId, code }, 'Paired');
  if (getState().node.settings.own_machines.includes(peerId)) {
    $<HTMLInputElement>('cluster-pair-code').value = '';
    update({ pairDrawerOpen: false });
    renderCluster();
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountPairing() {
  $('swarms-tb-connect').addEventListener('click', () => openSwarmsConnect(swarmsConnectMode, true));
  $('peers-tb-connect').addEventListener('click', () => {
    switchView('swarms');
    openSwarmsConnect('pair', false);
  });
  $('swarms-connect-mode').addEventListener('click', e => {
    const mode = (e.target as HTMLElement).closest<HTMLElement>('[data-connect-mode]')?.dataset.connectMode;
    if (mode) openSwarmsConnect(mode, false);
  });
  $('cluster-pair-close').addEventListener('click', () => {
    update({ pairDrawerOpen: false });
    update({ pairDismissedCode: getState().node?.cluster?.pairing?.code ?? null });
    $('swarms-connect-bar').hidden = true;
    $('swarms-join-bar').hidden = true;
    renderCluster();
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
  $('pipeline-start').addEventListener('click', async () => {
    const repo = getState().selectedPoolRepo;
    if (!repo) return showSwarmsStatus('Add a model first', 'err');
    const saved = loadPoolModels().find(m => m.repo === repo);
    const swarm = saved?.swarm || getState().node?.settings?.pipeline_swarm || 'auto';
    addPoolModel(repo, swarm);
    const patch: Record<string, unknown> = {};
    if (getState().node?.settings?.pipeline_model_dir !== repo) patch.pipeline_model_dir = repo;
    if (getState().node?.settings?.pipeline_swarm !== swarm) patch.pipeline_swarm = swarm;
    if (getState().node?.pipeline?.status === 'running' || getState().node?.pipeline?.status === 'waiting' || getState().node?.pipeline?.status === 'starting') {
      await clusterAction(client.stopPipeline, {});
    }
    if (Object.keys(patch).length) await saveCluster(patch);
    await clusterAction(client.startPipeline, {}, 'GPU Pool started');
  });
  $('pipeline-stop').addEventListener('click', () => clusterAction(client.stopPipeline, {}, 'GPU Pool stopped'));
  $('pipeline-env-install').addEventListener('click', () => clusterAction(client.installPipelineEnv, {}, 'GPU worker runtime ready'));
  $('pipeline-env-retry').addEventListener('click', () => clusterAction(client.installPipelineEnv, {}, 'GPU worker runtime ready'));
  $('pipeline-env-uninstall').addEventListener('click', () => clusterAction(client.uninstallPipelineEnv, {}, 'GPU worker runtime uninstalled'));
}
