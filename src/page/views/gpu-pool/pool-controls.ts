// The GPU Pool & Split controls: saving hardware/cluster settings, starting/stopping/removing
// splits (from Library or GPU Pool), shard cache management, and adding split models.
import { ApiClient } from '../../shared/protocol/api-client.ts';
import { clearShardCache, installPipelineEnv, startPipelineCommand, stopPipeline, uninstallPipelineEnv } from '../../store/actions/gpu-pool.ts';
import { fmtSize } from '../../lib/format.ts';
import { sendCommand } from '../../store/actions/node.ts';
import { addPoolModel, removePoolModel } from '../../store/actions/gpu-pool-models.ts';
import { loadPoolModels } from '../../store/gpu-pool-models.ts';
import { saveSettings } from '../../store/actions/settings.ts';
import { chatModels, modelRows, rowKey } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { selectChatModel } from '../chat/model-picker.ts';
import { icon } from '../../components/icon.ts';
import { $, drawnParts } from '../../components/dom.ts';
import { wireTableSorts } from '../../components/data-table.ts';
import { showStatus } from '../../components/toast.ts';
import { renderModels, renderModelsAlert } from '../models/models-view.ts';
import { switchActiveNode } from '../shell/device-switcher.ts';
import { renderNav, switchView } from '../shell/sidebar.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { button } from '../../components/button.ts';
import { closeDialog, DIALOG_DESCRIPTION_ID, openDialog } from '../../components/dialog.ts';
import { confirmDialog } from '../../components/confirm-dialog.ts';
import { estimateModelGb, findLivePoolMatch, machineName, poolModelDisplayName, savingCluster } from './pool-models.ts';
import { renderGpuPool } from './gpu-pool-view.ts';

export function showStatusMessage(message, tone) {
  const view = getState().currentView;
  if (view === 'models') {
    update(tone === 'err' ? { modelsError: message, modelsNotice: '' } : { modelsNotice: message, modelsError: '' });
    renderModelsAlert();
    return;
  }
  const targetId = view === 'pool' ? 'pool-status' : 'swarms-status';
  showStatus($(targetId), message, tone);
}

export async function saveCluster(patch, keys = Object.keys(patch)) {
  for (const key of keys) savingCluster.add(key);
  let ok = false;
  try {
    await saveSettings(patch);
    showStatusMessage('Saved', 'ok');
    ok = true;
  } catch (err) {
    showStatusMessage(Object.values(err.errors ?? {}).join('; ') || err.message, 'err');
  } finally {
    for (const key of keys) savingCluster.delete(key);
    for (const id of ['cluster-helpers', 'pool-tbody', 'models-tbody']) drawnParts.delete(id);
    renderNav();
    if (getState().currentView === 'models') renderModels();
    renderGpuPool();
  }
  return ok;
}

export async function clusterAction(endpoint, body, done?: string) {
  try {
    await sendCommand(endpoint, body);
    if (done) showStatusMessage(done, 'ok');
  } catch (err) {
    showStatusMessage(err.message, 'err');
  }
}

export function openLiveChatModel(modelId: string) {
  update({ pendingChatPoolRepo: '' });
  selectChatModel(modelId);
  switchView('chat');
  $('chat-prompt')?.focus();
}

// Opens Library filtered to Split across GPUs with the matching split row selected.
export function openSplitInLibrary(repo: string) {
  const clean = String(repo || '').trim();
  update({ modelsQuery: '', selectedPoolRepo: clean });
  const match = modelRows().find(row => row.pool_repo && row.pool_repo.toLowerCase() === clean.toLowerCase());
  update({ selectedKey: match ? rowKey(match) : `pool:${clean}` });
  switchView('models', 'split');
}

// Escalates a model from Library or Get Models into Library → Split across GPUs without starting yet.
export async function escalateModelToPool(repo: string) {
  const clean = String(repo || '').trim();
  if (!clean) return;
  const swarm = getState().node?.settings?.pipeline_swarm || 'auto';
  addPoolModel(clean, swarm);
  update({ selectedPoolRepo: clean, selectedKey: `pool:${clean}` });
  const active = getState().node?.pipeline?.status === 'running' || getState().node?.pipeline?.status === 'waiting' || getState().node?.pipeline?.status === 'starting';
  if (!active) await saveCluster({ pipeline_model_dir: clean, pipeline_swarm: swarm });
  switchView('models', 'split');
}

// Guard before any multi-GPU split start:
// if a peer or local engine already serves this model, offer instant Chat before downloading shards.
// Returns true ONLY when the user explicitly chooses to split across GPUs (or when no live copy exists).
export function confirmStartOrChatLive(repo: string): Promise<boolean> {
  const match = findLivePoolMatch(repo);
  if (!match) return Promise.resolve(true);
  const estGb = estimateModelGb(repo, null);
  const speedPart = match.tps ? ` (${match.tps} tok/s)` : '';
  const sizeLine = estGb > 0
    ? `Splitting ${repo} across GPUs needs ~${estGb} GB estimated memory (the shard download may be larger).`
    : `Splitting ${repo} across GPUs will download its shards first.`;
  return new Promise(resolve => {
    let splitAnyway = false;
    const modal = openDialog({
      title: `Already live on ${match.source}`,
      titleTag: 'h3',
      role: 'alertdialog',
      described: true,
      body: `<div class="prose" id="${DIALOG_DESCRIPTION_ID}">
        <p><strong>${esc(match.name)}</strong> is already ready on <strong>${esc(match.source)}</strong>${esc(speedPart)} — chatting with it directly needs no download or layer split.</p>
        <p>${esc(sizeLine)}</p>
      </div>
      <div class="modal-actions">
        ${button({ tip: 'Download shards and split this model across GPUs anyway', label: 'Split across GPUs anyway', data: { action: 'poolGuard', choice: 'split' } })}
        ${button({ tip: `Chat with ${match.name} on ${match.source} without downloading`, label: 'Open in Chat', html: icon('chat'), kind: 'primary', data: { action: 'poolGuard', choice: 'chat' } })}
      </div>`,
      onClose: () => resolve(splitAnyway),
      actions: {
        poolGuard(control) {
          const choice = control.dataset.choice;
          if (choice === 'split') {
            splitAnyway = true;
            closeDialog();
            return;
          }
          closeDialog();
          openLiveChatModel(match.modelId);
        },
      },
    });
    modal.querySelector<HTMLElement>('[data-choice="chat"]')?.focus();
  });
}

export function findPooledChatModel(repo) {
  const clean = String(repo || '').trim().toLowerCase();
  const pipeUrl = getState().node?.pipeline?.url || '';
  const models = chatModels();
  return models.find(m => m.local && pipeUrl && m.engine_url === pipeUrl)
    ?? models.find(m => m.local && clean && (String(m.name || '').toLowerCase() === clean || String(m.repository || '').toLowerCase() === clean))
    ?? null;
}

// When All Cloud is ON and a single paired `own_machines` GPU server can run 100% of `repo`
// locally (either because it's the only available remote GPU or its VRAM fits the model alone),
// start the model directly on that server instead of driving every decode step over Wi-Fi/WAN.
// This unlocks local multi-GPU Tensor Parallel (TP=2+) and 0 ms decode-loop RTT (~2.5-3x faster),
// while the live model immediately appears in this device's Chat over normal streaming inference.
async function tryDelegateAllCloudToOwnHost(repo: string, swarm: string): Promise<boolean> {
  const node = getState().node;
  if (!node || getState().activeTargetPeerId) return false;
  if (!node.settings?.pipeline_all_cloud) return false;
  const ownIds = new Set<string>(node.settings?.own_machines ?? []);
  if (!ownIds.size) return false;
  const want = repo.trim().toLowerCase();
  const estGb = estimateModelGb(repo, node.pipeline);
  const poolPeers = (node.peers ?? []).filter(p => p.gpu_pool && !p.gpu_pool.busy && (
    swarm === 'private'
      ? ownIds.has(p.peer_id)
      : swarm === 'public'
        ? (p.gpu_pool.public || ownIds.has(p.peer_id))
        : swarm === 'auto'
          ? (ownIds.has(p.peer_id) || p.gpu_pool.public)
          : (Array.isArray(p.groups) && p.groups.includes(swarm))
  ));
  const ownCandidates = poolPeers.filter(p => ownIds.has(p.peer_id)).filter(p => {
    const vramGb = (Number(p.gpu_pool?.vram_mb) || 0) / 1024;
    if (poolPeers.length === 1) return vramGb > 0;
    return estGb > 0 && vramGb >= estGb * 0.92;
  });
  if (!ownCandidates.length) return false;
  // Prefer a paired server that already has this model warm on disk, then highest VRAM.
  ownCandidates.sort((a, b) => {
    const aWarm = (a.gpu_pool?.cached_models ?? []).some(r => String(r).toLowerCase() === want) ? 1 : 0;
    const bWarm = (b.gpu_pool?.cached_models ?? []).some(r => String(r).toLowerCase() === want) ? 1 : 0;
    if (aWarm !== bWarm) return bWarm - aWarm;
    return (Number(b.gpu_pool?.vram_mb) || 0) - (Number(a.gpu_pool?.vram_mb) || 0);
  });
  const target = ownCandidates[0];
  const label = target.nickname || machineName(target.peer_id);
  try {
    const remote = new ApiClient({ baseUrl: `/api/remote/${encodeURIComponent(target.peer_id)}` });
    const remoteState = await remote.getState();
    if (remoteState?.settings?.pipeline_all_cloud) {
      await remote.updateSettings({ pipeline_all_cloud: false });
    }
    showStatusMessage(`Starting ${poolModelDisplayName(repo)} directly on ${label} for full local GPU speed (0 ms per-token lag)…`, 'ok');
    await remote.startPipeline({ model_dir: repo, swarm: 'private' });
    showStatusMessage(`Running ${poolModelDisplayName(repo)} directly on ${label} — ready in Chat!`, 'ok');
    return true;
  } catch {
    return false;
  }
}

export async function startSplitModel(repoArg?: string) {
  const repo = String(repoArg || getState().selectedPoolRepo || '').trim();
  if (!repo) return showStatusMessage('Add a split model first', 'err');
  update({ selectedPoolRepo: repo, modelsNotice: '', modelsError: '' });
  renderModelsAlert();
  if (!await confirmStartOrChatLive(repo)) return;
  const saved = loadPoolModels().find(m => m.repo === repo);
  const swarm = saved?.swarm || getState().node?.settings?.pipeline_swarm || 'auto';
  addPoolModel(repo, swarm);
  if (getState().node?.pipeline?.status === 'running' || getState().node?.pipeline?.status === 'waiting' || getState().node?.pipeline?.status === 'starting') {
    await clusterAction(stopPipeline, {});
  }
  if (await tryDelegateAllCloudToOwnHost(repo, swarm)) return;
  const patch: Record<string, unknown> = {};
  if (getState().node?.settings?.pipeline_model_dir !== repo) patch.pipeline_model_dir = repo;
  if (getState().node?.settings?.pipeline_swarm !== swarm) patch.pipeline_swarm = swarm;
  if (Object.keys(patch).length) await saveCluster(patch);
  await clusterAction(startPipelineCommand, {}, 'Multi-GPU split started');
}

export async function stopSplitModel() {
  await clusterAction(stopPipeline, {}, 'Multi-GPU split stopped');
}

function buildLendOffPatch(nodeState) {
  const patch: Record<string, unknown> = {
    pipeline_own_helper: false,
    pipeline_helper: false,
    pipeline_public_helper: false,
  };
  const rawConfigs = nodeState?.settings?.pipeline_gpu_configs;
  if (rawConfigs && typeof rawConfigs === 'object' && !Array.isArray(rawConfigs) && Object.keys(rawConfigs).length > 0) {
    const nextConfigs: Record<string, { use: boolean; lend: 'off' | 'own' | 'private' | 'public'; max_vram_gb: number }> = {};
    for (const [idx, prev] of Object.entries<any>(rawConfigs)) {
      nextConfigs[idx] = {
        use: prev?.use !== false,
        lend: 'off',
        max_vram_gb: Number(prev?.max_vram_gb || 0),
      };
    }
    patch.pipeline_gpu_configs = nextConfigs;
  }
  return patch;
}

// Stops any active GPU Pool split/helping and turns GPU lending Off on this device AND every
// connected paired `own_machines` device (e.g. home GPU servers) in one click.
export async function disconnectAllMyGpus() {
  const node = getState().node;
  if (!node) return;
  const activeRemote = Boolean(getState().activeTargetPeerId);
  let disconnected = 0;
  try {
    const localPipe = node.pipeline;
    if (localPipe && (['running', 'starting', 'waiting'].includes(localPipe.status) || (localPipe.helping?.length ?? 0) > 0)) {
      await stopPipeline().catch(() => {});
    }
    await saveCluster(buildLendOffPatch(node));
    disconnected++;
    if (!activeRemote) {
      const ownIds = new Set<string>(node.settings?.own_machines ?? []);
      const connectedOwn = (node.peers ?? []).filter(p => ownIds.has(p.peer_id));
      await Promise.allSettled(connectedOwn.map(async peer => {
        const remote = new ApiClient({ baseUrl: `/api/remote/${encodeURIComponent(peer.peer_id)}` });
        const remoteState = await remote.getState().catch(() => null);
        await remote.stopPipeline().catch(() => {});
        await remote.updateSettings(buildLendOffPatch(remoteState)).catch(() => {});
        disconnected++;
      }));
    }
    const label = disconnected > 1
      ? `Disconnected all GPUs across ${disconnected} devices (lending turned off)`
      : 'Disconnected all GPUs on this device (lending turned off)';
    showStatusMessage(label, 'ok');
  } catch (err) {
    showStatusMessage(err?.message || 'Could not disconnect all GPUs', 'err');
  }
}

export async function restartSplitModel() {
  const repo = getState().selectedPoolRepo || getState().node?.pipeline?.model || getState().node?.settings?.pipeline_model_dir || '';
  await clusterAction(stopPipeline, {}, 'Restarting with new split settings…');
  if (repo) await startSplitModel(repo);
}

export async function removeSelectedPoolModel(repo) {
  if (!repo) return;
  removePoolModel(repo);
  if (getState().selectedKey === `pool:${repo}`) update({ selectedKey: '' });
  const configured = (getState().node?.settings?.pipeline_model_dir || '').trim();
  const p = getState().node?.pipeline;
  const stoppedOrFailed = !p || p.status === 'stopped' || p.status === 'failed';
  if (configured && configured.toLowerCase() === String(repo).trim().toLowerCase() && stoppedOrFailed) {
    await saveCluster({ pipeline_model_dir: '' });
  } else {
    renderNav();
    if (getState().currentView === 'models') renderModels();
    renderGpuPool();
  }
}

// Permanently deletes cached shard files for `repo` from the active device's models folder
// (`pipeline-shards/` and `models--*`), leaving `~/.cache/huggingface` and external symlink targets untouched.
export async function deleteCachedPoolModel(repo: string) {
  if (!repo) return;
  const targetLabel = getState().activeTargetPeerId
    ? (getState().node?.settings?.nickname || machineName(getState().activeTargetPeerId))
    : 'this device';
  const confirmed = await confirmDialog({
    title: 'Delete cached model from disk?',
    message: `Permanently delete cached files for ${poolModelDisplayName(repo)} (${repo}) from ${targetLabel}'s disk?\n\nExternal symlink targets are left untouched. You can download it again later.`,
    confirmLabel: 'Delete from disk',
    danger: true,
  });
  if (!confirmed) return;
  update({ modelsError: '', modelsNotice: '' });
  try {
    const { removed, kept, freed_bytes: freed } = await clearShardCache({ repo });
    if (kept.length && !removed.length) {
      update({ modelsError: `Cannot delete ${poolModelDisplayName(repo)} while it is active in a running pool. Stop the split first.` });
    } else if (removed.length) {
      removePoolModel(repo);
      if (getState().selectedKey === `pool:${repo}`) update({ selectedKey: '' });
      const configured = (getState().node?.settings?.pipeline_model_dir || '').trim();
      if (configured && configured.toLowerCase() === repo.trim().toLowerCase()) {
        await saveCluster({ pipeline_model_dir: '' });
      }
      const freedNote = freed > 0 ? ` (${fmtSize(freed)} freed)` : '';
      update({ modelsNotice: `Deleted ${poolModelDisplayName(repo)} from ${targetLabel}${freedNote}.` });
      showStatusMessage(`Deleted ${poolModelDisplayName(repo)}${freedNote}`, 'ok');
    } else {
      update({ modelsNotice: `No cached files for ${poolModelDisplayName(repo)} were found on ${targetLabel}.` });
    }
  } catch (err) {
    update({ modelsError: err?.message || 'Could not delete cached shards from disk' });
  }
  renderModelsAlert();
  renderNav();
  if (getState().currentView === 'models') renderModels();
  renderGpuPool();
}

export async function forgetPoolMachine(peerId: string) {
  if (!peerId) return;
  if (!await confirmDialog({ title: 'Forget this machine?', message: 'It leaves the pool and is no longer one of your own machines. Pair it again with a new code to undo this.', confirmLabel: 'Forget machine', danger: true })) return;
  const without = list => list.filter(id => id !== peerId);
  await saveCluster({
    own_machines: without(getState().node.settings.own_machines),
    cluster_helpers: without(getState().node.settings.cluster_helpers),
    pipeline_helpers: without(getState().node.settings.pipeline_helpers ?? []),
  });
}

function isValidPoolModelRef(v) {
  if (typeof v !== 'string' || !v || v.length > 4096 || v.includes('\0')) return false;
  return v.startsWith('/') || /^[A-Za-z]:[\\/]/.test(v) || /^[\w.-]+\/[\w.-]+$/.test(v);
}

async function confirmAddPoolModel() {
  const raw = ($<HTMLInputElement>('pool-inline-repo').value.trim() || $<HTMLSelectElement>('c-pipeline_model_select').value.trim());
  if (!raw) return showStatusMessage('Choose a model or paste a Hugging Face repo like Qwen/Qwen4-35B-A3B-FP8', 'err');
  if (!isValidPoolModelRef(raw)) {
    return showStatusMessage('Must be an absolute model snapshot folder path or a Hugging Face repo id (org/model)', 'err');
  }
  const swarm = $<HTMLSelectElement>('pool-add-swarm').value || 'auto';
  const active = getState().node?.pipeline?.status === 'running' || getState().node?.pipeline?.status === 'waiting' || getState().node?.pipeline?.status === 'starting';
  if (!active) {
    const ok = await saveCluster({ pipeline_model_dir: raw, pipeline_swarm: swarm });
    if (!ok) return;
  }
  addPoolModel(raw, swarm);
  update({ selectedKey: `pool:${raw}`, selectedPoolRepo: raw, modelsError: '' });
  $<HTMLInputElement>('pool-inline-repo').value = '';
  $<HTMLSelectElement>('c-pipeline_model_select').value = '';
  $('pool-add-bar').hidden = true;
  renderNav();
  if (getState().currentView === 'models') renderModels();
  if (getState().currentView === 'pool') renderGpuPool();
}

// Wires GPU Pool & Split controls; app.ts calls it once, in page order.
export function mountPoolControls() {
  // The Available GPUs table and the logger inside GPU Pool.
  wireTableSorts($('view-pool'), () => renderGpuPool());
  $('pipeline-start').addEventListener('click', () => void startSplitModel());
  $('pipeline-stop').addEventListener('click', () => void stopSplitModel());
  $('pipeline-env-install').addEventListener('click', () => clusterAction(installPipelineEnv, {}, 'GPU worker runtime ready'));
  $('pipeline-env-retry').addEventListener('click', () => clusterAction(installPipelineEnv, {}, 'GPU worker runtime ready'));
  $('pipeline-env-uninstall').addEventListener('click', async () => {
    if (await confirmDialog({ title: 'Uninstall the pool\'s runtime?', message: 'Its files are removed from this device. The pool downloads them again the next time it needs them.', confirmLabel: 'Uninstall', danger: true })) clusterAction(uninstallPipelineEnv, {}, 'GPU worker runtime uninstalled');
  });
  $('pool-clear-cache').addEventListener('click', async () => {
    if (!await confirmDialog({
      title: 'Clear the shard cache now?',
      message: 'The layer shards cached in your models folder are deleted, except those of a model a pool runs, starts or that this device helps with. A pool downloads what it needs again. The Hugging Face cache in your home folder is left as it is.',
      confirmLabel: 'Clear cache',
      danger: true,
    })) return;
    try {
      const { removed, freed_bytes: freed } = await clearShardCache();
      showStatusMessage(removed.length ? `Cleared ${removed.length === 1 ? '1 cached model' : `${removed.length} cached models`} (${fmtSize(freed)})` : 'Nothing to clear', 'ok');
    } catch (err) {
      showStatusMessage(err.message, 'err');
    }
    renderGpuPool();
  });
  $('view-pool').addEventListener('change', e => {
    const field = e.target as HTMLInputElement;
    const key = field.dataset.clusterSetting;
    if (key) {
      const val = field.type === 'checkbox'
        ? field.checked
        : key === 'pipeline_helper_models'
          ? [...new Set(field.value.split(/[,\n]/).map(s => s.trim()).filter(Boolean))].slice(0, 64)
          : (field.type === 'number' || key === 'pipeline_quantize_bits')
            ? Math.max(0, Number(field.value) || 0)
            : field.value.trim();
      if (key === 'pipeline_swarm' && getState().selectedPoolRepo) {
        addPoolModel(getState().selectedPoolRepo, val as string);
      }
      if (key === 'pipeline_all_cloud' && val) {
        saveCluster({ pipeline_all_cloud: true, pipeline_shielded: false });
      } else if (key === 'pipeline_shielded' && val) {
        saveCluster({ pipeline_shielded: true, pipeline_all_cloud: false });
      } else {
        saveCluster({ [key]: val });
      }
    }
    if (field.dataset.gpuUse !== undefined || field.dataset.gpuLend !== undefined || field.dataset.gpuCap !== undefined) {
      // Unchecking a GPU turns off lending on that card too so unchecked GPUs stay 100% idle
      // unless the owner explicitly re-enables Lend (Friends/Public) for lend-only mode.
      if (field.dataset.gpuUse !== undefined && !field.checked) {
        const ownRow = field.closest<HTMLElement>('[data-gpu-row]');
        const ownLend = ownRow?.querySelector<HTMLSelectElement>('[data-gpu-lend]');
        if (ownLend) ownLend.value = 'off';
      }
      const rows = [...$('pool-gpus-select').querySelectorAll<HTMLElement>('[data-gpu-row]')];
      const configs: Record<string, { use: boolean; lend: 'off' | 'own' | 'private' | 'public'; max_vram_gb: number }> = {};
      const usedIndices: string[] = [];
      let anyOwn = false;
      let anyPrivate = false;
      let anyPublic = false;
      for (const row of rows) {
        const idx = row.dataset.gpuRow;
        if (!idx) continue;
        const useBox = row.querySelector<HTMLInputElement>('[data-gpu-use]');
        const lendSel = row.querySelector<HTMLSelectElement>('[data-gpu-lend]');
        const capIn = row.querySelector<HTMLInputElement>('[data-gpu-cap]');
        const use = Boolean(useBox?.checked);
        const lend = (lendSel?.value === 'public' || lendSel?.value === 'private' || lendSel?.value === 'own') ? lendSel.value : 'off';
        const maxVramGb = Math.max(0, Math.min(4096, Math.round(Number(capIn?.value) || 0)));
        configs[idx] = { use, lend, max_vram_gb: maxVramGb };
        if (use) usedIndices.push(idx);
        if (lend === 'public') { anyPublic = true; anyPrivate = true; anyOwn = true; }
        else if (lend === 'private') { anyPrivate = true; anyOwn = true; }
        else if (lend === 'own') anyOwn = true;
      }
      const nextDevices = usedIndices.length === rows.length ? '' : usedIndices.join(',');
      saveCluster({
        pipeline_gpu_configs: configs,
        pipeline_gpu_devices: nextDevices,
        pipeline_own_helper: anyOwn,
        pipeline_helper: anyPrivate,
        pipeline_public_helper: anyPublic,
      });
      return;
    }
    if (field.dataset.clusterHelper) {
      saveCluster({ cluster_helpers: [...$('cluster-helpers').querySelectorAll<HTMLInputElement>('input:checked')].map(box => box.dataset.clusterHelper) });
    }
  });
  $('pool-active-card').addEventListener('click', e => {
    const el = e.target as HTMLElement;
    const chatId = el.closest<HTMLElement>('[data-pool-open-chat]')?.dataset.poolOpenChat;
    if (chatId) return openLiveChatModel(chatId);
    const libRepo = el.closest<HTMLElement>('[data-pool-open-library-split]')?.dataset.poolOpenLibrarySplit;
    if (libRepo) return openSplitInLibrary(libRepo);
    if (el.closest('[data-pool-nav-split]')) return switchView('models', 'split');
    if (el.closest('[data-pool-action="stop"]')) return void stopSplitModel();
  });
  $('pool-tbody').addEventListener('click', e => {
    const el = e.target as HTMLElement;
    if (el.closest('[data-pool-action="stop"]')) return void stopSplitModel();
    const chatId = el.closest<HTMLElement>('[data-pool-open-chat]')?.dataset.poolOpenChat;
    if (chatId) return openLiveChatModel(chatId);
    const openSplitRepo = el.closest<HTMLElement>('[data-pool-open-library-split]')?.dataset.poolOpenLibrarySplit;
    if (openSplitRepo) return openSplitInLibrary(openSplitRepo);
    const manageId = el.closest<HTMLElement>('[data-manage-device]')?.dataset.manageDevice;
    if (manageId) return switchActiveNode(manageId);
    const peerId = el.closest<HTMLElement>('[data-forget]')?.dataset.forget;
    if (peerId) return void forgetPoolMachine(peerId);
  });
  $('pool-mem-presets').addEventListener('click', e => {
    const btn = (e.target as HTMLElement).closest<HTMLElement>('[data-mem-cap]');
    if (!btn) return;
    saveCluster({ pipeline_max_vram_gb: Number(btn.dataset.memCap) || 0 });
  });
  $('pool-lend-select').addEventListener('change', e => {
    const mode = (e.target as HTMLSelectElement).value as 'off' | 'own' | 'private' | 'public';
    (e.target as HTMLSelectElement).dataset.mode = mode;
    const settings = getState().node?.settings;
    const rawConfigs = settings?.pipeline_gpu_configs;
    const envGpus = getState().node?.pipeline?.env?.gpus ?? [];
    const patch: Record<string, unknown> = mode === 'off'
      ? { pipeline_own_helper: false, pipeline_helper: false, pipeline_public_helper: false }
      : mode === 'own'
        ? { pipeline_own_helper: true, pipeline_helper: false, pipeline_public_helper: false }
        : mode === 'private'
          ? { pipeline_own_helper: true, pipeline_helper: true, pipeline_public_helper: false }
          : { pipeline_own_helper: true, pipeline_helper: true, pipeline_public_helper: true };
    if (rawConfigs && typeof rawConfigs === 'object' && Object.keys(rawConfigs).length > 0 && envGpus.length > 0) {
      const nextConfigs: Record<string, { use: boolean; lend: 'off' | 'own' | 'private' | 'public'; max_vram_gb: number }> = {};
      for (const g of envGpus) {
        const key = String(g.index);
        const prev = rawConfigs[key] ?? {};
        const use = prev.use !== false;
        nextConfigs[key] = {
          use,
          lend: mode === 'off' ? 'off' : (use ? mode : (prev.lend || 'off')),
          max_vram_gb: Number(prev.max_vram_gb || 0),
        };
      }
      patch.pipeline_gpu_configs = nextConfigs;
    }
    saveCluster(patch);
  });
  $('pool-privacy-select')?.addEventListener('change', e => {
    const val = (e.target as HTMLSelectElement).value;
    (e.target as HTMLSelectElement).dataset.mode = (val === 'off' || val === 'all_cloud') ? 'off' : 'shield';
    if (val === 'all_cloud') {
      saveCluster({ pipeline_shielded: false, pipeline_all_cloud: true });
    } else if (val === 'off') {
      saveCluster({ pipeline_shielded: false, pipeline_all_cloud: false });
    } else {
      saveCluster({ pipeline_shielded: true, pipeline_all_cloud: false });
    }
  });
  $('pool-add-btn').addEventListener('click', () => {
    const bar = $('pool-add-bar');
    bar.hidden = !bar.hidden;
    if (!bar.hidden) $('pool-inline-repo').focus();
  });
  $('pool-add-cancel').addEventListener('click', () => {
    $('pool-add-bar').hidden = true;
    $<HTMLInputElement>('pool-inline-repo').value = '';
    update({ modelsError: '' });
    renderModelsAlert();
  });
  $('c-pipeline_model_select').addEventListener('change', e => {
    const val = (e.target as HTMLSelectElement).value.trim();
    if (val) $<HTMLInputElement>('pool-inline-repo').value = val;
  });
  $('pool-add-confirm').addEventListener('click', confirmAddPoolModel);
  $('pool-inline-repo').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); confirmAddPoolModel(); } });
}
