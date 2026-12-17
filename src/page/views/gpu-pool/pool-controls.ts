// The GPU Pool's controls: saving its settings, starting and stopping it, its row menu, presets and adding models.
import { clearShardCache, installPipelineEnv, startPipelineCommand, stopPipeline, uninstallPipelineEnv } from '../../store/actions/gpu-pool.ts';
import { fmtSize } from '../../lib/format.ts';
import { sendCommand } from '../../store/actions/node.ts';
import { addPoolModel, removePoolModel } from '../../store/actions/gpu-pool-models.ts';
import { loadPoolModels } from '../../store/gpu-pool-models.ts';
import { saveSettings } from '../../store/actions/settings.ts';
import { chatModels } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { selectChatModel } from '../chat/model-picker.ts';
import { menuItem, menuSeparator, openContextMenu } from '../../components/context-menu.ts';
import { icon } from '../../components/icon.ts';
import { $, drawnParts } from '../../components/dom.ts';
import { wireTableSorts } from '../../components/data-table.ts';
import { showStatus } from '../../components/toast.ts';
import { closeAllMenus } from '../models/model-table.ts';
import { switchView } from '../shell/sidebar.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { button } from '../../components/button.ts';
import { closeDialog, DIALOG_DESCRIPTION_ID, openDialog } from '../../components/dialog.ts';
import { confirmDialog } from '../../components/confirm-dialog.ts';
import { estimateModelGb, findLivePoolMatch, savingCluster } from './pool-models.ts';
import { renderGpuPool } from './gpu-pool-view.ts';

export function showStatusMessage(message, tone) {
  const targetId = getState().currentView === 'pool' ? 'pool-status' : 'swarms-status';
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
    for (const id of ['cluster-helpers', 'pool-tbody']) drawnParts.delete(id);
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
export function hidePoolRowMenu(restoreFocus = false) {
  const menu = $('pool-row-menu');
  if (!menu || menu.hidden) return;
  menu.hidden = true;
  if (restoreFocus) $('pool-tbody').focus();
}

export function openLiveChatModel(modelId: string) {
  update({ pendingChatPoolRepo: '' });
  selectChatModel(modelId);
  switchView('chat');
  $('chat-prompt')?.focus();
}

// Escalates a model from Library or Get Models into GPU Pool as a split without starting yet.
export async function escalateModelToPool(repo: string) {
  const clean = String(repo || '').trim();
  if (!clean) return;
  const swarm = getState().node?.settings?.pipeline_swarm || 'auto';
  addPoolModel(clean, swarm);
  update({ selectedPoolRepo: clean });
  const active = getState().node?.pipeline?.status === 'running' || getState().node?.pipeline?.status === 'waiting' || getState().node?.pipeline?.status === 'starting';
  if (!active) await saveCluster({ pipeline_model_dir: clean, pipeline_swarm: swarm });
  switchView('pool');
}

// Guard before any GPU Pool start (toolbar, row menu, Chat quick-start, or external link):
// if a peer or local engine already serves this model, offer instant Chat before downloading shards.
// Returns true ONLY when the user explicitly chooses to split in GPU Pool (or when no live copy exists).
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
        ${button({ tip: 'Download shards and split this model across GPUs anyway', label: 'Split in GPU Pool anyway', data: { action: 'poolGuard', choice: 'split' } })}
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

function showPoolRowMenu(x, y, repo) {
  if (!repo) return;
  closeAllMenus();
  const menu = $('pool-row-menu');
  const pipeline = getState().node?.pipeline;
  const activeRepo = pipeline?.model || getState().node?.settings?.pipeline_model_dir || '';
  const isActive = repo === activeRepo && (pipeline?.status === 'running' || pipeline?.status === 'starting' || pipeline?.status === 'waiting');
  const isRunning = repo === activeRepo && pipeline?.status === 'running';
  const items = [
    menuItem({ tip: 'Open a chat with this model', label: 'Chat with this model', html: icon('chat'), tone: isRunning ? 'primary' : undefined, data: { poolAct: 'chat' } }),
    isActive
      ? menuItem({ tip: 'Stop running this model across the pool', label: 'Stop', html: icon('stop'), data: { poolAct: 'stop' } })
      : menuItem({ tip: 'Run this model across the pooled GPUs', label: 'Start', html: icon('play'), tone: 'primary', data: { poolAct: 'start' } }),
    menuItem({ tip: 'Copy the id the API asks for it by', label: 'Copy model ID', data: { poolAct: 'copy' } }),
    menuSeparator(),
    menuItem({ label: 'Remove from GPU Pool', shortcut: '⌫', tone: 'danger', data: { poolAct: 'remove' }, disabled: isActive, tip: isActive ? 'Stop this model before removing it' : 'Take this model out of the GPU Pool' }),
  ];
  menu.dataset.repo = repo;
  openContextMenu(menu, items.join(''), x, y, 8);
}

async function removeSelectedPoolModel(repo) {
  if (!repo) return;
  removePoolModel(repo);
  const configured = (getState().node?.settings?.pipeline_model_dir || '').trim();
  const p = getState().node?.pipeline;
  const stoppedOrFailed = !p || p.status === 'stopped' || p.status === 'failed';
  if (configured && configured.toLowerCase() === String(repo).trim().toLowerCase() && stoppedOrFailed) {
    await saveCluster({ pipeline_model_dir: '' });
  } else {
    renderGpuPool();
  }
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
  $<HTMLInputElement>('pool-inline-repo').value = '';
  $<HTMLSelectElement>('c-pipeline_model_select').value = '';
  $('pool-add-bar').hidden = true;
  renderGpuPool();
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountPoolControls() {
  // The models in the pool, the GPUs & layers list and the logger.
  wireTableSorts($('view-pool'), () => renderGpuPool());
  $('pipeline-start').addEventListener('click', async () => {
    const repo = getState().selectedPoolRepo;
    if (!repo) return showStatusMessage('Add a model first', 'err');
    if (!await confirmStartOrChatLive(repo)) return;
    const saved = loadPoolModels().find(m => m.repo === repo);
    const swarm = saved?.swarm || getState().node?.settings?.pipeline_swarm || 'auto';
    addPoolModel(repo, swarm);
    const patch: Record<string, unknown> = {};
    if (getState().node?.settings?.pipeline_model_dir !== repo) patch.pipeline_model_dir = repo;
    if (getState().node?.settings?.pipeline_swarm !== swarm) patch.pipeline_swarm = swarm;
    if (getState().node?.pipeline?.status === 'running' || getState().node?.pipeline?.status === 'waiting' || getState().node?.pipeline?.status === 'starting') {
      await clusterAction(stopPipeline, {});
    }
    if (Object.keys(patch).length) await saveCluster(patch);
    await clusterAction(startPipelineCommand, {}, 'GPU Pool started');
  });
  $('pipeline-stop').addEventListener('click', () => clusterAction(stopPipeline, {}, 'GPU Pool stopped'));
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
        : field.type === 'number'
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
    if (field.dataset.clusterHelper) {
      saveCluster({ cluster_helpers: [...$('cluster-helpers').querySelectorAll<HTMLInputElement>('input:checked')].map(box => box.dataset.clusterHelper) });
    }
  });
  $('pool-tbody').addEventListener('click', e => {
    const row = (e.target as HTMLElement).closest<HTMLElement>('tr[data-pool-repo]');
    if (!row) return;
    update({ selectedPoolRepo: row.dataset.poolRepo });
    renderGpuPool();
  });
  $('pool-tbody').addEventListener('dblclick', e => {
    const row = (e.target as HTMLElement).closest<HTMLElement>('tr[data-pool-repo]');
    if (!row) return;
    update({ selectedPoolRepo: row.dataset.poolRepo });
    renderGpuPool();
    if (!$<HTMLButtonElement>('pipeline-start').disabled) $('pipeline-start').click();
  });

  $('pool-tbody').addEventListener('contextmenu', e => {
    const tr = (e.target as HTMLElement).closest<HTMLElement>('tr[data-pool-repo]');
    if (!tr) return;
    e.preventDefault();
    update({ selectedPoolRepo: tr.dataset.poolRepo });
    renderGpuPool();
    showPoolRowMenu(e.clientX, e.clientY, getState().selectedPoolRepo);
  });

  $('pool-row-menu').addEventListener('click', async e => {
    const btn = (e.target as HTMLElement).closest<HTMLElement>('[data-pool-act]');
    const repo = $('pool-row-menu').dataset.repo;
    hidePoolRowMenu(false);
    if (!btn || !repo) return;
    const act = btn.dataset.poolAct;
    if (act === 'chat') {
      update({ selectedPoolRepo: repo });
      renderGpuPool();
      const existing = findPooledChatModel(repo);
      const liveMatch = !existing ? findLivePoolMatch(repo) : null;
      if (existing) {
        openLiveChatModel(existing.model_id);
      } else if (liveMatch) {
        openLiveChatModel(liveMatch.modelId);
      } else {
        update({ pendingChatPoolRepo: repo });
        const pipe = getState().node?.pipeline;
        const activeRepo = pipe?.model || getState().node?.settings?.pipeline_model_dir || '';
        const alreadyLaunching = repo === activeRepo && (pipe?.status === 'starting' || pipe?.status === 'waiting');
        if (!alreadyLaunching && !$<HTMLButtonElement>('pipeline-start').disabled) $('pipeline-start').click();
        switchView('chat');
      }
    } else if (act === 'start') {
      update({ selectedPoolRepo: repo });
      renderGpuPool();
      if (!$<HTMLButtonElement>('pipeline-start').disabled) $('pipeline-start').click();
    } else if (act === 'stop') {
      if (!$<HTMLButtonElement>('pipeline-stop').disabled) $('pipeline-stop').click();
    } else if (act === 'copy') {
      navigator.clipboard?.writeText(repo).catch(() => {});
      showStatusMessage('Copied model ID', 'ok');
    } else if (act === 'remove') {
      await removeSelectedPoolModel(repo);
    }
  });

  $('pool-row-menu').addEventListener('keydown', e => {
    if (e.key === 'Escape') { e.preventDefault(); hidePoolRowMenu(true); }
  });

  $('pool-tbody').addEventListener('keydown', async e => {
    if (e.key === 'Delete' || e.key === 'Backspace') {
      if (!getState().selectedPoolRepo) return;
      const p = getState().node?.pipeline;
      const activeRepo = p?.model || getState().node?.settings?.pipeline_model_dir || '';
      const isActive = getState().selectedPoolRepo === activeRepo && (p?.status === 'running' || p?.status === 'starting' || p?.status === 'waiting');
      if (isActive) return;
      e.preventDefault();
      await removeSelectedPoolModel(getState().selectedPoolRepo);
      return;
    }
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    const rows = [...$('pool-tbody').querySelectorAll<HTMLTableRowElement>('tr[data-pool-repo]')];
    if (!rows.length) return;
    e.preventDefault();
    const idx = Math.max(0, rows.findIndex(r => r.dataset.poolRepo === getState().selectedPoolRepo));
    const next = e.key === 'ArrowDown' ? Math.min(rows.length - 1, idx + 1) : Math.max(0, idx - 1);
    update({ selectedPoolRepo: rows[next].dataset.poolRepo });
    renderGpuPool();
  });
  $('pool-gpu-list').addEventListener('click', async e => {
    const peerId = (e.target as HTMLElement).closest<HTMLElement>('[data-forget]')?.dataset.forget;
    if (!peerId) return;
    if (!await confirmDialog({ title: 'Forget this machine?', message: 'It leaves the pool and is no longer one of your own machines. Pair it again with a new code to undo this.', confirmLabel: 'Forget machine', danger: true })) return;
    const without = list => list.filter(id => id !== peerId);
    saveCluster({ own_machines: without(getState().node.settings.own_machines), cluster_helpers: without(getState().node.settings.cluster_helpers), pipeline_helpers: without(getState().node.settings.pipeline_helpers ?? []) });
  });
  $('pool-remove-model').addEventListener('click', async () => {
    await removeSelectedPoolModel(getState().selectedPoolRepo);
  });
  $('pool-general-facts')?.addEventListener('click', e => {
    const modelId = (e.target as HTMLElement).closest<HTMLElement>('[data-pool-open-chat]')?.dataset.poolOpenChat;
    if (modelId) openLiveChatModel(modelId);
  });
  $('pool-empty').addEventListener('click', e => {
    const navTarget = (e.target as HTMLElement).closest<HTMLElement>('[data-pool-nav]')?.dataset.poolNav;
    if (navTarget) switchView(navTarget);
  });
  $('pool-mem-presets').addEventListener('click', e => {
    const btn = (e.target as HTMLElement).closest<HTMLElement>('[data-mem-cap]');
    if (!btn) return;
    saveCluster({ pipeline_max_vram_gb: Number(btn.dataset.memCap) || 0 });
  });
  $('pool-lend-select').addEventListener('change', e => {
    const mode = (e.target as HTMLSelectElement).value;
    (e.target as HTMLSelectElement).dataset.mode = mode;
    if (mode === 'off') saveCluster({ pipeline_helper: false, pipeline_public_helper: false });
    else if (mode === 'private') saveCluster({ pipeline_helper: true, pipeline_public_helper: false });
    else if (mode === 'public') saveCluster({ pipeline_helper: true, pipeline_public_helper: true });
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
  $('pipeline-chat-btn')?.addEventListener('click', () => {
    const repo = getState().selectedPoolRepo || getState().node?.pipeline?.model || '';
    const existing = findPooledChatModel(repo);
    if (existing) {
      update({ pendingChatPoolRepo: '' });
      selectChatModel(existing.model_id);
    }
    switchView('chat');
    $('chat-prompt')?.focus();
  });
  $('pool-restart-apply')?.addEventListener('click', async () => {
    await clusterAction(stopPipeline, {}, 'Restarting with new privacy settings…');
    if (!$<HTMLButtonElement>('pipeline-start').disabled) $('pipeline-start').click();
  });
  $('pool-general-facts')?.addEventListener('click', async e => {
    if (!(e.target as HTMLElement).closest<HTMLElement>('[data-pool-restart]')) return;
    await clusterAction(stopPipeline, {}, 'Restarting with new privacy settings…');
    if (!$<HTMLButtonElement>('pipeline-start').disabled) $('pipeline-start').click();
  });
  $('pool-add-btn').addEventListener('click', () => {
    const bar = $('pool-add-bar');
    bar.hidden = !bar.hidden;
    if (!bar.hidden) $('pool-inline-repo').focus();
  });
  $('pool-add-cancel').addEventListener('click', () => {
    $('pool-add-bar').hidden = true;
    $<HTMLInputElement>('pool-inline-repo').value = '';
  });
  $('c-pipeline_model_select').addEventListener('change', e => {
    const val = (e.target as HTMLSelectElement).value.trim();
    if (val) $<HTMLInputElement>('pool-inline-repo').value = val;
  });
  $('pool-add-confirm').addEventListener('click', confirmAddPoolModel);
  $('pool-inline-repo').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); confirmAddPoolModel(); } });
}
