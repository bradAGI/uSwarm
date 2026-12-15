// The GPU Pool's controls: saving its settings, starting and stopping it, its row menu, presets and adding models.
import { sendCommand } from '../../store/actions/node.ts';
import * as client from '../../node-api/client.ts';
import { addPoolModel, removePoolModel } from '../../store/actions/gpu-pool-models.ts';
import { loadPoolModels } from '../../store/gpu-pool-models.ts';
import { saveSettings } from '../../store/actions/settings.ts';
import { chatModels } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { selectChatModel } from '../chat/model-picker.ts';
import { $, drawnParts } from '../../components/dom.ts';
import { closeAllMenus } from '../models/model-table.ts';
import { switchView } from '../shell/sidebar.ts';
import { savingCluster } from './pool-models.ts';
import { renderGpuPool } from './gpu-pool-view.ts';

export function showStatusMessage(message, tone) {
  const targetId = getState().currentView === 'pool' ? 'pool-status' : 'swarms-status';
  const el = $(targetId);
  if (!el) return;
  el.textContent = message;
  el.className = `status-msg ${tone}`;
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
    `<button type="button" class="ctx-item${isRunning ? ' primary' : ''}" role="menuitem" data-pool-act="chat"><span>💬 Chat with this model</span></button>`,
    isActive
      ? '<button type="button" class="ctx-item" role="menuitem" data-pool-act="stop"><span>■ Stop</span></button>'
      : '<button type="button" class="ctx-item primary" role="menuitem" data-pool-act="start"><span>▶ Start</span></button>',
    '<button type="button" class="ctx-item" role="menuitem" data-pool-act="copy"><span>Copy model ID</span></button>',
    '<div class="ctx-sep" role="separator"></div>',
    `<button type="button" class="ctx-item danger" role="menuitem" data-pool-act="remove"${isActive ? ' disabled title="Stop this model before removing"' : ''}><span>Remove from GPU Pool</span><span class="ctx-kbd">⌫</span></button>`,
  ];
  menu.innerHTML = items.join('');
  menu.dataset.repo = repo;
  menu.hidden = false;
  menu.style.left = `${Math.min(x, innerWidth - menu.offsetWidth - 8)}px`;
  menu.style.top = `${Math.min(y, innerHeight - menu.offsetHeight - 8)}px`;
  menu.querySelector<HTMLButtonElement>('button:not(:disabled)')?.focus();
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
  $('pipeline-start').addEventListener('click', async () => {
    const repo = getState().selectedPoolRepo;
    if (!repo) return showStatusMessage('Add a model first', 'err');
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
      if (existing) {
        update({ pendingChatPoolRepo: '' });
        selectChatModel(existing.model_id);
        switchView('chat');
        $('chat-prompt')?.focus();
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
  $('pool-gpu-list').addEventListener('click', e => {
    const peerId = (e.target as HTMLElement).closest<HTMLElement>('[data-forget]')?.dataset.forget;
    if (!peerId) return;
    const without = list => list.filter(id => id !== peerId);
    saveCluster({ own_machines: without(getState().node.settings.own_machines), cluster_helpers: without(getState().node.settings.cluster_helpers), pipeline_helpers: without(getState().node.settings.pipeline_helpers ?? []) });
  });
  $('pool-remove-model').addEventListener('click', async () => {
    await removeSelectedPoolModel(getState().selectedPoolRepo);
  });
  $('pool-empty').addEventListener('click', async e => {
    const repo = (e.target as HTMLElement).closest<HTMLElement>('[data-quick-pool]')?.dataset.quickPool;
    if (!repo) return;
    const swarm = getState().node?.settings?.pipeline_swarm || 'auto';
    addPoolModel(repo, swarm);
    const active = getState().node?.pipeline?.status === 'running' || getState().node?.pipeline?.status === 'waiting' || getState().node?.pipeline?.status === 'starting';
    if (!active) await saveCluster({ pipeline_model_dir: repo, pipeline_swarm: swarm });
    else renderGpuPool();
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
      saveCluster({ pipeline_shielded: false, pipeline_all_cloud: true, pipeline_privacy_shield: 'standard' });
    } else if (val === 'off') {
      saveCluster({ pipeline_shielded: false, pipeline_all_cloud: false, pipeline_privacy_shield: 'standard' });
    } else {
      saveCluster({ pipeline_shielded: true, pipeline_all_cloud: false, pipeline_privacy_shield: val });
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
    await clusterAction(client.stopPipeline, {}, 'Restarting with new privacy settings…');
    if (!$<HTMLButtonElement>('pipeline-start').disabled) $('pipeline-start').click();
  });
  $('pool-general-facts')?.addEventListener('click', async e => {
    if (!(e.target as HTMLElement).closest<HTMLElement>('[data-pool-restart]')) return;
    await clusterAction(client.stopPipeline, {}, 'Restarting with new privacy settings…');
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
