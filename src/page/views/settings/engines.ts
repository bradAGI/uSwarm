// Settings → Engines: the managed engine, the engines chosen from what is running, and their folders.
import {
  cancelManagedEngine, detectEngines, installManagedEngine, saveSettings, startManagedEngine, stopManagedEngine, uninstallManagedEngine,
} from '../../store/actions/settings.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { fmtSize, plural } from '../../lib/format.ts';
import { refreshNode, sendCommand } from '../../store/actions/node.ts';
import { getState, update } from '../../store/store.ts';
import { sortableTable } from '../../components/data-table.ts';
import { textSort } from '../../shared/ui/table-sort.ts';
import { $, drawnParts, part } from '../../components/dom.ts';
import { button } from '../../components/button.ts';
import { emptyState } from '../../components/empty-state.ts';
import { icon } from '../../components/icon.ts';
import { stateChip } from '../../components/state-chip.ts';
import { openDiscover } from '../discover/discover-list.ts';
import { renderModels } from '../models/models-view.ts';
import { deleteLocalModelAction } from '../models/row-menu.ts';
import { showSettingsStatus } from './settings-form.ts';
import { checkbox } from '../../components/switch.ts';
import { selectInput } from '../../components/form-field.ts';
import { confirmDialog } from '../../components/confirm-dialog.ts';

// Engines are chosen from what is running, not typed: a tick takes effect at once.

// The engines the owner chose. Cluster and managed engines are run by the node itself.
export const chosenEngines = () => getState().node.engines.filter(engine => !engine.cluster && engine.url !== getState().node.managed_engine?.url);

export function renderSettingsPoolStatus() {
  const slot = $('settings-pool-status');
  const node = getState().node;
  if (!slot || !node) return;
  const p = node.pipeline;
  const clusterEngine = node.engines.find(engine => engine.cluster && !engine.error);
  const liveModel = p?.model || clusterEngine?.models?.[0]?.name || '';
  if (p?.status === 'running' || clusterEngine) {
    part('settings-pool-status').html = stateChip(`Live${liveModel ? ` · ${liveModel}` : ''}`, 'ok');
  } else if (p?.status === 'starting' || p?.env?.status === 'installing') {
    part('settings-pool-status').html = stateChip('Starting…', 'unverified');
  } else if (p?.status === 'waiting') {
    part('settings-pool-status').html = stateChip('Waiting for GPUs', 'unverified');
  } else if (p?.helping?.length) {
    part('settings-pool-status').html = stateChip('Helping peer', 'ok');
  } else {
    part('settings-pool-status').html = stateChip('Idle');
  }
  const backendHint = $('s-pipeline-backend-hint');
  if (backendHint) {
    const runtime = p?.env?.status === 'ready' ? `Active runtime: ${p.env.label || 'GPU runtime'}` : '';
    if (p?.status === 'running') {
      const gpus = p.stages?.length ? new Set(p.stages.map(s => s.peer_id).filter(Boolean)).size || 1 : 1;
      const gpuText = `${gpus} ${gpus === 1 ? 'GPU' : 'GPUs'} online`;
      backendHint.textContent = runtime ? `${runtime} · ${gpuText}.` : `${gpuText} serving Safetensors & GPU Pool models.`;
    } else {
      backendHint.textContent = runtime
        ? `${runtime} · Used for Safetensors & GPU Pool models.`
        : 'Used for single-device and multi-GPU Safetensors models in GPU Pool.';
    }
  }
}

export function renderManagedEngine() {
  renderSettingsPoolStatus();
  const box = $('managed-engine-box');
  if (!box || !getState().node?.managed_engine) return;
  const m = getState().node.managed_engine;
  const models = m.available_models ?? [];
  const prevSelect = $<HTMLSelectElement>('managed-model-select')?.value ?? '';
  const uninstallBtn = m.source === 'managed'
    ? ` ${button({ label: 'Uninstall', tip: 'Stop and remove the µSwarm-installed llama-server binary', data: { managedUninstall: true } })}`
    : '';
  let statusBadge;
  let primaryAction;
  if (m.status === 'installing') {
    const pct = typeof m.progress === 'number' ? m.progress : 0;
    statusBadge = stateChip(pct >= 99 ? 'Verifying…' : `Downloading ${pct}%`, 'busy');
    primaryAction = button({ tip: 'Stop installing llama-server', label: 'Cancel', data: { managedCancel: true } });
  } else if (m.status === 'starting') {
    statusBadge = stateChip('Starting…', 'unverified');
    primaryAction = button({ tip: 'Stop the built-in engine', label: 'Stop', kind: 'warn', data: { managedStop: true } });
  } else if (m.status === 'running') {
    statusBadge = stateChip(`Running${m.model_name ? ` · ${m.model_name}` : ''}`, 'ok');
    primaryAction = `${button({ tip: 'Stop the built-in engine', label: 'Stop', kind: 'warn', data: { managedStop: true } })}${uninstallBtn}`;
  } else if (m.status === 'error') {
    statusBadge = stateChip(m.error ?? 'Error', 'err');
    primaryAction = m.installed
      ? `${button({ tip: 'Start the built-in engine again', label: 'Retry', kind: 'primary', disabled: !models.length, data: { managedStart: models[0]?.path ?? '' } })}${uninstallBtn}`
      : button({ tip: 'Try installing llama-server again', label: 'Retry install', kind: 'primary', data: { managedInstall: true } });
  } else if (m.installed) {
    const src = m.source === 'managed' && m.version ? `Stopped · Installed · ${m.version}` : `Stopped · Installed (${m.source_label ?? 'system'})`;
    statusBadge = stateChip(src);
    primaryAction = `${button({ label: 'Start', kind: 'primary', disabled: !models.length, tip: models.length ? 'Start the built-in engine with the model chosen below' : 'Download a GGUF model first', data: { managedStart: models[0]?.path ?? '' } })}${uninstallBtn}`;
  } else {
    statusBadge = stateChip('Not installed');
    primaryAction = button({ tip: 'Download and install llama-server, the built-in engine', label: 'Install llama-server', kind: 'primary', data: { managedInstall: true } });
  }

  const anotherWorks = chosenEngines().some(engine => !engine.error)
    || getState().node.engines.some(engine => engine.cluster && !engine.error)
    || getState().node.pipeline?.status === 'running';

  // While another engine (or GPU Pool) is already serving and llama-server is idle with no GGUF
  // models ready to start, show a single quiet row instead of a full hero card.
  if (anotherWorks && m.status !== 'installing' && m.status !== 'starting' && m.status !== 'running' && m.status !== 'error') {
    if (!m.installed) {
      part('managed-engine-box').html = `<div class="setting-row">
        <div class="setting-row__text"><span class="setting-row__label engine-label"><span>llama-server</span>${statusBadge}</span><p class="setting-row__hint">Optional local GGUF runner. µSwarm can install and run it if you want to serve single-file GGUF models locally.</p></div>
        <div class="setting-row__control">${primaryAction}</div>
      </div>`;
      return;
    }
    if (!models.length) {
      part('managed-engine-box').html = `<div class="setting-row">
        <div class="setting-row__text"><span class="setting-row__label engine-label"><span>llama-server</span>${statusBadge}</span><p class="setting-row__hint">Optional local GGUF runner. Download a GGUF model if you also want to run single-file GGUFs locally.</p></div>
        <div class="setting-row__control">${button({ tip: 'Find a model to download', label: 'Get Models', html: icon('download'), id: 'managed-discover-btn' })}${uninstallBtn}</div>
      </div>`;
      return;
    }
  }

  const selectedModelPath = (m.model_path && models.some(x => x.path === m.model_path))
    ? m.model_path
    : (prevSelect && models.some(x => x.path === prevSelect) ? prevSelect : models[0]?.path ?? '');
  const selectedModelInfo = models.find(x => x.path === selectedModelPath) ?? models[0] ?? null;
  const modelRow = m.installed && models.length
    ? `<div class="inline inline--wrap inline--center">
        ${selectInput({ id: 'managed-model-select', ariaLabel: 'GGUF model to load', options: models.map(item => ({ value: item.path, label: `${item.name} (${fmtSize(item.size_bytes)})`, selected: selectedModelPath === item.path })) })}
        ${m.status === 'running' ? button({ tip: 'Load the model chosen above instead', label: 'Switch model', data: { managedSwitch: true } }) : ''}
        ${primaryAction}
        ${selectedModelInfo ? button({ label: 'Delete model', kind: 'danger', id: 'managed-delete-model-btn', tip: 'Permanently delete the selected model file from disk' }) : ''}
        ${button({ tip: 'Find a model to download', label: 'Get Models', html: icon('download'), id: 'managed-discover-btn' })}
      </div>`
    : `<div class="inline inline--wrap inline--center">
        ${primaryAction}
        ${button({ tip: 'Find a model to download', label: 'Get Models', html: icon('download'), id: 'managed-discover-btn' })}
        ${m.installed && !models.length ? '<span class="muted text-12">Download a GGUF model first (e.g. Qwen3-4B) to start chatting.</span>' : ''}
      </div>`;

  part('managed-engine-box').html = `<div class="engine-hero">
    <div class="engine-hero-head">
      <strong>llama-server</strong>
      ${statusBadge}
    </div>
    <p class="engine-hero-sub">Install once to run local GGUF models without any other server.</p>
    ${modelRow}
  </div>`;
}

// What the settings say once each managed-engine command is done.
const MANAGED_ENGINE_DONE = new Map<unknown, string>([
  [stopManagedEngine, 'Managed engine stopped'],
  [cancelManagedEngine, 'Download canceled'],
  [uninstallManagedEngine, 'Managed llama-server removed'],
]);

// `endpoint` is one of the managed engine's commands (store/actions/settings.ts).
export async function managedEngineAction(endpoint, body, button) {
  if (button) button.disabled = true;
  try {
    await sendCommand(endpoint, body);
    if (getState().currentView === 'settings') {
      showSettingsStatus(MANAGED_ENGINE_DONE.get(endpoint) ?? 'Managed engine ready', 'ok');
    }
  } catch (err) {
    if (getState().currentView === 'settings') showSettingsStatus(err.message, 'err');
    else update({ starterError: err.message });
    renderModels();
  } finally {
    if (button) button.disabled = false;
    renderManagedEngine();
  }
}

export function renderPrivacyUi() {
  if (!getState().node) return;
  const on = Boolean(getState().node.settings.privacy_relay_only);
  $<HTMLInputElement>('s-nickname').disabled = on;
  $('s-nickname-hint').textContent = on
    ? 'Hidden from peers while relay-only privacy mode is on.'
    : 'Peers see it next to your peer ID.';
}

// Engines in use and reachable first, then those found, then those not reachable.
const STATUS_ORDER = { ok: 0, '': 1, err: 2 };
// Custom engine addresses unticked during this session stay listed (unticked) so they can be ticked back on.
const untickedEngines = new Set<string>();

export function renderEngineChoices() {
  const configured = chosenEngines().map(engine => engine.url);
  for (const url of configured) untickedEngines.delete(url);
  const detectedUrls = new Set(getState().detectedEngines.map(engine => engine.url));
  const names = new Map(getState().detectedEngines.map(engine => [engine.url, engine.name]));
  const rows = [
    ...chosenEngines().map(engine => ({ url: engine.url, on: true, tone: engine.error ? 'err' : 'ok', status: `${engine.error ? 'Not reachable' : plural(engine.models.length, 'model')}${engine.has_key ? ', key saved' : ''}` })),
    ...getState().detectedEngines.filter(engine => !configured.includes(engine.url))
      .map(engine => ({ url: engine.url, on: false, tone: '', status: `Found, ${plural(engine.models.length, 'model')}` })),
    ...[...untickedEngines].filter(url => !configured.includes(url) && !detectedUrls.has(url))
      .map(url => ({ url, on: false, tone: '', status: 'Not in use' })),
  ];
  const labelFor = url => {
    const detected = names.get(url);
    if (detected) return detected;
    try { return new URL(url).host; } catch { return 'Engine'; }
  };
  const columns = [
    { key: 'use', label: 'Use', head: 'fit', title: 'Whether your node uses the engine', sort: row => (row.on ? 0 : 1) },
    { key: 'engine', label: 'Engine', sort: row => textSort(labelFor(row.url)) },
    { key: 'address', label: 'Address', sort: row => textSort(row.url) },
    { key: 'status', label: 'Status', head: 'fit', sort: row => [STATUS_ORDER[row.tone] ?? 1, row.status] },
  ];
  part('engine-choices').html = rows.length ? sortableTable({ id: 'engine-choices-table', className: 'table--stack', columns, rows, row: row => `<tr>
      <td class="fit">${checkbox({ ariaLabel: `Use ${labelFor(row.url)} at ${row.url}`, tip: row.on ? 'Stop using this engine' : 'Use this engine', checked: row.on, data: { engineUrl: row.url } })}</td>
      <td><strong>${esc(labelFor(row.url))}</strong></td>
      <td class="mono" title="${esc(row.url)}">${esc(row.url)}</td>
      <td class="fit">${stateChip(row.status, row.tone)}</td>
    </tr>` })
    : emptyState('No external engine added. Start Ollama, LM Studio, Radiance, mlx_lm, or vLLM and click Find local engines.', { compact: true });
}

export async function scanEngines() {
  try {
    update({ detectedEngines: await detectEngines() });
    renderEngineChoices();
  } catch (err) {
    console.warn('[engines] could not scan local engines:', err.message);
  }
}

// `keys` holds only the keys to set; the node keeps the others, which the page never sees.
export async function useEngines(urls, keys?: Record<string, string>) {
  try {
    await saveSettings({ engines: urls, ...(keys && { engine_keys: keys }) });
    showSettingsStatus('Engines updated', 'ok');
  } catch (err) {
    // The ticks on screen no longer match the node's engines, so the list is drawn afresh.
    drawnParts.delete('engine-choices');
    renderEngineChoices();
    showSettingsStatus(Object.values(err.errors ?? {}).join('; ') || err.message, 'err');
  }
}

// The folders each chosen engine names its files by, mapped to this device's (`engine_paths`).
export function renderEngineFolders() {
  const mapped = Object.entries(getState().node.settings.engine_paths).flatMap(([url, folders]) => Object.entries(folders).map(([from, to]) => ({ url, from, to })));
  part('engine-folders').html = mapped.map(({ url, from, to }) => `<div class="choice">
      <span class="choice-main"><strong class="mono">${esc(from)} → ${esc(to)}</strong><span class="mono">${esc(url)}</span></span>
      ${button({ tip: 'Forget this folder mapping', label: 'Remove', data: { unmapEngine: url, unmapFolder: from } })}
    </div>`).join('') || emptyState('No folder mapped.');
  part('engine-folder-engine').html = chosenEngines().map(engine => `<option value="${esc(engine.url)}">${esc(engine.url)}</option>`).join('');
  // Most engines run directly on the machine and never need this: it stays folded until opened or
  // used, and with no engine there is nothing to map a folder for.
  const engines = chosenEngines().length > 0;
  showEngineFolders(engines && (engineFoldersOpen || mapped.length > 0));
  $('engine-folders-folded').hidden = !engines || engineFoldersOpen || mapped.length > 0;
}

let engineFoldersOpen = false;
function showEngineFolders(open) {
  $('engine-folders-unfolded').hidden = !open;
  $('engine-folders-folded').hidden = open;
}

// Saves one engine's folders, the others as they are; an engine left with none is left out.
async function saveEngineFolders(url, folders) {
  const { [url]: _, ...others } = getState().node.settings.engine_paths;
  try {
    await saveSettings({ engine_paths: { ...others, ...(Object.keys(folders).length && { [url]: folders }) } });
    showSettingsStatus('Folders updated', 'ok');
    return true;
  } catch (err) {
    showSettingsStatus(Object.values(err.errors ?? {}).join('; ') || err.message, 'err');
    return false;
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountEngines() {
  $('managed-engine-box').addEventListener('click', async e => {
    if ((e.target as HTMLElement).closest<HTMLElement>('[data-managed-install]')) {
      managedEngineAction(installManagedEngine, {}, (e.target as HTMLElement).closest<HTMLElement>('[data-managed-install]'));
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-managed-cancel]')) {
      managedEngineAction(cancelManagedEngine, {}, (e.target as HTMLElement).closest<HTMLElement>('[data-managed-cancel]'));
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-managed-uninstall]')) {
      if (!await confirmDialog({ title: 'Uninstall llama-server?', message: 'The built-in engine is stopped and its program removed from this device. Install it again from here at any time.', confirmLabel: 'Uninstall', danger: true })) return;
      managedEngineAction(uninstallManagedEngine, {}, (e.target as HTMLElement).closest<HTMLElement>('[data-managed-uninstall]'));
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-managed-start]') || (e.target as HTMLElement).closest<HTMLElement>('[data-managed-switch]')) {
      const btn = (e.target as HTMLElement).closest<HTMLElement>('[data-managed-start],[data-managed-switch]');
      const modelPath = $<HTMLSelectElement>('managed-model-select')?.value || btn.dataset.managedStart || null;
      managedEngineAction(startManagedEngine, { model_path: modelPath }, btn);
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-managed-stop]')) {
      managedEngineAction(stopManagedEngine, {}, (e.target as HTMLElement).closest<HTMLElement>('[data-managed-stop]'));
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-engine-connect]')) {
      useEngines([...new Set([...chosenEngines().map(eng => eng.url), (e.target as HTMLElement).closest<HTMLElement>('[data-engine-connect]').dataset.engineConnect])]);
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-engine-detect]')) {
      scanEngines();
      refreshNode().catch(() => {});
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-engine-add-open]')) {
      $('engine-address').focus();
    } else if ((e.target as HTMLElement).closest<HTMLElement>('#managed-delete-model-btn')) {
      const sel = $<HTMLSelectElement>('managed-model-select');
      const chosenPath = sel?.value || '';
      const info = (getState().node?.managed_engine?.available_models ?? []).find(x => x.path === chosenPath);
      if (chosenPath) {
        deleteLocalModelAction({
          path: chosenPath,
          label: info?.name || chosenPath.split(/[\\/]/).pop() || 'this model',
          sizeBytes: info?.size_bytes || 0,
          button: (e.target as HTMLElement).closest<HTMLElement>('#managed-delete-model-btn'),
        });
      }
    } else if ((e.target as HTMLElement).closest<HTMLElement>('#managed-discover-btn')) {
      openDiscover();
    }
  });
  $('engines-scan-btn').addEventListener('click', async e => {
    const btn = e.currentTarget as HTMLButtonElement;
    btn.disabled = true;
    try {
      await refreshNode();
      await scanEngines();
      showSettingsStatus('Scanned local engines', 'ok');
    } catch (err) {
      showSettingsStatus(err.message, 'err');
    } finally {
      btn.disabled = false;
    }
  });

  $('engine-choices').addEventListener('change', e => {
    const input = (e.target as HTMLElement).closest<HTMLInputElement>('input[data-engine-url]');
    if (input?.dataset.engineUrl) {
      if (input.checked) untickedEngines.delete(input.dataset.engineUrl);
      else untickedEngines.add(input.dataset.engineUrl);
    }
    useEngines([...$('engine-choices').querySelectorAll<HTMLInputElement>('input:checked')].map(box => box.dataset.engineUrl));
  });
  $('engine-add').addEventListener('click', async () => {
    const url = $<HTMLInputElement>('engine-address').value.trim();
    if (!url) return;
    const key = $<HTMLInputElement>('engine-key').value.trim();
    await useEngines([...new Set([...chosenEngines().map(engine => engine.url), url])], key ? { [url]: key } : undefined);
    if (getState().node.engines.some(engine => engine.url === url)) {
      $<HTMLInputElement>('engine-address').value = '';
      $<HTMLInputElement>('engine-key').value = '';
    }
  });
  $('engine-folders-open').addEventListener('click', () => {
    engineFoldersOpen = true;
    showEngineFolders(true);
    $('engine-folder-from').focus();
  });

  $('engine-folder-add').addEventListener('click', async () => {
    const url = $<HTMLSelectElement>('engine-folder-engine').value;
    const [from, to] = [$<HTMLInputElement>('engine-folder-from').value.trim(), $<HTMLInputElement>('engine-folder-to').value.trim()];
    if (!url || !from || !to) return;
    if (await saveEngineFolders(url, { ...getState().node.settings.engine_paths[url], [from]: to })) {
      $<HTMLInputElement>('engine-folder-from').value = '';
      $<HTMLInputElement>('engine-folder-to').value = '';
    }
  });
  $('engine-folders').addEventListener('click', e => {
    const button = (e.target as HTMLElement).closest<HTMLElement>('[data-unmap-engine]');
    if (!button) return;
    const { [button.dataset.unmapFolder]: _, ...kept } = getState().node.settings.engine_paths[button.dataset.unmapEngine];
    saveEngineFolders(button.dataset.unmapEngine, kept);
  });
}
