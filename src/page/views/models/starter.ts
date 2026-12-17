// A first model through Ollama, for a device with none, and the engines the owner can install.
import { cancelManagedEngine, installManagedEngine, startManagedEngine, stopManagedEngine, uninstallManagedEngine } from '../../store/actions/settings.ts';
import { button } from '../../components/button.ts';
import { icon } from '../../components/icon.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { sortableTable } from '../../components/data-table.ts';
import { numberSort, textSort } from '../../shared/ui/table-sort.ts';
import { fmtSize } from '../../lib/format.ts';
import { cancelStarter, fetchStarter, startStarter, starterPullEvents } from '../../store/actions/models.ts';
import { refreshNode } from '../../store/actions/node.ts';
import { copyText } from '../../components/copy-button.ts';
import { $ } from '../../components/dom.ts';
import { openDiscover } from '../discover/discover-list.ts';
import { escalateModelToPool } from '../gpu-pool/pool-controls.ts';
import { chosenEngines, managedEngineAction, scanEngines, useEngines } from '../settings/engines.ts';
import { showSettingsSection } from '../settings/settings-form.ts';
import { switchView } from '../shell/sidebar.ts';
import { allModels } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { MODEL_FILTERS } from '../shell/sidebar.ts';
import { renderModels } from './models-view.ts';

// The model files on this device, before any is loaded.
const STARTER_FILE_COLUMNS = [
  { key: 'name', label: 'Model file', sort: item => textSort(item.name) },
  { key: 'size', label: 'Size', head: 'num fit', sort: item => numberSort(item.size_bytes) },
  { key: 'action', label: 'Action', head: 'col-action', plain: true },
];

export const needsStarter = () => (getState().modelFilter === 'all' || getState().modelFilter === 'local') && !allModels().some(MODEL_FILTERS.local);

export function starterPanel() {
  const m = getState().node?.managed_engine;
  const enginesRunning = (getState().node?.engines ?? []).some(e => !e.error);
  const availableModels: any[] = m?.available_models ?? [];
  const error = getState().starterError ? `<p class="status-msg err starter-error">${esc(getState().starterError)}</p>` : '';

  if (m?.installed && !availableModels.length && !enginesRunning) {
    return `<div class="setup-workspace">
      ${error}
      <div class="setup-panel">
        <div class="panel-empty">
          <span><strong>Built-in engine ready</strong> — llama-server is installed on this device. Download a GGUF model to start chatting and seeding.</span>
          <div class="panel-empty-actions">
            ${button({ tip: 'Find a model to download', label: 'Get Models', html: icon('download'), kind: 'primary', id: 'starter-pull-hf' })}
            ${button({ tip: 'Open the Engines settings', label: 'Manage engines…', id: 'starter-manage-engines' })}
          </div>
        </div>
      </div>
    </div>`;
  }

  const modelRows = availableModels.length
    ? sortableTable({ id: 'starter-files-table', className: 'engine-table', columns: STARTER_FILE_COLUMNS, rows: availableModels, row: item => `<tr>
          <td><span class="mono">${esc(item.name)}</span></td>
          <td class="num fit">${fmtSize(item.size_bytes)}</td>
          <td class="col-action">${button({ label: 'Run', html: icon('play'), small: true, kind: 'primary', disabled: !m?.installed, tip: m?.installed ? 'Load this file in the built-in engine' : 'Install llama-server first', data: { managedStart: item.path } })} ${button({ label: 'Delete', small: true, kind: 'danger', tip: 'Delete model file from disk', data: { deleteModelPath: item.path, deleteModelLabel: item.name, deleteModelSize: item.size_bytes || 0 } })}</td>
        </tr>` })
    : `<div class="panel-empty">
        <span>No model file yet. Download a verified GGUF, MLX, or LoRA model from the swarm or Hugging Face.</span>
        <div class="panel-empty-actions">
          ${button({ tip: 'Find a model to download', label: 'Get Models', html: icon('download'), kind: 'primary', id: 'starter-pull-hf' })}
        </div>
      </div>`;

  return `<div class="setup-workspace">
    ${error}
    <div class="setup-panel">
      <div class="panel-strip">
        <span class="panel-num" data-done="${enginesRunning || Boolean(m?.installed)}">${enginesRunning || m?.installed ? icon('check') : '1'}</span>
        <strong>Models on this device</strong>
        <span class="muted">${m?.installed ? 'llama-server installed' : 'Install or connect an engine in Settings → Engines'}</span>
        <span class="spacer"></span>
        ${button({ tip: 'Open the Engines settings', label: 'Manage engines…', small: true, id: 'starter-manage-engines' })}
        ${availableModels.length ? button({ tip: 'Find a model to download', label: 'Get Models', html: icon('download'), small: true, kind: 'primary', id: 'starter-pull-hf' }) : ''}
      </div>
      ${modelRows}
    </div>
  </div>`;
}

export async function loadStarter() {
  try {
    await fetchStarter();
  } catch (e) {
    update({ starterError: e.message });
  }
  renderModels();
}

// Runs one starter action; what goes wrong is shown in the panel, and the panel is drawn afresh either way.
export async function starterAction(action) {
  update({ starterError: '' });
  try {
    await action();
  } catch (e) {
    update({ starterError: e.message });
  }
  update({ pulling: null });
  await loadStarter();
}

// TODO(framework): the download's progress is put in the store and drawn after every event the
// stream sends; a framework would draw it from the store by itself.
export async function pullStarterModel(model) {
  update({ pulling: { model, completed: 0 } });
  renderModels();
  for await (const event of starterPullEvents(model, getState().shareStarter)) {
    if (event.error) throw new Error(event.error.message);
    if (event.outcome) return;
    update({ pulling: event });
    renderModels();
  }
}

// Wires the empty list's controls (the starter panel, the engines table, Get Models); mountModelsView calls it once.
export function mountStarter() {
  $('models-empty').addEventListener('change', (e: Event & { target: HTMLInputElement }) => {
    if (e.target.id !== 'starter-share') return;
    update({ shareStarter: e.target.checked });
    renderModels();
  });
  $('models-empty').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const copy = e.target.closest<HTMLElement>('[data-copy]');
    if (copy) return copyText(copy, copy.dataset.copy);
    const pull = e.target.closest<HTMLElement>('[data-starter-pull]');
    if (pull) starterAction(() => pullStarterModel(pull.dataset.starterPull));
    else if (e.target.closest<HTMLElement>('[data-starter-cancel]')) starterAction(() => cancelStarter());
    else if (e.target.closest<HTMLElement>('[data-split-in-pool]')) void escalateModelToPool(e.target.closest<HTMLElement>('[data-split-in-pool]').dataset.splitInPool);
    else if (e.target.closest<HTMLElement>('#starter-pull-hf')) openDiscover();
    else if (e.target.closest<HTMLElement>('#starter-manage-engines')) {
      switchView('settings');
      showSettingsSection('engines');
    }
    else if (e.target.closest<HTMLElement>('[data-managed-install]')) managedEngineAction(installManagedEngine, {}, e.target.closest<HTMLElement>('[data-managed-install]'));
    else if (e.target.closest<HTMLElement>('[data-managed-cancel]')) managedEngineAction(cancelManagedEngine, {}, e.target.closest<HTMLElement>('[data-managed-cancel]'));
    else if (e.target.closest<HTMLElement>('[data-managed-uninstall]')) managedEngineAction(uninstallManagedEngine, {}, e.target.closest<HTMLElement>('[data-managed-uninstall]'));
    else if (e.target.closest<HTMLElement>('[data-managed-stop]')) managedEngineAction(stopManagedEngine, {}, e.target.closest<HTMLElement>('[data-managed-stop]'));
    else if (e.target.closest<HTMLElement>('[data-managed-start]')) managedEngineAction(startManagedEngine, { model_path: e.target.closest<HTMLElement>('[data-managed-start]').dataset.managedStart || null }, e.target.closest<HTMLElement>('[data-managed-start]'));
    else if (e.target.closest<HTMLElement>('[data-engine-connect]')) useEngines([...new Set([...chosenEngines().map(eng => eng.url), e.target.closest<HTMLElement>('[data-engine-connect]').dataset.engineConnect])], undefined);
    else if (e.target.closest<HTMLElement>('[data-engine-add-open]') || e.target.closest<HTMLElement>('#starter-add-engine')) {
      switchView('settings');
      showSettingsSection('engines');
      $('engine-address').focus();
    }
    else if (e.target.closest<HTMLElement>('#starter-start')) starterAction(() => startStarter());
    else if (e.target.closest<HTMLElement>('[data-engine-detect]') || e.target.closest<HTMLElement>('#starter-check')) starterAction(async () => {
      scanEngines();
      await refreshNode();
      await scanEngines();
    });
  });
  // Coming back to the window is when an engine installed meanwhile can be found.
  window.addEventListener('focus', () => {
    if (getState().currentView === 'models' && needsStarter() && !getState().pulling) loadStarter();
  });
}
