// Models: loading a model into the built-in llama-server and unloading it, and showing a model's
// files in the desktop app's file manager. Only models the built-in engine can serve (a GGUF in the
// models folder) are offered Load; engines the node does not manage are never touched.
import { esc } from '../../shared/ui/escape-html.ts';
import { revealModel } from '../../store/actions/models.ts';
import { sendCommand } from '../../store/actions/node.ts';
import { startManagedEngine, stopManagedEngine } from '../../store/actions/settings.ts';
import { getState, update } from '../../store/store.ts';
import { button } from '../../components/button.ts';
import { textInput } from '../../components/form-field.ts';
import { icon } from '../../components/icon.ts';
import { stateChip } from '../../components/state-chip.ts';

const inside = (path: string, folder: string) => path === folder || path.startsWith(`${folder}/`) || path.startsWith(`${folder}\\`);

// The GGUF the built-in engine would load for a model row: the first file of its own file or
// folder in the models folder; null for a listing, a network model, or one in no such file.
export function managedFileOf(row) {
  const managed = getState().node?.managed_engine;
  if (!managed || !row?.local || row.listing || !row.local_path) return null;
  return (managed.available_models ?? []).find(file => inside(file.path, row.local_path)) ?? null;
}

// Whether the built-in engine is serving this row's model now (or starting on it).
export function servedByManaged(row) {
  const managed = getState().node?.managed_engine;
  if (!managed || !row?.local || row.listing) return false;
  if (managed.status !== 'running' && managed.status !== 'starting') return false;
  return (managed.url && row.engine === managed.url) || Boolean(managed.model_path && row.local_path && inside(managed.model_path, row.local_path));
}

// What a Load would replace: the model the built-in engine is serving now, by its file's name.
const replacing = row => {
  const managed = getState().node?.managed_engine;
  return managed?.status === 'running' && !servedByManaged(row) ? managed.model_name : null;
};

// The menu's and the pane's words for loading or unloading a row; null where neither applies.
export function loadAction(row): { act: 'load' | 'unload'; label: string; tip: string } | null {
  if (servedByManaged(row)) return { act: 'unload', label: 'Unload from built-in engine', tip: 'Stop the built-in llama-server, which frees the memory this model holds' };
  const file = managedFileOf(row);
  if (!file) return null;
  const other = replacing(row);
  return { act: 'load', label: 'Load in built-in engine', tip: other ? `Start the built-in llama-server on this model, in place of ${other}` : 'Start the built-in llama-server on this model' };
}

// Starts or stops the built-in engine with `control` held still until the node answers; a refusal
// is said in the Models alert (`drawAlert`).
async function managedCommand(endpoint, body, control: HTMLElement | null, drawAlert: () => void) {
  if (control) (control as HTMLButtonElement).disabled = true;
  update({ modelsError: '' });
  try {
    await sendCommand(endpoint, body);
  } catch (err) {
    update({ modelsError: err.message });
  } finally {
    if (control) (control as HTMLButtonElement).disabled = false;
    drawAlert();
  }
}

// Loads `row` in the built-in engine with the owner's context and GPU layers settings, or with
// `options` for this run only (`ctx_size`, `gpu_layers`).
export function loadModel(row, control: HTMLElement | null, drawAlert: () => void, options: { ctx_size?: number; gpu_layers?: number } = {}) {
  const file = managedFileOf(row);
  if (!file) return;
  return managedCommand(startManagedEngine, { model_path: file.path, ...options }, control, drawAlert);
}

export function unloadModel(control: HTMLElement | null, drawAlert: () => void) {
  return managedCommand(stopManagedEngine, {}, control, drawAlert);
}

// The value typed in one of the Load fields: a whole number, or undefined when it is empty and the
// setting stands. Anything else goes to the node as typed, for it to refuse with its reason.
export function typedRunOption(field: HTMLInputElement | null) {
  const text = field?.value.trim() ?? '';
  return text ? Number(text) : undefined;
}

// The details pane's line about the built-in engine: what it runs this model with, and Unload; or
// the context and GPU layers to load it with, and Load. Empty where the built-in engine cannot serve it.
export function loadFact(row): [string, string] | null {
  const action = loadAction(row);
  if (!action) return null;
  const managed = getState().node.managed_engine;
  if (action.act === 'unload') {
    const ctx = managed.ctx_size > 0 ? `${managed.ctx_size.toLocaleString()}-token context` : 'the model\'s own context';
    const layers = managed.gpu_layers >= 0 ? `${managed.gpu_layers} GPU layers` : 'GPU layers chosen by llama-server';
    return ['Built-in engine', `${stateChip(managed.status === 'starting' ? 'Starting…' : 'Running', managed.status === 'starting' ? 'unverified' : 'ok')} <span class="muted">${esc(`With ${ctx} and ${layers}.`)}</span> ${button({ label: 'Unload', small: true, kind: 'warn', html: icon('stop'), tip: action.tip, data: { modelUnload: true } })}`];
  }
  const settings = getState().node.settings;
  const fields = `<span class="inline load-options">
      <span class="muted">Context</span> ${textInput({ id: 'model-load-ctx', type: 'number', inputMode: 'numeric', min: 0, step: 1, value: settings.managed_ctx_size > 0 ? settings.managed_ctx_size : '', placeholder: 'Model\'s own', ariaLabel: 'Context window in tokens for this load; empty for the setting', className: 'load-options__field' })}
      <span class="muted">GPU layers</span> ${textInput({ id: 'model-load-ngl', type: 'number', inputMode: 'numeric', min: 0, step: 1, value: settings.managed_gpu_layers >= 0 ? settings.managed_gpu_layers : '', placeholder: 'Auto', ariaLabel: 'Layers to put on the GPU for this load; empty for the setting', className: 'load-options__field' })}
      ${button({ label: 'Load', small: true, kind: 'primary', html: icon('play'), tip: action.tip, data: { modelLoad: true } })}
    </span>`;
  const other = replacing(row);
  return ['Built-in engine', `${fields}<span class="muted">${esc(other ? `Loads in place of ${other}. ` : '')}Empty fields use Settings › Engines.</span>`];
}

// Whether the desktop app can show this row's files: a model of its own with a file or folder in the models folder.
export const canReveal = row => Boolean(getState().node?.shell?.can_reveal_path && row?.local && !row.listing && row.local_path && row.model_id);

// Shows the row's file or folder in the file manager; a refusal is said in the Models alert.
export async function revealRow(row, drawAlert: () => void) {
  if (!canReveal(row)) return;
  try {
    await revealModel({ model_id: row.model_id });
  } catch (err) {
    update({ modelsError: err.message });
    drawAlert();
  }
}
