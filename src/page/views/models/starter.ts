// A first model through Ollama, for a device with none, and the engines the owner can install.
import { icon } from '../../components/icon.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { progressBar } from '../../components/download-strip.ts';
import { fmtSize } from '../../lib/format.ts';
import { fetchStarter, starterPullEvents } from '../../store/actions/models.ts';
import { allModels } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { MODEL_FILTERS } from '../shell/sidebar.ts';
import { renderModels } from './models-view.ts';

// A device with no model of its own is offered a first one through Ollama. `starter` is
// what the node last said about it, `pulling` the progress of the download this page began.
let starter = null;

export const needsStarter = () => (getState().modelFilter === 'all' || getState().modelFilter === 'local') && !allModels().some(MODEL_FILTERS.local);

function starterModels({ models, pull }) {
  const active = getState().pulling ?? pull;
  return `<table><thead><tr><th>Starter model</th><th class="wide fit">From</th><th class="wide fit">License</th><th class="fit num">Size</th><th class="fit"></th></tr></thead><tbody>${models.map(model => {
    const share = Math.min(100, 100 * (active?.completed ?? 0) / model.size_bytes);
    const action = active?.model === model.name
      ? `${progressBar({ value: share, name: `Downloading ${model.name}`, data: { 'starter-progress': active.completed } })}<button class="btn" data-starter-cancel>Cancel</button>`
      : `<button class="btn" data-starter-pull="${esc(model.name)}"${active ? ' disabled' : ''}>${model.pulled ? 'Use' : 'Download'}</button>`;
    return `<tr>
        <td title="${esc(model.name)}">${esc(model.name)}</td>
        <td class="wide fit">${esc(model.publisher)}</td>
        <td class="wide fit">${esc(model.license)}</td>
        <td class="fit num">${fmtSize(model.size_bytes)}</td>
        <td class="fit"><span class="starter-action">${action}</span></td>
      </tr>`;
  }).join('')}</tbody></table>`;
}

// Unified engine table used by Settings → Engines.
function engineCatalogHtml({ includeUninstall = false } = {}) {
  const m = getState().node?.managed_engine;
  const engines = getState().node?.engines ?? [];
  const otherInstalled = new Map((starter?.other_engines ?? []).map(e => [e.binary, e]));
  const platform = m?.platform ?? 'darwin';
  const arch = m?.arch ?? 'arm64';
  const availableModels = m?.available_models ?? [];

  const rows = [];

  // 1) Pinned first: Managed llama-server (all platforms, real 1-click install / start / stop).
  if (m) {
    const runningEngine = m.url ? engines.find(e => e.url === m.url && !e.error) : null;
    let statusCell;
    let actionCell;
    const modelsCell = runningEngine ? String(runningEngine.models.length) : '—';
    const addrCell = m.url ? `<span class="mono">${esc(m.url.replace(/^http:\/\//, ''))}</span>` : '<span class="muted">—</span>';

    const uninstallBtn = m.source === 'managed'
      ? ' <button type="button" class="btn btn-sm" data-managed-uninstall title="Stop and delete the µSwarm-installed llama-server binary">Uninstall</button>'
      : '';

    if (m.status === 'installing') {
      const pct = typeof m.progress === 'number' ? m.progress : 0;
      const label = pct >= 99 ? 'Verifying…' : `Downloading ${pct}%`;
      statusCell = progressBar({ value: pct, label, tone: pct >= 99 ? 'warn' : undefined });
      actionCell = '<button type="button" class="btn btn-sm" data-managed-cancel>Cancel</button>';
    } else if (m.status === 'starting') {
      statusCell = '<span class="state" data-tone="unverified">Starting…</span>';
      actionCell = '<button type="button" class="btn btn-sm btn-warn" data-managed-stop>Stop</button>';
    } else if (m.status === 'running') {
      statusCell = `<span class="state" data-tone="ok">Running${m.model_name ? ` · ${esc(m.model_name)}` : ''}</span>`;
      actionCell = `<button type="button" class="btn btn-sm btn-warn" data-managed-stop>Stop</button>${uninstallBtn}`;
    } else if (m.status === 'error') {
      statusCell = `<span class="state" data-tone="err" title="${esc(m.error ?? 'Error')}">${esc(m.error ?? 'Error')}</span>`;
      actionCell = m.installed
        ? `<button type="button" class="btn btn-sm" data-managed-start="${esc(availableModels[0]?.path ?? '')}"${availableModels.length ? '' : ' disabled title="Download a GGUF model first"'}>Retry</button>${uninstallBtn}`
        : '<button type="button" class="btn btn-sm btn-primary" data-managed-install>Retry</button>';
    } else if (m.installed) {
      const src = m.source === 'managed' && m.version ? `Installed · ${m.version}` : `Installed (${m.source_label ?? 'system'})`;
      statusCell = `<span class="state" data-tone="kept">${esc(src)}</span>`;
      actionCell = `<button type="button" class="btn btn-sm btn-primary" data-managed-start="${esc(availableModels[0]?.path ?? '')}"${availableModels.length ? '' : ' disabled title="Download a GGUF model first"'}>Start</button>${uninstallBtn}`;
    } else {
      statusCell = '<span class="state">Not installed</span>';
      actionCell = '<button type="button" class="btn btn-sm btn-primary" data-managed-install>Install</button>';
    }

    rows.push(`<tr>
      <td><span class="engine-name">llama-server</span> <span class="chip">Managed</span><span class="engine-sub">GGUF</span></td>
      <td class="col-status">${statusCell}</td>
      <td class="col-models num">${modelsCell}</td>
      <td class="col-addr">${addrCell}</td>
      <td class="col-action">${actionCell}</td>
    </tr>`);
  }

  // 2) Open local engines (honest Detect / Running status; no Ollama promotion).
  const externalCatalog = [
    ...(platform === 'darwin' && arch === 'arm64' ? [{ name: 'mlx_lm.server', format: 'MLX / Safetensors', binary: 'mlx_lm.server', port: '8080' }] : []),
    { name: 'LM Studio', format: 'GGUF / MLX', binary: 'lms', port: '1234' },
    ...(platform !== 'win32' ? [{ name: 'vLLM', format: 'Safetensors / FP8', binary: 'vllm', port: '8000' }] : []),
    { name: 'radiance', format: '.rad', binary: 'radiance', port: '8081' },
  ];

  for (const item of externalCatalog) {
    const running = engines.find(e => !e.error && e.url.includes(`:${item.port}`));
    const detected = getState().detectedEngines.find(e => e.url.includes(`:${item.port}`) || e.name.toLowerCase().includes(item.name.toLowerCase()));
    const onDisk = otherInstalled.has(item.binary);
    let statusCell;
    let actionCell;
    let modelsCell = '—';
    let addrCell = '<span class="muted">—</span>';
    if (running) {
      statusCell = '<span class="state" data-tone="ok">Running</span>';
      modelsCell = String(running.models.length);
      addrCell = `<span class="mono">${esc(running.url.replace(/^http:\/\//, ''))}</span>`;
      actionCell = '<span class="muted">Connected</span>';
    } else if (detected) {
      statusCell = '<span class="state" data-tone="ok">Detected</span>';
      modelsCell = String(detected.models.length);
      addrCell = `<span class="mono">${esc(detected.url.replace(/^http:\/\//, ''))}</span>`;
      actionCell = `<button type="button" class="btn btn-sm btn-primary" data-engine-connect="${esc(detected.url)}">Connect</button>`;
    } else if (onDisk) {
      statusCell = '<span class="state" data-tone="kept">Installed</span>';
      actionCell = '<button type="button" class="btn btn-sm" data-engine-detect>Detect</button>';
    } else {
      statusCell = '<span class="state">Not found</span>';
      actionCell = '<button type="button" class="btn btn-sm" data-engine-detect>Detect</button>';
    }
    rows.push(`<tr>
      <td><span class="engine-name">${esc(item.name)}</span><span class="engine-sub">${esc(item.format)}</span></td>
      <td class="col-status">${statusCell}</td>
      <td class="col-models num">${modelsCell}</td>
      <td class="col-addr">${addrCell}</td>
      <td class="col-action">${actionCell}</td>
    </tr>`);
  }

  // 3) Custom OpenAI-compatible server row.
  rows.push(`<tr>
    <td><span class="engine-name">Custom address</span><span class="engine-sub">Any OpenAI-compatible URL</span></td>
    <td class="col-status"><span class="muted">Remote or local</span></td>
    <td class="col-models num">—</td>
    <td class="col-addr"><span class="muted">—</span></td>
    <td class="col-action"><button type="button" class="btn btn-sm" id="starter-add-engine" data-engine-add-open>Add…</button></td>
  </tr>`);

  return `<table class="engine-table">
    <thead><tr><th>Engine</th><th>Status</th><th class="num">Models</th><th>Address</th><th class="col-action">Action</th></tr></thead>
    <tbody>${rows.join('')}</tbody>
  </table>`;
}

export function starterPanel() {
  const m = getState().node?.managed_engine;
  const enginesRunning = (getState().node?.engines ?? []).some(e => !e.error);
  const availableModels = m?.available_models ?? [];
  const error = getState().starterError ? `<p class="status-msg err starter-error">${esc(getState().starterError)}</p>` : '';

  if (m?.installed && !availableModels.length && !enginesRunning) {
    return `<div class="setup-workspace">
      ${error}
      <div class="setup-panel">
        <div class="panel-empty">
          <span><strong>Built-in engine ready</strong> — llama-server is installed on this device. Download a GGUF model to start chatting and seeding.</span>
          <div class="panel-empty-actions">
            <button type="button" class="btn btn-primary" id="starter-pull-hf">${icon('download')}Get Models</button>
            <button type="button" class="btn" id="starter-manage-engines">Manage engines…</button>
          </div>
        </div>
      </div>
    </div>`;
  }

  const modelRows = availableModels.length
    ? `<table class="engine-table">
        <thead><tr><th>Model file</th><th class="num fit">Size</th><th class="col-action">Action</th></tr></thead>
        <tbody>${availableModels.map(item => `<tr>
          <td><span class="mono">${esc(item.name)}</span></td>
          <td class="num fit">${fmtSize(item.size_bytes)}</td>
          <td class="col-action"><button type="button" class="btn btn-sm btn-primary" data-managed-start="${esc(item.path)}"${m?.installed ? '' : ' disabled title="Install llama-server first"'}>${icon('play')}Run</button> <button type="button" class="btn btn-sm btn-danger" data-delete-model-path="${esc(item.path)}" data-delete-model-label="${esc(item.name)}" data-delete-model-size="${item.size_bytes || 0}" title="Delete model file from disk">Delete</button></td>
        </tr>`).join('')}</tbody>
      </table>`
    : `<div class="panel-empty">
        <span>No model file yet. Download a verified GGUF, MLX, or LoRA model from the swarm or Hugging Face.</span>
        <div class="panel-empty-actions">
          <button type="button" class="btn btn-primary" id="starter-pull-hf">${icon('download')}Get Models</button>
          <button type="button" class="btn" id="starter-manage-engines">Manage engines…</button>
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
        <button type="button" class="btn btn-sm" id="starter-manage-engines">Manage engines…</button>
        ${availableModels.length ? `<button type="button" class="btn btn-sm btn-primary" id="starter-pull-hf">${icon('download')}Get Models</button>` : ''}
      </div>
      ${modelRows}
    </div>
  </div>`;
}

export async function loadStarter() {
  try {
    starter = await fetchStarter();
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
