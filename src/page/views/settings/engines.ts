// Settings → Engines: the managed engine, the engines chosen from what is running, and their folders.
import { esc } from '../../shared/ui/escape-html.ts';
import * as client from '../../node-api/client.ts';
import { fmtSize, plural } from '../../lib/format.ts';
import { refreshNode, sendCommand } from '../../store/actions/node.ts';
import { detectEngines, saveSettings } from '../../store/actions/settings.ts';
import { getState, update } from '../../store/store.ts';
import { $, drawnParts, part } from '../../components/dom.ts';
import { icon } from '../../components/icon.ts';
import { openDiscover } from '../discover/discover-list.ts';
import { renderModels } from '../models/models-view.ts';
import { deleteLocalModelAction } from '../models/row-menu.ts';
import { showSettingsStatus } from './settings-form.ts';

// Engines are chosen from what is running, not typed: a tick takes effect at once.

// The engines the owner chose. Cluster and managed engines are run by the node itself.
export const chosenEngines = () => getState().node.engines.filter(engine => !engine.cluster && engine.url !== getState().node.managed_engine?.url);

export function renderManagedEngine() {
  const box = $('managed-engine-box');
  if (!box || !getState().node?.managed_engine) return;
  const m = getState().node.managed_engine;
  const models = m.available_models ?? [];
  const prevSelect = $<HTMLSelectElement>('managed-model-select')?.value ?? '';
  const uninstallBtn = m.source === 'managed'
    ? ' <button type="button" class="btn" data-managed-uninstall title="Stop and remove the µSwarm-installed llama-server binary">Uninstall</button>'
    : '';
  let statusBadge;
  let primaryAction;
  if (m.status === 'installing') {
    const pct = typeof m.progress === 'number' ? m.progress : 0;
    statusBadge = `<span class="state" data-tone="busy">${pct >= 99 ? 'Verifying…' : `Downloading ${pct}%`}</span>`;
    primaryAction = '<button type="button" class="btn" data-managed-cancel>Cancel</button>';
  } else if (m.status === 'starting') {
    statusBadge = '<span class="state" data-tone="unverified">Starting…</span>';
    primaryAction = '<button type="button" class="btn btn-warn" data-managed-stop>Stop</button>';
  } else if (m.status === 'running') {
    statusBadge = `<span class="state" data-tone="ok">Running${m.model_name ? ` · ${esc(m.model_name)}` : ''}</span>`;
    primaryAction = `<button type="button" class="btn btn-warn" data-managed-stop>Stop</button>${uninstallBtn}`;
  } else if (m.status === 'error') {
    statusBadge = `<span class="state" data-tone="err">${esc(m.error ?? 'Error')}</span>`;
    primaryAction = m.installed
      ? `<button type="button" class="btn btn-primary" data-managed-start="${esc(models[0]?.path ?? '')}"${models.length ? '' : ' disabled'}>Retry</button>${uninstallBtn}`
      : '<button type="button" class="btn btn-primary" data-managed-install>Retry install</button>';
  } else if (m.installed) {
    const src = m.source === 'managed' && m.version ? `Installed · ${m.version}` : `Installed (${m.source_label ?? 'system'})`;
    statusBadge = `<span class="state" data-tone="ok">${esc(src)}</span>`;
    primaryAction = `<button type="button" class="btn btn-primary" data-managed-start="${esc(models[0]?.path ?? '')}"${models.length ? '' : ' disabled title="Download a GGUF model first"'}>Start</button>${uninstallBtn}`;
  } else {
    statusBadge = '<span class="state">Not installed</span>';
    primaryAction = '<button type="button" class="btn btn-primary" data-managed-install>Install llama-server</button>';
  }

  const selectedModelPath = (m.model_path && models.some(x => x.path === m.model_path))
    ? m.model_path
    : (prevSelect && models.some(x => x.path === prevSelect) ? prevSelect : models[0]?.path ?? '');
  const selectedModelInfo = models.find(x => x.path === selectedModelPath) ?? models[0] ?? null;
  const modelRow = m.installed && models.length
    ? `<div class="inline inline--wrap inline--center">
        <select id="managed-model-select" aria-label="GGUF model to load">${models.map(item =>
          `<option value="${esc(item.path)}"${selectedModelPath === item.path ? ' selected' : ''}>${esc(item.name)} (${fmtSize(item.size_bytes)})</option>`).join('')}</select>
        ${m.status === 'running' ? '<button type="button" class="btn" data-managed-switch>Switch model</button>' : ''}
        ${primaryAction}
        ${selectedModelInfo ? `<button type="button" class="btn btn-danger" id="managed-delete-model-btn" title="Permanently delete the selected model file from disk">Delete model</button>` : ''}
        <button type="button" class="btn" id="managed-discover-btn">${icon('download')}Get Models</button>
      </div>`
    : `<div class="inline inline--wrap inline--center">
        ${primaryAction}
        <button type="button" class="btn" id="managed-discover-btn">${icon('download')}Get Models</button>
        ${m.installed && !models.length ? '<span class="muted text-12">Download a GGUF model first (e.g. Qwen3-4B) to start chatting.</span>' : ''}
      </div>`;

  // While another engine answers and this one is not installed, it is one line: what it is and Install.
  const anotherWorks = chosenEngines().some(engine => !engine.error);
  if (anotherWorks && !m.installed && m.status !== 'installing' && m.status !== 'error') {
    part('managed-engine-box').html = `<div class="setting-row">
      <div class="setting-row__text"><span class="setting-row__label">llama-server</span><p class="setting-row__hint">Not installed. µSwarm can install and run it to serve local GGUF models.</p></div>
      <div class="setting-row__control">${primaryAction}</div>
    </div>`;
    return;
  }
  part('managed-engine-box').html = `<div class="engine-hero">
    <div class="engine-hero-head">
      <strong>llama-server</strong>
      ${statusBadge}
    </div>
    <p class="engine-hero-sub">The only engine you need to run local GGUF models on this machine.</p>
    ${modelRow}
  </div>`;
}

// What the settings say once each managed-engine command is done.
const MANAGED_ENGINE_DONE = new Map<unknown, string>([
  [client.stopManagedEngine, 'Managed engine stopped'],
  [client.cancelManagedEngine, 'Download canceled'],
  [client.uninstallManagedEngine, 'Managed llama-server removed'],
]);

// `endpoint` is one of node-api/client.ts's managed-engine functions.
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

export function renderEngineChoices() {
  const configured = chosenEngines().map(engine => engine.url);
  const names = new Map(getState().detectedEngines.map(engine => [engine.url, engine.name]));
  const rows = [
    ...chosenEngines().map(engine => ({ url: engine.url, on: true, tone: engine.error ? 'err' : 'ok', status: `${engine.error ? 'Not reachable' : plural(engine.models.length, 'model')}${engine.has_key ? ', key saved' : ''}` })),
    ...getState().detectedEngines.filter(engine => !configured.includes(engine.url))
      .map(engine => ({ url: engine.url, on: false, tone: '', status: `Found, ${plural(engine.models.length, 'model')}` })),
  ];
  const labelFor = url => {
    const detected = names.get(url);
    if (detected) return detected;
    try { return new URL(url).host; } catch { return 'Engine'; }
  };
  part('engine-choices').html = rows.length ? `<table>
    <thead><tr><th class="fit">Use</th><th>Engine</th><th>Address</th><th class="fit">Status</th></tr></thead>
    <tbody>${rows.map(row => `<tr>
      <td class="fit"><input type="checkbox" data-engine-url="${esc(row.url)}" aria-label="${esc(`Use ${labelFor(row.url)} at ${row.url}`)}"${row.on ? ' checked' : ''}></td>
      <td><strong>${esc(labelFor(row.url))}</strong></td>
      <td class="mono" title="${esc(row.url)}">${esc(row.url)}</td>
      <td class="fit"><span class="state" data-tone="${row.tone}">${esc(row.status)}</span></td>
    </tr>`).join('')}</tbody></table>`
    : '<p class="empty empty--compact">No other local engine detected. Start LM Studio, Ollama, mlx_lm, or vLLM and click Scan local.</p>';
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
      <button type="button" class="btn" data-unmap-engine="${esc(url)}" data-unmap-folder="${esc(from)}">Remove</button>
    </div>`).join('') || '<p class="empty">No folder mapped.</p>';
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
  $('managed-engine-box').addEventListener('click', e => {
    if ((e.target as HTMLElement).closest<HTMLElement>('[data-managed-install]')) {
      managedEngineAction(client.installManagedEngine, {}, (e.target as HTMLElement).closest<HTMLElement>('[data-managed-install]'));
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-managed-cancel]')) {
      managedEngineAction(client.cancelManagedEngine, {}, (e.target as HTMLElement).closest<HTMLElement>('[data-managed-cancel]'));
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-managed-uninstall]')) {
      managedEngineAction(client.uninstallManagedEngine, {}, (e.target as HTMLElement).closest<HTMLElement>('[data-managed-uninstall]'));
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-managed-start]') || (e.target as HTMLElement).closest<HTMLElement>('[data-managed-switch]')) {
      const btn = (e.target as HTMLElement).closest<HTMLElement>('[data-managed-start],[data-managed-switch]');
      const modelPath = $<HTMLSelectElement>('managed-model-select')?.value || btn.dataset.managedStart || null;
      managedEngineAction(client.startManagedEngine, { model_path: modelPath }, btn);
    } else if ((e.target as HTMLElement).closest<HTMLElement>('[data-managed-stop]')) {
      managedEngineAction(client.stopManagedEngine, {}, (e.target as HTMLElement).closest<HTMLElement>('[data-managed-stop]'));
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

  $('engine-choices').addEventListener('change', () => {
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
