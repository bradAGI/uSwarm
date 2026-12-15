// The Models view: its alerts, its rows, what selecting one shows, and its controls.
import { shareState } from '../../shared/models/model-status.ts';
import * as client from '../../node-api/client.ts';
import { filteredCatalog, sortedCatalog } from '../../shared/ui/explore.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { creditsTyped } from '../../lib/format.ts';
import { cancelStarter, saveGroupModels, startStarter } from '../../store/actions/models.ts';
import { refreshNode, reloadNodeState, sendCommand } from '../../store/actions/node.ts';
import { saveSettings } from '../../store/actions/settings.ts';
import { allModels, chatTargetOf, modelRows, rowKey } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { selectChatModel } from '../chat/model-picker.ts';
import { copyText } from '../../components/clipboard.ts';
import { wireTablistKeys } from '../../components/controls.ts';
import { $, drawnParts, part } from '../../components/dom.ts';
import { openDiscover } from '../discover/discover-list.ts';
import { renderNetworkFilters } from './network-filters.ts';
import { chosenEngines, managedEngineAction, scanEngines, useEngines } from '../settings/engines.ts';
import { AS_SOME_CREDITS } from '../settings/setting-readers.ts';
import { showSettingsSection } from '../settings/settings-form.ts';
import { MODEL_FILTERS, modelsPaneControl, switchView } from '../shell/sidebar.ts';
import { BYTES_PER_GB, licenseName, PRICE_PARTS, quantText } from './model-facts.ts';
import { leastBits, MODEL_TABS, selectedRow } from './model-pane.ts';
import {
  commonText, nameText, openListings, renderModelColumns, renderModelFilters, rowRunsOn,
  shareableCopies, shownColumns, sortedModels,
} from './model-table.ts';
import { canChatRow, showRowMenu, toggleRowSharing } from './row-menu.ts';
import { loadStarter, needsStarter, pullStarterModel, starterAction, starterPanel } from './starter.ts';
import { parseMbpsToBps, promptTorrentLimits, saveTorrentLimit, setModelSeeding } from './torrent-limits.ts';

export function renderModelsAlert() {
  const modErr = getState().node.moderation.error && (getState().modelFilter === 'attention' || getState().modelFilter === 'all' || getState().modelFilter === 'local');
  const html = [
    modErr ? `<span class="state" data-tone="err">Serving paused by content check: ${esc(getState().node.moderation.error)}</span><span class="spacer"></span><button type="button" class="btn btn-sm" data-fix-moderation>Fix in Sharing settings</button>` : '',
    getState().modelsError ? `<span class="state" data-tone="err">${esc(getState().modelsError)}</span>` : '',
    getState().modelsNotice ? `<span class="state" data-tone="peer">${esc(getState().modelsNotice)}</span>` : '',
  ].filter(Boolean).join('');
  const alertEl = $('models-alert');
  alertEl.className = (modErr || getState().modelsError) ? 'strip strip-alert' : 'strip strip-info';
  alertEl.hidden = !html;
  part('models-alert').html = html;
}

// Under Needs attention, the engines in error are listed above the models, which they are not.
function renderModelsNote() {
  const broken = getState().modelFilter === 'attention' ? getState().attention.engines : [];
  $('models-note').hidden = !broken.length;
  part('models-note').html = broken.map(engine => `<span class="state" data-tone="err">Engine <code>${esc(engine.url)}</code> cannot be reached: ${esc(engine.error)}</span>`).join('');
}

// What the list says when no model is in it, by the filter chosen.
function noModels() {
  if (getState().modelFilter === 'network' && getState().catalog.length) return '<p><strong>No network models match these filters.</strong></p><p>Try resetting a filter above to see all available models from peers.</p>';
  if (getState().modelsQuery.trim()) return '<p><strong>No models match this search.</strong></p><p>Clear the search box or pull a new model from <button type="button" class="btn btn-sm" id="starter-pull-hf">↓ Get Models</button>.</p>';
  if (needsStarter()) return starterPanel();
  if (getState().modelFilter === 'attention') return '<p><strong>Nothing needs your attention.</strong></p>';
  if (getState().modelFilter === 'network') return '<p><strong>No peers are serving models on the network yet.</strong></p><p>Models shared by connected peers appear here automatically — or pull models directly from <button type="button" class="btn btn-sm" id="starter-pull-hf">↓ Get Models</button>.</p>';
  return '<p><strong>No models on this device yet.</strong></p><p>Download a verified model from <button type="button" class="btn btn-sm" id="starter-pull-hf">↓ Get Models</button> or connect a local engine in Settings.</p>';
}

function matchesModelsQuery(row, q) {
  if (!q) return true;
  const hay = [
    nameText(row),
    row.name ?? '',
    commonText(row, quantText),
    commonText(row, licenseName),
    rowRunsOn(row).text,
  ].join(' ').toLowerCase();
  return hay.includes(q);
}

// Rows for `Models → On the network`, filtered & sorted through src/shared/ui/explore.ts so all catalog filters apply.
function networkFilteredRows() {
  const matched = sortedCatalog(filteredCatalog(getState().catalog, getState().exploreFilters), getState().exploreSort);
  const byEntryId = new Map(modelRows().filter(MODEL_FILTERS.network).map(row => [row.listing ? row.listing.listing_id : row.model_id, row]));
  const rows = matched.map(entry => {
    const row = byEntryId.get(entry.target);
    return row ? { ...row, entryId: entry.id } : null;
  }).filter(Boolean);
  const q = getState().exploreFilters.query.trim().toLowerCase();
  const swarmRows = modelRows().filter(row => row.swarm_only && matchesModelsQuery(row, q));
  const combined = [...rows, ...swarmRows];
  return getState().modelView.sort ? sortedModels(combined) : combined;
}

export function renderModels() {
  renderModelFilters();
  const isNetwork = getState().modelFilter === 'network';
  $('network-filters').hidden = !isNetwork;
  renderModelsAlert();
  renderModelsNote();
  let rows;
  if (isNetwork) {
    renderNetworkFilters();
    rows = networkFilteredRows();
    $('explore-count').textContent = rows.length === getState().catalog.length ? `${getState().catalog.length} on the network` : `${rows.length} of ${getState().catalog.length}`;
  } else {
    const q = getState().modelsQuery.trim().toLowerCase();
    rows = sortedModels(modelRows().filter(MODEL_FILTERS[getState().modelFilter] ?? MODEL_FILTERS.all).filter(row => matchesModelsQuery(row, q)));
  }
  const shown = rows.flatMap(row => [{ row }, ...(openListings.has(row.key) ? sortedModels(row.copies).map(copy => ({ row: copy, parent: row.key })) : [])]);
  if (!shown.some(({ row }) => rowKey(row) === getState().selectedKey)) update({ selectedKey: '' });
  renderModelColumns();
  const columns = shownColumns();
  part('models-tbody').html = shown.map(({ row, parent }) => {
    const ids = row.listing ? `data-listing-id="${esc(row.listing.listing_id)}"` : `data-model-id="${esc(row.model_id)}"`;
    const entryAttr = row.entryId ? ` data-entry="${esc(row.entryId)}"` : '';
    return `<tr data-key="${esc(rowKey(row))}" ${ids}${entryAttr}${parent ? ` data-parent="${esc(parent)}"` : ''}>${columns.map(column => column.cell(row, Boolean(parent))).join('')}<td class="col-gear"></td></tr>`;
  }).join('');
  for (const box of $('models-tbody').querySelectorAll<HTMLInputElement>('[data-share-group]')) box.indeterminate = box.hasAttribute('data-mixed');
  const isStarter = rows.length === 0 && needsStarter();
  $('models-empty').hidden = rows.length > 0;
  $('models-empty').dataset.starter = String(isStarter);
  part('models-empty').html = rows.length ? '' : noModels();
  // Keep the unified table header, toolbar, and bottom inspector consistent across
  // Library / On this device / On the network even when empty — only hide them for full-width first-run setup.
  $('models-table').hidden = isStarter;
  $('models-splitter').hidden = isStarter;
  $('models-pane').hidden = isStarter;
  $('chat-selected').hidden = isStarter;
  renderModelSelection();
}

// Marks the selected row and fills the pane under the list. The rows themselves are left
// in place, so a double-click still lands on the row its first click selected.
export function renderModelSelection() {
  for (const row of $('models-tbody').children as HTMLCollectionOf<HTMLElement>) row.setAttribute('aria-selected', String(row.dataset.key === getState().selectedKey));
  ($('chat-selected') as HTMLButtonElement).disabled = !canChatRow(selectedRow());
  if (!['general', 'pricing', 'providers', 'api'].includes(getState().modelTab)) update({ modelTab: 'general' });
  for (const tab of $('model-tabs').querySelectorAll<HTMLElement>('[role="tab"]')) {
    const selected = tab.dataset.tab === getState().modelTab;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  part('model-pane').html = MODEL_TABS[getState().modelTab]();
}

// Opens a chat with a model or a listing (`target`, its id).
export function chatWith(target) {
  if (!target) return;
  selectChatModel(target);
  switchView('chat');
}
// Saves how models are offered to peers, with the control that asked held still until the
// node has answered. A refused change puts the controls back as the node has them.
export async function saveSharing(control, patch, privateChange?: { names: string[]; mode: 'off' | 'swarms' }) {
  update({ modelsError: '' });
  if (control) control.disabled = true;
  const errors: string[] = [];
  try {
    await saveSettings(patch);
  } catch (err) {
    errors.push(err.message);
  }
  // Don't grant access if we couldn't revoke the public setting. Off still tries every revocation.
  if (privateChange && (!errors.length || privateChange.mode === 'off')) {
    const { names, mode } = privateChange;
    for (const group of getState().node.groups) {
      const current = group.shared_models;
      const next = mode === 'off' ? current.filter(name => !names.includes(name)) : [...new Set([...current, ...names])];
      if (next.length === current.length) continue;
      try {
        await saveGroupModels({ group_id: group.group_id, shared_models: next });
      } catch (err) {
        errors.push(`${group.name}: ${err.message}`);
      }
    }
  }
  if (errors.length) {
    try {
      await reloadNodeState();
    } catch (err) {
      errors.push(`Could not verify sharing: ${err.message}`);
    }
    update({ modelsError: `Could not update sharing: ${errors.join('. ')}` });
    drawnParts.delete('models-tbody');
    drawnParts.delete('model-pane');
    renderModels();
    renderModelSelection();
  }
  if (control) control.disabled = false;
}

export function restrictSharing(control, names: string[], mode: 'off' | 'swarms') {
  const settings = getState().node.settings;
  const keep = name => !names.includes(name);
  return saveSharing(control, {
    shared_models: settings.shared_models.filter(keep),
    public_override: settings.public_override.filter(keep),
  }, { names, mode });
}

export const shareModels = (control, names) => saveSharing(control, { shared_models: names });
// Saves one model's entry in a per-model setting from its fields in the details pane: `entry`
// is what the fields say, or undefined when they are empty, which removes the entry.
async function setPerModel(button, setting, fields, name, entry, invalid?: string) {
  const values = { ...getState().node.settings[setting] };
  if (entry === undefined) delete values[name];
  else values[name] = entry;
  const container = button.closest('dd');
  container?.querySelectorAll('.saved-pill, .inline-err').forEach(el => el.remove());
  button.disabled = true;
  try {
    await saveSettings({ [setting]: values });
    for (const field of fields) field.removeAttribute('aria-invalid');
    const freshBtn = $('model-pane').querySelector(`[data-set-${setting === 'model_base_prices' ? 'price' : setting === 'model_sizes' ? 'size' : setting === 'model_sources' ? 'source' : 'quantization'}]`);
    const pill = document.createElement('span');
    pill.className = 'saved-pill';
    pill.textContent = '✓ Saved';
    freshBtn?.insertAdjacentElement('afterend', pill);
    setTimeout(() => pill.remove(), 2200);
  } catch (err) {
    const message = (err.errors && invalid) || Object.values(err.errors ?? {}).join('; ') || err.message;
    for (const field of fields) {
      field.setAttribute('aria-invalid', 'true');
      field.title = message;
    }
    const note = document.createElement('span');
    note.className = 'inline-err';
    note.textContent = message;
    button.closest('.inline')?.insertAdjacentElement('afterend', note);
  } finally {
    button.disabled = false;
  }
}
// The number in a field, or undefined for an empty one. Thousands separators are read past.
const numberIn = field => (field.value.trim() ? Number(field.value.replace(/[,\s_]/g, '')) : undefined);

// The price the owner typed for a model, each part in credits per million tokens and read as base
// units: the parts filled in, or undefined when neither is. A part that is no amount of credits is
// sent as typed, for the node to refuse.
function typedPrice(fields) {
  const parts = PRICE_PARTS.map(([part], i) => [part, fields[i].value.trim()]).filter(([, text]) => text).map(([part, text]) => [part, creditsTyped(text)]);
  return parts.length ? Object.fromEntries(parts) : undefined;
}
export async function modelDownloadAction(endpoint, modelId, button, extra = {}) {
  update({ modelsError: '' });
  if (button) button.disabled = true;
  try {
    await sendCommand(endpoint, { model_id: modelId, ...extra });
  } catch (err) {
    update({ modelsError: err.message });
    renderModelsAlert();
  } finally {
    if (button) button.disabled = false;
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountModelsView() {
  $('models-alert').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    if (!e.target.closest<HTMLElement>('[data-fix-moderation]')) return;
    switchView('settings');
    showSettingsSection('sharing');
    $('s-moderation_model').focus();
  });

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
    else if (e.target.closest<HTMLElement>('#starter-pull-hf')) openDiscover();
    else if (e.target.closest<HTMLElement>('#starter-manage-engines')) {
      switchView('settings');
      showSettingsSection('engines');
    }
    else if (e.target.closest<HTMLElement>('[data-managed-install]')) managedEngineAction(client.installManagedEngine, {}, e.target.closest<HTMLElement>('[data-managed-install]'));
    else if (e.target.closest<HTMLElement>('[data-managed-cancel]')) managedEngineAction(client.cancelManagedEngine, {}, e.target.closest<HTMLElement>('[data-managed-cancel]'));
    else if (e.target.closest<HTMLElement>('[data-managed-uninstall]')) managedEngineAction(client.uninstallManagedEngine, {}, e.target.closest<HTMLElement>('[data-managed-uninstall]'));
    else if (e.target.closest<HTMLElement>('[data-managed-stop]')) managedEngineAction(client.stopManagedEngine, {}, e.target.closest<HTMLElement>('[data-managed-stop]'));
    else if (e.target.closest<HTMLElement>('[data-managed-start]')) managedEngineAction(client.startManagedEngine, { model_path: e.target.closest<HTMLElement>('[data-managed-start]').dataset.managedStart || null }, e.target.closest<HTMLElement>('[data-managed-start]'));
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

  $('models-tbody').addEventListener('click', async (e: MouseEvent & { target: HTMLElement }) => {
    const seedBtn = e.target.closest<HTMLElement>('[data-seed-mode]');
    if (seedBtn) {
      e.stopPropagation();
      const seg = seedBtn.closest<HTMLElement>('[data-seed-model]');
      const name = seg?.dataset.seedModel;
      const mode = seedBtn.dataset.seedMode;
      if (!name || !mode) return;
      const model = allModels().find(m => m.local && m.name === name);
      if (model) await setModelSeeding(seedBtn, model, mode === 'on');
      return;
    }
    const modeBtn = e.target.closest<HTMLElement>('[data-share-mode]');
    if (modeBtn) {
      e.stopPropagation();
      const seg = modeBtn.closest<HTMLElement>('[data-share-model]');
      const name = seg?.dataset.shareModel;
      const mode = modeBtn.dataset.shareMode;
      if (!name || !mode) return;
      if (mode === 'off' || mode === 'swarms') return restrictSharing(modeBtn, [name], mode);
      const model = allModels().find(m => m.local && m.name === name);
      const others = (getState().node.settings.shared_models ?? []).filter(n => n !== name);
      const otherOverrides = (getState().node.settings.public_override ?? []).filter(n => n !== name);
      if (mode === 'public') {
        const patch: { shared_models: string[]; public_override?: string[] } = { shared_models: [...others, name] };
        if (model && shareState(model).overridable) patch.public_override = [...otherOverrides, name];
        await saveSharing(modeBtn, patch);
        return;
      }
    }
    const expand = e.target.closest<HTMLElement>('[data-expand]')?.dataset.expand;
    if (expand) {
      if (!openListings.delete(expand)) openListings.add(expand);
      renderModels();
      // The list was drawn afresh: the keyboard goes back to the control it was on.
      $('models-tbody').querySelector<HTMLElement>(`[data-expand="${CSS.escape(expand)}"]`)?.focus();
    }
    update({ selectedKey: e.target.closest<HTMLElement>('[data-key]')?.dataset.key ?? '' });
    renderModelSelection();
  });
  $('models-tbody').addEventListener('contextmenu', (e: MouseEvent & { target: HTMLElement }) => {
    const tr = e.target.closest<HTMLElement>('tr[data-key]');
    if (!tr) return;
    e.preventDefault();
    update({ selectedKey: tr.dataset.key });
    renderModelSelection();
    showRowMenu(e.clientX, e.clientY, selectedRow());
  });
  $('models-tbody').addEventListener('dblclick', (e: MouseEvent & { target: HTMLElement }) => {
    const key = e.target.closest<HTMLElement>('[data-key]')?.dataset.key;
    const row = selectedRow();
    if (key && row && canChatRow(row) && !e.target.closest<HTMLElement>('[data-expand], label')) chatWith(chatTargetOf(row));
  });
  // Keyboard navigation on the Models table: ↑/↓ select, Enter chats, Space toggles share, ←/→ expand listings.
  $('models-tbody').addEventListener('keydown', (e: KeyboardEvent & { target: HTMLElement }) => {
    if (e.target.closest<HTMLElement>('input')) return;
    const onDisclosure = Boolean(e.target.closest<HTMLElement>('.disclosure'));
    if (!onDisclosure && e.target.closest<HTMLElement>('button')) return;
    const rows = [...$('models-tbody').querySelectorAll<HTMLTableRowElement>('tr[data-key]')];
    if (!rows.length) return;
    const at = rows.findIndex(r => r.dataset.key === getState().selectedKey);
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      const next = rows[e.key === 'ArrowDown' ? Math.min(rows.length - 1, at + 1) : Math.max(0, at === -1 ? 0 : at - 1)];
      update({ selectedKey: next.dataset.key });
      renderModelSelection();
      if (onDisclosure) $('models-tbody').focus();
      next.scrollIntoView({ block: 'nearest' });
    } else if (e.key === 'Enter' && getState().selectedKey && !onDisclosure) {
      const row = selectedRow();
      if (row && canChatRow(row)) {
        e.preventDefault();
        chatWith(chatTargetOf(row));
      }
    } else if (e.key === ' ' && getState().selectedKey && !onDisclosure) {
      const row = selectedRow();
      const tr = rows[at];
      const box = tr?.querySelector('[data-share], [data-share-group]') ?? null;
      if (toggleRowSharing(row, box)) e.preventDefault();
    } else if ((e.key === 'ArrowRight' || e.key === 'ArrowLeft') && getState().selectedKey) {
      const tr = rows[at];
      const btn = tr?.querySelector<HTMLElement>('[data-expand]');
      if (btn && ((e.key === 'ArrowRight' && btn.getAttribute('aria-expanded') === 'false') || (e.key === 'ArrowLeft' && btn.getAttribute('aria-expanded') === 'true'))) {
        e.preventDefault();
        btn.click();
        $('models-tbody').focus();
      }
    } else if ((e.key === 'ContextMenu' || (e.shiftKey && e.key === 'F10')) && getState().selectedKey) {
      e.preventDefault();
      const tr = rows[at];
      const rect = tr?.getBoundingClientRect();
      if (rect) showRowMenu(rect.left + 24, rect.bottom, selectedRow());
    }
  });
  $('model-tabs').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const tab = e.target.closest<HTMLElement>('[data-tab]');
    if (!tab) return;
    update({ modelTab: tab.dataset.tab });
    modelsPaneControl.expand();
    renderModelSelection();
  });
  wireTablistKeys($('model-tabs'), tab => {
    update({ modelTab: tab.dataset.tab });
    modelsPaneControl.expand();
    renderModelSelection();
  });
  $('chat-selected').addEventListener('click', () => {
    const row = selectedRow();
    if (row && canChatRow(row)) chatWith(chatTargetOf(row));
  });
  $('models-tbody').addEventListener('change', (e: Event & { target: HTMLElement }) => {
    const group = e.target.closest<HTMLInputElement>('[data-share-group]');
    if (group) {
      const names = shareableCopies(modelRows().find(row => row.key === group.dataset.shareGroup)).map(copy => copy.name);
      const others = getState().node.settings.shared_models.filter(name => !names.includes(name));
      return group.checked ? shareModels(group, [...others, ...names]) : restrictSharing(group, names, 'off');
    }
    const box = e.target.closest<HTMLInputElement>('[data-share]');
    if (!box) return;
    const others = getState().node.settings.shared_models.filter(name => name !== box.dataset.share);
    shareModels(box, box.checked ? [...others, box.dataset.share] : others);
  });

  $('model-pane').addEventListener('change', (e: Event & { target: HTMLInputElement }) => {
    const seedBox = e.target.closest<HTMLInputElement>('[data-toggle-seed]');
    if (seedBox) {
      const name = seedBox.dataset.toggleSeed;
      const model = allModels().find(m => m.local && m.name === name);
      if (model) return setModelSeeding(seedBox, model, seedBox.checked);
      return;
    }
    const override = e.target.closest<HTMLInputElement>('[data-public-override]');
    if (override) {
      const name = override.dataset.publicOverride;
      const others = getState().node.settings.public_override.filter(other => other !== name);
      return saveSharing(override, { public_override: override.checked ? [...others, name] : others });
    }
    if (e.target.id === 'model-api-route') {
      update({ apiRoute: e.target.value || null });
      renderModelSelection();
      $('model-api-route')?.focus();
      return;
    }
    if (e.target.id !== 'least-bits') return;
    if (e.target.value) leastBits.set(e.target.dataset.listing, Number(e.target.value));
    else leastBits.delete(e.target.dataset.listing);
    renderModelSelection();
  });

  $('model-pane').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const copy = e.target.closest<HTMLElement>('[data-copy]');
    if (copy) return copyText(copy, copy.dataset.copy);
    const startManaged = e.target.closest<HTMLElement>('[data-managed-start]');
    if (startManaged) return managedEngineAction(client.startManagedEngine, { model_path: startManaged.dataset.managedStart }, startManaged);
    const startDl = e.target.closest<HTMLElement>('[data-download-model]');
    if (startDl) return modelDownloadAction(client.downloadModel, startDl.dataset.downloadModel, startDl);
    const startHf = e.target.closest<HTMLElement>('[data-download-hf]');
    if (startHf) return modelDownloadAction(client.downloadModel, startHf.dataset.downloadHf, startHf, { allow_hf_fallback: true });
    const cancelDl = e.target.closest<HTMLElement>('[data-download-cancel]');
    if (cancelDl) return modelDownloadAction(client.cancelModelDownload, cancelDl.dataset.downloadCancel, cancelDl);
    const dlLimit = e.target.closest<HTMLElement>('[data-dl-speed-limit]');
    if (dlLimit) {
      return promptTorrentLimits(
        dlLimit,
        dlLimit.dataset.dlSpeedLimit,
        Number(dlLimit.dataset.dlCurDl) || null,
        Number(dlLimit.dataset.dlCurUl) || null,
      );
    }
    const dlSeed = e.target.closest<HTMLElement>('[data-dl-toggle-seed]');
    if (dlSeed) {
      const key = dlSeed.dataset.dlToggleSeed;
      const enable = dlSeed.dataset.dlSeedEnable === '1';
      const match = allModels().find(m => m.local && (m.name === key || m.repository === key || m.converted_from === key));
      return setModelSeeding(dlSeed, match ?? { name: key }, enable);
    }
    const dismissDl = e.target.closest<HTMLElement>('[data-download-dismiss]');
    if (dismissDl) return modelDownloadAction(client.dismissModelDownload, dismissDl.dataset.downloadDismiss, dismissDl);
    const setLimit = e.target.closest<HTMLElement>('[data-set-torrent-limit]');
    if (setLimit) {
      const dlBps = parseMbpsToBps(($('torrent-dl-limit') as HTMLInputElement)?.value);
      const ulBps = parseMbpsToBps(($('torrent-ul-limit') as HTMLInputElement)?.value);
      if (Number.isNaN(dlBps) || Number.isNaN(ulBps)) {
        update({ modelsError: 'Torrent speed caps must be non-negative numbers in MB/s (or blank for Unlimited).' });
        renderModels();
        return;
      }
      return saveTorrentLimit(setLimit, setLimit.dataset.setTorrentLimit, { download_bps: dlBps, upload_bps: ulBps });
    }
    const clearLimit = e.target.closest<HTMLElement>('[data-clear-torrent-limit]');
    if (clearLimit) {
      return saveTorrentLimit(clearLimit, clearLimit.dataset.clearTorrentLimit, { download_bps: null, upload_bps: null });
    }
    const price = e.target.closest<HTMLElement>('[data-set-price]');
    if (price) {
      const fields = PRICE_PARTS.map(([part]) => $(`model-price-${part}`));
      return setPerModel(price, 'model_base_prices', fields, price.dataset.setPrice, typedPrice(fields), AS_SOME_CREDITS.invalid);
    }
    const unshare = e.target.closest<HTMLElement>('[data-unshare]');
    if (unshare) return restrictSharing(unshare, [unshare.dataset.unshare], 'off');
    const quantization = e.target.closest<HTMLElement>('[data-set-quantization]');
    if (quantization) return setPerModel(quantization, 'model_quantizations', [$('model-quantization')], quantization.dataset.setQuantization, ($('model-quantization') as HTMLSelectElement).value || undefined);
    const source = e.target.closest<HTMLElement>('[data-set-source]');
    if (source) return setPerModel(source, 'model_sources', [$('model-source')], source.dataset.setSource, ($('model-source') as HTMLInputElement).value.trim() || undefined);
    const size = e.target.closest<HTMLElement>('[data-set-size]');
    if (size) {
      const field = $('model-size') as HTMLInputElement;
      if (field.validity.badInput) {
        field.setAttribute('aria-invalid', 'true');
        const container = size.closest('dd');
        container?.querySelectorAll('.saved-pill, .inline-err').forEach(el => el.remove());
        const errEl = document.createElement('span');
        errEl.className = 'inline-err';
        errEl.textContent = 'Enter a number of gigabytes';
        size.insertAdjacentElement('afterend', errEl);
        return;
      }
      const gigabytes = numberIn(field);
      return setPerModel(size, 'model_sizes', [field], size.dataset.setSize, gigabytes === undefined ? undefined : Math.round(gigabytes * BYTES_PER_GB));
    }
    const button = e.target.closest<HTMLElement>('[data-share-all]');
    if (!button) return;
    const engine = getState().node.engines.find(listed => listed.url === button.dataset.shareAll);
    const shareable = engine.models.filter(model => model.shareable).map(model => model.name);
    shareModels(button, [...new Set([...getState().node.settings.shared_models, ...shareable])]);
  });
}
