// The Models view: its alerts, its rows, what selecting one shows, and its controls.
import { filteredCatalog, sortedCatalog } from '../../shared/ui/explore.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { alertContent, alertMessage, showAlertStrip } from '../../components/alert-strip.ts';
import { button } from '../../components/button.ts';
import { stateChip } from '../../components/state-chip.ts';
import { changeSharing, saveGroupModels } from '../../store/actions/models.ts';
import { reloadNodeState, sendCommand } from '../../store/actions/node.ts';
import { saveSettings } from '../../store/actions/settings.ts';
import { copiesOf, isSplitRow, modelRows, rowKey } from '../../store/selectors.ts';
import { tag } from '../../components/badge.ts';
import { copyIconButton } from '../../components/copy-button.ts';
import { getState, update } from '../../store/store.ts';
import { selectChatModel } from '../chat/model-picker.ts';
import { icon } from '../../components/icon.ts';
import { $, drawnParts, part } from '../../components/dom.ts';
import { wireTableSorts } from '../../components/data-table.ts';
import { renderNetworkFilters } from './network-filters.ts';
import { showSettingsSection } from '../settings/settings-form.ts';
import { MODEL_FILTERS, switchView } from '../shell/sidebar.ts';
import { licenseName, quantText } from './model-facts.ts';
import { MODEL_TABS, rangeText, selectedRow } from './model-pane.ts';
import { fmtSize, plural } from '../../lib/format.ts';
import {
  commonText, modelFacts, nameText, openListings, renderModelColumns, renderModelFilters, rowRunsOn, setTablePoolSnapshot, shownColumns, shownName, sortedModels,
} from './model-table.ts';
import { canChatRow } from './row-menu.ts';
import { mountModelList } from './model-list-controls.ts';
import { mountModelPane } from './model-pane-controls.ts';
import { mountStarter, needsStarter, starterPanel } from './starter.ts';
import { SHARD_ONLY_POOL_PRESETS } from '../gpu-pool/pool-models.ts';
import { poolEntryMetrics, poolSnapshot } from '../gpu-pool/pool-snapshot.ts';
import { diskUsage } from '../../shared/ui/disk-usage.ts';
import { isChosen, noteShownRows, renderBulkBar, selectCell } from './model-bulk.ts';
import { cardPanel } from './model-card.ts';

const GET_MODELS_ICON = icon('download');

export function renderModelsAlert() {
  const modErr = getState().node.moderation.error && (getState().modelFilter === 'attention' || getState().modelFilter === 'all' || getState().modelFilter === 'local');
  const html = [
    modErr ? alertContent([alertMessage(`Serving paused by content check: ${getState().node.moderation.error}`)], button({ tip: 'Open the Privacy settings to see what the content check needs', label: 'Fix in Sharing settings', small: true, data: { fixModeration: true } })) : '',
    getState().modelsError ? alertMessage(getState().modelsError) : '',
    getState().modelsNotice ? alertMessage(getState().modelsNotice, 'peer') : '',
  ].filter(Boolean).join('');
  showAlertStrip($('models-alert'), html, (modErr || getState().modelsError) ? 'err' : 'info');
}

// Under Needs attention, the engines in error are listed above the models, which they are not.
function renderModelsNote() {
  const broken = getState().modelFilter === 'attention' ? getState().attention.engines : [];
  $('models-note').hidden = !broken.length;
  part('models-note').html = broken.map(engine => stateChip(`cannot be reached: ${engine.error}`, 'err', { html: `Engine <code>${esc(engine.url)}</code>` })).join('');
}

// What the list says when no model is in it, by the filter chosen.
function noModels() {
  if (getState().modelFilter === 'network' && getState().catalog.length) return '<p><strong>No network models match these filters.</strong></p><p>Try resetting a filter above to see all available models from peers.</p>';
  const query = getState().modelsQuery.trim();
  if (query) {
    const qLow = query.toLowerCase();
    const poolMatches = SHARD_ONLY_POOL_PRESETS.filter(p => p.repo.toLowerCase().includes(qLow) || p.label.toLowerCase().includes(qLow)).slice(0, 3);
    const poolChips = poolMatches.length
      ? `<div class="starter-chips"><span class="muted text-11-5">No peer serves this yet — split across GPUs:</span>${poolMatches.map(p => button({ tip: `Split ${p.repo} across multiple GPUs (~${p.gb} GB est. memory)`, label: `${p.repo} (~${p.gb} GB)`, html: icon('pool'), small: true, data: { splitInPool: p.repo } })).join('')}</div>`
      : '';
    return `<p><strong>No models match this search.</strong></p><p>Clear the search box or search in ${button({ tip: 'Find a model to download or split across GPUs', label: 'Get Models', html: GET_MODELS_ICON, small: true, id: 'starter-pull-hf' })}.</p>${poolChips}`;
  }
  if (getState().modelFilter === 'split') {
    return `<p><strong>No multi-GPU splits yet.</strong></p><p>Split a large model across your own machines or peers when it does not fit on one GPU.</p><div class="starter-chips">${button({ label: 'Split a model', html: icon('plus'), kind: 'primary', small: true, tip: 'Add a Hugging Face repo or local model folder to split across GPUs', data: { openSplitAdd: true } })}${button({ label: 'Browse Get Models', html: GET_MODELS_ICON, small: true, tip: 'Find a model to download or split across GPUs', id: 'starter-pull-hf' })}${button({ label: 'View available GPUs', html: icon('pool'), small: true, tip: 'Inspect available GPUs, lending, and shard cache in GPU Pool', data: { poolNav: 'pool' } })}</div>`;
  }
  if (needsStarter()) return starterPanel();
  if (getState().modelFilter === 'attention') {
    const engCount = getState().attention?.engines?.length ?? 0;
    const modErr = Boolean(getState().node?.moderation?.error);
    if (engCount > 0 || modErr) {
      const parts = [
        engCount > 0 ? `${engCount} ${engCount === 1 ? 'engine' : 'engines'} above cannot be reached` : '',
        modErr ? 'serving is halted until the moderation model issue is resolved' : '',
      ].filter(Boolean).join('; ');
      return `<p><strong>Check the ${esc(engCount > 0 ? 'engine' : 'serving')} alerts above.</strong></p><p>${esc(parts)}. Start them or uncheck unused engine URLs in ${button({ tip: 'Open Settings to start or remove unreachable engines', label: 'Settings → Engines', small: true, data: { openSettingsSection: 'engines' } })}.</p>`;
    }
    return '<p><strong>Nothing needs your attention.</strong></p>';
  }
  if (getState().modelFilter === 'network') {
    // Peers that serve only models this device holds already are listed under On this device.
    const local = new Set(getState().node.engines.flatMap(engine => engine.models.map(model => model.name)));
    const servedHere = new Set(getState().node.peers.flatMap(peer => peer.models ?? []).filter(name => local.has(name)));
    if (getState().node.peers.length && servedHere.size) return `<p><strong>Peers serve only models you already have (${esc(servedHere.size)}).</strong></p><p>Those are under On this device, with the peers that serve them. Models you don't have appear here once a peer shares one.</p>`;
    return `<p><strong>No peers are serving models on the network yet.</strong></p><p>Models shared by connected peers appear here automatically — or find one in ${button({ tip: 'Find a model to download', label: 'Get Models', html: GET_MODELS_ICON, small: true, id: 'starter-pull-hf' })}.</p>`;
  }
  return `<p><strong>No models on this device yet.</strong></p><p>Download a verified model from ${button({ tip: 'Find a model to download', label: 'Get Models', html: GET_MODELS_ICON, small: true, id: 'starter-pull-hf' })} or connect a local engine in Settings.</p>`;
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
  const poolSnap = poolSnapshot();
  setTablePoolSnapshot(poolSnap);
  const addSwarmSel = $<HTMLSelectElement>('pool-add-swarm');
  if (addSwarmSel) {
    const prev = addSwarmSel.value || poolSnap.settings?.pipeline_swarm || 'auto';
    part('pool-add-swarm').html = poolSnap.swarmOptsHtml;
    addSwarmSel.value = poolSnap.validSwarms.includes(prev) ? prev : 'auto';
  }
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
  noteShownRows(shown.map(({ row }) => row));
  renderModelColumns();
  const columns = shownColumns();
  part('models-tbody').html = shown.map(({ row, parent }) => {
    const ids = row.listing ? `data-listing-id="${esc(row.listing.listing_id)}"` : `data-model-id="${esc(row.model_id)}"`;
    const poolAttr = row.pool_repo ? ` data-pool-repo="${esc(row.pool_repo)}"` : '';
    const entryAttr = row.entryId ? ` data-entry="${esc(row.entryId)}"` : '';
    const chosen = isChosen(row) ? ' data-chosen="true"' : '';
    return `<tr data-key="${esc(rowKey(row))}" ${ids}${poolAttr}${entryAttr}${parent ? ` data-parent="${esc(parent)}"` : ''}${chosen}>${selectCell(row)}${columns.map(column => column.cell(row, Boolean(parent))).join('')}<td class="col-gear"></td></tr>`;
  }).join('');
  renderBulkBar();
  renderModelsDisk();
  for (const box of $('models-tbody').querySelectorAll<HTMLInputElement>('[data-share-group]')) box.indeterminate = box.hasAttribute('data-mixed');
  const isStarter = rows.length === 0 && getState().modelFilter !== 'split' && needsStarter();
  $('models-empty').hidden = rows.length > 0;
  $('models-empty').dataset.starter = String(isStarter);
  part('models-empty').html = rows.length ? '' : noModels();
  // Keep the unified table header, toolbar, and bottom inspector consistent across
  // Library / On this device / On the network / Split across GPUs even when empty — only hide them for full-width first-run setup.
  $('models-table').hidden = isStarter;
  // The detail pane waits until there is a model to show.
  $('models-splitter').hidden = isStarter || rows.length === 0;
  $('models-pane').hidden = isStarter || rows.length === 0;
  $('chat-selected').hidden = isStarter;
  renderModelSelection();
}

// What the models of this device take on disk, and what the disk that holds the models folder has
// left (`models_disk`, read by the node with statfs). Shown under the list in both designs.
function renderModelsDisk() {
  const node = getState().node;
  const local = [...node.engines.flatMap(engine => engine.models), ...(node.seeded_models ?? [])];
  const usage = diskUsage(local.map(model => ({ model_id: model.model_id, local_path: model.local_path, file_bytes: model.file_bytes ?? model.facts?.file_bytes })));
  const disk = node.models_disk;
  const parts = [
    usage.count ? `Models on this device: ${fmtSize(usage.bytes)} in ${plural(usage.count, 'model')}` : '',
    usage.unsized ? `${usage.unsized.toLocaleString()} more of unknown size` : '',
    disk ? `${fmtSize(disk.free_bytes) || '0 B'} free of ${fmtSize(disk.total_bytes)} on the models folder's disk` : '',
  ].filter(Boolean);
  const el = $('models-disk');
  el.hidden = !parts.length || getState().modelFilter === 'network';
  el.title = disk?.path ?? '';
  el.textContent = parts.join(' · ');
}

// Marks the selected row and fills the pane under the list. The rows themselves are left
// in place, so a double-click still lands on the row its first click selected.
export function renderModelSelection() {
  const row = selectedRow();
  if (row?.pool_repo && row.pool_repo !== getState().selectedPoolRepo) {
    update({ selectedPoolRepo: row.pool_repo });
  }
  for (const tr of $('models-tbody').children as HTMLCollectionOf<HTMLElement>) tr.setAttribute('aria-selected', String(tr.dataset.key === getState().selectedKey));
  ($('chat-selected') as HTMLButtonElement).disabled = !canChatRow(row);

  // Sync Start / Stop split toolbar buttons in Library when viewing or selecting splits.
  const pipeline = getState().node?.pipeline;
  const isPipelineLive = Boolean(pipeline && ['running', 'starting', 'waiting'].includes(pipeline.status));
  const splitSelected = Boolean(row && isSplitRow(row));
  const activeRepos = new Set([pipeline?.model, pipeline?.waiting?.model, getState().node?.settings?.pipeline_model_dir].filter(Boolean));
  const isSelActive = Boolean(splitSelected && isPipelineLive && (!row.pool_only || (row.pool_repo && activeRepos.has(row.pool_repo))));
  const startBtn = $<HTMLButtonElement>('pipeline-start');
  const stopBtn = $<HTMLButtonElement>('pipeline-stop');
  if (startBtn?.parentElement && getState().currentView === 'models') {
    startBtn.parentElement.hidden = !splitSelected && getState().modelFilter !== 'split';
    startBtn.disabled = !splitSelected || !pipeline || pipeline.status === 'starting' || isSelActive;
  }
  if (stopBtn?.parentElement && getState().currentView === 'models') {
    stopBtn.parentElement.hidden = !splitSelected && !isPipelineLive && getState().modelFilter !== 'split';
    stopBtn.disabled = !isPipelineLive;
  }

  // Show split-specific inspector tabs only for split rows; hide inapplicable tabs for stopped splits.
  const allowedTabs = row?.pool_only
    ? ['general', 'layers', 'split']
    : splitSelected
      ? ['general', 'layers', 'split', 'pricing', 'providers', 'api', 'card']
      : ['general', 'pricing', 'providers', 'api', 'card'];
  if (!allowedTabs.includes(getState().modelTab)) update({ modelTab: 'general' });
  for (const tab of $('model-tabs').querySelectorAll<HTMLElement>('[role="tab"]')) {
    const visible = allowedTabs.includes(tab.dataset.tab ?? '');
    tab.hidden = !visible;
    const selected = visible && tab.dataset.tab === getState().modelTab;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  part('model-pane').html = getState().modelTab === 'card' ? cardPanel(row, () => {
    if (getState().modelTab === 'card') renderModelSelection();
  }) : MODEL_TABS[getState().modelTab]();
  part('model-inspector-head').html = inspectorHead(row);
  part('model-inspector-actions').html = inspectorActions(row);
  for (const control of $('model-pane').querySelectorAll<HTMLInputElement>('[data-public-override], [data-unshare]')) control.disabled = getState().sharingBusy;
}

// The selected model over its details: where it runs, its name, its fingerprint, its facts as
// badges and three figures the model pane also shows (size, output price, providers). Studio shows
// it at the top of the inspector; Classic hides it.
function inspectorHead(row) {
  if (!row) return '';
  if (row.pool_only) {
    const m = poolEntryMetrics(row.pool_entry, poolSnapshot(row.pool_repo));
    const figures = [
      m.neededGb ? [String(m.neededGb), 'GB est. VRAM'] : null,
      [String(m.gpuCount), m.gpuCount === 1 ? 'GPU' : 'GPUs'],
      [m.statusLabel, 'status'],
    ].filter(Boolean);
    const stats = figures.length ? `<div class="inspector-head__stats">${figures.map(([value, label]) => `<p><strong>${esc(value)}</strong><span>${esc(label)}</span></p>`).join('')}</div>` : '';
    const copy = copyIconButton(row.pool_repo, 'Copy the split model\'s ID', { className: 'inspector-head__copy', tip: 'Copy this model\'s repository ID' });
    return `${copy}<p class="inspector-head__where">${esc(rowRunsOn(row).text)}</p><p class="inspector-head__name">${esc(shownName(row).title)}</p><p class="inspector-head__facts">${modelFacts(row).map(fact => tag(fact)).join('')}</p>${stats}`;
  }
  const print = copiesOf(row).length === 1 && row.fingerprint ? `<p class="inspector-head__print">${esc(`${row.fingerprint.kind} ${row.fingerprint.value.slice(0, 16)}…`)}</p>` : '';
  const providers = row.local ? copiesOf(row).flatMap(copy => copy.offers ?? []).length : (row.listing?.providers ?? copiesOf(row).flatMap(copy => copy.offers ?? []).length);
  const figures = [
    // The size's figure big, its unit with the words under it ("1.2", "MB on disk").
    fmtSize(row.file_bytes) ? [fmtSize(row.file_bytes).split(' ')[0], `${fmtSize(row.file_bytes).split(' ')[1]} on disk`] : null,
    row.price_range || row.price ? [rangeText(row.price_range ?? { output: { min: row.price.output, max: row.price.output } }, 'output', row.local), 'pts / M out'] : null,
    [String(providers), providers === 1 ? 'provider' : 'providers'],
  ].filter(figure => figure && figure[0]);
  const stats = figures.length ? `<div class="inspector-head__stats">${figures.map(([value, label]) => `<p><strong>${esc(value)}</strong><span>${esc(label)}</span></p>`).join('')}</div>` : '';
  const id = row.listing?.listing_id ?? row.model_id;
  const copy = id ? copyIconButton(id, row.listing ? 'Copy the listing\'s ID' : 'Copy the model\'s ID', { className: 'inspector-head__copy', tip: 'Copy the ID the API takes for this model' }) : '';
  return `${copy}<p class="inspector-head__where">${esc(rowRunsOn(row).text)}</p><p class="inspector-head__name">${esc(shownName(row).title)}</p>${print}<p class="inspector-head__facts">${modelFacts(row).map(fact => tag(fact)).join('')}</p>${stats}`;
}

// The selected model's chat action, held at the foot of the inspector (Studio; Classic has it in the toolbar).
function inspectorActions(row) {
  if (!row) return '';
  if (row.pool_only) {
    const pipeline = getState().node?.pipeline;
    const activeRepo = pipeline?.model || getState().node?.settings?.pipeline_model_dir || '';
    const isActive = row.pool_repo === activeRepo && ['running', 'starting', 'waiting'].includes(pipeline?.status);
    return isActive
      ? button({ label: 'Stop split', tip: 'Stop this multi-GPU split', data: { poolAction: 'stop' } })
      : button({ kind: 'primary', label: 'Start split', tip: 'Run this model across the pooled GPUs', data: { poolAction: 'start', poolRepo: row.pool_repo } });
  }
  if (!canChatRow(row)) return '';
  return button({ kind: 'primary', label: 'Chat with model', tip: 'Open a chat with this model', data: { inspectorChat: true } });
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
  await changeSharing(async () => {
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
    }
    if (control) control.disabled = false;
  });
}

export function restrictSharing(control, names: string[], mode: 'off' | 'swarms') {
  const settings = getState().node.settings;
  const keep = name => !names.includes(name);
  return saveSharing(control, {
    shared_models: settings.shared_models.filter(keep),
    public_override: settings.public_override.filter(keep),
  }, { names, mode });
}

export async function setModelSeeding(control, model, enable) {
  if (!model) return;
  const keys = new Set([model.name, model.repository, model.converted_from].filter(Boolean).map(v => String(v).toLowerCase()));
  const others = (getState().node.settings.unseeded_models ?? []).filter(v => !keys.has(String(v).toLowerCase()));
  const next = enable ? others : [...others, model.name];
  await saveSharing(control, { unseeded_models: next });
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
  // The details pane's tables and the files of the first-model panel; the list has its own sort.
  wireTableSorts($('view-models'), () => renderModels());
  $('models-alert').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    if (!e.target.closest<HTMLElement>('[data-fix-moderation]')) return;
    switchView('settings');
    showSettingsSection('sharing');
    $('s-moderation_model').focus();
  });
  $('models-empty').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    if (e.target.closest('[data-open-split-add]')) {
      const bar = $('pool-add-bar');
      bar.hidden = false;
      $('pool-inline-repo')?.focus();
      return;
    }
    const settingsSection = e.target.closest<HTMLElement>('[data-open-settings-section]')?.dataset.openSettingsSection;
    if (settingsSection) {
      switchView('settings');
      showSettingsSection(settingsSection);
      return;
    }
    const navTarget = e.target.closest<HTMLElement>('[data-pool-nav]')?.dataset.poolNav;
    if (navTarget) switchView(navTarget);
  });
  mountStarter();
  mountModelList();
  mountModelPane();
}
