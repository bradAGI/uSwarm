// The Models list's row menu, and deleting a model from this device.
import { deleteModel, downloadModel } from '../../store/actions/models.ts';
import { modelName } from '../../shared/models/model-name.ts';
import { fmtSize } from '../../lib/format.ts';
import { receiveNodeState } from '../../store/actions/node.ts';
import { chatTargetOf, copiesOf, isSplitRow } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { confirmDialog } from '../../components/confirm-dialog.ts';
import { menuItem, menuSeparator, openContextMenu, wireMenuKeys } from '../../components/context-menu.ts';
import { writeClipboard } from '../../components/copy-button.ts';
import { icon } from '../../components/icon.ts';
import { $ } from '../../components/dom.ts';
import { renderDiscover, renderDiscoverAlert } from '../discover/discover-list.ts';
import { deleteCachedPoolModel, disconnectAllMyGpus, escalateModelToPool, openLiveChatModel, removeSelectedPoolModel, startSplitModel, stopSplitModel } from '../gpu-pool/pool-controls.ts';
import { findLivePoolMatch, splitRepoForModel } from '../gpu-pool/pool-models.ts';
import { modelsPaneControl } from '../shell/sidebar.ts';
import { fullFingerprint, HUGGING_FACE, REVISION_KIND } from './model-facts.ts';
import { downloadOf, isActiveDownload, selectedRow } from './model-pane.ts';
import { canReveal, loadAction, loadModel, revealRow, unloadModel } from './model-loading.ts';
import { closeAllMenus, rowSharing } from './model-table.ts';
import { chatWith, modelDownloadAction, renderModels, renderModelsAlert, renderModelSelection, restrictSharing, saveSharing, setModelSeeding } from './models-view.ts';

// Whether a row can be chatted with: at least one of its copies supports chat (never a stopped split).
export function canChatRow(row) {
  if (!row || row.pool_only) return false;
  return copiesOf(row).some(copy => (Array.isArray(copy.capabilities) ? copy.capabilities.includes('chat') : copy.capabilities?.chat !== false));
}

// Toggles sharing for a local model or listing row, whether or not the Sharing column is visible.
export function toggleRowSharing(row, fromMenu = false) {
  if (!row?.local || row.pool_only || getState().sharingBusy) return false;
  const { requested, additions, all } = rowSharing(row);
  if (additions.length) {
    saveSharing(null, { shared_models: [...new Set([...getState().node.settings.shared_models, ...additions])] });
  } else if (all || (fromMenu && requested.length)) {
    restrictSharing(null, requested, 'off');
  } else return false;
  return true;
}

// Right-click context menu on model rows.
export function hideRowMenu(restoreFocus = false) {
  if ($('row-menu').hidden) return;
  $('row-menu').hidden = true;
  if (restoreFocus) $('models-tbody').focus();
}

export function showRowMenu(x, y, row) {
  if (!row) return;
  closeAllMenus();
  const menu = $('row-menu');
  if (row.pool_only) {
    const repo = row.pool_repo || row.name;
    const pipeline = getState().node?.pipeline;
    const activeRepo = pipeline?.model || getState().node?.settings?.pipeline_model_dir || '';
    const isActive = (repo === activeRepo || repo === pipeline?.waiting?.model) && ['running', 'starting', 'waiting'].includes(pipeline?.status);
    const isCachedHere = (pipeline?.cached_models ?? []).some(r => String(r).toLowerCase() === String(repo).toLowerCase());
    const liveMatch = findLivePoolMatch(repo);
    const items = [
      liveMatch ? menuItem({ tip: `Chat with ${liveMatch.name} on ${liveMatch.source} without downloading`, label: 'Open live model in Chat', html: icon('chat'), tone: 'primary', data: { rowAct: 'pool-live-chat', val: liveMatch.modelId } }) : '',
      isActive
        ? menuItem({ tip: 'Stop this multi-GPU split', label: 'Stop split', html: icon('stop'), data: { rowAct: 'pool-stop' } })
        : menuItem({ tip: 'Run this model across the pooled GPUs', label: 'Start split', html: icon('play'), tone: liveMatch ? undefined : 'primary', data: { rowAct: 'pool-start', val: repo } }),
      menuItem({ tip: 'Inspect which GPUs hold each layer', label: 'Inspect GPUs & layers', html: icon('pool'), data: { rowAct: 'pool-layers' } }),
      menuItem({ tip: 'Stop active splits/helping and turn GPU lending off across this device and your connected paired devices', label: 'Disconnect all my GPUs', html: icon('stop'), tone: 'danger', data: { rowAct: 'pool-disconnect-all' } }),
      menuSeparator(),
      menuItem({ tip: 'Copy this model\'s repository ID', label: 'Copy model ID', data: { rowAct: 'copy-id', val: repo } }),
      menuSeparator(),
      menuItem({ label: 'Remove from splits', shortcut: '⌫', tone: 'danger', data: { rowAct: 'pool-remove', val: repo }, disabled: isActive, tip: isActive ? 'Stop this split before removing it' : 'Take this model out of splits' }),
      isCachedHere ? menuItem({ label: 'Delete from disk…', html: icon('trash'), tone: 'danger', data: { rowAct: 'pool-delete-disk', val: repo }, disabled: isActive, tip: isActive ? 'Stop this split before deleting its cached shards' : 'Permanently delete cached shard files for this model from this device\'s models folder (asks first)' }) : '',
    ].filter(Boolean);
    openContextMenu(menu, items.join(''), x, y);
    return;
  }
  const target = chatTargetOf(row);
  const chatable = canChatRow(row);
  const runningSplit = isSplitRow(row);
  const { requested, additions } = rowSharing(row);
  const canShare = !getState().sharingBusy && (requested.length || additions.length);
  const canSeedToggle = row.local && !row.listing && row.shareable && (row.seeded_only || row.can_seed_files);
  const isSeedEnabled = canSeedToggle && !row.seeding_disabled;
  const hubRepo = row.listing?.base ?? (row.converted_from || row.repository || (row.fingerprint?.kind === REVISION_KIND ? row.fingerprint.value.split('@')[0] : null));
  const splitTarget = !row.cluster && !runningSplit ? splitRepoForModel(row) : null;
  const canDownload = !row.local && !row.listing && row.downloadable && !isActiveDownload(downloadOf(row.model_id));
  const size = row.file_bytes ? ` (${fmtSize(row.file_bytes)})` : '';
  const load = loadAction(row);
  const items = [
    chatable ? menuItem({ tip: 'Open a chat with this model', label: 'Chat with model', html: icon('play'), shortcut: '↵', tone: 'primary', data: { rowAct: 'chat' } }) : '',
    runningSplit ? menuItem({ tip: 'Stop this multi-GPU split', label: 'Stop split', html: icon('stop'), data: { rowAct: 'pool-stop' } }) : '',
    runningSplit ? menuItem({ tip: 'Inspect which GPUs hold each layer', label: 'Inspect GPUs & layers', html: icon('pool'), data: { rowAct: 'pool-layers' } }) : '',
    runningSplit ? menuItem({ tip: 'Stop active splits/helping and turn GPU lending off across this device and your connected paired devices', label: 'Disconnect all my GPUs', html: icon('stop'), tone: 'danger', data: { rowAct: 'pool-disconnect-all' } }) : '',
    load ? menuItem({ tip: load.tip, label: load.label, html: icon(load.act === 'load' ? 'play' : 'stop'), data: { rowAct: load.act } }) : '',
    canDownload ? menuItem({ tip: 'Download its file from peers, checked against its fingerprint', label: `Download P2P${size}`, html: icon('download'), data: { rowAct: 'download' } }) : '',
    splitTarget ? menuItem({ tip: 'Split this model across multiple GPUs', label: 'Split across GPUs', html: icon('pool'), data: { rowAct: 'split-pool', val: splitTarget.repo } }) : '',
    canShare ? menuItem({ tip: additions.length ? 'Offer the copies that may be shared to public peers; private group grants stay as they are' : 'Stop offering it to peers and to your private groups', label: additions.length ? 'Share eligible models publicly' : 'Make private', shortcut: 'Space', data: { rowAct: 'toggle-share' } }) : '',
    canSeedToggle ? menuItem({ tip: isSeedEnabled ? 'Stop seeding its files over iroh P2P' : 'Let peers download its verified files over iroh P2P', label: isSeedEnabled ? 'Pause P2P file seeding' : 'Enable P2P file seeding', data: { rowAct: 'toggle-seed' } }) : '',
    (chatable || runningSplit || load || canShare || canSeedToggle || canDownload) ? menuSeparator() : '',
    menuItem({ tip: 'Copy the id the API asks for it by', label: 'Copy API model ID', data: { rowAct: 'copy-id', val: target } }),
    !row.listing && row.verified ? menuItem({ tip: 'Copy the hash that identifies its exact weights', label: 'Copy fingerprint', data: { rowAct: 'copy-fp', val: fullFingerprint(row.fingerprint) } }) : '',
    menuItem({ tip: 'Show code that calls this model through the API', label: 'Show API snippet', data: { rowAct: 'api' } }),
    row.local && !row.listing ? menuItem({ tip: 'Set what peers pay to use it', label: 'Edit price…', data: { rowAct: 'price' } }) : '',
    !row.local ? menuItem({ tip: 'See which peers serve it, and at what price', label: 'Inspect providers', data: { rowAct: 'providers' } }) : '',
    canReveal(row) ? menuItem({ tip: 'Show its file or folder in your file manager', label: 'Open containing folder', html: icon('folder'), data: { rowAct: 'reveal' } }) : '',
    hubRepo ? `${menuSeparator()}${menuItem({ tip: 'Open its page on Hugging Face in your browser', label: 'Open on Hugging Face', trailingHtml: icon('external'), href: `${HUGGING_FACE}/${hubRepo}` })}` : '',
    row.local && !row.listing && row.deletable ? `${menuSeparator()}${menuItem({ tip: 'Delete its files from this device (asks first)', label: `Delete model files…${size}`, tone: 'danger', data: { rowAct: 'delete' } })}` : '',
  ].filter(Boolean);
  openContextMenu(menu, items.join(''), x, y);
}

export async function deleteLocalModelAction({ modelId = null, path = null, label = 'this model', sizeBytes = 0, button = null } = {}) {
  const sizeNote = sizeBytes ? ` (${fmtSize(sizeBytes)})` : '';
  const runningPath = getState().node?.managed_engine?.status === 'running' ? getState().node.managed_engine.model_path : null;
  const stopping = runningPath && path && (runningPath === path || runningPath.startsWith(`${path}/`) || runningPath.startsWith(`${path}\\`));
  const confirmed = await confirmDialog({
    title: 'Delete model files?',
    message: `${stopping ? 'This model is currently running in the built-in engine. Stopping it and deleting' : 'Permanently delete'} ${label}${sizeNote} from disk?\n\nYou can always download it again later from Get Models.`,
    confirmLabel: 'Delete',
    danger: true,
  });
  if (!confirmed) return;
  update({ modelsError: '' });
  update({ modelsNotice: '' });
  update({ discoverError: '' });
  if (button) button.disabled = true;
  try {
    const res = await deleteModel({
      ...(modelId ? { model_id: modelId } : {}),
      ...(path ? { path } : {}),
    });
    if (res.state) receiveNodeState(res.state);
    if (modelId && getState().selectedKey && getState().selectedKey.includes(modelId)) update({ selectedKey: '' });
    update({ modelsNotice: `Deleted ${res.deleted || label} from disk.` });
    renderModelsAlert();
    renderModels();
    if (getState().currentView === 'discover') renderDiscover();
  } catch (err) {
    update({ modelsError: err.message });
    update({ discoverError: err.message });
    renderModelsAlert();
    if (getState().currentView === 'discover') renderDiscoverAlert();
  } finally {
    if (button) button.disabled = false;
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountRowMenu() {
  wireMenuKeys($('row-menu'));

  $('row-menu').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const item = e.target.closest<HTMLElement>('[data-row-act]');
    if (!item) return hideRowMenu(false);
    const row = selectedRow();
    hideRowMenu(false);
    if (!row) return;
    const act = item.dataset.rowAct;
    if (act === 'chat' && canChatRow(row)) chatWith(chatTargetOf(row));
    else if (act === 'pool-live-chat' && item.dataset.val) openLiveChatModel(item.dataset.val);
    else if (act === 'pool-start' && item.dataset.val) void startSplitModel(item.dataset.val);
    else if (act === 'pool-stop') void stopSplitModel();
    else if (act === 'pool-disconnect-all') void disconnectAllMyGpus();
    else if (act === 'pool-remove' && item.dataset.val) void removeSelectedPoolModel(item.dataset.val);
    else if (act === 'pool-delete-disk' && item.dataset.val) void deleteCachedPoolModel(item.dataset.val);
    else if (act === 'pool-layers') {
      update({ modelTab: 'layers' });
      modelsPaneControl.expand();
      renderModelSelection();
    } else if (act === 'load') void loadModel(row, null, renderModelsAlert);
    else if (act === 'unload') void unloadModel(null, renderModelsAlert);
    else if (act === 'reveal') void revealRow(row, renderModelsAlert);
    else if (act === 'split-pool' && item.dataset.val) void escalateModelToPool(item.dataset.val);
    else if (act === 'download' && !row.local && !row.listing) {
      modelsPaneControl.expand();
      modelDownloadAction(downloadModel, row.model_id, null);
    } else if (act === 'copy-id' || act === 'copy-fp') writeClipboard(item.dataset.val).catch(() => {});
    else if (act === 'api') {
      update({ modelTab: 'api' });
      modelsPaneControl.expand();
      renderModelSelection();
    } else if (act === 'providers') {
      update({ modelTab: 'providers' });
      modelsPaneControl.expand();
      renderModelSelection();
    } else if (act === 'price') {
      update({ modelTab: 'pricing' });
      modelsPaneControl.expand();
      renderModelSelection();
      $('model-price-input')?.focus();
    } else if (act === 'toggle-share') {
      toggleRowSharing(row, true);
    } else if (act === 'toggle-seed' && row.local && !row.listing) {
      setModelSeeding(null, row, Boolean(row.seeding_disabled));
    } else if (act === 'delete' && row.deletable) {
      deleteLocalModelAction({
        modelId: row.model_id,
        path: row.local_path ?? null,
        label: modelName(row).full || row.name,
        sizeBytes: row.file_bytes || 0,
      });
    }
  });

  document.addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const btn = e.target.closest<HTMLButtonElement>('[data-delete-model-id], [data-delete-model-path]');
    if (!btn) return;
    deleteLocalModelAction({
      modelId: btn.dataset.deleteModelId || null,
      path: btn.dataset.deleteModelPath || null,
      label: btn.dataset.deleteModelLabel || 'this model',
      sizeBytes: Number(btn.dataset.deleteModelSize || 0),
      button: btn,
    });
  });
}
