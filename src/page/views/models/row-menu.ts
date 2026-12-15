// The Models list's row menu, and deleting a model from this device.
import { modelName } from '../../shared/models/model-name.ts';
import * as client from '../../node-api/client.ts';
import { shareState } from '../../shared/models/model-status.ts';
import { fmtSize } from '../../lib/format.ts';
import { deleteModel } from '../../store/actions/models.ts';
import { receiveNodeState } from '../../store/actions/node.ts';
import { chatTargetOf, copiesOf, rowKey } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { confirmDialog } from '../../components/confirm-dialog.ts';
import { menuItem, menuSeparator, openContextMenu, wireMenuKeys } from '../../components/context-menu.ts';
import { writeClipboard } from '../../components/copy-button.ts';
import { $ } from '../../components/dom.ts';
import { renderDiscover, renderDiscoverAlert } from '../discover/discover-list.ts';
import { modelsPaneControl } from '../shell/sidebar.ts';
import { fullFingerprint, HUGGING_FACE, REVISION_KIND } from './model-facts.ts';
import { setModelSeeding } from './torrent-limits.ts';
import { downloadOf, isActiveDownload, selectedRow } from './model-pane.ts';
import { closeAllMenus, shareableCopies } from './model-table.ts';
import { chatWith, modelDownloadAction, renderModels, renderModelsAlert, renderModelSelection, shareModels } from './models-view.ts';

// Whether a row can be chatted with: at least one of its copies supports chat.
export function canChatRow(row) {
  if (!row) return false;
  return copiesOf(row).some(copy => (Array.isArray(copy.capabilities) ? copy.capabilities.includes('chat') : copy.capabilities?.chat !== false));
}

// Toggles sharing for a local model or listing row, whether or not the Sharing column is visible.
export function toggleRowSharing(row, control = null) {
  if (!row?.local) return false;
  if (row.listing) {
    const shareable = shareableCopies(row);
    if (!shareable.length) return false;
    const names = shareable.map(copy => copy.name);
    const allShared = shareable.every(copy => copy.share_requested);
    const others = getState().node.settings.shared_models.filter(name => !names.includes(name));
    shareModels(control, allShared ? others : [...others, ...names]);
    return true;
  }
  if (shareState(row).box === null) return false;
  const others = getState().node.settings.shared_models.filter(name => name !== row.name);
  shareModels(control, row.share_requested ? others : [...others, row.name]);
  return true;
}

export const MAGNET_ICO = '<svg class="bt-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 3v5a4 4 0 0 0 8 0V3M2.5 5.5h3M10.5 5.5h3"/></svg>';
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
  const target = chatTargetOf(row);
  const chatable = canChatRow(row);
  const canShare = row.local && (row.listing ? shareableCopies(row).length > 0 : shareState(row).box !== null);
  const isShared = row.local && (row.listing ? shareableCopies(row).every(c => c.share_requested) : Boolean(row.share_requested));
  const canSeedToggle = row.local && !row.listing && row.shareable && (row.seeded_only || row.can_seed_files);
  const isSeedEnabled = canSeedToggle && !row.seeding_disabled;
  const hubRepo = row.listing?.base ?? (row.converted_from || row.repository || (row.fingerprint?.kind === REVISION_KIND ? row.fingerprint.value.split('@')[0] : null));
  const canDownload = !row.local && !row.listing && row.downloadable && !isActiveDownload(downloadOf(row.model_id));
  const size = row.file_bytes ? ` (${fmtSize(row.file_bytes)})` : '';
  const items = [
    chatable ? menuItem({ label: '▶ Chat with model', shortcut: '↵', tone: 'primary', data: { rowAct: 'chat' } }) : '',
    canDownload ? menuItem({ label: `↓ Download P2P${size}`, data: { rowAct: 'download' } }) : '',
    canShare ? menuItem({ label: isShared ? 'Make private' : 'Share with peers', shortcut: 'Space', data: { rowAct: 'toggle-share' } }) : '',
    canSeedToggle ? menuItem({ label: isSeedEnabled ? 'Pause torrent seeding' : 'Enable torrent seeding', data: { rowAct: 'toggle-seed' } }) : '',
    canSeedToggle ? menuItem({ label: 'Set torrent speed limits…', data: { rowAct: 'torrent-limits' } }) : '',
    (chatable || canShare || canSeedToggle || canDownload) ? menuSeparator() : '',
    menuItem({ label: 'Copy API model ID', data: { rowAct: 'copy-id', val: target } }),
    !row.listing && row.verified ? menuItem({ label: 'Copy fingerprint', data: { rowAct: 'copy-fp', val: fullFingerprint(row.fingerprint) } }) : '',
    menuItem({ label: 'Show API snippet', data: { rowAct: 'api' } }),
    row.local && !row.listing ? menuItem({ label: 'Edit ratio cost…', data: { rowAct: 'price' } }) : '',
    !row.local ? menuItem({ label: 'Inspect providers', data: { rowAct: 'providers' } }) : '',
    hubRepo ? `${menuSeparator()}${menuItem({ label: 'Open on Hugging Face ↗', href: `${HUGGING_FACE}/${hubRepo}` })}` : '',
    row.local && !row.listing && row.deletable ? `${menuSeparator()}${menuItem({ label: `Delete model files…${size}`, tone: 'danger', data: { rowAct: 'delete' } })}` : '',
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
    else if (act === 'download' && !row.local && !row.listing) {
      modelsPaneControl.expand();
      modelDownloadAction(client.downloadModel, row.model_id, null);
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
      const tr = $('models-tbody').querySelector(`tr[data-key="${CSS.escape(rowKey(row))}"]`);
      toggleRowSharing(row, tr?.querySelector('[data-share], [data-share-group]') ?? null);
    } else if (act === 'toggle-seed' && row.local && !row.listing) {
      setModelSeeding(null, row, Boolean(row.seeding_disabled));
    } else if (act === 'torrent-limits' && row.local && !row.listing) {
      update({ modelTab: 'general' });
      modelsPaneControl.expand();
      renderModelSelection();
      $('torrent-dl-limit')?.focus();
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
