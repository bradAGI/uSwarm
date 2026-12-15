// The Models list's row menu, and deleting a model from this device.
import { modelName } from '../../shared/models/model-name.ts';
import * as client from '../../node-api/client.ts';
import { shareState } from '../../shared/models/model-status.ts';
import { esc } from '../../shared/ui/html.ts';
import { fmtSize } from '../../shared/format.ts';
import { deleteModel } from '../../store/actions/models.ts';
import { receiveNodeState } from '../../store/actions/node.ts';
import { chatTargetOf, copiesOf, rowKey } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { writeClipboard } from '../components/clipboard.ts';
import { $ } from '../components/dom.ts';
import { renderDiscover, renderDiscoverAlert } from '../discover/discover-list.ts';
import { modelsPaneControl } from '../sidebar.ts';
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
  const items = [
    chatable ? `<button type="button" class="ctx-item primary" role="menuitem" data-row-act="chat"><span>▶ Chat with model</span><span class="ctx-kbd">↵</span></button>` : '',
    canDownload ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="download"><span>↓ Download P2P${row.file_bytes ? ` (${esc(fmtSize(row.file_bytes))})` : ''}</span></button>` : '',
    canShare ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="toggle-share"><span>${isShared ? 'Make private' : 'Share with peers'}</span><span class="ctx-kbd">Space</span></button>` : '',
    canSeedToggle ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="toggle-seed"><span>${isSeedEnabled ? 'Pause torrent seeding' : 'Enable torrent seeding'}</span></button>` : '',
    canSeedToggle ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="torrent-limits"><span>Set torrent speed limits…</span></button>` : '',
    (chatable || canShare || canSeedToggle || canDownload) ? '<div class="ctx-sep"></div>' : '',
    `<button type="button" class="ctx-item" role="menuitem" data-row-act="copy-id" data-val="${esc(target)}"><span>Copy API model ID</span></button>`,
    !row.listing && row.verified ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="copy-fp" data-val="${esc(fullFingerprint(row.fingerprint))}"><span>Copy fingerprint</span></button>` : '',
    `<button type="button" class="ctx-item" role="menuitem" data-row-act="api"><span>Show API snippet</span></button>`,
    row.local && !row.listing ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="price"><span>Edit ratio cost…</span></button>` : '',
    !row.local ? `<button type="button" class="ctx-item" role="menuitem" data-row-act="providers"><span>Inspect providers</span></button>` : '',
    hubRepo ? `<div class="ctx-sep"></div><a class="ctx-item" role="menuitem" href="${HUGGING_FACE}/${esc(hubRepo)}" target="_blank" rel="noopener noreferrer" style="text-decoration:none;color:inherit"><span>Open on Hugging Face ↗</span></a>` : '',
    row.local && !row.listing && row.deletable ? `<div class="ctx-sep"></div><button type="button" class="ctx-item danger" role="menuitem" data-row-act="delete"><span>Delete model files…${row.file_bytes ? ` (${esc(fmtSize(row.file_bytes))})` : ''}</span></button>` : '',
  ].filter(Boolean);
  menu.innerHTML = items.join('');
  menu.hidden = false;
  menu.style.left = `${Math.max(4, Math.min(x, innerWidth - menu.offsetWidth - 4))}px`;
  menu.style.top = `${Math.max(4, Math.min(y, innerHeight - menu.offsetHeight - 4))}px`;
  menu.querySelector<HTMLElement>('[role="menuitem"]')?.focus();
}

export async function deleteLocalModelAction({ modelId = null, path = null, label = 'this model', sizeBytes = 0, button = null } = {}) {
  const sizeNote = sizeBytes ? ` (${fmtSize(sizeBytes)})` : '';
  const runningPath = getState().node?.managed_engine?.status === 'running' ? getState().node.managed_engine.model_path : null;
  const stopping = runningPath && path && (runningPath === path || runningPath.startsWith(`${path}/`) || runningPath.startsWith(`${path}\\`));
  const msg = `${stopping ? 'This model is currently running in the built-in engine. Stopping it and deleting' : 'Permanently delete'} ${label}${sizeNote} from disk?\n\nYou can always download it again later from Get Models.`;
  if (!confirm(msg)) return;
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
  $('row-menu').addEventListener('keydown', e => {
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) return;
    const items = [...$('row-menu').querySelectorAll<HTMLElement>('[role="menuitem"]')];
    if (!items.length) return;
    e.preventDefault();
    const at = items.indexOf(document.activeElement as HTMLElement);
    const next = {
      ArrowDown: items[(at + 1) % items.length],
      ArrowUp: items.at(at <= 0 ? -1 : at - 1),
      Home: items[0],
      End: items.at(-1),
    }[e.key];
    next?.focus();
  });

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
