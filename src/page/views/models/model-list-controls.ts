// The Models list's controls: selecting a row, its menu, the keyboard, sharing and seeding from
// a row's switches, and opening a listing's copies. Wired once, on the list's body.
import { shareState } from '../../shared/models/model-status.ts';
import { allModels, chatTargetOf, modelRows } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { $ } from '../../components/dom.ts';
import { selectedRow } from './model-pane.ts';
import { openListings } from './model-table.ts';
import { chatWith, renderModels, renderModelSelection, restrictSharing, saveSharing, setModelSeeding } from './models-view.ts';
import { canChatRow, showRowMenu, toggleRowSharing } from './row-menu.ts';
import { chooseAll, chooseRow, clearChoice, deleteChosen, priceChosen, shareChosen } from './model-bulk.ts';
import { removeSelectedPoolModel } from '../gpu-pool/pool-controls.ts';

// Wires the list's controls; mountModelsView calls it once.
export function mountModelList() {
  // Choosing rows: a row's box (Shift for a run of rows), or a Ctrl, Cmd or Shift click on the row.
  $('models-tbody').addEventListener('mousedown', (e: MouseEvent & { target: HTMLElement }) => {
    // A Shift click chooses rows; it should not also select the text between them.
    if (e.shiftKey && e.target.closest('tr[data-key]')) e.preventDefault();
  });
  $('models-tbody').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const box = e.target.closest<HTMLInputElement>('input[data-select-row]');
    const key = box?.dataset.selectRow ?? e.target.closest<HTMLElement>('tr[data-key]')?.dataset.key;
    const onControl = e.target.closest('button, a, input, select, label, [data-share-model], [data-seed-model]');
    if (box || (key && !onControl && (e.shiftKey || e.ctrlKey || e.metaKey))) {
      if (chooseRow(key, { toggle: Boolean(box) || e.ctrlKey || e.metaKey, range: e.shiftKey })) {
        e.stopImmediatePropagation();
        renderModels();
        $('models-tbody').querySelector<HTMLElement>(`[data-select-row="${CSS.escape(key)}"]`)?.focus();
      }
    }
  }, { capture: true });
  $('models-head').addEventListener('change', (e: Event & { target: HTMLInputElement }) => {
    if (!e.target.matches('[data-select-all]')) return;
    chooseAll(e.target.checked);
    renderModels();
    $('models-head').querySelector<HTMLElement>('[data-select-all]')?.focus();
  });
  $('models-bulk').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const share = e.target.closest<HTMLElement>('[data-bulk-share]')?.dataset.bulkShare;
    if (share) return void shareChosen(share as 'off' | 'swarms' | 'public', { restrict: restrictSharing, save: saveSharing }).then(renderModels);
    if (e.target.closest('[data-bulk-price]')) return priceChosen(renderModels);
    if (e.target.closest('[data-bulk-delete]')) return void deleteChosen(renderModels);
    if (e.target.closest('[data-bulk-clear]')) {
      clearChoice();
      renderModels();
    }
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
      // Off and Swarms take the model off the public network first; Swarms grants the groups only
      // once that held, and Off still revokes every group grant (models-view.ts, saveSharing).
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
      if (toggleRowSharing(row)) e.preventDefault();
    } else if ((e.key === 'ArrowRight' || e.key === 'ArrowLeft') && getState().selectedKey) {
      const tr = rows[at];
      const btn = tr?.querySelector<HTMLElement>('[data-expand]');
      if (btn && ((e.key === 'ArrowRight' && btn.getAttribute('aria-expanded') === 'false') || (e.key === 'ArrowLeft' && btn.getAttribute('aria-expanded') === 'true'))) {
        e.preventDefault();
        btn.click();
        $('models-tbody').focus();
      }
    } else if ((e.key === 'Delete' || e.key === 'Backspace') && getState().selectedKey && !onDisclosure) {
      const row = selectedRow();
      if (row?.pool_only && row.pool_repo) {
        const p = getState().node?.pipeline;
        const activeRepo = p?.model || getState().node?.settings?.pipeline_model_dir || '';
        const isActive = (row.pool_repo === activeRepo || row.pool_repo === p?.waiting?.model) && ['running', 'starting', 'waiting'].includes(p?.status);
        if (!isActive) {
          e.preventDefault();
          void removeSelectedPoolModel(row.pool_repo);
        }
      }
    } else if ((e.key === 'ContextMenu' || (e.shiftKey && e.key === 'F10')) && getState().selectedKey) {
      e.preventDefault();
      const tr = rows[at];
      const rect = tr?.getBoundingClientRect();
      if (rect) showRowMenu(rect.left + 24, rect.bottom, selectedRow());
    }
  });
  $('chat-selected').addEventListener('click', () => {
    const row = selectedRow();
    if (row && canChatRow(row)) chatWith(chatTargetOf(row));
  });
  $('models-tbody').addEventListener('change', (e: Event & { target: HTMLElement }) => {
    const group = e.target.closest<HTMLInputElement>('[data-share-group]');
    if (group) toggleRowSharing(modelRows().find(row => row.key === group.dataset.shareGroup));
  });
}
