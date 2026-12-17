// Models: choosing several models of this device at once (a box per row, Shift and Ctrl clicks) and
// what the bar over the list does with them: share them (Off, Swarms, Public), set their price, or
// delete their files after one question that names how many. Each change says what it could not do.
import { shareChoice, shareState } from '../../shared/models/model-status.ts';
import { formatCredits } from '../../shared/economy/money.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { clickedSelection, shownSelection } from '../../shared/ui/row-selection.ts';
import type { RowSelection } from '../../shared/ui/row-selection.ts';
import { fmtSize, plural } from '../../lib/format.ts';
import { deleteModel } from '../../store/actions/models.ts';
import { reloadNodeState } from '../../store/actions/node.ts';
import { saveSettings } from '../../store/actions/settings.ts';
import { rowKey } from '../../store/selectors.ts';
import { getState, update } from '../../store/store.ts';
import { button } from '../../components/button.ts';
import { confirmDialog } from '../../components/confirm-dialog.ts';
import { closeDialog, openDialog } from '../../components/dialog.ts';
import { formField, textInput } from '../../components/form-field.ts';
import { checkbox } from '../../components/switch.ts';
import { $, part } from '../../components/dom.ts';
import { PRICE_PARTS } from './model-facts.ts';
import { typedPrice } from './model-entries.ts';

let selection: RowSelection = { keys: [], anchor: null };
// The rows the list shows now, in its order, by key: what a Shift click spans.
let shown = new Map<string, any>();

// A row that can be chosen: a model of this device itself, never a listing or a network model.
export const isSelectable = row => Boolean(row?.local && !row.listing);

// The list tells this module the rows it drew, in order; choices of rows no longer shown are dropped.
export function noteShownRows(rows) {
  shown = new Map(rows.filter(isSelectable).map(row => [rowKey(row), row]));
  selection = shownSelection(selection, [...shown.keys()]);
}

export const selectedRows = () => selection.keys.map(key => shown.get(key)).filter(Boolean);
export const isChosen = row => selection.keys.includes(rowKey(row));

// A row's first cell: its box, or nothing for a row that cannot be chosen.
export function selectCell(row) {
  if (!isSelectable(row)) return '<td class="col-select"></td>';
  const name = row.name ?? row.model_id;
  return `<td class="col-select">${checkbox({ tip: 'Choose this model for the bar above the list (Shift chooses a run of them)', ariaLabel: `Choose ${name}`, checked: isChosen(row), className: 'row-select', data: { selectRow: rowKey(row) } })}</td>`;
}

// The header's first cell: one box for every row that can be chosen.
export function selectHeadCell() {
  const total = shown.size;
  if (!total) return '<th class="col-select"></th>';
  const all = selection.keys.length === total;
  return `<th class="col-select">${checkbox({ tip: all ? 'Choose none of the models' : 'Choose every model of this device shown', ariaLabel: 'Choose every model shown', checked: all, mixed: selection.keys.length > 0 && !all, className: 'row-select', data: { selectAll: true } })}</th>`;
}

// A click on a row's box, or a Ctrl or Shift click on the row. Answers whether the choice changed.
export function chooseRow(key: string, { toggle = false, range = false } = {}) {
  if (!shown.has(key)) return false;
  selection = clickedSelection(selection, [...shown.keys()], key, { toggle, range });
  return true;
}

export function chooseAll(on: boolean) {
  selection = { keys: on ? [...shown.keys()] : [], anchor: null };
}

export const clearChoice = () => {
  selection = { keys: [], anchor: null };
};

// The bar over the list while models are chosen.
export function renderBulkBar() {
  const rows = selectedRows();
  const bar = $('models-bulk');
  bar.hidden = rows.length === 0;
  if (!rows.length) {
    part('models-bulk').html = '';
    return;
  }
  const busy = getState().sharingBusy;
  const shareable = rows.filter(row => !row.seeded_only && shareState(row).box !== null);
  const priced = rows.filter(row => !row.seeded_only);
  const deletable = rows.filter(row => row.deletable);
  const bytes = deletable.reduce((sum, row) => sum + (row.file_bytes || 0), 0);
  const canSwarms = getState().node.groups.length > 0;
  part('models-bulk').html = `<span class="bulk-bar__count">${esc(`${plural(rows.length, 'model')} chosen`)}</span>
    <span class="share-seg" role="group" aria-label="Share the chosen models">
      ${button({ label: 'Off', kind: 'bare', disabled: busy || !shareable.length, tip: 'Keep the chosen models to yourself: off the public network and out of your private swarms', data: { bulkShare: 'off' } })}
      ${button({ label: 'Swarms', kind: 'bare', disabled: busy || !shareable.length || !canSwarms, tip: canSwarms ? 'Share the chosen models with your private swarms only' : 'Create a private swarm in Swarms to share privately', data: { bulkShare: 'swarms', tone: 'peer' } })}
      ${button({ label: 'Public', kind: 'bare', disabled: busy || !shareable.length, tip: 'Offer the chosen models whose license allows it to public peers; the others stay as they are', data: { bulkShare: 'public', tone: 'ok' } })}
    </span>
    ${button({ label: 'Set price…', small: true, disabled: !priced.length, tip: 'Set what peers pay for each chosen model', data: { bulkPrice: true } })}
    ${button({ label: `Delete files…${bytes ? ` (${fmtSize(bytes)})` : ''}`, small: true, kind: 'danger', disabled: !deletable.length, tip: 'Delete the chosen models\' files from this device (asks first)', data: { bulkDelete: true } })}
    <span class="spacer"></span>
    ${button({ label: 'Clear', small: true, tip: 'Choose none of the models', data: { bulkClear: true } })}`;
}

// What a bulk change could not do, said after what it did.
function report(done: string, problems: string[]) {
  update({ modelsNotice: done });
  update({ modelsError: problems.length ? problems.join(' ') : '' });
}

// Shares the chosen models as `mode` says, through the same saves as a row's own switch
// (`restrict` for Off and Swarms, `save` for Public). Public never promotes a model kept to
// groups or one whose license is unclear: those are named as left as they were.
export async function shareChosen(mode: 'off' | 'swarms' | 'public', { restrict, save }) {
  const rows = selectedRows().filter(row => !row.seeded_only && shareState(row).box !== null);
  const names = rows.map(row => row.name);
  if (!names.length) return;
  if (mode !== 'public') {
    await restrict(null, names, mode);
    if (!getState().modelsError) report(mode === 'off' ? `${plural(names.length, 'model')} kept to yourself.` : `${plural(names.length, 'model')} shared with your private swarms.`, []);
    return;
  }
  const eligible = rows.filter(row => row.share_requested || shareChoice(row, getState().node.groups).preselected).map(row => row.name);
  const left = rows.length - eligible.length;
  if (eligible.length) await save(null, { shared_models: [...new Set([...getState().node.settings.shared_models, ...eligible])] });
  if (getState().modelsError) return;
  report(
    `${plural(eligible.length, 'model')} offered to public peers.`,
    left ? [`${plural(left, 'model')} left as ${left === 1 ? 'it was' : 'they were'}: ${left === 1 ? 'its' : 'their'} license is unclear or ${left === 1 ? 'it is' : 'they are'} kept to your groups. Choose Public on each to decide.`] : [],
  );
}

// Asks for one price and sets it as the base price of every chosen model that is served.
export function priceChosen(redraw: () => void) {
  const rows = selectedRows().filter(row => !row.seeded_only);
  if (!rows.length) return;
  const fields = PRICE_PARTS.map(([part, label, verb]) => formField({
    id: `bulk-price-${part}`,
    label: `${label} (Swarm Points)`,
    control: textInput({ id: `bulk-price-${part}`, inputMode: 'decimal', placeholder: 'As its size suggests', ariaLabel: `Base rate ${verb} a million tokens, in Swarm Points` }),
  })).join('');
  const modal = openDialog({
    title: `Set the price of ${plural(rows.length, 'model')}`,
    titleTag: 'h3',
    body: `<form class="modal-form" id="bulk-price-form">${fields}<p class="hint">${esc('Swarm Points per million tokens, before demand moves them. A part left empty goes back to the one each model\'s size suggests.')}</p>
      <p class="inline-err" id="bulk-price-error" hidden></p>
      <div class="modal-actions">${button({ label: 'Cancel', tip: 'Close this without changing any price', data: { action: 'cancel' } })}${button({ label: 'Set prices', kind: 'primary', type: 'submit', tip: 'Set this price on every chosen model' })}</div></form>`,
    actions: { cancel: () => closeDialog() },
    onSubmit: async form => {
      const inputs = PRICE_PARTS.map(([part]) => form.querySelector<HTMLInputElement>(`#bulk-price-${part}`));
      const price = typedPrice(inputs);
      const prices = { ...getState().node.settings.model_base_prices };
      for (const row of rows) {
        if (price === undefined) delete prices[row.name];
        else prices[row.name] = price;
      }
      try {
        await saveSettings({ model_base_prices: prices });
        closeDialog();
        report(price === undefined
          ? `${plural(rows.length, 'model')} back to the price ${rows.length === 1 ? 'its' : 'their'} size suggests.`
          : `Price set on ${plural(rows.length, 'model')}: ${PRICE_PARTS.filter(([part]) => price[part] !== undefined).map(([part]) => `${formatCredits(price[part])} ${part === 'input' ? 'to read' : 'to write'}`).join(', ')} per million tokens.`, []);
        redraw();
      } catch (err) {
        const message = Object.values(err.errors ?? {}).join('; ') || err.message;
        const note = form.querySelector<HTMLElement>('#bulk-price-error');
        note.textContent = message;
        note.hidden = false;
        for (const input of inputs) input.setAttribute('aria-invalid', 'true');
      }
    },
  });
  modal.querySelector<HTMLInputElement>('#bulk-price-output')?.focus();
}

// Deletes the chosen models' files after one question naming how many; each that fails is named.
export async function deleteChosen(redraw: () => void) {
  const rows = selectedRows().filter(row => row.deletable);
  if (!rows.length) return;
  const skipped = selectedRows().length - rows.length;
  const bytes = rows.reduce((sum, row) => sum + (row.file_bytes || 0), 0);
  const confirmed = await confirmDialog({
    title: `Delete ${plural(rows.length, 'model')}?`,
    message: `Permanently delete the files of ${plural(rows.length, 'model')}${bytes ? ` (${fmtSize(bytes)})` : ''} from this device? A model running in the built-in engine is stopped first.${skipped ? `\n\n${plural(skipped, 'other chosen model')} ${skipped === 1 ? 'is' : 'are'} not in your models folder and ${skipped === 1 ? 'is' : 'are'} left alone.` : ''}\n\nYou can download them again from Get Models.`,
    confirmLabel: `Delete ${plural(rows.length, 'model')}`,
    danger: true,
  });
  if (!confirmed) return;
  const failed: string[] = [];
  let deleted = 0;
  for (const row of rows) {
    try {
      await deleteModel({ model_id: row.model_id, ...(row.local_path ? { path: row.local_path } : {}) });
      deleted += 1;
    } catch (err) {
      failed.push(`${row.name}: ${err.message}`);
    }
  }
  clearChoice();
  try {
    await reloadNodeState();
  } catch (err) {
    failed.push(`Could not reload the list: ${err.message}`);
  }
  report(`Deleted ${deleted} of ${plural(rows.length, 'model')} from disk.`, failed.length ? [`Not deleted: ${failed.join('; ')}.`] : []);
  redraw();
}
