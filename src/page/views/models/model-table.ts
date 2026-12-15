// The Models list's columns, sorting, column menu, sharing cells and filters.
import { formatCredits } from '../../shared/economy/money.ts';
import { modelName, titleOf } from '../../shared/models/model-name.ts';
import { shareState } from '../../shared/models/model-status.ts';
import { esc } from '../../shared/ui/html.ts';
import { restoredColumns } from '../../shared/ui/model-view.ts';
import { fmtSize, plural } from '../../shared/format.ts';
import { copiesOf, modelRows } from '../../store/selectors.ts';
import { MODEL_VIEW_KEY, storage } from '../../store/storage.ts';
import { getState, update } from '../../store/store.ts';
import { showModelMenu } from '../chat/model-picker.ts';
import { hidePoolRowMenu } from '../cluster/pool-controls.ts';
import { $, part } from '../components/dom.ts';
import { closeFilterPopovers } from '../network-filters.ts';
import { fmtSpeed, hidePeerColumnMenu } from '../peers.ts';
import { attentionTotal, MODEL_FILTERS, switchView } from '../sidebar.ts';
import { formatOf, licenseName, LOADED_NOTES, loadedOf, quantText, runsOn, verifiedCell } from './model-facts.ts';
import { rangeText, rowTransferTag } from './model-pane.ts';
import { renderModels } from './models-view.ts';
import { hideRowMenu } from './row-menu.ts';

// The control that offers a local model to peers or takes it back: a single 3-way inline switch
// (Off | Swarms | Public) as the one source of truth for per-model sharing.
function shareModeOf(model) {
  const sharing = shareState(model);
  if (sharing.box === null) return null;
  if (model.shared_publicly) return 'public';
  if (model.share_requested || (getState().node?.groups ?? []).some(g => g.shared_models?.includes(model.name))) return 'swarms';
  return 'off';
}

function shareCell(model) {
  if (!model.local) return '<span class="muted">—</span>';
  if (model.seeded_only) {
    if (!model.shareable) return '<span class="state" data-tone="kept">Can’t seed</span>';
    const seedOn = !model.seeding_disabled;
    const globalOff = !getState().node.settings.share_model_files || !getState().node.settings.seed_models_dir;
    const onTitle = globalOff
      ? 'Global file seeding is off in Settings → Sharing'
      : model.bt_seed?.active
        ? `Seeding via BitTorrent (${plural(model.bt_seed.peers, 'peer')}${model.bt_seed.upload_bps ? ` · ${fmtSize(model.bt_seed.upload_bps)}/s` : ''}) & P2P`
        : 'Seed this model over BitTorrent & P2P';
    const onLabel = seedOn && (model.bt_seed?.active || model.seeding_publicly) ? 'Seeding' : 'Seed';
    return `<span class="share-seg" data-seed-model="${esc(model.name)}" role="group" aria-label="Torrent seeding for ${esc(model.name)}">
      <button type="button" data-seed-mode="off" aria-pressed="${!seedOn}" title="Stop seeding this model">Off</button>
      <button type="button" data-seed-mode="on" aria-pressed="${seedOn}" data-tone="${seedOn && !globalOff ? 'ok' : ''}" title="${esc(onTitle)}">${onLabel}</button>
    </span>`;
  }
  const sharing = shareState(model);
  if (sharing.box === null) {
    return `<span class="state" data-tone="${sharing.tone}"${sharing.reason ? ` title="${esc(sharing.reason)}"` : ''}>${sharing.text}</span>`;
  }
  const mode = shareModeOf(model);
  const canSwarms = (getState().node?.groups?.length ?? 0) > 0 || sharing.overridable || mode === 'swarms';
  const swarmsTitle = canSwarms
    ? 'Share only with your private swarms'
    : 'Create a private swarm in Swarms to share privately';
  const pubTitle = sharing.overridable
    ? 'License not declared — click to explicitly allow sharing on the public swarm'
    : 'Share on the public swarm and with your private swarms';
  return `<span class="share-seg" data-share-model="${esc(model.name)}" role="group" aria-label="Sharing for ${esc(model.name)}">
    <button type="button" data-share-mode="off" aria-pressed="${mode === 'off'}">Off</button>
    <button type="button" data-share-mode="swarms" aria-pressed="${mode === 'swarms'}" data-tone="peer" title="${esc(swarmsTitle)}"${canSwarms ? '' : ' disabled'}>Swarms</button>
    <button type="button" data-share-mode="public" aria-pressed="${mode === 'public'}" data-tone="ok" title="${esc(pubTitle)}">Public</button>
  </span>`;
}

// The copies of a listing of this device that could be shared, by their one share state.
export const shareableCopies = row => row.copies.filter(copy => shareState(copy).box !== null);

// A listing of this device's copies: one box that shares every copy that can be, or takes them
// all back, marked as mixed while only some are shared. Each copy keeps its own box in its row.
function shareAllCell(row) {
  if (!row.local) return '';
  const copies = shareableCopies(row);
  if (!copies.length) return '<span class="state" data-tone="kept">Can’t share</span>';
  const requested = copies.filter(copy => copy.share_requested).length;
  const text = requested === copies.length ? 'All shared' : requested ? `${requested} of ${copies.length} shared` : 'Private';
  const tone = row.copies.some(copy => copy.shared) ? 'ok' : '';
  return `<label class="share"><input type="checkbox" data-share-group="${esc(row.key)}" aria-label="Share every copy of ${esc(row.listing.name)} with peers"${requested === copies.length ? ' checked' : ''}${requested && requested < copies.length ? ' data-mixed' : ''}><span class="state wide" data-tone="${tone}">${text}</span></label>`;
}

// A listing of several copies is named by the repository they declare, as a model is by src/shared/models/model-name.ts.
const listingName = name => ({ ...titleOf(name), full: name, stated: false, served_as: null });
// What a row or a chat target is shown as: a listing by its repository, a model by what it is known to be.
export const shownName = target => (target.listing ? listingName(target.listing === true ? target.name : target.listing.name) : modelName(target));

// Whose word a source is, where only someone's word ties the weights to it.
export const statedBy = target => (target.local ? 'you' : 'its provider\'s owner');

export const isFsPath = s => typeof s === 'string' && (s.startsWith('/') || /^[A-Za-z]:[\\/]/.test(s));

// A name as the page shows it: the title, then in gray the publisher in front of it, a source
// only someone stated marked as such, and a clean engine id where that differs (never a raw file path).
export function nameHtml(target) {
  const shown = shownName(target);
  const publisher = shown.publisher ? ` <span class="muted">${esc(shown.publisher)}</span>` : '';
  const stated = shown.stated ? ` <span class="muted" title="Named by the source ${statedBy(target)} stated: nothing read from the weights confirms it">(stated)</span>` : '';
  const served = shown.served_as && !isFsPath(shown.served_as) ? ` <span class="muted">· ${esc(shown.served_as)}</span>` : '';
  return `${esc(shown.title)}${publisher}${stated}${served}`;
}

// The same name in plain text, for a tooltip, with the exact id its engine serves it as.
export function nameText(target) {
  const shown = shownName(target);
  return `${shown.full}${shown.stated ? ` (stated by ${statedBy(target)})` : ''}${shown.served_as ? `, served as ${shown.served_as}` : ''}`;
}

// The listings of this device's copies that are open, showing a row per copy, by row key.
export const openListings = new Set();

// Where a row runs, as { tone, text }: a listing of several copies here or at its providers.
export function rowRunsOn(row) {
  if (!row.listing) return runsOn(row);
  if (!row.local) return { tone: 'peer', text: plural(row.listing.providers, 'peer') };
  // Copies of one model can sit on different machines: name each once.
  const places = [...new Set(row.copies.map(copy => runsOn(copy).text))];
  return { tone: 'ok', text: places.join(', ') };
}

// By the name shown, then, for copies that are shown alike, by the id each is served as.
const rowName = row => [shownName(row).title, row.listing ? '' : row.name];

// One part of a row's price: a range across its copies or its providers, or the one price of a
// copy shown under its listing, which carries no range of its own.
const priceRangeOf = row => row.price_range ?? Object.fromEntries(['input', 'output'].map(part => [part, { min: row.price[part], max: row.price[part] }]));

function priceCell(row, part) {
  if (row.seeded_only || row.swarm_only) return `<td class="fit num${part === 'input' ? ' wide' : ''}"><span class="muted">—</span></td>`;
  const range = priceRangeOf(row);
  const text = rangeText(range, part, row.local);
  const title = row.typical_price ? ` title="Peers typically ask ${formatCredits(row.typical_price[part])} credits per million tokens"` : '';
  return `<td class="fit num${part === 'input' ? ' wide' : ''}"${title}>${row.far_above_typical ? `<span class="steep">${text}</span>` : text}</td>`;
}

// What the copies of a listing declare, when they all declare the same; else what each does.
export const commonText = (row, read) => [...new Set(copiesOf(row).map(read).filter(Boolean))].join(', ');

// The columns the Models list can show, in their order. `sort` gives what a row is sorted by:
// a number, a text, or a list of them compared in turn. `cell(row, child)` is the whole cell,
// `child` true for a copy shown under its listing. A row is a model or a listing of several copies.
const MODEL_COLUMNS = [
  {
    key: 'name', label: 'Model', always: true, title: 'The model, then its publisher: a listing\'s copies say which repository their weights come from', sort: rowName,
    cell: (row, child) => {
      const open = openListings.has(row.key);
      const toggle = row.listing && row.local
        ? `<button type="button" class="disclosure" data-expand="${esc(row.key)}" aria-expanded="${open}" aria-label="${open ? 'Hide' : 'Show'} the copies of ${esc(row.listing.name)}"></button>` : '';
      const copiesBadge = row.listing && !row.local ? ` <span class="tag">${copiesOf(row).length} copies</span>` : '';
      return `<td class="name${child ? ' copy' : ''}" title="${esc(nameText(row))}">${toggle}${nameHtml(row)}${copiesBadge}${rowTransferTag(row)}</td>`;
    },
  },
  {
    key: 'runs', label: 'Runs on', head: 'fit', sort: row => rowRunsOn(row).text,
    cell: row => `<td class="fit"><span class="state" data-tone="${rowRunsOn(row).tone}">${esc(rowRunsOn(row).text)}</span></td>`,
  },
  {
    key: 'format', label: 'Format', head: 'fit wide', title: 'File format, where known, and bits per weight, read from the model', sort: row => commonText(row, formatOf),
    cell: row => `<td class="fit wide"${row.bits_per_weight ? ` title="${row.bits_per_weight} bits per weight on average"` : ''}>${esc(commonText(row, formatOf)) || '—'}</td>`,
  },
  {
    key: 'quant', label: 'Quant', head: 'fit wide', title: 'How its weights are quantized: read from the model, or as its owner or its providers state it', sort: row => commonText(row, quantText),
    cell: row => `<td class="fit wide"${row.quantization_stated ? ' title="As you stated it"' : ''}>${esc(commonText(row, quantText)) || '—'}</td>`,
  },
  {
    key: 'size', label: 'Size', head: 'fit num wide', sort: row => row.file_bytes ?? 0,
    cell: row => `<td class="fit num wide"${row.local && !row.listing && !row.file_bytes ? ' title="Size not known: the price suggested for it is a gigabyte\'s"' : row.size_stated ? ' title="As you stated it"' : ''}>${fmtSize(row.file_bytes) || '—'}</td>`,
  },
  {
    key: 'verified', label: 'Verified', head: 'fit wide', title: 'Whether the model is known by its exact weights, not only by its name', sort: row => Number(copiesOf(row).every(copy => copy.verified)),
    cell: row => `<td class="fit wide">${verifiedCell(row.listing ? { verified: row.copies.every(copy => copy.verified) } : row)}</td>`,
  },
  {
    key: 'peers', label: 'Providers', head: 'fit num wide', title: 'Peers that serve it: any of a listing\'s copies, or this exact model besides you', sort: row => row.listing?.providers ?? row.peers ?? 0,
    cell: row => `<td class="fit num wide">${(row.listing?.providers ?? row.peers)?.toLocaleString() ?? ''}</td>`,
  },
  {
    key: 'copies', label: 'Copies', head: 'fit num wide', title: 'Files of the same weights, at the precisions they are served in', sort: row => copiesOf(row).length,
    cell: (row, child) => `<td class="fit num wide">${child ? '' : copiesOf(row).length}</td>`,
  },
  {
    key: 'input', label: 'Input / M', head: 'fit num wide', title: 'Ratio weight per million tokens read (used under load)', sort: row => priceRangeOf(row).input.min,
    cell: row => priceCell(row, 'input'),
  },
  {
    key: 'output', label: 'Ratio / M', head: 'fit num', title: 'Ratio weight per million tokens written (used under load)', sort: row => priceRangeOf(row).output.min,
    cell: row => priceCell(row, 'output'),
  },
  {
    key: 'speed', label: 'Best speed', head: 'fit num wide', title: 'The fastest any of its providers answered you, in tokens per second', sort: row => row.best_tokens_per_second ?? -1,
    cell: row => `<td class="fit num wide">${row.local ? '' : fmtSpeed(row.best_tokens_per_second ?? null)}</td>`,
  },
  {
    key: 'loaded', label: 'Status', head: 'fit wide', title: 'Whether the model is ready in memory or waiting to load', sort: row => (row.listing ? '' : loadedOf(row).text),
    cell: row => {
      if (row.listing) return '<td class="fit wide"></td>';
      if (row.local && getState().attention.models.has(row.model_id)) return `<td class="fit wide"><span class="state" data-tone="unverified" title="${esc(getState().attention.models.get(row.model_id))}">Needs check</span></td>`;
      const loaded = loadedOf(row);
      const label = loaded.tone === 'warm' ? (row.local ? 'Ready' : 'Online') : loaded.text;
      return loaded.tone
        ? `<td class="fit wide"><span class="state" data-tone="${loaded.tone === 'warm' ? 'ok' : loaded.tone}" title="${LOADED_NOTES[loaded.tone]}">${esc(label)}</span></td>`
        : `<td class="fit wide muted" title="${LOADED_NOTES['']}">—</td>`;
    },
  },
  {
    key: 'license', label: 'License', head: 'fit wide', title: 'The license the model declares', sort: row => commonText(row, licenseName),
    cell: row => `<td class="fit wide">${esc(commonText(row, licenseName)) || '<span class="muted">unknown</span>'}</td>`,
  },
  {
    key: 'sharing', label: 'Sharing', head: 'fit', title: 'Whether peers may use the model. Models are private until you share them.', sort: row => (!row.local ? '' : row.listing ? (shareableCopies(row).some(copy => copy.share_requested) ? 'Shared' : 'Private') : shareState(row).text),
    cell: row => `<td class="fit">${row.listing ? shareAllCell(row) : shareCell(row)}</td>`,
  },
];

const DEFAULT_MODEL_COLUMNS = ['name', 'size', 'runs', 'loaded', 'sharing', 'output'];
const DESCENDING_FIRST_COLUMNS = new Set(['speed', 'peers']);

// TODO(framework): the Models, Peers and Discover lists keep their columns and sort in localStorage
// from here, because restoring a saved view needs the column definitions, which draw the cells.
// A view saved by another version may name columns this one does not have, or lack ones added
// since (src/shared/ui/model-view.ts). It is stored again at once, so that it records the columns known now.
function storedModelView() {
  const saved = storage.read(MODEL_VIEW_KEY, null);
  const keys = MODEL_COLUMNS.map(column => column.key);
  const view = { ...restoredColumns(saved, keys, DEFAULT_MODEL_COLUMNS), sort: keys.includes(saved?.sort) ? saved.sort : null, descending: saved?.descending === true };
  storage.write(MODEL_VIEW_KEY, view);
  return view;
}

export function changeModelView(change) {
  update({ modelView: { ...getState().modelView, ...change } });
  storage.write(MODEL_VIEW_KEY, getState().modelView);
  renderModels();
}

export const shownColumns = () => MODEL_COLUMNS.filter(column => column.always || getState().modelView.columns.includes(column.key));

// Compares two sort values, numbers or texts or lists of them; texts as people read them, "model-9" before "model-10".
export function compareValues(a, b) {
  const [left, right] = [[a].flat(), [b].flat()];
  for (const [i, value] of left.entries()) {
    const order = typeof value === 'string' ? value.localeCompare(right[i], undefined, { numeric: true, sensitivity: 'base' }) : value - right[i];
    if (order) return order;
  }
  return 0;
}

export function sortedModels(models) {
  const column = MODEL_COLUMNS.find(candidate => candidate.key === getState().modelView.sort);
  if (!column) return models;
  const direction = getState().modelView.descending ? -1 : 1;
  return [...models].sort((a, b) => direction * compareValues(column.sort(a), column.sort(b)));
}

export function renderModelColumns() {
  part('models-columns').html = shownColumns().map(column => {
    const order = getState().modelView.sort !== column.key ? 'none' : getState().modelView.descending ? 'descending' : 'ascending';
    return `<th class="${column.head ?? ''}" aria-sort="${order}"${column.title ? ` title="${column.title}"` : ''}><button type="button" class="sort" data-sort="${column.key}">${column.label}</button></th>`;
  }).join('') + '<th class="col-gear"><button type="button" id="models-col-gear" title="Choose columns" aria-label="Choose columns">⚙</button></th>';
}

// The header's menu of columns, opened by a right-click, ⚙ button, or from the keyboard at `x`, `y` in the
// window. The keyboard goes back to the header it came from when the menu closes; that header is
// found again by its column, since choosing columns draws the header afresh.
let columnMenuOpener = '';

export function closeAllMenus() {
  showModelMenu(false);
  hideColumnMenu(false);
  hidePeerColumnMenu(false);
  hideRowMenu(false);
  hidePoolRowMenu(false);
  closeFilterPopovers();
}

function showColumnMenu(x, y, column) {
  closeAllMenus();
  columnMenuOpener = column;
  const menu = $('column-menu');
  menu.innerHTML = MODEL_COLUMNS.map(col => `<label><input type="checkbox" data-column="${col.key}"${shownColumns().includes(col) ? ' checked' : ''}${col.always ? ' disabled' : ''}><span>${col.label}</span></label>`).join('')
    + '<div class="ctx-sep"></div><button type="button" class="ctx-item" data-reset-columns>Reset to default columns</button>';
  menu.hidden = false;
  // Kept inside the window, however near its edge the pointer was.
  menu.style.left = `${Math.max(4, Math.min(x, innerWidth - menu.offsetWidth - 4))}px`;
  menu.style.top = `${Math.max(4, Math.min(y, innerHeight - menu.offsetHeight - 4))}px`;
  menu.querySelector<HTMLInputElement>('input:not([disabled])').focus();
}

export function hideColumnMenu(restoreFocus = false) {
  if ($('column-menu').hidden) return;
  $('column-menu').hidden = true;
  if (restoreFocus) ($('models-head').querySelector<HTMLElement>(`[data-sort="${columnMenuOpener}"]`) ?? $('models-head').querySelector<HTMLElement>('[data-sort]'))?.focus();
}

// Library filter bar above the model table (All, On this device, On the network, and Needs attention when > 0).
export function renderModelFilters() {
  const attn = attentionTotal();
  const strip = $('model-filters')?.closest<HTMLElement>('.model-filters');
  if (strip) strip.hidden = attn === 0 && getState().modelFilter !== 'attention';
  const filters: { filter: string; label: string; count: number; alert?: boolean }[] = [
    { filter: 'all', label: 'All', count: modelRows().length },
    { filter: 'local', label: 'On this device', count: modelRows().filter(MODEL_FILTERS.local).length },
    { filter: 'network', label: 'On the network', count: modelRows().filter(MODEL_FILTERS.network).length },
  ];
  if (attn > 0 || getState().modelFilter === 'attention') {
    filters.push({ filter: 'attention', label: '⚠ Needs attention', count: attn, alert: true });
  }
  part('model-filters').html = filters.map(item =>
    `<button type="button" data-filter="${item.filter}" aria-pressed="${item.filter === getState().modelFilter}"${item.alert ? ' data-alert="true"' : ''}>${item.label} <span class="muted">${item.count}</span></button>`).join('');
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountModelTable() {
  update({ modelView: storedModelView() });

  $('models-head').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    if (e.target.closest('#models-col-gear')) {
      const { right, bottom } = e.target.closest('#models-col-gear').getBoundingClientRect();
      return showColumnMenu(right - 180, bottom + 2, 'name');
    }
    const key = e.target.closest<HTMLElement>('[data-sort]')?.dataset.sort;
    if (!key) return;
    const descending = getState().modelView.sort === key ? !getState().modelView.descending : DESCENDING_FIRST_COLUMNS.has(key);
    changeModelView({ sort: key, descending });
  });
  $('models-head').addEventListener('contextmenu', (e: MouseEvent & { target: HTMLElement }) => {
    e.preventDefault();
    showColumnMenu(e.clientX, e.clientY, e.target.closest<HTMLElement>('[data-sort]')?.dataset.sort ?? '');
  });
  // The keyboard's way to the same menu: the context menu key, or Shift+F10.
  $('models-head').addEventListener('keydown', (e: KeyboardEvent & { target: HTMLElement }) => {
    if (e.key !== 'ContextMenu' && !(e.shiftKey && e.key === 'F10')) return;
    e.preventDefault();
    const { left, bottom } = e.target.getBoundingClientRect();
    showColumnMenu(left, bottom, e.target.dataset.sort);
  });
  $('column-menu').addEventListener('change', (e: Event & { target: HTMLInputElement }) => {
    const key = e.target.dataset.column;
    if (!key) return;
    changeModelView({ columns: e.target.checked ? [...getState().modelView.columns, key] : getState().modelView.columns.filter(shown => shown !== key) });
  });
  $('column-menu').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    if (e.target.closest('[data-reset-columns]')) {
      changeModelView({ columns: [...DEFAULT_MODEL_COLUMNS], sort: null, descending: false });
      hideColumnMenu(true);
    }
  });

  $('model-filters').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const filter = e.target.closest<HTMLElement>('[data-filter]')?.dataset.filter;
    if (filter) switchView('models', filter);
  });
}
