// The Models list's columns, sorting, column menu, sharing cells and filters.
import { formatCredits } from '../../shared/economy/money.ts';
import { modelName, titleOf } from '../../shared/models/model-name.ts';
import { shareChoice, shareState } from '../../shared/models/model-status.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { restoredColumns } from '../../shared/ui/model-view.ts';
import { nextSort, numberSort, sortedBy } from '../../shared/ui/table-sort.ts';
import { fmtSize, paramsText, plural } from '../../lib/format.ts';
import { copiesOf, modelRows } from '../../store/selectors.ts';
import { MODEL_VIEW_KEY, storage } from '../../store/storage.ts';
import { getState, update } from '../../store/store.ts';
import { showModelMenu } from '../chat/model-picker.ts';
import { openContextMenu, wireMenuKeys } from '../../components/context-menu.ts';
import { columnMenuHtml, columnsGearCell, headerCells } from '../../components/data-table.ts';
import { badge, tag } from '../../components/badge.ts';
import { percent } from '../../components/download-strip.ts';
import { stateChip } from '../../components/state-chip.ts';
import { titleAttr } from '../../components/tooltip.ts';
import { button } from '../../components/button.ts';
import { disclosureButton } from '../../components/disclosure.ts';
import { $, part } from '../../components/dom.ts';
import { closeFilterPopovers } from './network-filters.ts';
import { fmtSpeed, hidePeerColumnMenu } from '../peers/peers-view.ts';
import { attentionTotal, MODEL_FILTERS, switchView } from '../shell/sidebar.ts';
import { formatOf, licenseName, LOADED_NOTES, loadedOf, quantText, runsOn, statedBy, verifiedCell } from './model-facts.ts';
import { rangeText, rowTransferTag } from './model-pane.ts';
import { renderModels } from './models-view.ts';
import { hideRowMenu } from './row-menu.ts';
import { checkbox } from '../../components/switch.ts';
import { selectHeadCell } from './model-bulk.ts';
import { poolModelDisplayName, swarmDisplayName } from '../gpu-pool/pool-models.ts';
import { poolEntryMetrics, poolSnapshot } from '../gpu-pool/pool-snapshot.ts';
import type { PoolSnapshot } from '../gpu-pool/pool-snapshot.ts';

let cachedPoolView: PoolSnapshot | null = null;
export function setTablePoolSnapshot(view: PoolSnapshot | null) {
  cachedPoolView = view;
}
function splitMetricsOf(row) {
  if (!row?.pool_only || !row.pool_entry) return null;
  const view = cachedPoolView ?? poolSnapshot();
  return poolEntryMetrics(row.pool_entry, view);
}

const sharingRequested = model => model.share_requested || getState().node.groups.some(group => group.shared_models.includes(model.name));

function shareCell(model) {
  if (!model.local) return '<span class="muted">—</span>';
  if (model.seeded_only) {
    if (!model.shareable) return stateChip('Can’t seed', 'kept');
    const seedOn = !model.seeding_disabled;
    const globalOff = !getState().node.settings.share_model_files || !getState().node.settings.seed_models_dir;
    const onTitle = globalOff
      ? 'Global file seeding is off in Settings → Sharing'
      : 'Seed this model to connected peers over encrypted iroh QUIC';
    const onLabel = seedOn && model.seeding_publicly ? 'Seeding' : 'Seed';
    return `<span class="share-seg" data-seed-model="${esc(model.name)}" role="group" aria-label="P2P file seeding for ${esc(model.name)}">
      ${button({ label: 'Off', kind: 'bare', pressed: !seedOn, tip: 'Stop seeding this model', data: { seedMode: 'off' } })}
      ${button({ label: onLabel, kind: 'bare', pressed: seedOn, tip: onTitle, data: { seedMode: 'on', tone: seedOn && !globalOff ? 'ok' : '' } })}
    </span>`;
  }
  const sharing = shareState(model);
  if (sharing.box === null) {
    return stateChip(sharing.text, sharing.tone, { title: sharing.reason || undefined });
  }
  const mode = model.share_requested ? 'public' : sharingRequested(model) ? 'swarms' : 'off';
  const canSwarms = getState().node.groups.length > 0;
  const busy = getState().sharingBusy;
  const swarmsTitle = canSwarms
    ? 'Share only with all your current private swarms'
    : 'Create a private swarm in Swarms to share privately';
  const pending = model.share_requested && !model.shared_publicly;
  const pubTitle = sharing.overridable && !model.public_override
    ? 'License unclear. Click to explicitly allow sharing on the public swarm.'
    : pending ? sharing.reason : 'Offer this model to public peers';
  return `<span class="share-seg" data-share-model="${esc(model.name)}" role="group" aria-label="Sharing for ${esc(model.name)}">
    ${button({ tip: 'Keep this model to yourself', label: 'Off', kind: 'bare', pressed: mode === 'off', disabled: busy, data: { shareMode: 'off' } })}
    ${button({ label: 'Swarms', kind: 'bare', pressed: mode === 'swarms', tip: swarmsTitle, disabled: !canSwarms || busy, data: { shareMode: 'swarms', tone: 'peer' } })}
    ${button({ label: pending ? 'Public pending' : 'Public', kind: 'bare', pressed: mode === 'public', tip: pubTitle, disabled: busy, data: { shareMode: 'public', tone: pending ? 'warn' : 'ok' } })}
  </span>`;
}

// Bulk actions can add eligible copies but must never promote an existing private grant.
export function rowSharing(row) {
  const copies = row.local && !row.seeded_only ? copiesOf(row).filter(copy => shareState(copy).box !== null) : [];
  const requested = copies.filter(sharingRequested).map(copy => copy.name);
  const additions = copies.filter(copy => !copy.share_requested && shareChoice(copy, getState().node.groups).preselected).map(copy => copy.name);
  return { requested, additions, total: copies.length, all: copies.length > 0 && requested.length === copies.length };
}

function shareAllCell(row) {
  if (!row.local) return '';
  const { requested, additions, total, all } = rowSharing(row);
  if (!total) return stateChip('Can’t share', 'kept');
  const text = all ? 'All shared' : requested.length ? `${requested.length} of ${total} shared` : 'Private';
  const tone = row.copies.some(copy => copy.shared) ? 'ok' : '';
  const action = all ? 'Remove all public and private grants' : additions.length ? 'Share eligible copies publicly, keeping private groups unchanged' : 'Expand the listing to change each copy individually';
  const disabled = getState().sharingBusy || (!all && !additions.length);
  return checkbox({ className: 'share', tip: action, ariaLabel: action, checked: all, mixed: Boolean(requested.length && !all), disabled, data: { shareGroup: row.key }, after: stateChip(text, tone, { wide: true }) });
}

// A listing of several copies is named by the repository they declare, as a model is by src/shared/models/model-name.ts.
const listingName = name => ({ ...titleOf(name), full: name, stated: false, served_as: null });
// What a row or a chat target is shown as: a listing by its repository, a model by what it is known to be.
export const shownName = target => (
  target.pool_only
    ? { ...titleOf(poolModelDisplayName(target.pool_repo || target.name)), full: poolModelDisplayName(target.pool_repo || target.name), stated: false, served_as: null }
    : target.listing
      ? listingName(target.listing === true ? target.name : target.listing.name)
      : modelName(target)
);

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

// A row's facts, each where known: parameters, quantization, format and size.
export const modelFacts = row => {
  if (row.pool_only) {
    const m = splitMetricsOf(row);
    return [
      m?.neededGb ? `${m.neededGb} GB est.` : '',
      row.pool_entry ? swarmDisplayName(row.pool_entry.swarm) : '',
      m?.vramText || '',
    ].filter(Boolean);
  }
  return [
    paramsText(Number(commonText(row, copy => copy.parameters))),
    commonText(row, quantText),
    // A file format by its name (GGUF, MLX), as model cards write it.
    commonText(row, formatOf).replace(/^[a-z]+$/, name => name.toUpperCase()),
    fmtSize(row.file_bytes),
  ].filter(Boolean);
};

// The same facts as a second line under the name (shown by Studio only; Classic has them as columns).
export function modelSubline(row) {
  const facts = modelFacts(row);
  return facts.length ? `<span class="model-sub">${esc(facts.join(' · '))}</span>` : '';
}

// The listings of this device's copies that are open, showing a row per copy, by row key.
export const openListings = new Set();

// Where a row runs, as { tone, text }: a listing of several copies here or at its providers.
export function rowRunsOn(row) {
  if (row.pool_only) {
    const entry = row.pool_entry;
    const m = splitMetricsOf(row);
    const label = `Split · ${swarmDisplayName(entry?.swarm)}`;
    return { tone: m?.isRunning || entry?.helping ? 'ok' : 'peer', text: label };
  }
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
  if (row.seeded_only || row.swarm_only || row.pool_only) return `<td class="fit num${part === 'input' ? ' wide' : ''}"><span class="muted">—</span></td>`;
  const range = priceRangeOf(row);
  const text = rangeText(range, part, row.local);
  const title = row.typical_price ? titleAttr(`Peers typically ask ${formatCredits(row.typical_price[part])} Swarm Points per million tokens`) : '';
  return `<td class="fit num${part === 'input' ? ' wide' : ''}"${title}>${row.far_above_typical ? `<span class="steep">${esc(text)}</span>` : esc(text)}</td>`;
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
      if (row.pool_only) {
        const entry = row.pool_entry;
        const machines: string[] = Array.isArray(entry?.warmMachines) ? entry.warmMachines : [];
        const cachedPlaces = [...(entry?.localCached ? ['this device'] : []), ...machines];
        const warmLabel = entry?.localCached && machines.length === 0
          ? 'On disk'
          : !entry?.localCached && machines.length === 1
            ? `On ${machines[0]}`
            : cachedPlaces.length > 0
              ? `Warm · ${cachedPlaces.length} devices`
              : '';
        const warmBadge = warmLabel
          ? ` ${badge(warmLabel, { ok: true, title: `Cached shards ready on: ${cachedPlaces.join(', ')}` })}`
          : '';
        const seekingBadge = entry?.seekingPeers > 0 ? ` ${badge('Seeking GPUs', { title: `${plural(entry.seekingPeers, 'peer')} opened this split and is waiting for more GPUs` })}` : '';
        return `<td class="name" title="${esc(row.pool_repo || row.name)}">${nameHtml(row)} ${tag('Split', { tone: 'peer' })}${warmBadge}${seekingBadge}${modelSubline(row)}</td>`;
      }
      const open = openListings.has(row.key);
      const toggle = row.listing && row.local
        ? disclosureButton({ expanded: open, what: `the copies of ${row.listing.name}`, data: { expand: row.key } }) : '';
      const copiesBadge = row.listing && !row.local ? ` ${tag(`${copiesOf(row).length} copies`)}` : '';
      const splitBadge = row.is_split ? ` ${tag('Split', { tone: 'ok' })}` : '';
      return `<td class="name${child ? ' copy' : ''}" title="${esc(nameText(row))}">${toggle}${nameHtml(row)}${splitBadge}${copiesBadge}${rowTransferTag(row)}${modelSubline(row)}</td>`;
    },
  },
  {
    key: 'runs', label: 'Runs on', head: 'fit', sort: row => rowRunsOn(row).text,
    cell: row => `<td class="fit">${stateChip(rowRunsOn(row).text, rowRunsOn(row).tone)}</td>`,
  },
  {
    key: 'format', label: 'Format', head: 'fit wide', title: 'File format, where known, and bits per weight, read from the model', sort: row => (row.pool_only ? '' : commonText(row, formatOf)),
    cell: row => (row.pool_only ? '<td class="fit wide"><span class="muted">—</span></td>' : `<td class="fit wide"${row.bits_per_weight ? ` title="${esc(row.bits_per_weight)} bits per weight on average"` : ''}>${esc(commonText(row, formatOf)) || '—'}</td>`),
  },
  {
    key: 'quant', label: 'Quant', head: 'fit wide', title: 'How its weights are quantized: read from the model, or as its owner or its providers state it', sort: row => (row.pool_only ? '' : commonText(row, quantText)),
    cell: row => (row.pool_only ? '<td class="fit wide"><span class="muted">—</span></td>' : `<td class="fit wide"${row.quantization_stated ? ' title="As you stated it"' : ''}>${esc(commonText(row, quantText)) || '—'}</td>`),
  },
  {
    key: 'size', label: 'Size', head: 'fit num wide', sort: row => (row.pool_only ? numberSort(splitMetricsOf(row)?.neededGb ? splitMetricsOf(row).neededGb * (1024 ** 3) : null) : numberSort(row.file_bytes)),
    cell: row => {
      if (row.pool_only) {
        const gb = splitMetricsOf(row)?.neededGb || 0;
        return `<td class="fit num wide"${gb ? ' title="Estimated memory needed across GPUs"' : ''}>${gb ? esc(`${gb} GB`) : '—'}</td>`;
      }
      return `<td class="fit num wide"${row.local && !row.listing && !row.file_bytes ? ' title="Size not known: the price suggested for it is a gigabyte&#39;s"' : row.size_stated ? ' title="As you stated it"' : ''}>${esc(fmtSize(row.file_bytes) || '—')}</td>`;
    },
  },
  {
    key: 'verified', label: 'Verified', head: 'fit wide', title: 'Whether the model is known by its exact weights, not only by its name', sort: row => (row.pool_only ? 0 : Number(copiesOf(row).every(copy => copy.verified))),
    cell: row => (row.pool_only ? '<td class="fit wide"><span class="muted">—</span></td>' : `<td class="fit wide">${verifiedCell(row.listing ? { verified: row.copies.every(copy => copy.verified) } : row)}</td>`),
  },
  {
    key: 'peers', label: 'Providers', head: 'fit num wide', title: 'Peers that serve it: any of a listing\'s copies, or this exact model besides you', sort: row => (row.pool_only ? (splitMetricsOf(row)?.gpuCount ?? 0) : (row.listing?.providers ?? row.peers ?? 0)),
    cell: row => (row.pool_only ? `<td class="fit num wide">${esc(plural(splitMetricsOf(row)?.gpuCount ?? 0, 'GPU'))}</td>` : `<td class="fit num wide">${esc((row.listing?.providers ?? row.peers)?.toLocaleString() ?? '')}</td>`),
  },
  {
    key: 'copies', label: 'Copies', head: 'fit num wide', title: 'Files of the same weights, at the precisions they are served in', sort: row => (row.pool_only ? 0 : copiesOf(row).length),
    cell: (row, child) => `<td class="fit num wide">${child || row.pool_only ? '' : esc(copiesOf(row).length)}</td>`,
  },
  {
    key: 'input', label: 'Input / M', head: 'fit num wide', title: 'Swarm Points per million tokens read (used under load)', sort: row => (row.pool_only ? null : priceRangeOf(row).input.min),
    cell: row => priceCell(row, 'input'),
  },
  {
    key: 'output', label: 'Output / M', head: 'fit num', title: 'Swarm Points per million tokens written (used under load)', sort: row => (row.pool_only ? null : priceRangeOf(row).output.min),
    cell: row => priceCell(row, 'output'),
  },
  {
    key: 'speed', label: 'Best speed', head: 'fit num wide', title: 'The fastest any of its providers answered you, in tokens per second', sort: row => (row.pool_only ? numberSort(splitMetricsOf(row)?.speedValue) : numberSort(row.best_tokens_per_second)),
    cell: row => (row.pool_only ? `<td class="fit num wide">${esc(splitMetricsOf(row)?.speedText ?? '—')}</td>` : `<td class="fit num wide">${row.local ? '' : esc(fmtSpeed(row.best_tokens_per_second ?? null))}</td>`),
  },
  {
    key: 'loaded', label: 'Status', head: 'fit wide', title: 'Whether the model is ready in memory or waiting to load', sort: row => {
      if (row.pool_only) return splitMetricsOf(row)?.statusLabel || null;
      if (row.listing) return null;
      if (row.local && getState().attention.models.has(row.model_id)) return 'Needs check';
      const loaded = loadedOf(row);
      if (!loaded.tone) return null;
      return loaded.tone === 'warm' ? (row.local ? 'Ready' : 'Online') : loaded.text;
    },
    cell: row => {
      if (row.pool_only) {
        const m = splitMetricsOf(row);
        if (!m) return '<td class="fit wide muted">—</td>';
        const etaPart = m.timeLeftText !== '—' ? ` <span class="muted mono">${esc(m.timeLeftText)}</span>` : '';
        return `<td class="fit wide" title="${esc(m.vramText)}"><span class="pool-vram-cell"><span class="pool-bar" data-tone="${m.barTone}"><i data-fill="${esc(percent(Math.max(4, m.barPct)))}"></i></span>${stateChip(m.statusLabel, m.statusTone)}${etaPart}</span></td>`;
      }
      if (row.listing) return '<td class="fit wide"></td>';
      if (row.local && getState().attention.models.has(row.model_id)) return `<td class="fit wide">${stateChip('Needs check', 'unverified', { title: getState().attention.models.get(row.model_id) })}</td>`;
      const loaded = loadedOf(row);
      const label = loaded.tone === 'warm' ? (row.local ? 'Ready' : 'Online') : loaded.text;
      return loaded.tone
        ? `<td class="fit wide">${stateChip(label, loaded.tone === 'warm' ? 'ok' : loaded.tone, { title: LOADED_NOTES[loaded.tone] })}</td>`
        : `<td class="fit wide muted" title="${LOADED_NOTES['']}">—</td>`;
    },
  },
  {
    key: 'license', label: 'License', head: 'fit wide', title: 'The license the model declares', sort: row => (row.pool_only ? '' : commonText(row, licenseName)),
    cell: row => (row.pool_only ? '<td class="fit wide"><span class="muted">—</span></td>' : `<td class="fit wide">${esc(commonText(row, licenseName)) || '<span class="muted">unknown</span>'}</td>`),
  },
  {
    key: 'sharing', label: 'Sharing', head: 'fit', title: 'Whether peers may use the model. Models are private until you share them.', sort: row => (!row.local || row.pool_only ? '' : row.listing ? (row.copies.some(sharingRequested) ? 'Shared' : 'Private') : shareState(row).text),
    cell: row => `<td class="fit">${row.pool_only ? '<span class="muted">—</span>' : row.listing ? shareAllCell(row) : shareCell(row)}</td>`,
  },
];

const DEFAULT_MODEL_COLUMNS = ['name', 'size', 'runs', 'loaded', 'sharing', 'output'];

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

export function sortedModels(models) {
  const column = MODEL_COLUMNS.find(candidate => candidate.key === getState().modelView.sort);
  return sortedBy(models, column, getState().modelView.descending);
}

export function renderModelColumns() {
  part('models-columns').html = selectHeadCell() + headerCells(shownColumns(), getState().modelView) + columnsGearCell('models-col-gear', 'Choose columns', 'column-menu');
}

// The header's menu of columns, opened by a right-click, the gear button, or from the keyboard at `x`, `y` in the
// window. The keyboard goes back to the header it came from when the menu closes; that header is
// found again by its column, since choosing columns draws the header afresh.
let columnMenuOpener = '';
// The opener when the gear opened the menu: the keyboard goes back to the gear.
const GEAR = '\u0000gear';

export function closeAllMenus() {
  showModelMenu(false);
  hideColumnMenu(false);
  hidePeerColumnMenu(false);
  hideRowMenu(false);
  closeFilterPopovers();
}

function showColumnMenu(x, y, column) {
  closeAllMenus();
  columnMenuOpener = column;
  openContextMenu($('column-menu'), columnMenuHtml(MODEL_COLUMNS, shownColumns(), 'column', 'data-reset-columns'), x, y);
  $('models-col-gear')?.setAttribute('aria-expanded', 'true');
}

export function hideColumnMenu(restoreFocus = false) {
  if ($('column-menu').hidden) return;
  $('column-menu').hidden = true;
  $('models-col-gear')?.setAttribute('aria-expanded', 'false');
  if (restoreFocus && columnMenuOpener === GEAR) $('models-col-gear')?.focus();
  else if (restoreFocus) ($('models-head').querySelector<HTMLElement>(`[data-sort="${columnMenuOpener}"]`) ?? $('models-head').querySelector<HTMLElement>('[data-sort]'))?.focus();
}

// Library filter bar above the model table (All, On this device, On the network, and Needs attention when > 0).
export function renderModelFilters() {
  const attn = attentionTotal();
  const strip = $('model-filters')?.closest<HTMLElement>('.model-filters');
  // Classic shows the filters only while something needs attention (views/models.css); Studio always, in its section list.
  if (strip) strip.dataset.quiet = String(attn === 0 && getState().modelFilter !== 'attention');
  const filters: { filter: string; label: string; tip: string; count: number; alert?: boolean }[] = [
    { filter: 'all', label: 'All', tip: 'Show every model, here and on the network', count: modelRows().length },
    { filter: 'local', label: 'On this device', tip: 'Show only the models this device serves', count: modelRows().filter(MODEL_FILTERS.local).length },
    { filter: 'network', label: 'On the network', tip: 'Show only the models peers serve', count: modelRows().filter(MODEL_FILTERS.network).length },
    { filter: 'split', label: 'Split across GPUs', tip: 'Show models split across multiple GPUs', count: modelRows().filter(MODEL_FILTERS.split).length },
  ];
  if (attn > 0 || getState().modelFilter === 'attention') {
    filters.push({ filter: 'attention', label: 'Needs attention', tip: 'Show the models that need you to do something', count: attn, alert: true });
  }
  part('model-filters').html = filters.map(item =>
    button({ tip: item.tip, label: item.label, after: ` <span class="muted">${esc(item.count)}</span>`, kind: 'bare', pressed: item.filter === getState().modelFilter, data: { filter: item.filter, alert: item.alert ? 'true' : null } })).join('');
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountModelTable() {
  update({ modelView: storedModelView() });

  $('models-head').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    if (e.target.closest('#models-col-gear')) {
      const { right, bottom } = e.target.closest('#models-col-gear').getBoundingClientRect();
      return showColumnMenu(right - 180, bottom + 2, GEAR);
    }
    const key = e.target.closest<HTMLElement>('[data-sort]')?.dataset.sort;
    if (!key) return;
    changeModelView(nextSort(getState().modelView, key));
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
  wireMenuKeys($('column-menu'));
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
