// Data table: https://www.w3.org/WAI/ARIA/apg/patterns/table/ with sortable headers
// (https://www.w3.org/WAI/ARIA/apg/patterns/table/examples/sortable-table/).
// The header cells of a sortable table (a button per column, `aria-sort` on its cell), the gear cell
// and menu that choose the columns to show, and column widths: each header's edge is a vertical
// separator that a drag, or the arrow keys once it has the keyboard, makes wider or narrower,
// kept per table in localStorage. Looks: styles/components/tables.css.
import { esc } from '../shared/ui/escape-html.ts';
import { COL_WIDTHS_KEY, storage } from '../store/storage.ts';
import { menuCheckbox, menuSeparator } from './context-menu.ts';
import { attrs } from './dom.ts';
import { icon } from './icon.ts';
import { tipAttr } from './tooltip.ts';

export interface TableColumn {
  key: string;
  label: string;
  head?: string;
  title?: string;
  always?: boolean;
}

export interface SortView {
  sort: string | null;
  descending: boolean;
}

export const sortOrder = (view: SortView, key: string) => (view.sort !== key ? 'none' : view.descending ? 'descending' : 'ascending');

// A sort button's tooltip: what the column holds, where it says, and what a press does.
export function sortTip(column: Pick<TableColumn, 'title' | 'key'>, view: SortView) {
  const order = sortOrder(view, column.key) === 'none' ? 'Sort by this column' : 'Reverse the order';
  return column.title ? `${column.title}. ${order}` : order;
}

// A header cell per column, each a button carrying `attribute` (such as `data-sort`) with its key.
export function headerCells(columns: TableColumn[], view: SortView, attribute = 'data-sort') {
  return columns.map(column =>
    `<th${attrs({ class: column.head ?? '', 'aria-sort': sortOrder(view, column.key) })}><button type="button" class="sort"${attrs({ [attribute]: column.key })}${tipAttr(sortTip(column, view))}>${esc(column.label)}</button></th>`).join('');
}

// The header cells of a table that does not sort, each label escaped. `head` is the cell's class.
export const plainHeaderCells = (columns: Pick<TableColumn, 'label' | 'head' | 'title'>[]) =>
  columns.map(column => `<th${attrs({ class: column.head || null })}${tipAttr(column.title)}>${esc(column.label)}</th>`).join('');

export interface DataTableOptions {
  // The header row's cells: plainHeaderCells, or headerCells for one that sorts.
  head: string;
  // The rows, drawn by the view with esc() on every value.
  body: string;
  id?: string;
  className?: string;
}

// A table: its one header row, then its rows.
export const dataTable = ({ head, body, id, className }: DataTableOptions) =>
  `<table${attrs({ id, class: className })}><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;

// The last header cell: the gear button that opens the menu of columns.
// `menu` is the id of the menu it opens, which it says is open in `aria-expanded`.
export const columnsGearCell = (id: string, ariaLabel = 'Choose columns', menu?: string) =>
  `<th class="col-gear"><button type="button"${attrs({ id, 'aria-label': ariaLabel, 'aria-haspopup': 'true', 'aria-expanded': 'false', 'aria-controls': menu })}${tipAttr('Choose which columns this table shows')}>${icon('gear')}</button></th>`;

// The menu of columns: a box per column (those always shown ticked and fixed), then a reset.
export function columnMenuHtml(columns: TableColumn[], shown: TableColumn[], attribute: string, resetAttribute: string) {
  return columns.map(column => menuCheckbox({ label: column.label, tip: column.always ? 'Always shown' : `Show or hide the ${column.label} column`, checked: shown.includes(column), disabled: column.always, data: { [attribute]: column.key }, id: `${attribute}-${column.key}` })).join('')
    + `${menuSeparator()}<button type="button" class="ctx-item" role="menuitem"${attrs({ [resetAttribute]: true })}${tipAttr('Show the columns this table starts with')}>Reset to default columns</button>`;
}

// Column widths.
export const MIN_COLUMN_WIDTH = 44;
export const MAX_COLUMN_WIDTH = 900;
export const COLUMN_STEP = 16;

// A width a drag or a key asked for, kept between the narrowest and widest a column may be.
export const clampColumnWidth = (width: number) => Math.max(MIN_COLUMN_WIDTH, Math.min(MAX_COLUMN_WIDTH, Math.round(width)));

// The width an arrow key gives a column, or null for a key that does not resize.
export function keyedColumnWidth(width: number, key: string, shift = false): number | null {
  const step = shift ? COLUMN_STEP * 3 : COLUMN_STEP;
  if (key === 'ArrowRight') return clampColumnWidth(width + step);
  if (key === 'ArrowLeft') return clampColumnWidth(width - step);
  return null;
}

// Read when the tables are first made resizable, not when this module loads.
let savedColWidths: Record<string, Record<string, number>> = {};

// The key a column's width is kept under: its sort key in the Models, Peers and Get Models lists,
// else its header's text.
function colKeyOf(th: HTMLTableCellElement, idx: number) {
  const sortEl = th.querySelector<HTMLElement>('[data-sort], [data-peer-sort], [data-discover-sort]');
  return sortEl?.dataset.sort || sortEl?.dataset.peerSort || sortEl?.dataset.discoverSort || th.textContent.trim().toLowerCase() || `col-${idx}`;
}

const headersOf = (table: HTMLTableElement) => [...table.querySelectorAll<HTMLTableCellElement>('thead tr:first-child > th')];

function decorateResizableTable(table: HTMLTableElement) {
  if (!table?.id) return;
  const ths = headersOf(table);
  if (!ths.length) return;
  const widths = savedColWidths[table.id] || {};
  let hasCustom = false;
  ths.forEach((th, idx) => {
    if (th.classList.contains('col-gear')) return;
    const key = colKeyOf(th, idx);
    th.dataset.colKey = key;
    if (Number.isFinite(widths[key]) && widths[key] >= MIN_COLUMN_WIDTH) {
      th.style.setProperty('width', `${widths[key]}px`);
      th.style.setProperty('max-width', 'none');
      hasCustom = true;
    }
    if (!th.querySelector('.col-resizer')) {
      const handle = document.createElement('span');
      handle.className = 'col-resizer';
      handle.dataset.tip = 'Drag, or use ← and →, to resize the column; double-click or Delete resets it';
      handle.tabIndex = 0;
      handle.setAttribute('role', 'separator');
      handle.setAttribute('aria-orientation', 'vertical');
      handle.setAttribute('aria-label', `Resize column ${th.textContent.trim() || key}`);
      th.append(handle);
    }
  });
  table.classList.toggle('cols-resized', hasCustom);
  if (!hasCustom) table.style.setProperty('table-layout', '');
}

// Every header gets a width of its own before one changes, so that nothing else jumps.
function freezeWidths(table: HTMLTableElement) {
  for (const col of headersOf(table)) {
    if (col.classList.contains('col-gear') || col.style.width) continue;
    col.style.setProperty('width', `${Math.max(48, Math.round(col.getBoundingClientRect().width))}px`);
    col.style.setProperty('max-width', 'none');
  }
  table.classList.add('cols-resized');
}

function saveWidth(table: HTMLTableElement, key: string, width: number) {
  savedColWidths[table.id] = { ...(savedColWidths[table.id] || {}), [key]: width };
  storage.write(COL_WIDTHS_KEY, savedColWidths);
}

function resetWidth(th: HTMLTableCellElement, table: HTMLTableElement) {
  const key = th.dataset.colKey;
  th.style.setProperty('width', '');
  th.style.setProperty('max-width', '');
  if (savedColWidths[table.id] && key) {
    delete savedColWidths[table.id][key];
    if (!Object.keys(savedColWidths[table.id]).length) {
      delete savedColWidths[table.id];
      table.classList.remove('cols-resized');
      table.style.setProperty('table-layout', '');
    }
    storage.write(COL_WIDTHS_KEY, savedColWidths);
  }
}

// Makes the columns of every table with an id resizable, now and whenever its header is redrawn.
export function initResizableTables() {
  savedColWidths = storage.read(COL_WIDTHS_KEY, {}) || {};
  for (const table of document.querySelectorAll<HTMLTableElement>('table[id]')) {
    decorateResizableTable(table);
    const thead = table.querySelector('thead');
    if (thead) new MutationObserver(() => decorateResizableTable(table)).observe(thead, { childList: true, subtree: true });
  }
  let suppressClickUntil = 0;
  document.addEventListener('click', e => {
    if (Date.now() < suppressClickUntil && (e.target as HTMLElement).closest('th')) {
      e.stopPropagation();
      e.preventDefault();
    }
  }, true);

  document.addEventListener('dblclick', e => {
    const handle = (e.target as HTMLElement).closest<HTMLElement>('.col-resizer');
    const th = handle?.closest('th');
    const table = handle?.closest<HTMLTableElement>('table[id]');
    if (!th || !table) return;
    e.preventDefault();
    e.stopPropagation();
    resetWidth(th, table);
    suppressClickUntil = Date.now() + 250;
  });

  // From the keyboard: ← and → (with Shift, three times as far), Delete or Backspace to reset.
  document.addEventListener('keydown', e => {
    const handle = (e.target as HTMLElement).closest?.<HTMLElement>('.col-resizer');
    const th = handle?.closest('th');
    const table = handle?.closest<HTMLTableElement>('table[id]');
    if (!th || !table) return;
    if (e.key === 'Delete' || e.key === 'Backspace') {
      e.preventDefault();
      resetWidth(th, table);
      return;
    }
    const width = keyedColumnWidth(th.getBoundingClientRect().width, e.key, e.shiftKey);
    if (width === null) return;
    e.preventDefault();
    e.stopPropagation();
    freezeWidths(table);
    th.style.setProperty('width', `${width}px`);
    th.style.setProperty('max-width', 'none');
    saveWidth(table, th.dataset.colKey || colKeyOf(th, headersOf(table).indexOf(th)), width);
  });

  document.addEventListener('pointerdown', e => {
    const handle = (e.target as HTMLElement).closest<HTMLElement>('.col-resizer');
    if (!handle || e.button !== 0) return;
    const th = handle.closest('th');
    const table = handle.closest<HTMLTableElement>('table[id]');
    if (!th || !table) return;
    e.preventDefault();
    e.stopPropagation();
    freezeWidths(table);
    const startX = e.clientX;
    const startW = Math.round(th.getBoundingClientRect().width);
    const key = th.dataset.colKey || colKeyOf(th, headersOf(table).indexOf(th));
    handle.classList.add('dragging');
    document.body.classList.add('col-resizing');
    handle.setPointerCapture?.(e.pointerId);

    const onMove = (ev: PointerEvent) => {
      th.style.setProperty('width', `${clampColumnWidth(startW + (ev.clientX - startX))}px`);
      th.style.setProperty('max-width', 'none');
    };
    const onUp = () => {
      handle.classList.remove('dragging');
      document.body.classList.remove('col-resizing');
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      saveWidth(table, key, Math.round(th.getBoundingClientRect().width));
      suppressClickUntil = Date.now() + 250;
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  });
}
