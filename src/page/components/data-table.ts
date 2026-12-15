// Data table: https://www.w3.org/WAI/ARIA/apg/patterns/table/ with sortable headers
// (https://www.w3.org/WAI/ARIA/apg/patterns/table/examples/sortable-table/).
// Every grid in the page sorts the same way: each data column's header is a button that sorts the
// table ascending, then descending, then back to its natural order (`nextSort` in
// src/shared/ui/table-sort.ts), with `aria-sort` on the active header and a line arrow for the
// direction. Action columns (`plain`) stay plain. `sortableTable` draws such a table, its rows
// sorted by the sort the viewer chose for it, kept per table in localStorage (`TABLE_SORTS_KEY`)
// so that it survives the node's state pushes and a reload; `wireTableSorts` is the one delegated
// listener a view root needs for all its tables. Then the gear cell and menu that choose the
// columns to show, and column widths: each header's edge is a vertical separator that a drag, or
// the arrow keys once it has the keyboard, makes wider or narrower, on every table with an id,
// kept per table in localStorage. Looks: styles/components/tables.css.
import { esc } from '../shared/ui/escape-html.ts';
import { nextSort, restoredSort, sortColumn, sortedBy } from '../shared/ui/table-sort.ts';
import { COL_WIDTHS_KEY, storage, TABLE_SORTS_KEY } from '../store/storage.ts';
import { menuCheckbox, menuSeparator } from './context-menu.ts';
import { attrs } from './dom.ts';
import { icon } from './icon.ts';
import { tipAttr } from './tooltip.ts';

export interface TableColumn<Row = any> {
  key: string;
  label: string;
  // What the tooltip and the sort call the column when its label is a sign (`#`).
  name?: string;
  head?: string;
  title?: string;
  always?: boolean;
  // The value the column sorts by, from the row behind it (src/shared/ui/table-sort.ts).
  sort?: (row: Row) => unknown;
  // A column that does not sort: actions and buttons.
  plain?: boolean;
}

export interface SortView {
  sort: string | null;
  descending: boolean;
}

export const sortOrder = (view: SortView, key: string) => (view.sort !== key ? 'none' : view.descending ? 'descending' : 'ascending');

// A sort button's tooltip: "Sort by" the column, then what the column holds, where it says.
export function sortTip(column: Pick<TableColumn, 'title' | 'key' | 'label' | 'name'>) {
  const name = column.name || column.label || column.key;
  return column.title ? `Sort by ${name}. ${column.title}` : `Sort by ${name}`;
}

// The arrow beside a sorted header's label; it is drawn on every sort button, hidden until its
// column sorts, so that a label never moves.
const sortArrow = (order: string) => `<span class="sort__arrow">${icon(order === 'descending' ? 'arrowDown' : 'arrowUp')}</span>`;

// A header cell per column, each a button carrying `attribute` (such as `data-sort`) with its key,
// and `data-sort-table` naming its table when `table` is given. A `plain` column gets a plain cell.
export function headerCells(columns: TableColumn[], view: SortView, attribute = 'data-sort', table?: string) {
  return columns.map(column => {
    if (column.plain) return plainHeaderCells([column]);
    const order = sortOrder(view, column.key);
    return `<th${attrs({ class: column.head || null, 'aria-sort': order })}><button type="button" class="sort"${attrs({ [attribute]: column.key, 'data-sort-table': table })}${tipAttr(sortTip(column))}><span class="sort__label">${esc(column.label)}</span>${sortArrow(order)}</button></th>`;
  }).join('');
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

// Sorts chosen per table, by the table's id. Read when first asked for, not when this module loads.
let tableSorts: Record<string, SortView> | null = null;
const storedSorts = () => {
  if (!tableSorts) {
    const saved = storage.read(TABLE_SORTS_KEY, {});
    tableSorts = saved && typeof saved === 'object' && !Array.isArray(saved) ? saved : {};
  }
  return tableSorts;
};

// The sort the viewer chose for the table `table`, kept only while it names one of `columns` that sorts.
export const tableSort = (table: string, columns: TableColumn[]): SortView =>
  restoredSort(Object.hasOwn(storedSorts(), table) ? storedSorts()[table] : null, columns);

// A press on the header of `key` in `table`: the next step of the cycle, kept.
export function cycleTableSort(table: string, key: string): SortView {
  const sorts = storedSorts();
  const next = nextSort(Object.hasOwn(sorts, table) ? sorts[table] : null, key);
  if (next.sort) sorts[table] = next;
  else delete sorts[table];
  storage.write(TABLE_SORTS_KEY, sorts);
  return next;
}

// The header cells of the table `table`, sortable by every column that is not `plain`.
export const sortableHead = (table: string, columns: TableColumn[]) => headerCells(columns, tableSort(table, columns), 'data-table-sort', table);

// `rows` in the order the viewer chose for the table `table`, else as they came (its natural order).
export function sortedRows<Row>(table: string, columns: TableColumn<NoInfer<Row>>[], rows: Row[]): Row[] {
  const view = tableSort(table, columns);
  return sortedBy(rows, sortColumn(columns, view), view.descending);
}

export interface SortableTableOptions<Row> {
  // The table's id: what its sort and its column widths are kept under. Unique in the page.
  id: string;
  columns: TableColumn<NoInfer<Row>>[];
  rows: Row[];
  // A row's markup, drawn by the view with esc() on every value.
  row: (row: Row) => string;
  className?: string;
}

// A table whose every data column sorts it.
export const sortableTable = <Row>({ id, columns, rows, row, className }: SortableTableOptions<Row>) =>
  dataTable({ id, className, head: sortableHead(id, columns), body: sortedRows(id, columns, rows).map(row).join('') });

// The one listener a view root needs for the sortable tables in it: a press on a header (a click,
// or Enter or Space on its button) steps that table's sort and draws the view again with
// `redraw`, then gives the keyboard back to the header, which the redraw replaced.
export function wireTableSorts(root: HTMLElement, redraw: (table: string) => void) {
  root.addEventListener('click', e => {
    const button = (e.target as HTMLElement).closest<HTMLElement>('[data-table-sort][data-sort-table]');
    if (!button || !root.contains(button)) return;
    const { tableSort: key, sortTable: table } = button.dataset;
    const focused = document.activeElement === button;
    cycleTableSort(table, key);
    redraw(table);
    if (focused) root.querySelector<HTMLElement>(`[data-sort-table="${CSS.escape(table)}"][data-table-sort="${CSS.escape(key)}"]`)?.focus();
  });
}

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

// The key a column's width is kept under: its sort key, else its header's text.
function colKeyOf(th: HTMLTableCellElement, idx: number) {
  const sortEl = th.querySelector<HTMLElement>('[data-table-sort], [data-sort], [data-peer-sort], [data-discover-sort]');
  return sortEl?.dataset.tableSort || sortEl?.dataset.sort || sortEl?.dataset.peerSort || sortEl?.dataset.discoverSort || th.textContent.trim().toLowerCase() || `col-${idx}`;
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

// Gives every table with an id that lacks them its column separators and saved widths.
function decorateTables() {
  for (const table of document.querySelectorAll<HTMLTableElement>('table[id]')) {
    if (headersOf(table).some(th => !th.classList.contains('col-gear') && !th.querySelector('.col-resizer'))) decorateResizableTable(table);
  }
}

// Makes the columns of every table with an id resizable: those of the page now, and every table a
// view draws or redraws later (the panes draw theirs whenever what they show changes).
export function initResizableTables() {
  savedColWidths = storage.read(COL_WIDTHS_KEY, {}) || {};
  decorateTables();
  let queued = false;
  new MutationObserver(() => {
    if (queued) return;
    queued = true;
    queueMicrotask(() => {
      queued = false;
      decorateTables();
    });
  }).observe(document.body, { childList: true, subtree: true });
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
