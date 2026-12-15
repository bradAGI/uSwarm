// Drag-to-resize column headers across all main tables (persisted in localStorage; double-click to reset).
import { COL_WIDTHS_KEY, storage } from '../../store/storage.ts';

// Drag-to-resize column headers across all main tables (persisted in localStorage; double-click to reset).
const savedColWidths = storage.read(COL_WIDTHS_KEY, {}) || {};

function colKeyOf(th, idx) {
  const sortEl = th.querySelector('[data-sort], [data-peer-sort], [data-discover-sort]');
  return sortEl?.dataset.sort || sortEl?.dataset.peerSort || sortEl?.dataset.discoverSort || th.textContent.trim().toLowerCase() || `col-${idx}`;
}

function decorateResizableTable(table: HTMLTableElement) {
  if (!table?.id) return;
  const ths = [...table.querySelectorAll<HTMLTableCellElement>('thead tr:first-child > th')];
  if (!ths.length) return;
  const widths = savedColWidths[table.id] || {};
  let hasCustom = false;
  ths.forEach((th, idx) => {
    if (th.classList.contains('col-gear')) return;
    const key = colKeyOf(th, idx);
    th.dataset.colKey = key;
    if (Number.isFinite(widths[key]) && widths[key] >= 44) {
      th.style.width = `${widths[key]}px`;
      th.style.maxWidth = 'none';
      hasCustom = true;
    }
    if (!th.querySelector('.col-resizer')) {
      const handle = document.createElement('span');
      handle.className = 'col-resizer';
      handle.title = 'Drag to resize column (double-click to reset)';
      handle.setAttribute('aria-hidden', 'true');
      th.append(handle);
    }
  });
  table.classList.toggle('cols-resized', hasCustom);
  if (!hasCustom) table.style.tableLayout = '';
}

export function initResizableTables() {
  const tables = [...document.querySelectorAll<HTMLTableElement>('table[id]')];
  for (const t of tables) {
    decorateResizableTable(t);
    const thead = t.querySelector('thead');
    if (thead) {
      new MutationObserver(() => decorateResizableTable(t)).observe(thead, { childList: true, subtree: true });
    }
  }
  let suppressClickUntil = 0;
  document.addEventListener('click', e => {
    if (Date.now() < suppressClickUntil && (e.target as HTMLElement).closest<HTMLElement>('th')) {
      e.stopPropagation();
      e.preventDefault();
    }
  }, true);

  document.addEventListener('dblclick', e => {
    const handle = (e.target as HTMLElement).closest<HTMLElement>('.col-resizer');
    if (!handle) return;
    e.preventDefault();
    e.stopPropagation();
    const th = handle.closest('th');
    const table = handle.closest<HTMLTableElement>('table[id]');
    if (!th || !table) return;
    const key = th.dataset.colKey;
    th.style.width = '';
    th.style.maxWidth = '';
    if (savedColWidths[table.id] && key) {
      delete savedColWidths[table.id][key];
      if (!Object.keys(savedColWidths[table.id]).length) {
        delete savedColWidths[table.id];
        table.classList.remove('cols-resized');
        table.style.tableLayout = '';
      }
      storage.write(COL_WIDTHS_KEY, savedColWidths);
    }
    suppressClickUntil = Date.now() + 250;
  });

  document.addEventListener('pointerdown', e => {
    const handle = (e.target as HTMLElement).closest<HTMLElement>('.col-resizer');
    if (!handle || e.button !== 0) return;
    const th = handle.closest('th');
    const table = handle.closest<HTMLTableElement>('table[id]');
    if (!th || !table) return;
    e.preventDefault();
    e.stopPropagation();

    // Freeze current widths on all sibling headers before switching to fixed layout so nothing jumps.
    const ths = [...table.querySelectorAll<HTMLTableCellElement>('thead tr:first-child > th')];
    for (const col of ths) {
      if (col.classList.contains('col-gear')) continue;
      if (!col.style.width) {
        col.style.width = `${Math.max(48, Math.round(col.getBoundingClientRect().width))}px`;
        col.style.maxWidth = 'none';
      }
    }
    table.classList.add('cols-resized');

    const startX = e.clientX;
    const startW = Math.round(th.getBoundingClientRect().width);
    const key = th.dataset.colKey || colKeyOf(th, ths.indexOf(th));
    handle.classList.add('dragging');
    document.body.classList.add('col-resizing');
    handle.setPointerCapture?.(e.pointerId);

    const onMove = ev => {
      const nextW = Math.max(44, Math.min(900, Math.round(startW + (ev.clientX - startX))));
      th.style.width = `${nextW}px`;
      th.style.maxWidth = 'none';
    };
    const onUp = () => {
      handle.classList.remove('dragging');
      document.body.classList.remove('col-resizing');
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      const finalW = Math.round(th.getBoundingClientRect().width);
      savedColWidths[table.id] = { ...(savedColWidths[table.id] || {}), [key]: finalW };
      storage.write(COL_WIDTHS_KEY, savedColWidths);
      suppressClickUntil = Date.now() + 250;
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  });
}
