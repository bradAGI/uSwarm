// Sortable table headers.
import { esc } from '../shared/ui/escape-html.ts';

export function headerCells(columns, view, attr = 'data-sort') {
  return columns.map(column => {
    const order = view.sort !== column.key ? 'none' : view.descending ? 'descending' : 'ascending';
    return `<th class="${column.head ?? ''}" aria-sort="${order}"${column.title ? ` title="${esc(column.title)}"` : ''}><button type="button" class="sort" ${attr}="${esc(column.key)}">${esc(column.label)}</button></th>`;
  }).join('');
}
