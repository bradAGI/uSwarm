// Context menu, after the Menu and Menu button patterns:
// https://www.w3.org/WAI/ARIA/apg/patterns/menu-button/ and https://www.w3.org/WAI/ARIA/apg/patterns/menubar/
// A floating `.context-menu` (or filter popover) opened at a point of the window: its items, the
// one routine that keeps it inside the window, and arrow-key movement between its items. The
// view keeps what each item does. Looks: styles/components/menus.css.
import { esc } from '../shared/ui/escape-html.ts';
import { attrs, classes, dataAttrs, setHtml } from './dom.ts';
import { tipAttr } from './tooltip.ts';

export interface MenuItemOptions {
  label: string;
  // Markup drawn before the label, such as an icon.
  html?: string;
  // Markup drawn after the label, such as an external-link arrow.
  trailingHtml?: string;
  // The key that does the same from the list, shown at the item's end.
  shortcut?: string;
  tone?: 'primary' | 'danger';
  data?: Record<string, unknown>;
  // A link instead of a button.
  href?: string;
  disabled?: boolean;
  // What choosing it does, in a few plain words: its tooltip (components/tooltip.ts).
  tip: string;
}

export function menuItem({ label, html = '', trailingHtml = '', shortcut, tone, data, href, disabled, tip }: MenuItemOptions) {
  const content = `<span>${html}${html ? ' ' : ''}${esc(label)}${trailingHtml ? ` ${trailingHtml}` : ''}</span>${shortcut ? `<span class="ctx-kbd">${esc(shortcut)}</span>` : ''}`;
  const common = `${attrs({ class: classes('ctx-item', tone), role: 'menuitem' })}${dataAttrs(data)}${tipAttr(tip)}`;
  return href !== undefined
    ? `<a${common}${attrs({ href, target: '_blank', rel: 'noopener noreferrer' })}>${content}</a>`
    : `<button type="button"${common}${attrs({ disabled })}>${content}</button>`;
}

export const menuSeparator = () => '<div class="ctx-sep" role="separator"></div>';

// A ticked or unticked choice in a menu that is a group of checkboxes (the columns to show).
export const menuCheckbox = ({ label, tip, checked, disabled, data, id }: { label: string; tip: string; checked: boolean; disabled?: boolean; data?: Record<string, unknown>; id?: string }) =>
  `<label${tipAttr(tip)}><input type="checkbox" role="menuitemcheckbox"${attrs({ id })}${dataAttrs(data)}${attrs({ checked, disabled, 'aria-label': label })}><span aria-hidden="true">${esc(label)}</span></label>`;

// Where a menu of `size` opened at `point` goes so that all of it stays inside `viewport`, at
// least `margin` from each edge.
export function menuPosition(point: { x: number; y: number }, size: { width: number; height: number }, viewport: { width: number; height: number }, margin = 4) {
  return {
    left: Math.max(margin, Math.min(point.x, viewport.width - size.width - margin)),
    top: Math.max(margin, Math.min(point.y, viewport.height - size.height - margin)),
  };
}

// Shows `menu` with its top-left corner at (x, y), kept inside the window.
export function placeMenu(menu: HTMLElement, x: number, y: number, margin = 4) {
  menu.hidden = false;
  const { left, top } = menuPosition({ x, y }, { width: menu.offsetWidth, height: menu.offsetHeight }, { width: innerWidth, height: innerHeight }, margin);
  menu.style.setProperty('left', `${left}px`);
  menu.style.setProperty('top', `${top}px`);
}

// Draws `html` into `menu`, shows it at (x, y) and puts the keyboard on its first item.
export function openContextMenu(menu: HTMLElement, html: string, x: number, y: number, margin = 4) {
  setHtml(menu, html);
  placeMenu(menu, x, y, margin);
  menu.querySelector<HTMLElement>('[role="menuitem"]:not([disabled]), [role="menuitemcheckbox"]:not([disabled])')?.focus();
}

// Which item the arrow keys, Home and End move to from `at` (-1 when none has the keyboard).
export function nextMenuIndex(at: number, count: number, key: string): number | null {
  if (!count) return null;
  return ({ ArrowDown: (at + 1) % count, ArrowUp: at <= 0 ? count - 1 : at - 1, Home: 0, End: count - 1 })[key] ?? null;
}

// Arrow keys, Home and End move between the menu's items.
export function wireMenuKeys(menu: HTMLElement) {
  menu.addEventListener('keydown', e => {
    const items = [...menu.querySelectorAll<HTMLElement>('[role="menuitem"]:not([disabled]), [role="menuitemcheckbox"]:not([disabled])')];
    const next = nextMenuIndex(items.indexOf(document.activeElement as HTMLElement), items.length, e.key);
    if (next === null) return;
    e.preventDefault();
    items[next].focus();
  });
}
