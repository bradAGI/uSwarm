// Window splitter: https://www.w3.org/WAI/ARIA/apg/patterns/windowsplitter/
// The bar between a view's list and its detail pane: dragged, or moved with the arrow keys, it
// sets the pane's size; a double click or the pane's toggle collapses it. The view's stylesheet
// says which way the pane lies, by the custom property `--pane-axis`: `block` (the default) puts
// it under the list and the bar sets its height, `inline` (Studio in a wide window) puts it to
// the right and the bar sets its width. The axis is read again whenever the design or the
// window's width class changes. Its height, its width and whether it is collapsed are kept per
// view, so a height never becomes a width. On a phone the pane is a sheet over its list instead:
// closed until a row is chosen, then the whole view, its toggle a Back button.
// Looks: styles/components/splitter.css (and styles/design/studio-panes.css).
import { storage } from '../store/storage.ts';
import { $, setHtml } from './dom.ts';
import { icon } from './icon.ts';

export const MIN_PANE_HEIGHT = 120;
export const MIN_PANE_WIDTH = 260;
// The room a list keeps beside a pane on its right.
export const MIN_LIST_WIDTH = 320;
export const PANE_STEP = 24;
// The widths at which a detail pane is a sheet over its list (the phone rules in the stylesheets).
export const PHONE_QUERY = '(max-width: 599px)';
// The widths from which a design may lay a pane beside its list (styles/design/studio-panes.css).
export const WIDE_QUERY = '(min-width: 1024px)';
// A tap on these inside a row does its own thing and leaves the sheet closed.
const ROW_CONTROLS = 'button, a, input, select, textarea, label, summary, [role="menuitem"]';

export type PaneAxis = 'block' | 'inline';

// The pane's height kept between the smallest a pane may be and the view's height less room
// for the list above it.
export function clampPaneHeight(height: number, viewHeight: number) {
  const max = Math.max(160, viewHeight - 160);
  return Math.max(MIN_PANE_HEIGHT, Math.min(max, height));
}

// The pane's width kept between the smallest a pane may be and the view's width less room for
// the list beside it.
export function clampPaneWidth(width: number, viewWidth: number) {
  const max = Math.max(MIN_PANE_WIDTH, viewWidth - MIN_LIST_WIDTH);
  return Math.max(MIN_PANE_WIDTH, Math.min(max, width));
}

// The axis a stylesheet's `--pane-axis` names: `inline`, or else `block`.
export const paneAxisOf = (value: unknown): PaneAxis => (typeof value === 'string' && value.trim() === 'inline' ? 'inline' : 'block');

export interface KeptPane {
  height: number | null;
  width: number | null;
  collapsed: boolean;
}

// What was kept of a pane, each size only if it is one a pane may have.
export function keptPane(saved: unknown): KeptPane {
  const kept = saved && typeof saved === 'object' ? saved as Record<string, unknown> : {};
  const size = (value: unknown, least: number) => (typeof value === 'number' && Number.isFinite(value) && value >= least ? value : null);
  return { height: size(kept.height, MIN_PANE_HEIGHT), width: size(kept.width, MIN_PANE_WIDTH), collapsed: kept.collapsed === true };
}

// What is stored for a pane: the sizes it has, and whether it is collapsed.
export function paneRecord(height: number | null, width: number | null, collapsed: boolean) {
  return { ...(height ? { height } : {}), ...(width ? { width } : {}), collapsed };
}

export interface PaneControl {
  toggle(): void;
  expand(): void;
}

// Draggable splitter + collapse toggle for a view's detail pane, under its list or beside it.
export function wirePaneSplitter(splitterId: string, paneId: string, toggleId: string, storageKey: string): PaneControl {
  const splitter = $(splitterId);
  const pane = $(paneId);
  const toggle = $(toggleId);
  const view = pane.parentElement;
  const phone = matchMedia(PHONE_QUERY);
  const wide = matchMedia(WIDE_QUERY);
  const kept = keptPane(storage.read(storageKey, null));
  let savedCollapsed = kept.collapsed;
  let lastHeight = kept.height;
  let lastWidth = kept.width;
  const readAxis = () => paneAxisOf(getComputedStyle(view).getPropertyValue('--pane-axis'));
  let axis = readAxis();
  const inline = () => axis === 'inline';
  // The room the list and the pane share across: the view's width, or, where a design lays the
  // view's children straight into the window's grid (it then has no box of its own), from the
  // list's left edge to the pane's right edge.
  const viewWidth = () => view.clientWidth || Math.round(pane.getBoundingClientRect().right - (view.querySelector<HTMLElement>(':scope > .scroll')?.getBoundingClientRect().left ?? 0));
  const collapsedNow = () => pane.dataset.collapsed === 'true';
  const save = (collapsed: boolean) => storage.write(storageKey, paneRecord(lastHeight, lastWidth, collapsed));
  splitter.setAttribute('aria-controls', paneId);
  splitter.setAttribute('aria-valuemin', '0');
  splitter.setAttribute('aria-valuemax', '100');
  const tellValue = () => {
    const whole = inline() ? viewWidth() : view?.clientHeight;
    const share = collapsedNow() || !whole ? 0 : Math.round(((inline() ? pane.offsetWidth : pane.offsetHeight) / whole) * 100);
    splitter.setAttribute('aria-valuenow', String(share));
  };
  const setHeight = (height: number) => {
    pane.style.setProperty('height', `${height}px`);
  };
  const setWidth = (width: number) => {
    pane.style.setProperty('width', `${width}px`);
  };
  // The pane's kept size along its axis, and none along the other. A collapsed pane beside its
  // list takes only its toggle's width.
  const applySize = () => {
    if (inline()) {
      pane.style.removeProperty('height');
      if (lastWidth && !collapsedNow()) setWidth(lastWidth);
      else pane.style.removeProperty('width');
    } else {
      pane.style.removeProperty('width');
      if (lastHeight) setHeight(lastHeight);
    }
  };
  const tellAxis = () => splitter.setAttribute('aria-orientation', inline() ? 'vertical' : 'horizontal');
  tellAxis();
  applySize();
  // Where the list was scrolled when its sheet opened over it, to go back to.
  let listScroll: [HTMLElement, number][] = [];
  const applyCollapsed = (collapsed: boolean) => {
    const sheet = phone.matches;
    if (sheet && !collapsed && pane.dataset.collapsed !== 'false') listScroll = [view, ...view.querySelectorAll<HTMLElement>('.scroll')].filter(el => !pane.contains(el)).map(el => [el, el.scrollTop]);
    pane.dataset.collapsed = String(collapsed);
    const shut = inline() ? 'chevronLeft' : 'chevronUp';
    const open = inline() ? 'chevronRight' : 'chevronDown';
    setHtml(toggle, sheet ? `${icon('arrowLeft')}<span>Back</span>` : `${icon(collapsed ? shut : open)}<span>${collapsed ? 'Show' : 'Hide'}</span>`);
    toggle.dataset.tip = sheet ? 'Back to the list' : collapsed ? 'Show the details pane' : 'Hide the details pane';
    toggle.setAttribute('aria-expanded', String(!collapsed));
    if (sheet && collapsed) {
      for (const [el, top] of listScroll) el.scrollTop = top;
      listScroll = [];
    }
    if (sheet && !collapsed) {
      for (const el of pane.querySelectorAll<HTMLElement>('.scroll')) el.scrollTop = 0;
      requestAnimationFrame(() => pane.querySelector('[role="tab"][aria-selected="true"]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' }));
    }
    // The toggle shows and hides the pane's content; its tabs stay.
    toggle.setAttribute('aria-controls', pane.querySelector<HTMLElement>('.scroll[id]:not([hidden])')?.id ?? paneId);
    if (inline()) applySize();
    else if (!collapsed && lastHeight) setHeight(lastHeight);
    tellValue();
  };
  applyCollapsed(phone.matches || savedCollapsed);
  // The design or the window's width changed: the pane may now lie the other way.
  const reconsider = () => {
    const next = readAxis();
    if (next !== axis) {
      axis = next;
      tellAxis();
      applySize();
    }
    applyCollapsed(phone.matches || savedCollapsed);
  };
  phone.addEventListener('change', reconsider);
  wide.addEventListener('change', reconsider);
  new MutationObserver(reconsider).observe(document.documentElement, { attributes: true, attributeFilter: ['data-design'] });
  toggle.addEventListener('click', () => {
    const collapsing = !collapsedNow();
    if (collapsing && !phone.matches) {
      if (inline() && pane.offsetWidth >= MIN_PANE_WIDTH) lastWidth = pane.offsetWidth;
      if (!inline() && pane.offsetHeight >= MIN_PANE_HEIGHT) lastHeight = pane.offsetHeight;
    }
    applyCollapsed(collapsing);
    // A phone's sheet opens and closes with every row: what is kept is the window's pane.
    if (phone.matches) return;
    savedCollapsed = collapsing;
    storage.write(storageKey, paneRecord(inline() ? lastHeight : (lastHeight ?? pane.offsetHeight), lastWidth, collapsing));
  });
  // On a phone, choosing a row opens its details over the list, and Escape goes back.
  view.addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    if (!phone.matches || pane.dataset.collapsed !== 'true' || pane.contains(e.target)) return;
    if (!e.target.closest('tbody tr') || e.target.closest(ROW_CONTROLS)) return;
    requestAnimationFrame(() => {
      if ([...view.querySelectorAll('tbody tr[aria-selected="true"]')].some(row => !pane.contains(row))) applyCollapsed(false);
    });
  });
  pane.addEventListener('keydown', e => {
    if (e.key !== 'Escape' || !phone.matches || pane.dataset.collapsed === 'true' || e.defaultPrevented) return;
    if ((e.target as HTMLElement).closest('[role="menu"], dialog')) return;
    applyCollapsed(true);
    toggle.focus();
  });
  splitter.addEventListener('dblclick', () => toggle.click());
  splitter.addEventListener('keydown', e => {
    if (e.key === 'Enter') {
      e.preventDefault();
      toggle.click();
      return;
    }
    // A bar under the list moves up and down; one beside it, left and right (left widens the pane).
    const grow = inline() ? 'ArrowLeft' : 'ArrowUp';
    const shrink = inline() ? 'ArrowRight' : 'ArrowDown';
    if (e.key !== grow && e.key !== shrink) return;
    e.preventDefault();
    const step = e.key === grow ? PANE_STEP : -PANE_STEP;
    if (inline()) {
      const base = collapsedNow() ? (lastWidth ?? 360) : pane.offsetWidth;
      lastWidth = clampPaneWidth(base + step, viewWidth());
    } else {
      const base = collapsedNow() ? (lastHeight ?? 180) : pane.offsetHeight;
      lastHeight = clampPaneHeight(base + step, view.clientHeight);
    }
    savedCollapsed = false;
    applyCollapsed(false);
    applySize();
    tellValue();
    save(false);
  });
  splitter.addEventListener('pointerdown', e => {
    e.preventDefault();
    splitter.setPointerCapture(e.pointerId);
    splitter.dataset.dragging = 'true';
    const across = inline();
    const viewSize = across ? viewWidth() : view.clientHeight;
    const start = across ? e.clientX : e.clientY;
    const startSize = collapsedNow() ? ((across ? lastWidth : lastHeight) ?? (across ? 360 : 180)) : (across ? pane.offsetWidth : pane.offsetHeight);
    savedCollapsed = false;
    applyCollapsed(false);
    const onMove = (ev: PointerEvent) => {
      if (across) {
        lastWidth = clampPaneWidth(startSize + (start - ev.clientX), viewSize);
        setWidth(lastWidth);
      } else {
        lastHeight = clampPaneHeight(startSize + (start - ev.clientY), viewSize);
        setHeight(lastHeight);
      }
    };
    const onUp = () => {
      delete splitter.dataset.dragging;
      splitter.removeEventListener('pointermove', onMove);
      splitter.removeEventListener('pointerup', onUp);
      splitter.removeEventListener('pointercancel', onUp);
      tellValue();
      save(false);
    };
    splitter.addEventListener('pointermove', onMove);
    splitter.addEventListener('pointerup', onUp);
    splitter.addEventListener('pointercancel', onUp);
  });
  return {
    toggle: () => toggle.click(),
    expand: () => {
      if (pane.dataset.collapsed === 'true') toggle.click();
    },
  };
}

// An edge splitter: the bar at the right edge of a side panel, dragged or moved with the arrow
// keys (Home and End for its narrowest and widest), sizing the panel through a custom property on
// `target`; a double click goes back to the default width. The width is kept under `storageKey`.
// Dragged well below its narrowest, the panel folds (`onFold`). Window splitter pattern, vertical.
export const PANEL_STEP = 16;
// How far under its narrowest a drag goes before the panel folds instead.
export const FOLD_DRAG = 48;

// A width kept between `min` and `max` (and never under `min`, however small `max` is).
export function clampPanelWidth(width: number, min: number, max: number) {
  return Math.round(Math.max(min, Math.min(Math.max(min, max), width)));
}

// A kept width as a width the panel may have now, or null for none (the default).
export function keptPanelWidth(saved: unknown, min: number, max: number): number | null {
  return typeof saved === 'number' && Number.isFinite(saved) ? clampPanelWidth(saved, min, max) : null;
}

export interface EdgeSplitterOptions {
  handle: HTMLElement;
  // Where the width is set, and the custom property that carries it (`--panel-width`).
  target: HTMLElement;
  property: string;
  storageKey: string;
  min: number;
  // The widest the panel may be now, given the room the rest of the window needs.
  max: () => number;
  // The width the panel has with nothing kept.
  defaultWidth: () => number;
  // Called when a drag goes well under the narrowest width.
  onFold?: () => void;
}

export interface EdgeSplitterControl {
  // Sizes the panel again for the window as it is now (after a resize).
  refresh(): void;
}

export function wireEdgeSplitter({ handle, target, property, storageKey, min, max, defaultWidth, onFold }: EdgeSplitterOptions): EdgeSplitterControl {
  let kept = keptPanelWidth(storage.read(storageKey, null), min, max());
  const width = () => kept ?? clampPanelWidth(defaultWidth(), min, max());
  const tell = () => {
    handle.setAttribute('aria-valuemin', String(min));
    handle.setAttribute('aria-valuemax', String(Math.max(min, Math.round(max()))));
    handle.setAttribute('aria-valuenow', String(width()));
  };
  const apply = () => {
    if (kept === null) target.style.removeProperty(property);
    else target.style.setProperty(property, `${kept}px`);
    tell();
  };
  const keep = (next: number | null) => {
    kept = next === null ? null : clampPanelWidth(next, min, max());
    if (kept === null) storage.remove(storageKey);
    else storage.write(storageKey, kept);
    apply();
  };
  handle.setAttribute('role', 'separator');
  handle.setAttribute('aria-orientation', 'vertical');
  handle.addEventListener('dblclick', () => keep(null));
  handle.addEventListener('keydown', e => {
    const steps: Record<string, () => number> = {
      ArrowLeft: () => width() - PANEL_STEP,
      ArrowRight: () => width() + PANEL_STEP,
      Home: () => min,
      End: () => max(),
    };
    if (e.key === 'Enter') {
      e.preventDefault();
      keep(null);
      return;
    }
    if (!steps[e.key]) return;
    e.preventDefault();
    keep(steps[e.key]());
  });
  handle.addEventListener('pointerdown', e => {
    e.preventDefault();
    handle.setPointerCapture(e.pointerId);
    handle.dataset.dragging = 'true';
    const startX = e.clientX;
    const startWidth = width();
    let raw = startWidth;
    const onMove = (ev: PointerEvent) => {
      raw = startWidth + (ev.clientX - startX);
      kept = clampPanelWidth(raw, min, max());
      apply();
    };
    const onUp = () => {
      delete handle.dataset.dragging;
      handle.removeEventListener('pointermove', onMove);
      handle.removeEventListener('pointerup', onUp);
      handle.removeEventListener('pointercancel', onUp);
      if (onFold && raw < min - FOLD_DRAG && raw !== startWidth) {
        keep(startWidth);
        onFold();
        return;
      }
      keep(kept);
    };
    handle.addEventListener('pointermove', onMove);
    handle.addEventListener('pointerup', onUp);
    handle.addEventListener('pointercancel', onUp);
  });
  apply();
  return {
    refresh: () => {
      if (kept !== null) kept = clampPanelWidth(kept, min, max());
      apply();
    },
  };
}
