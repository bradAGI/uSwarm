// Window splitter: https://www.w3.org/WAI/ARIA/apg/patterns/windowsplitter/
// The bar between a view's list and its detail pane: dragged, or moved with the arrow keys, it
// sets the pane's height; a double click or the pane's toggle collapses it. Its height and
// whether it is collapsed are kept per view. On a phone the pane is a sheet over its list
// instead: closed until a row is chosen, then the whole view, its toggle a Back button.
// Looks: styles/components/splitter.css.
import { storage } from '../store/storage.ts';
import { $, setHtml } from './dom.ts';
import { icon } from './icon.ts';

export const MIN_PANE_HEIGHT = 120;
export const PANE_STEP = 24;
// The widths at which a detail pane is a sheet over its list (the phone rules in the stylesheets).
export const PHONE_QUERY = '(max-width: 599px)';
// A tap on these inside a row does its own thing and leaves the sheet closed.
const ROW_CONTROLS = 'button, a, input, select, textarea, label, summary, [role="menuitem"]';

// The pane's height kept between the smallest a pane may be and the view's height less room
// for the list above it.
export function clampPaneHeight(height: number, viewHeight: number) {
  const max = Math.max(160, viewHeight - 160);
  return Math.max(MIN_PANE_HEIGHT, Math.min(max, height));
}

export interface PaneControl {
  toggle(): void;
  expand(): void;
}

// Draggable horizontal splitter + collapse toggle for a view's bottom inspector pane.
export function wirePaneSplitter(splitterId: string, paneId: string, toggleId: string, storageKey: string): PaneControl {
  const splitter = $(splitterId);
  const pane = $(paneId);
  const toggle = $(toggleId);
  const view = pane.parentElement;
  const phone = matchMedia(PHONE_QUERY);
  const saved = storage.read(storageKey, null);
  let savedCollapsed = saved?.collapsed === true;
  let lastHeight = typeof saved?.height === 'number' && saved.height >= MIN_PANE_HEIGHT ? saved.height : null;
  splitter.setAttribute('aria-controls', paneId);
  splitter.setAttribute('aria-valuemin', '0');
  splitter.setAttribute('aria-valuemax', '100');
  const tellValue = () => {
    const share = pane.dataset.collapsed === 'true' || !view?.clientHeight ? 0 : Math.round((pane.offsetHeight / view.clientHeight) * 100);
    splitter.setAttribute('aria-valuenow', String(share));
  };
  const setHeight = (height: number) => {
    pane.style.setProperty('height', `${height}px`);
  };
  if (lastHeight) setHeight(lastHeight);
  // Where the list was scrolled when its sheet opened over it, to go back to.
  let listScroll: [HTMLElement, number][] = [];
  const applyCollapsed = (collapsed: boolean) => {
    const sheet = phone.matches;
    if (sheet && !collapsed && pane.dataset.collapsed !== 'false') listScroll = [view, ...view.querySelectorAll<HTMLElement>('.scroll')].filter(el => !pane.contains(el)).map(el => [el, el.scrollTop]);
    pane.dataset.collapsed = String(collapsed);
    setHtml(toggle, sheet ? `${icon('arrowLeft')}<span>Back</span>` : `${icon(collapsed ? 'chevronUp' : 'chevronDown')}<span>${collapsed ? 'Show' : 'Hide'}</span>`);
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
    if (!collapsed && lastHeight) setHeight(lastHeight);
    tellValue();
  };
  applyCollapsed(phone.matches || savedCollapsed);
  phone.addEventListener('change', () => applyCollapsed(phone.matches || savedCollapsed));
  toggle.addEventListener('click', () => {
    const collapsing = pane.dataset.collapsed !== 'true';
    applyCollapsed(collapsing);
    // A phone's sheet opens and closes with every row: what is kept is the window's pane.
    if (phone.matches) return;
    if (collapsing && pane.offsetHeight >= MIN_PANE_HEIGHT) lastHeight = pane.offsetHeight;
    savedCollapsed = collapsing;
    storage.write(storageKey, { height: lastHeight ?? pane.offsetHeight, collapsed: collapsing });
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
    if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return;
    e.preventDefault();
    const base = pane.dataset.collapsed === 'true' ? (lastHeight ?? 180) : pane.offsetHeight;
    const next = clampPaneHeight(base + (e.key === 'ArrowUp' ? PANE_STEP : -PANE_STEP), pane.parentElement.clientHeight);
    lastHeight = next;
    applyCollapsed(false);
    setHeight(next);
    tellValue();
    storage.write(storageKey, { height: next, collapsed: false });
  });
  splitter.addEventListener('pointerdown', e => {
    e.preventDefault();
    splitter.setPointerCapture(e.pointerId);
    splitter.dataset.dragging = 'true';
    const viewHeight = pane.parentElement.clientHeight;
    const startY = e.clientY;
    const startH = pane.dataset.collapsed === 'true' ? (lastHeight ?? 180) : pane.offsetHeight;
    applyCollapsed(false);
    const onMove = (ev: PointerEvent) => {
      lastHeight = clampPaneHeight(startH + (startY - ev.clientY), viewHeight);
      setHeight(lastHeight);
    };
    const onUp = () => {
      delete splitter.dataset.dragging;
      splitter.removeEventListener('pointermove', onMove);
      splitter.removeEventListener('pointerup', onUp);
      splitter.removeEventListener('pointercancel', onUp);
      tellValue();
      storage.write(storageKey, { height: lastHeight ?? pane.offsetHeight, collapsed: false });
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
