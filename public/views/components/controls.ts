// Keyboard handling for tab lists, and panes resized by dragging a splitter.
import { storage } from '../../store/storage.ts';
import { $ } from './dom.ts';

// Wire arrow-key navigation onto any horizontal ARIA tablist (`role="tablist"`).
export function wireTablistKeys(list, onSelect) {
  list.addEventListener('keydown', e => {
    if (!e.target.matches('[role="tab"]') || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
    e.preventDefault();
    const tabs = [...list.querySelectorAll('[role="tab"]:not([hidden])')];
    const at = tabs.indexOf(e.target);
    const next = { ArrowLeft: tabs.at(at - 1), ArrowRight: tabs[(at + 1) % tabs.length], Home: tabs[0], End: tabs.at(-1) }[e.key];
    if (!next) return;
    onSelect(next);
    next.focus();
  });
}

// Draggable horizontal splitter + collapse toggle for a view's bottom inspector pane.
export function wirePaneSplitter(splitterId, paneId, toggleId, storageKey) {
  const splitter = $(splitterId);
  const pane = $(paneId);
  const toggle = $(toggleId);
  const saved = storage.read(storageKey, null);
  let lastHeight = typeof saved?.height === 'number' && saved.height >= 120 ? saved.height : null;
  if (lastHeight) pane.style.height = `${lastHeight}px`;
  const applyCollapsed = collapsed => {
    pane.dataset.collapsed = String(collapsed);
    toggle.textContent = collapsed ? '▴ Show' : '▾ Hide';
    toggle.setAttribute('aria-expanded', String(!collapsed));
    if (!collapsed && lastHeight) pane.style.height = `${lastHeight}px`;
  };
  applyCollapsed(saved?.collapsed === true);
  toggle.addEventListener('click', () => {
    const collapsing = pane.dataset.collapsed !== 'true';
    if (collapsing && pane.offsetHeight >= 120) lastHeight = pane.offsetHeight;
    applyCollapsed(collapsing);
    storage.write(storageKey, { height: lastHeight ?? pane.offsetHeight, collapsed: collapsing });
  });
  splitter.addEventListener('dblclick', () => toggle.click());
  splitter.addEventListener('keydown', e => {
    if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return;
    e.preventDefault();
    const view = pane.parentElement;
    const maxH = Math.max(160, view.clientHeight - 160);
    const base = pane.dataset.collapsed === 'true' ? (lastHeight ?? 180) : pane.offsetHeight;
    const next = Math.max(120, Math.min(maxH, base + (e.key === 'ArrowUp' ? 24 : -24)));
    lastHeight = next;
    applyCollapsed(false);
    pane.style.height = `${next}px`;
    storage.write(storageKey, { height: next, collapsed: false });
  });
  splitter.addEventListener('pointerdown', e => {
    e.preventDefault();
    splitter.setPointerCapture(e.pointerId);
    splitter.dataset.dragging = 'true';
    const view = pane.parentElement;
    const maxH = Math.max(160, view.clientHeight - 160);
    const startY = e.clientY;
    const startH = pane.dataset.collapsed === 'true' ? (lastHeight ?? 180) : pane.offsetHeight;
    applyCollapsed(false);
    const onMove = ev => {
      const next = Math.max(120, Math.min(maxH, startH + (startY - ev.clientY)));
      lastHeight = next;
      pane.style.height = `${next}px`;
    };
    const onUp = () => {
      delete splitter.dataset.dragging;
      splitter.removeEventListener('pointermove', onMove);
      splitter.removeEventListener('pointerup', onUp);
      splitter.removeEventListener('pointercancel', onUp);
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
