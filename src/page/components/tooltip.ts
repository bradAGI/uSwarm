// Tooltip: https://www.w3.org/WAI/ARIA/apg/patterns/tooltip/
// A short description of a control, shown while the pointer rests on it (after a short delay) or
// at once when it has the keyboard, and hidden again on Escape, blur, a press or the pointer
// leaving. The page has one bubble, `role="tooltip"`, that every control shares: a control says
// what its tooltip reads in `data-tip` (tipAttr), and while the bubble shows for it the control
// names the bubble in `aria-describedby`, so assistive technology reads the text as its
// description. A tooltip only adds to a control's name: it says what the control does, and a
// control whose only label would be its tooltip gets `aria-label` (or visible text) as well.
// The bubble is placed below its control, or above when there is no room below, never over the
// control itself, and kept inside the window. `titleAttr` is the browser's own `title`, kept for
// text that is not a control (a cut-off table cell). A control may also name itself in
// `data-tip-title`, drawn as the bubble's first line where a design shows it (Studio's icon rail).
// Looks: styles/components/tooltip.css.
import { attrs } from './dom.ts';

export const TOOLTIP_ID = 'page-tooltip';
// How long the pointer rests on a control before its tooltip shows.
export const TOOLTIP_DELAY_MS = 450;
// The gap between a control and its bubble, and the least room kept to the window's edges.
const GAP = 6;
const MARGIN = 8;

// A `title` attribute, escaped, or nothing when there is no text.
export const titleAttr = (text: unknown) => (text === null || text === undefined || text === '' ? '' : attrs({ title: String(text) }));

// The attribute that gives a control its tooltip, escaped, or nothing when there is no text.
export const tipAttr = (text: unknown) => (text === null || text === undefined || text === '' ? '' : attrs({ 'data-tip': String(text) }));

interface Box { left: number; top: number; width: number; height: number }

// Where the bubble goes: under the control, or over it when it would pass the window's bottom
// and there is more room above; centred on the control and moved in to stay inside the window.
export function tooltipPlacement(control: Box, bubble: { width: number; height: number }, view: { width: number; height: number }) {
  const below = control.top + control.height + GAP;
  const above = control.top - GAP - bubble.height;
  const fitsBelow = below + bubble.height <= view.height - MARGIN;
  const side: 'below' | 'above' = fitsBelow || above < MARGIN && view.height - below >= control.top ? 'below' : 'above';
  const centred = control.left + control.width / 2 - bubble.width / 2;
  const left = Math.max(MARGIN, Math.min(centred, view.width - MARGIN - bubble.width));
  return { side, left: Math.round(left), top: Math.round(side === 'below' ? below : above) };
}

// `aria-describedby` with the bubble's id added, or taken out, keeping any other ids.
export function describedBy(current: string | null, on: boolean) {
  const ids = (current ?? '').split(/\s+/).filter(id => id && id !== TOOLTIP_ID);
  if (on) ids.push(TOOLTIP_ID);
  return ids.join(' ');
}

// What the tooltip does next, as a pure step: `state` is the control it shows for (`shown`) and
// the one a timer waits on (`waiting`); an event is what happened, and on which control.
export interface TooltipState { shown: unknown; waiting: unknown }
export type TooltipEvent =
  | { type: 'pointerenter' | 'pointerleave' | 'focus' | 'blur' | 'timer'; control: unknown }
  | { type: 'escape' | 'press' | 'scroll' };
export function nextTooltip(state: TooltipState, event: TooltipEvent): TooltipState {
  switch (event.type) {
    case 'pointerenter':
      return event.control === state.shown ? state : { shown: state.shown && null, waiting: event.control };
    case 'timer':
      return event.control === state.waiting ? { shown: event.control, waiting: null } : state;
    case 'focus':
      return { shown: event.control, waiting: null };
    case 'pointerleave':
    case 'blur':
      return { shown: state.shown === event.control ? null : state.shown, waiting: state.waiting === event.control ? null : state.waiting };
    default:
      return { shown: null, waiting: null };
  }
}

// Wires the page's one tooltip: app.ts calls it once.
export function mountTooltips() {
  const bubble = document.createElement('div');
  bubble.id = TOOLTIP_ID;
  bubble.className = 'tooltip-bubble';
  bubble.setAttribute('role', 'tooltip');
  bubble.hidden = true;
  document.body.append(bubble);
  let state: TooltipState = { shown: null, waiting: null };
  let timer = 0;
  let described: HTMLElement | null = null;

  const draw = () => {
    const control = state.shown as HTMLElement | null;
    if (described) {
      const rest = describedBy(described.getAttribute('aria-describedby'), false);
      if (rest) described.setAttribute('aria-describedby', rest);
      else described.removeAttribute('aria-describedby');
      described = null;
    }
    const text = control?.dataset.tip ?? (control as HTMLLabelElement | null)?.control?.getAttribute('data-tip');
    if (!control || !control.isConnected || !text) {
      bubble.hidden = true;
      return;
    }
    const title = control.dataset.tipTitle;
    if (title) {
      const head = document.createElement('span');
      head.className = 'tooltip-bubble__title';
      head.textContent = title;
      bubble.replaceChildren(head, text);
    } else bubble.textContent = text;
    bubble.hidden = false;
    const place = tooltipPlacement(control.getBoundingClientRect(), bubble.getBoundingClientRect(), { width: innerWidth, height: innerHeight });
    bubble.dataset.side = place.side;
    bubble.style.left = `${place.left}px`;
    bubble.style.top = `${place.top}px`;
    // A tip on a label row (a switch, a checkbox) describes the box inside it.
    const owner = control.matches('label') ? control.querySelector<HTMLElement>('input, select, textarea') ?? control : control;
    owner.setAttribute('aria-describedby', describedBy(owner.getAttribute('aria-describedby'), true));
    described = owner;
  };
  const step = (event: TooltipEvent) => {
    const before = state.waiting;
    state = nextTooltip(state, event);
    if (state.waiting !== before) {
      clearTimeout(timer);
      const waiting = state.waiting;
      if (waiting) timer = window.setTimeout(() => step({ type: 'timer', control: waiting }), TOOLTIP_DELAY_MS);
    }
    draw();
  };
  // The control a tooltip is for: one with `data-tip`, or the label around a box that has one.
  const tipped = (target: EventTarget | null) => {
    if (!(target instanceof Element)) return null;
    const own = target.closest<HTMLElement>('[data-tip]');
    if (own) return own;
    const label = target.closest('label');
    return label?.control?.matches('[data-tip]') ? label : null;
  };

  document.addEventListener('pointerover', e => {
    const control = tipped(e.target);
    if (control && e.pointerType !== 'touch') step({ type: 'pointerenter', control });
  });
  document.addEventListener('pointerout', e => {
    const control = tipped(e.target);
    if (control && !control.contains(e.relatedTarget as Node | null)) step({ type: 'pointerleave', control });
  });
  document.addEventListener('focusin', e => {
    const control = tipped(e.target);
    if (control && (e.target as Element).matches(':focus-visible')) step({ type: 'focus', control });
  });
  document.addEventListener('focusout', e => {
    const control = tipped(e.target);
    if (control && !control.contains(e.relatedTarget as Node | null)) step({ type: 'blur', control });
  });
  // Escape hides the tooltip and lets the key go on, so a menu or dialog it sits in closes too.
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && (state.shown || state.waiting)) step({ type: 'escape' }); });
  document.addEventListener('pointerdown', () => { if (state.shown || state.waiting) step({ type: 'press' }); }, true);
  addEventListener('scroll', () => { if (state.shown) step({ type: 'scroll' }); }, true);
  addEventListener('resize', () => { if (state.shown) step({ type: 'scroll' }); });
}
