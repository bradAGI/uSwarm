// Dialog (modal): https://www.w3.org/WAI/ARIA/apg/patterns/dialog-modal/
// One dialog at a time, in `#modal` inside `#modal-backdrop` (index.html). It is labelled by its
// title (`aria-labelledby`), keeps Tab inside itself, closes on Escape or a click outside when it
// may be left unanswered, and gives the keyboard back to where it was. Looks:
// styles/components/dialogs.css.
import { esc } from '../shared/ui/escape-html.ts';
import { $, attrs, setHtml } from './dom.ts';

export const DIALOG_TITLE_ID = 'modal-title';
export const DIALOG_DESCRIPTION_ID = 'modal-description';

export interface DialogOptions {
  title: string;
  // The heading's level: h2 for a dialog of its own, h3 for one that reads as part of a view.
  titleTag?: 'h2' | 'h3';
  // The dialog's markup under its title, built with esc() by the caller.
  body: string;
  // Whether Escape and a click outside close it; a notice that must be answered passes false.
  dismissable?: boolean;
  // `alertdialog` for a question that interrupts (components/confirm-dialog.ts).
  role?: 'dialog' | 'alertdialog';
  // Whether an element with DIALOG_DESCRIPTION_ID in `body` describes the dialog.
  described?: boolean;
  // Called once the dialog closes, however it was closed.
  onClose?: () => void;
}

const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

let dismissable = false;
let opener: HTMLElement | null = null;
let onClosed: (() => void) | null = null;

// The dialog's markup: its title, then its body.
export const dialogHtml = ({ title, titleTag = 'h2', body }: Pick<DialogOptions, 'title' | 'titleTag' | 'body'>) =>
  `<${titleTag}${attrs({ id: DIALOG_TITLE_ID })}>${esc(title)}</${titleTag}>${body}`;

export const isDialogOpen = () => $('modal-backdrop').classList.contains('open');

// Opens the dialog and returns its element, so the caller can wire what it drew.
export function openDialog(options: DialogOptions): HTMLElement {
  if (isDialogOpen()) closeDialog();
  const modal = $('modal');
  opener = document.activeElement as HTMLElement;
  dismissable = options.dismissable ?? true;
  onClosed = options.onClose ?? null;
  modal.setAttribute('role', options.role ?? 'dialog');
  modal.setAttribute('aria-labelledby', DIALOG_TITLE_ID);
  if (options.described) modal.setAttribute('aria-describedby', DIALOG_DESCRIPTION_ID);
  else modal.removeAttribute('aria-describedby');
  setHtml(modal, dialogHtml(options));
  $('modal-backdrop').classList.add('open');
  modal.focus();
  return modal;
}

export function closeDialog() {
  if (!isDialogOpen()) return;
  $('modal-backdrop').classList.remove('open');
  setHtml($('modal'), '');
  const closed = onClosed;
  onClosed = null;
  opener?.focus();
  closed?.();
}

// Where Tab goes from `active` among `focusable`, or null to let the browser move it: the
// first after the last, the last before the first (and before the dialog itself).
export function trappedFocus<T>(focusable: T[], active: T | null, backwards: boolean, container: T): T | null {
  if (!focusable.length) return null;
  const first = focusable[0];
  const last = focusable.at(-1);
  if (backwards && (active === first || active === container)) return last;
  if (!backwards && active === last) return first;
  return null;
}

// Wires the dialog's keyboard and its backdrop once; app.ts calls it through the shell's dialogs.
export function mountDialog() {
  $('modal-backdrop').addEventListener('click', e => {
    if (e.target === $('modal-backdrop') && dismissable) closeDialog();
  });
  $('modal').addEventListener('click', e => {
    if ((e.target as HTMLElement).closest('[data-close]')) closeDialog();
  });
  document.addEventListener('keydown', e => {
    if (!isDialogOpen()) return;
    if (e.key === 'Escape' && dismissable) return closeDialog();
    if (e.key !== 'Tab') return;
    const modal = $('modal');
    const focusable = [...modal.querySelectorAll<HTMLElement>(FOCUSABLE)].filter(el => !el.hidden && !el.closest('[hidden]'));
    const next = trappedFocus(focusable, document.activeElement as HTMLElement, e.shiftKey, modal);
    if (next) {
      e.preventDefault();
      next.focus();
    }
  });
}
