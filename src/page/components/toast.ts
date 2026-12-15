// Status message (toast), after the Alert pattern: https://www.w3.org/WAI/ARIA/apg/patterns/alert/
// A short line that says how an action went ("Saved", "Could not reach the node") in an element
// with `role="status"`, so it is read out without taking the keyboard. Its tone colors it and
// its words say the same. `clearAfter` takes it away after so many milliseconds.
// Looks: styles/components/toast.css (`.status-msg`).
import { esc } from '../shared/ui/escape-html.ts';
import { attrs, classes } from './dom.ts';

export type StatusTone = '' | 'ok' | 'err';

const timers = new WeakMap<HTMLElement, ReturnType<typeof setTimeout>>();

export function showStatus(element: HTMLElement | null, message: string, tone: StatusTone = '', { clearAfter = 0 }: { clearAfter?: number } = {}) {
  if (!element) return;
  clearTimeout(timers.get(element));
  element.textContent = message;
  element.className = classes('status-msg', tone);
  element.hidden = !message;
  if (clearAfter) timers.set(element, setTimeout(() => showStatus(element, '', ''), clearAfter));
}

// A status line drawn as markup, hidden until it has something to say.
export const statusLine = ({ id, tone = 'err', message = '' }: { id?: string; tone?: StatusTone; message?: string }) =>
  `<p${attrs({ class: classes('status-msg', tone), id, role: tone === 'err' ? 'alert' : 'status', hidden: !message })}>${esc(message)}</p>`;
