// Alert strip: https://www.w3.org/WAI/ARIA/apg/patterns/alert/
// The strip above a list that tells of a failure (`err`, `role="alert"`: read out at once) or of
// something worth knowing (`info`, `role="status"`: read out when the reader is idle). Each
// message is a state chip (its words carry it, the dot repeats it); `actions` takes buttons
// another component drew. Looks: styles/components/strips.css.
import { part } from './dom.ts';
import { stateChip } from './state-chip.ts';
import type { Tone } from './state-chip.ts';

export type AlertTone = 'err' | 'info';

export const alertRole = (tone: AlertTone) => (tone === 'err' ? 'alert' : 'status');

// One message of a strip.
export const alertMessage = (text: string, tone: Tone = 'err') => stateChip(text, tone);

// A strip's content: its messages, then a gap, then its actions.
export const alertContent = (messages: string[], actions = '') =>
  `${messages.join('')}${actions ? `<span class="spacer"></span>${actions}` : ''}`;

// Shows `html` (alertContent) in the strip `element` with its tone, or hides the strip when empty.
// The strip is redrawn only when what it says changed, so it is read out once.
export function showAlertStrip(element: HTMLElement, html: string, tone: AlertTone = 'err') {
  element.className = `strip ${tone === 'err' ? 'strip-alert' : 'strip-info'}`;
  element.setAttribute('role', alertRole(tone));
  element.hidden = !html;
  part(element.id).html = html;
}
