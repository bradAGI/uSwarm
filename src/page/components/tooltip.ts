// Tooltip: https://www.w3.org/WAI/ARIA/apg/patterns/tooltip/
// A short description of a control, shown while the pointer rests on it or it has the keyboard,
// and tied to it with `aria-describedby` so assistive technology reads it too. A tooltip only
// adds to a control's name: a control whose only label would be its tooltip gets `aria-label`
// (or visible text) as well. `titleAttr` is the plain form, a `title` the browser shows itself,
// for text that only adds detail. Looks: styles/components/tooltip.css.
import { esc } from '../shared/ui/escape-html.ts';
import { attrs } from './dom.ts';

// A `title` attribute, escaped, or nothing when there is no text.
export const titleAttr = (text: unknown) => (text === null || text === undefined || text === '' ? '' : attrs({ title: String(text) }));

// `trigger` (markup another component drew, such as a button) with its tooltip `text`, which
// the trigger names in `aria-describedby="<id>"`.
export const tooltip = ({ trigger, text, id }: { trigger: string; text: string; id: string }) =>
  `<span class="tooltip">${trigger}<span${attrs({ class: 'tooltip__bubble', role: 'tooltip', id })}>${esc(text)}</span></span>`;
