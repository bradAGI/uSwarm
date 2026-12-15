// State chip: a status (Ready, Seeding, Failed) shown as a word with a colored dot before it.
// The word carries the status; the dot's color only repeats it, so nothing is told by color
// alone (WCAG 1.4.1, https://www.w3.org/WAI/WCAG22/Understanding/use-of-color). It is a
// `role="status"` only where it changes in place and should be announced (`live`).
// Looks: styles/components/chips.css (`.state`).
import { esc } from '../shared/ui/escape-html.ts';
import { attrs, classes } from './dom.ts';

// The tones a chip takes, by what they mean: ok (working, shared), peer (at a peer), kept (ready
// but kept from peers), unverified (needs a look), err (failed), warm and cold (in memory or not).
export type Tone = '' | 'ok' | 'peer' | 'kept' | 'unverified' | 'err' | 'warm' | 'cold';

export interface StateChipOptions {
  title?: string;
  id?: string;
  wide?: boolean;
  live?: boolean;
}

export const stateChip = (text: string, tone: Tone | string = '', { title, id, wide, live }: StateChipOptions = {}) =>
  `<span${attrs({ class: classes('state', wide && 'wide'), id, 'data-tone': tone, title, role: live ? 'status' : null })}>${esc(text)}</span>`;
