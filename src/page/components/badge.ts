// Badge and tag: a short label beside a name (a count of copies, "you", a group). A badge is a
// filled box, a tag an outlined pill; both are plain text, so their meaning never rests on
// color (https://www.w3.org/WAI/WCAG22/Understanding/use-of-color).
// Looks: styles/components/chips.css (`.badge`, `.tag`, `.chip`).
import { esc } from '../shared/ui/escape-html.ts';
import { attrs, classes } from './dom.ts';

export const badge = (text: string, { ok = false, title }: { ok?: boolean; title?: string } = {}) =>
  `<span${attrs({ class: classes('badge', ok && 'badge-ok'), title })}>${esc(text)}</span>`;

export const tag = (text: string, { tone, title }: { tone?: 'ok' | 'err' | 'live'; title?: string } = {}) =>
  `<span${attrs({ class: 'tag', 'data-tone': tone, title })}>${esc(text)}</span>`;

export const chip = (text: string, { tone, title }: { tone?: 'ok' | 'warn'; title?: string } = {}) =>
  `<span${attrs({ class: 'chip', 'data-tone': tone, title })}>${esc(text)}</span>`;
