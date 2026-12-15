// Badge and tag: a short label beside a name (a count of copies, "you", a group). A badge is a
// filled box, a tag an outlined pill; both are plain text, so their meaning never rests on
// color (https://www.w3.org/WAI/WCAG22/Understanding/use-of-color).
// Looks: styles/components/chips.css (`.badge`, `.tag`, `.chip`).
import { esc } from '../shared/ui/escape-html.ts';
import { attrs, classes } from './dom.ts';

// `html` is markup another component drew (an icon), drawn before the text.
export const badge = (text: string, { ok = false, title, html = '' }: { ok?: boolean; title?: string; html?: string } = {}) =>
  `<span${attrs({ class: classes('badge', ok && 'badge-ok'), title })}>${html}${html && text ? ' ' : ''}${esc(text)}</span>`;

// `html` is markup another component drew (an icon), drawn before the text with a space.
export const tag = (text: string, { tone, title, html }: { tone?: 'ok' | 'err' | 'live' | 'peer'; title?: string; html?: string } = {}) =>
  `<span${attrs({ class: 'tag', 'data-tone': tone, title })}>${html ? `${html} ` : ''}${esc(text)}</span>`;

// `modifier` names a variant in BEM (`format` is `chip chip--format`).
export const chip = (text: string, { tone, title, modifier }: { tone?: 'ok' | 'warn'; title?: string; modifier?: string } = {}) =>
  `<span${attrs({ class: classes('chip', modifier && `chip--${modifier}`), 'data-tone': tone, title })}>${esc(text)}</span>`;
