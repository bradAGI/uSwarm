// Empty state: what a list or pane shows when it has nothing to show, and how to get something
// there. Plain text in a paragraph (or a few), so it is read in order with the list it stands in
// for. Looks: styles/components/empty-state.css.
import { esc } from '../shared/ui/escape-html.ts';
import { attrs, classes } from './dom.ts';
import { icon } from './icon.ts';
import type { IconName } from './icon.ts';

export interface EmptyStateOptions {
  // `html` takes markup built with esc() (a <strong>, a button), for a message that needs it.
  html?: string;
  compact?: boolean;
  // Drawn as a block of paragraphs (<div><p>…</p></div>) rather than one paragraph.
  block?: boolean;
  // An icon and a short headline over the words, drawn only by a design that shows them (Studio).
  iconName?: IconName;
  headline?: string;
}

export function emptyState(message: string, { html, compact, block, iconName, headline }: EmptyStateOptions = {}) {
  const lead = (iconName ? `<span class="empty__icon">${icon(iconName)}</span>` : '') + (headline ? `<strong class="empty__headline">${esc(headline)}</strong>` : '');
  const content = lead + (html ?? esc(message));
  const className = classes('empty', compact && 'empty--compact');
  return block ? `<div${attrs({ class: className })}><p>${content}</p></div>` : `<p${attrs({ class: className })}>${content}</p>`;
}
