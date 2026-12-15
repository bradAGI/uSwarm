// Empty state: what a list or pane shows when it has nothing to show, and how to get something
// there. Plain text in a paragraph (or a few), so it is read in order with the list it stands in
// for. Looks: styles/components/empty-state.css.
import { esc } from '../shared/ui/escape-html.ts';
import { attrs, classes } from './dom.ts';

export interface EmptyStateOptions {
  // `html` takes markup built with esc() (a <strong>, a button), for a message that needs it.
  html?: string;
  compact?: boolean;
  // Drawn as a block of paragraphs (<div><p>…</p></div>) rather than one paragraph.
  block?: boolean;
}

export function emptyState(message: string, { html, compact, block }: EmptyStateOptions = {}) {
  const content = html ?? esc(message);
  const className = classes('empty', compact && 'empty--compact');
  return block ? `<div${attrs({ class: className })}><p>${content}</p></div>` : `<p${attrs({ class: className })}>${content}</p>`;
}
