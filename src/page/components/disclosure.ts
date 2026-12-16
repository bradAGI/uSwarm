// Disclosure (show/hide): https://www.w3.org/WAI/ARIA/apg/patterns/disclosure/
// Two forms: a native <details> block with its summary, and a toggle button that shows or hides
// something else on the page (a listing's copies, a pane), carrying `aria-expanded`.
// Looks: styles/components/forms.css (`.form-disclosure`) and tables.css (`.disclosure`).
import { esc } from '../shared/ui/escape-html.ts';
import { attrs, classes, dataAttrs } from './dom.ts';
import { tipAttr } from './tooltip.ts';

export interface DisclosureOptions {
  summary: string;
  // The hidden part's markup, built with esc() by the caller.
  body: string;
  id?: string;
  open?: boolean;
  // `spaced` keeps a gap above it, as between two blocks of a form.
  spaced?: boolean;
}

export const disclosure = ({ summary, body, id, open, spaced }: DisclosureOptions) =>
  `<details${attrs({ class: classes('form-disclosure', spaced && 'form-disclosure--spaced'), id, open })}><summary class="form-disclosure__summary"${tipAttr('Show or hide the details')}>${esc(summary)}</summary><div class="form-disclosure__body">${body}</div></details>`;

export interface DisclosureButtonOptions {
  expanded: boolean;
  // What it shows or hides, for its accessible name ("the copies of X").
  what: string;
  controls?: string;
  data?: Record<string, unknown>;
}

// A small triangle button: ▸ when closed, ▾ when open (drawn by its stylesheet).
export const disclosureButton = ({ expanded, what, controls, data }: DisclosureButtonOptions) =>
  `<button type="button" class="disclosure"${dataAttrs(data)}${attrs({ 'aria-expanded': String(expanded), 'aria-controls': controls, 'aria-label': `${expanded ? 'Hide' : 'Show'} ${what}` })}${tipAttr(`${expanded ? 'Hide' : 'Show'} ${what}`)}></button>`;
