// Button: https://www.w3.org/WAI/ARIA/apg/patterns/button/
// A native <button> (or a link drawn as one), with the page's kinds and sizes. Every value is
// escaped; `html` takes markup another component built (an icon), never text from data.
// Looks: styles/components/buttons.css.
import { esc } from '../shared/ui/escape-html.ts';
import { attrs, classes, dataAttrs } from './dom.ts';
import { tipAttr } from './tooltip.ts';

// `inline` is the text-like action beside facts and messages (`.chat-action`); `bare` draws no
// button look of its own, for a button another pattern styles by its own class (a segmented
// control's option, a list item, a sidebar link).
export type ButtonKind = 'default' | 'primary' | 'danger' | 'warn' | 'inline' | 'bare';

export interface ButtonOptions {
  label?: string;
  // Markup drawn before the label, such as an icon (components/icon.ts).
  html?: string;
  // Markup drawn after the label, such as the external-link icon of a link out.
  after?: string;
  kind?: ButtonKind;
  small?: boolean;
  type?: 'button' | 'submit';
  id?: string;
  className?: string;
  // What pressing it does, in a few plain words: its tooltip (components/tooltip.ts). Every
  // button has one; it says what happens rather than repeating the label.
  tip: string;
  // The accessible name, where the visible label is not enough.
  ariaLabel?: string;
  disabled?: boolean;
  hidden?: boolean;
  pressed?: boolean;
  expanded?: boolean;
  controls?: string;
  // `data-` attributes, by name in camelCase (`{ rowAct: 'chat' }` is `data-row-act="chat"`).
  data?: Record<string, unknown>;
  // A link drawn as a button.
  href?: string;
  newTab?: boolean;
  // Other attributes, written as they are named.
  attributes?: Record<string, unknown>;
}

const KIND_CLASS: Record<ButtonKind, string> = { default: '', primary: 'btn-primary', danger: 'btn-danger', warn: 'btn-warn', inline: '', bare: '' };

export function buttonClass({ kind = 'default', small = false, className = '' }: Pick<ButtonOptions, 'kind' | 'small' | 'className'> = {}) {
  if (kind === 'bare') return classes(className);
  return kind === 'inline' ? classes('chat-action', className) : classes('btn', small && 'btn-sm', KIND_CLASS[kind], className);
}

export function button(options: ButtonOptions): string {
  const { label = '', html = '', after = '', type = 'button', id, tip, ariaLabel, disabled, hidden, pressed, expanded, controls, data, href, newTab, attributes } = options;
  const common = attrs({ id, class: buttonClass(options) || null, 'aria-label': ariaLabel, hidden }) + tipAttr(tip) + dataAttrs(data) + attrs(attributes);
  const content = `${html}${html && label ? ' ' : ''}${esc(label)}${after}`;
  if (href !== undefined) {
    return `<a${common}${attrs({ href, target: newTab ? '_blank' : null, rel: newTab ? 'noopener noreferrer' : null })}>${content}</a>`;
  }
  return `<button${attrs({ type })}${common}${attrs({ disabled, 'aria-pressed': pressed === undefined ? null : String(pressed), 'aria-expanded': expanded === undefined ? null : String(expanded), 'aria-controls': controls })}>${content}</button>`;
}
