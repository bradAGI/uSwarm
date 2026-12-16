// Switch: https://www.w3.org/WAI/ARIA/apg/patterns/switch/
// An on/off setting: a checkbox with `role="switch"` inside the row that names it (`.choice`),
// so the whole row is its label and a screen reader says "on" or "off" rather than "checked".
// Looks: styles/components/forms.css (`.choice`).
import { esc } from '../shared/ui/escape-html.ts';
import { attrs, dataAttrs } from './dom.ts';
import { tipAttr } from './tooltip.ts';

export interface SwitchOptions {
  // What it turns on, in a few words.
  label: string;
  // What that means, in a sentence, drawn under the label.
  description?: string;
  // What turning it on or off does, in a few plain words: its tooltip (components/tooltip.ts).
  tip: string;
  checked: boolean;
  id?: string;
  disabled?: boolean;
  data?: Record<string, unknown>;
  // A box ticked for some of what it stands for (a listing's copies).
  mixed?: boolean;
}

export const switchControl = ({ label, description, tip, checked, id, disabled, data, mixed }: SwitchOptions) =>
  `<label class="choice"${tipAttr(tip)}><input type="checkbox" role="switch" class="switch"${attrs({ id, checked, disabled, 'aria-checked': mixed ? 'mixed' : null })}${dataAttrs(data)}><span class="choice-main"><strong>${esc(label)}</strong>${description ? `<span>${esc(description)}</span>` : ''}</span></label>`;

// A plain checkbox row, for a choice among several (the models to share) rather than an on/off setting.
export const checkboxChoice = ({ label, description, tip, checked, id, disabled, data }: SwitchOptions) =>
  `<label class="choice"${tipAttr(tip)}><input type="checkbox"${attrs({ id, checked, disabled })}${dataAttrs(data)}><span class="choice-main"><strong>${esc(label)}</strong>${description ? `<span>${esc(description)}</span>` : ''}</span></label>`;

// A box ticked or not, with its words after it in one label (a filter, a row's choice). `label` is
// text, escaped here; `after` is markup another component drew (a state chip) that follows it.
export interface CheckboxOptions {
  label?: string;
  after?: string;
  tip: string;
  checked: boolean;
  id?: string;
  className?: string;
  ariaLabel?: string;
  disabled?: boolean;
  data?: Record<string, unknown>;
  // Ticked for some of what it stands for.
  mixed?: boolean;
}
export const checkbox = ({ label = '', after = '', tip, checked, id, className, ariaLabel, disabled, data, mixed }: CheckboxOptions) =>
  `<label${attrs({ class: className })}${tipAttr(tip)}><input type="checkbox"${attrs({ id, 'aria-label': ariaLabel, checked, disabled, 'data-mixed': mixed })}${dataAttrs(data)}>${esc(label)}${after}</label>`;

// A switch after its words, its description tied to it by `aria-describedby`, in a row of the
// view's own class (the welcome screen's `.welcome-toggle`).
export const trailingSwitch = ({ label, description = '', tip, id, className }: { label: string; description?: string; tip: string; id: string; className: string }) =>
  `<label${attrs({ class: className, for: id })}${tipAttr(tip)}><span><strong>${esc(label)}</strong><small${attrs({ id: `${id}-hint` })}>${esc(description)}</small></span><input type="checkbox" role="switch"${attrs({ id, 'aria-describedby': `${id}-hint` })}></label>`;
