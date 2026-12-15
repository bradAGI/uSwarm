// Switch: https://www.w3.org/WAI/ARIA/apg/patterns/switch/
// An on/off setting: a checkbox with `role="switch"` inside the row that names it (`.choice`),
// so the whole row is its label and a screen reader says "on" or "off" rather than "checked".
// Looks: styles/components/forms.css (`.choice`).
import { esc } from '../shared/ui/escape-html.ts';
import { attrs, dataAttrs } from './dom.ts';

export interface SwitchOptions {
  // What it turns on, in a few words.
  label: string;
  // What that means, in a sentence, drawn under the label.
  description?: string;
  checked: boolean;
  id?: string;
  disabled?: boolean;
  data?: Record<string, unknown>;
  // A box ticked for some of what it stands for (a listing's copies).
  mixed?: boolean;
}

export const switchControl = ({ label, description, checked, id, disabled, data, mixed }: SwitchOptions) =>
  `<label class="choice"><input type="checkbox" role="switch" class="switch"${attrs({ id, checked, disabled, 'aria-checked': mixed ? 'mixed' : null })}${dataAttrs(data)}><span class="choice-main"><strong>${esc(label)}</strong>${description ? `<span>${esc(description)}</span>` : ''}</span></label>`;

// A plain checkbox row, for a choice among several (the models to share) rather than an on/off setting.
export const checkboxChoice = ({ label, description, checked, id, disabled, data }: SwitchOptions) =>
  `<label class="choice"><input type="checkbox"${attrs({ id, checked, disabled })}${dataAttrs(data)}><span class="choice-main"><strong>${esc(label)}</strong>${description ? `<span>${esc(description)}</span>` : ''}</span></label>`;

// A switch after its words, its description tied to it by `aria-describedby`, in a row of the
// view's own class (the welcome screen's `.welcome-toggle`).
export const trailingSwitch = ({ label, description = '', id, className }: { label: string; description?: string; id: string; className: string }) =>
  `<label${attrs({ class: className, for: id })}><span><strong>${esc(label)}</strong><small${attrs({ id: `${id}-hint` })}>${esc(description)}</small></span><input type="checkbox" role="switch"${attrs({ id, 'aria-describedby': `${id}-hint` })}></label>`;
