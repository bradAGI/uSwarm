// Form field: a labelled input, after the forms tutorial of the WAI
// (https://www.w3.org/WAI/tutorials/forms/labels/ and /instructions/) as the APG uses it.
// The label names the control with `for`, and a hint under it is tied with `aria-describedby`.
// In the page's settings grid the label sits in the first column and the control in the second.
// Looks: styles/components/forms.css.
import { esc } from '../shared/ui/escape-html.ts';
import { attrs, dataAttrs } from './dom.ts';

export interface InputOptions {
  // An id where a label or a script finds the field; a field found by its `data` needs none.
  id?: string;
  type?: string;
  value?: string | number;
  placeholder?: string;
  inputMode?: string;
  readOnly?: boolean;
  required?: boolean;
  min?: number;
  max?: number;
  step?: number | 'any';
  // Turns off spelling checks and autocomplete, for codes, addresses and keys.
  code?: boolean;
  describedBy?: string;
  ariaLabel?: string;
  maxLength?: number;
  className?: string;
  data?: Record<string, unknown>;
}

export const textInput = ({ id, type = 'text', value, placeholder, inputMode, readOnly, required, min, max, step, code, describedBy, ariaLabel, maxLength, className, data }: InputOptions) =>
  `<input${attrs({ type, id, class: className, value, placeholder, inputmode: inputMode, readonly: readOnly, required, min, max, step, maxlength: maxLength, spellcheck: code ? 'false' : null, autocomplete: code ? 'off' : null, 'aria-describedby': describedBy, 'aria-label': ariaLabel })}${dataAttrs(data)}>`;

export interface SelectOptions {
  id?: string;
  ariaLabel?: string;
  describedBy?: string;
  options: { value: string | number; label: string; selected?: boolean; disabled?: boolean }[];
  data?: Record<string, unknown>;
}

// A native <select> of the given options, every value and label escaped.
export const selectInput = ({ id, ariaLabel, describedBy, options, data }: SelectOptions) =>
  `<select${attrs({ id, 'aria-label': ariaLabel, 'aria-describedby': describedBy })}${dataAttrs(data)}>${options.map(option => `<option${attrs({ value: option.value, selected: option.selected, disabled: option.disabled })}>${esc(option.label)}</option>`).join('')}</select>`;

export interface FormFieldOptions {
  id: string;
  label: string;
  // The control's markup, such as textInput(...); its id must be `id`.
  control: string;
  hint?: string;
}

export const hintId = (id: string) => `${id}-hint`;

export const formField = ({ id, label, control, hint }: FormFieldOptions) =>
  `<label${attrs({ for: id })}>${esc(label)}</label>${control}${hint ? `<p${attrs({ class: 'hint', id: hintId(id) })}>${esc(hint)}</p>` : ''}`;
