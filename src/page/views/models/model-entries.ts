// Models › details pane: what the owner states about one model in its fields (its size, source,
// quantization and base price), saved as that model's entry in a per-model setting.
import { creditsTyped } from '../../lib/format.ts';
import { saveSettings } from '../../store/actions/settings.ts';
import { getState } from '../../store/store.ts';
import { $ } from '../../components/dom.ts';
import { PRICE_PARTS } from './model-facts.ts';

// Saves one model's entry in a per-model setting from its fields in the details pane: `entry`
// is what the fields say, or undefined when they are empty, which removes the entry.
export async function setPerModel(button, setting, fields, name, entry, invalid?: string) {
  const values = { ...getState().node.settings[setting] };
  if (entry === undefined) delete values[name];
  else values[name] = entry;
  const container = button.closest('dd');
  container?.querySelectorAll('.saved-pill, .inline-err').forEach(el => el.remove());
  button.disabled = true;
  try {
    await saveSettings({ [setting]: values });
    for (const field of fields) { field.removeAttribute('aria-invalid'); delete field.dataset.tip; }
    const freshBtn = $('model-pane').querySelector(`[data-set-${setting === 'model_base_prices' ? 'price' : setting === 'model_sizes' ? 'size' : setting === 'model_sources' ? 'source' : 'quantization'}]`);
    const pill = document.createElement('span');
    pill.className = 'saved-pill';
    pill.textContent = 'Saved';
    freshBtn?.insertAdjacentElement('afterend', pill);
    setTimeout(() => pill.remove(), 2200);
  } catch (err) {
    const message = (err.errors && invalid) || Object.values(err.errors ?? {}).join('; ') || err.message;
    for (const field of fields) {
      field.setAttribute('aria-invalid', 'true');
      field.dataset.tip = message;
    }
    const note = document.createElement('span');
    note.className = 'inline-err';
    note.textContent = message;
    button.closest('.inline')?.insertAdjacentElement('afterend', note);
  } finally {
    button.disabled = false;
  }
}
// The number in a field, or undefined for an empty one. Commas that part thousands ("1,500") are
// read past; any other comma ("1,5") makes it no number, for the node to refuse, never 15.
export function numberIn(field) {
  const text = field.value.trim();
  if (!text) return undefined;
  return Number(/^\d{1,3}(,\d{3})+(\.\d+)?$/.test(text) ? text.replaceAll(',', '') : text);
}

// The price the owner typed for a model, each part in credits per million tokens and read as base
// units: the parts filled in, or undefined when neither is. A part that is no amount of credits is
// sent as typed, for the node to refuse.
export function typedPrice(fields) {
  const parts = PRICE_PARTS.map(([part], i) => [part, fields[i].value.trim()]).filter(([, text]) => text).map(([part, text]) => [part, creditsTyped(text)]);
  return parts.length ? Object.fromEntries(parts) : undefined;
}
