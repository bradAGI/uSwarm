// Chat: the system-prompt presets under the system prompt, saved in this browser
// (SYSTEM_PRESETS_KEY): apply one to the open conversation, save its prompt as one, delete one.
import { esc } from '../../shared/ui/escape-html.ts';
import { MAX_PRESET_NAME, MAX_PRESETS, storedPresets, withoutPreset, withPreset } from '../../shared/ui/system-presets.ts';
import type { SystemPreset } from '../../shared/ui/system-presets.ts';
import { currentChat, saveChats } from '../../store/conversations.ts';
import { storage, SYSTEM_PRESETS_KEY } from '../../store/storage.ts';
import { button } from '../../components/button.ts';
import { confirmDialog } from '../../components/confirm-dialog.ts';
import { closeDialog, openDialog } from '../../components/dialog.ts';
import { $, part } from '../../components/dom.ts';
import { textInput } from '../../components/form-field.ts';
import { statusLine } from '../../components/toast.ts';
import { renderSystemPrompt } from './messages.ts';

const presets = (): SystemPreset[] => storedPresets(storage.read(SYSTEM_PRESETS_KEY, []));

// The preset list, keeping the one chosen where it is still there; Apply and Delete need one.
export function renderPresets(chosen = ($('chat-preset') as HTMLSelectElement).value) {
  const list = presets();
  const keep = list.some(p => p.name === chosen) ? chosen : '';
  part('chat-preset').html = [`<option value="">${list.length ? 'Choose a preset' : 'No presets yet'}</option>`,
    ...list.map(p => `<option value="${esc(p.name)}"${p.name === keep ? ' selected' : ''}>${esc(p.name)}</option>`)].join('');
  ($('chat-preset') as HTMLSelectElement).value = keep;
  ($('chat-preset') as HTMLSelectElement).disabled = !list.length;
  ($('chat-preset-apply') as HTMLButtonElement).disabled = !keep;
  ($('chat-preset-delete') as HTMLButtonElement).disabled = !keep;
}

function applyPreset() {
  const preset = presets().find(p => p.name === ($('chat-preset') as HTMLSelectElement).value);
  if (!preset) return;
  currentChat().system = preset.text;
  saveChats();
  renderSystemPrompt();
  $('chat-system').focus();
}

// Asks for a name and saves the open conversation's system prompt under it.
function savePreset() {
  const text = currentChat().system;
  if (!text.trim()) {
    $('chat-system').focus();
    return;
  }
  const modal = openDialog({
    title: 'Save system prompt as a preset',
    titleTag: 'h3',
    body: `<form class="prose" novalidate>
        <label for="preset-name">Name</label>
        ${textInput({ id: 'preset-name', value: ($('chat-preset') as HTMLSelectElement).value, maxLength: MAX_PRESET_NAME, describedBy: 'preset-name-hint' })}
        <p class="hint" id="preset-name-hint">Saved in this browser. A preset of the same name is replaced. At most ${esc(MAX_PRESETS)} presets.</p>
        ${statusLine({ id: 'preset-error' })}
        <div class="modal-actions">
          ${button({ tip: 'Close without saving', label: 'Cancel', data: { close: true } })}
          ${button({ tip: 'Save this system prompt under the name', label: 'Save', kind: 'primary', type: 'submit' })}
        </div>
      </form>`,
    onSubmit(form) {
      const name = (form.querySelector('#preset-name') as HTMLInputElement).value;
      const next = withPreset(presets(), name, text);
      const error = form.querySelector<HTMLElement>('#preset-error');
      if (!next) {
        error.textContent = !name.trim() ? 'Give the preset a name.' : presets().length >= MAX_PRESETS ? `There are ${MAX_PRESETS} presets already: delete one first.` : 'That preset cannot be saved.';
        error.hidden = false;
        return;
      }
      if (!storage.write(SYSTEM_PRESETS_KEY, next)) {
        error.textContent = 'This browser\'s storage is full, so the preset was not saved.';
        error.hidden = false;
        return;
      }
      closeDialog();
      renderPresets(name.trim());
    },
  });
  modal.querySelector<HTMLInputElement>('#preset-name').focus();
}

async function deletePreset() {
  const name = ($('chat-preset') as HTMLSelectElement).value;
  if (!name) return;
  const sure = await confirmDialog({ title: 'Delete this preset?', message: `"${name}" is removed from this browser. Conversations that use its text keep it.`, confirmLabel: 'Delete preset', danger: true });
  if (!sure) return;
  storage.write(SYSTEM_PRESETS_KEY, withoutPreset(presets(), name));
  renderPresets('');
}

// Wires the preset controls; composer.ts calls it once.
export function mountPresets() {
  renderPresets('');
  $('chat-preset').addEventListener('change', () => renderPresets());
  $('chat-preset-apply').addEventListener('click', applyPreset);
  $('chat-preset-save').addEventListener('click', savePreset);
  $('chat-preset-delete').addEventListener('click', deletePreset);
  // Another tab may have saved or deleted a preset.
  addEventListener('storage', e => {
    if (e.key === SYSTEM_PRESETS_KEY) renderPresets();
  });
}
