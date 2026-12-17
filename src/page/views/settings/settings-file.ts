// Settings › General › Settings file: export the settings as JSON (src/shared/ui/settings-file.ts:
// never engine keys or paired machines), import a file, or reset to the defaults. An import or a
// reset first shows every setting it would change and asks; the node then checks the change as it
// checks any other (PUT /api/settings). Identity, ledger, groups and API keys are files of their
// own, which none of these touch.
import { changedValueText, readSettingsFile, resetSettings, settingsChanges, settingsFile } from '../../shared/ui/settings-file.ts';
import { fetchDefaultSettings } from '../../node-api/client.ts';
import { saveSettings } from '../../store/actions/settings.ts';
import { getState } from '../../store/store.ts';
import { saveFile } from '../../lib/save-file.ts';
import { plural } from '../../lib/format.ts';
import { confirmDialog } from '../../components/confirm-dialog.ts';
import { $ } from '../../components/dom.ts';
import { clearRefusal, explainRefusal, fillSettings, showSettingsStatus } from './settings-form.ts';

// The most changes the question names in its message; every one is in its details.
const NAMED_CHANGES = 6;

// A setting as its label in Settings names it, else by its own name.
function labelOf(key: string) {
  const field = $(`s-${key}`) ?? $(`d-${key}`) ?? $(`p-${key}`);
  return (field && document.querySelector(`label[for="${field.id}"]`)?.textContent.trim()) || key;
}

// Asks before applying `next`, naming every change, and applies it. `what` says where it came from.
async function applyAfterAsking(next: Record<string, unknown>, what: string, ignored: string[] = []) {
  const current = getState().node.settings;
  const changes = settingsChanges(current, next);
  const left = ignored.length ? `Left out: ${ignored.join(', ')} (secrets, paired devices, or settings this node does not have).` : '';
  if (!changes.length) {
    showSettingsStatus(`${what} would change nothing.${left ? ` ${left}` : ''}`, 'ok');
    return;
  }
  const names = changes.map(change => labelOf(change.key));
  const named = names.length > NAMED_CHANGES ? `${names.slice(0, NAMED_CHANGES).join(', ')} and ${names.length - NAMED_CHANGES} more` : names.join(', ');
  const go = await confirmDialog({
    title: `${what}: change ${plural(changes.length, 'setting')}?`,
    message: `This changes ${named}.\n\nYour identity, Swarm Points ledger, groups, paired devices and API keys stay as they are.${left ? `\n\n${left}` : ''}`,
    confirmLabel: `Change ${plural(changes.length, 'setting')}`,
    danger: true,
    details: { summary: 'Every change', paragraphs: changes.map(change => `${change.key}: ${changedValueText(change.from)} → ${changedValueText(change.to)}`) },
  });
  if (!go) return;
  try {
    await saveSettings(Object.fromEntries(changes.map(change => [change.key, change.to])));
    fillSettings();
    showSettingsStatus(`${what}: ${plural(changes.length, 'setting')} changed`, 'ok');
  } catch (err) {
    clearRefusal($('settings-form'));
    showSettingsStatus(`Nothing was changed. ${explainRefusal(err)}`, 'err');
  }
}

function exportSettings() {
  const file = settingsFile(getState().node.settings);
  saveFile(`uswarm-settings-${file.exported_at.slice(0, 10)}.json`, `${JSON.stringify(file, null, 2)}\n`);
  showSettingsStatus('Settings exported, without engine keys or paired devices', 'ok');
}

async function importSettings(file: File) {
  try {
    const { settings, ignored } = readSettingsFile(await file.text(), getState().node.settings);
    await applyAfterAsking(settings, 'Import', ignored);
  } catch (err) {
    showSettingsStatus(`${file.name}: ${err.message}`, 'err');
  }
}

async function resetToDefaults() {
  try {
    await applyAfterAsking(resetSettings(await fetchDefaultSettings(), getState().node.settings), 'Reset to defaults');
  } catch (err) {
    showSettingsStatus(err.message, 'err');
  }
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountSettingsFile() {
  $('settings-export').addEventListener('click', exportSettings);
  $('settings-import').addEventListener('click', () => $('settings-import-file').click());
  $('settings-import-file').addEventListener('change', e => {
    const field = e.target as HTMLInputElement;
    const [file] = field.files ?? [];
    field.value = '';
    if (file) importSettings(file);
  });
  $('settings-reset').addEventListener('click', resetToDefaults);
}
