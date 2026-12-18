// Settings: its sections, the fields of the settings form, and saving them.
import { saveSettings } from '../../store/actions/settings.ts';
import { getState, update } from '../../store/store.ts';
import { setFolderPill } from '../gpu-pool/pool-models.ts';
import { selectTab, wireVerticalTablistKeys } from '../../components/tabs.ts';
import { $ } from '../../components/dom.ts';
import { currentDesign, onDesignChange } from '../shell/design.ts';
import { renderNav, renderViewHeader, switchView } from '../shell/sidebar.ts';
import { renderEngineChoices, renderSettingsPoolStatus } from './engines.ts';
import { wireTableSorts } from '../../components/data-table.ts';
import { AS_CREDITS, AS_LINES, AS_NUMBER, AS_SOME_CREDITS, AS_TEXT } from './setting-readers.ts';
import { isSearchingSettings } from './settings-search.ts';

// A field of the settings form that holds a setting's text.
type SettingInput = HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement;

// How a setting is shown in its field and read back from it (setting-readers.ts).
interface SettingField {
  show(value: any): any;
  read(text: string): any;
  invalid?: string;
}

// How each setting is shown in its field and read back from it, and, where the node's own
// reason would not fit the field as shown, what the owner is told when the node refuses it.
const SETTING_FIELDS: Record<string, SettingField> = {
  nickname: AS_TEXT,
  models_dir: AS_TEXT,
  moderation_model: AS_TEXT,
  pipeline_backend: AS_TEXT,
  nostr_relays: AS_LINES,
  dht_bootstrap: AS_LINES,
  iroh_relays: AS_LINES,
  newcomer_credit: AS_SOME_CREDITS,
  receipt_credit_cap: AS_CREDITS,
  newcomer_credit_budget: { ...AS_CREDITS, invalid: 'Enter an amount of Swarm Points, no less than the starter allowance for a new peer' },
  max_tokens: AS_NUMBER,
  max_concurrent: AS_NUMBER,
  price_floor: AS_NUMBER,
  price_ceiling: AS_NUMBER,
  max_price: AS_NUMBER,
  price_cap_per_million: AS_SOME_CREDITS,
  spot_check_every: AS_NUMBER,
  spot_checks_per_minute: AS_NUMBER,
  // The built-in llama-server's context window and GPU layers: empty for llama-server's own choice (0 and -1).
  managed_ctx_size: { show: value => (value > 0 ? String(value) : ''), read: text => (text.trim() ? Number(text) : 0) },
  managed_gpu_layers: { show: value => (value >= 0 ? String(value) : ''), read: text => (text.trim() ? Number(text) : -1) },
};

// The field that shows a setting, wherever it is on the page.
const fieldOf = key => $(`s-${key}`) ?? $(`d-${key}`) ?? $(`p-${key}`);
// A field whose label reads on into a unit beside it (two read "Never pay more than") is named with that unit.
export function nameOf(key) {
  const field = fieldOf(key);
  if (!field) return key;
  const label = document.querySelector(`label[for="${field.id}"]`)?.textContent ?? key;
  const unit = $(field.getAttribute('aria-describedby'))?.textContent;
  return unit ? `${label} ${unit}` : label;
}
const SETTING_NAME = /\b[a-z]+(?:_[a-z]+)+\b/g;

// A refusal from the node in the owner's terms: every refused field is marked and named by
// its label, as is any setting a reason mentions. `overrides` replaces a reason by setting.
export function explainRefusal(err, overrides = {}) {
  const errors = err.errors ?? {};
  for (const key of Object.keys(errors)) fieldOf(key)?.setAttribute('aria-invalid', 'true');
  const named = reason => reason.replace(SETTING_NAME, key => (fieldOf(key) ? `"${nameOf(key)}"` : key));
  return Object.entries(errors).map(([key, reason]) => `${nameOf(key)}: ${overrides[key] ?? named(reason)}`).join('; ') || err.message;
}

export const clearRefusal = form => {
  for (const field of form.querySelectorAll('[aria-invalid]')) field.removeAttribute('aria-invalid');
};

// The sections of Settings, in the order of its section list.
export const SETTINGS_SECTIONS = ['general', 'engines', 'sharing', 'privacy', 'limits', 'discovery', 'keys'];
// Classic groups the 7 sections into 3 calm tabs: General (+ Engines), Sharing & Privacy, and Advanced (Limits, Discovery, API).
const CLASSIC_SETTINGS_GROUPS: Record<string, { label: string; sections: string[] }> = {
  general: { label: 'General', sections: ['general', 'engines'] },
  sharing: { label: 'Sharing & Privacy', sections: ['sharing', 'privacy'] },
  limits: { label: 'Advanced', sections: ['limits', 'discovery', 'keys'] },
};
export const classicGroupFor = (section: string) => (
  Object.entries(CLASSIC_SETTINGS_GROUPS).find(([, g]) => g.sections.includes(section))?.[0] ?? 'general'
);
// Older names of a section, kept for links into Settings from elsewhere on the page.
const SECTION_ALIASES = { asking: 'limits', advanced: 'limits' };

function syncSettingsTabsForDesign() {
  const classic = currentDesign() !== 'studio';
  const labels: Record<string, string> = {
    general: 'General',
    engines: 'Engines',
    sharing: classic ? 'Sharing & Privacy' : 'Sharing & seeding',
    privacy: 'Privacy',
    limits: classic ? 'Advanced' : 'Limits & rates',
    discovery: 'Discovery',
    keys: 'API',
  };
  for (const tab of $('settings-tabs').querySelectorAll<HTMLElement>('[data-section]')) {
    const sec = tab.dataset.section;
    const hideInClassic = classic && !Object.hasOwn(CLASSIC_SETTINGS_GROUPS, sec);
    tab.hidden = hideInClassic;
    const textSpan = tab.querySelector<HTMLElement>('span:last-child');
    if (textSpan && labels[sec]) textSpan.textContent = labels[sec];
  }
  const picker = $('settings-section-select') as HTMLSelectElement;
  if (picker) {
    for (const opt of picker.options) {
      const hideInClassic = classic && !Object.hasOwn(CLASSIC_SETTINGS_GROUPS, opt.value);
      opt.hidden = hideInClassic;
      opt.disabled = hideInClassic;
      if (labels[opt.value]) opt.textContent = labels[opt.value];
    }
  }
}

export function showSettingsSection(section) {
  section = SECTION_ALIASES[section] ?? section;
  if (!SETTINGS_SECTIONS.includes(section)) section = 'general';
  // While searching, every matching section is shown: a section chosen is scrolled to instead.
  if (isSearchingSettings()) {
    $('view-settings').querySelector<HTMLElement>(`.settings__section[data-section="${section}"]`)?.scrollIntoView({ block: 'start' });
    return;
  }
  syncSettingsTabsForDesign();
  const classic = currentDesign() !== 'studio';
  const activeTabSection = classic ? classicGroupFor(section) : section;
  const visibleSections = classic ? CLASSIC_SETTINGS_GROUPS[activeTabSection].sections : [section];
  update({ settingsSection: section });
  selectTab($('settings-tabs'), $('settings-tabs').querySelector<HTMLElement>(`[data-section="${activeTabSection}"]`));
  ($('settings-section-select') as HTMLSelectElement).value = activeTabSection;
  for (const panel of $('view-settings').querySelectorAll<HTMLElement>('.settings__section')) {
    panel.hidden = !visibleSections.includes(panel.dataset.section);
  }
  renderViewHeader();
  $('settings-form').scrollTop = 0;
  if (getState().node) renderNav();
}

export function fillSettings() {
  for (const [key, field] of Object.entries(SETTING_FIELDS)) $<SettingInput>(`s-${key}`).value = field.show(getState().node.settings[key]);
  setFolderPill('s-models_dir-display', getState().node.settings.models_dir || '', 'Default (app data/models)');
  $<HTMLInputElement>('s-peer-id').value = getState().node.peer_id;
  for (const key of INSTANT_SETTINGS) $<HTMLInputElement>(`s-${key}`).checked = getState().node.settings[key];
  renderSettingsPoolStatus();
  renderHfToken();
  $('unsigned-limit').textContent = String(getState().node.unsigned_receipt_limit);
  clearRefusal($('settings-form'));
}

// Whether a Hugging Face token is kept; the token itself never comes back from the node.
function renderHfToken() {
  const set = Boolean(getState().node.has_hf_token);
  $('hf-token-status').textContent = set ? 'A token is set' : 'No token';
  $<HTMLButtonElement>('hf-token-remove').hidden = !set;
  $<HTMLInputElement>('s-hf_token').placeholder = set ? 'Type a new token to replace it' : 'hf_…';
}

// Saves the token typed (or "" to forget the one kept), and clears the field either way.
async function saveHfToken(token: string) {
  const field = $<HTMLInputElement>('s-hf_token');
  try {
    await saveSettings({ hf_token: token });
    field.value = '';
    field.removeAttribute('aria-invalid');
    renderHfToken();
    showSettingsStatus(token ? 'Hugging Face token saved' : 'Hugging Face token removed', 'ok');
  } catch (err) {
    showSettingsStatus(explainRefusal(err), 'err');
  }
}

export function showSettingsStatus(message, tone) {
  $('settings-status').textContent = message;
  $('settings-status').className = `status-msg ${tone}`;
}

async function saveAllSettings() {
  const patch = Object.fromEntries(Object.entries(SETTING_FIELDS).map(([key, field]) => [key, field.read($<SettingInput>(`s-${key}`).value)]));
  try {
    await saveSettings(patch);
    fillSettings();
    if (getState().node.moderation.error) showSettingsStatus(getState().node.moderation.error, 'err');
    else showSettingsStatus('Saved', 'ok');
  } catch (err) {
    clearRefusal($('settings-form'));
    const invalid = Object.fromEntries(Object.entries(SETTING_FIELDS).filter(([, field]) => field.invalid).map(([key, field]) => [key, field.invalid]));
    showSettingsStatus(explainRefusal(err, invalid), 'err');
    const first = $('settings-form').querySelector<HTMLElement>('[aria-invalid]');
    if (first) {
      showSettingsSection(first.closest<HTMLElement>('.settings__section').dataset.section);
      first.closest('details')?.setAttribute('open', '');
      first.focus();
    }
  }
}

// Switches that take effect as soon as they are changed: nothing more is looked up once the
// owner says no, and models are shared, or not, from the next one an engine lists.
const INSTANT_SETTINGS = ['license_lookup', 'share_new_models', 'idle_seeding', 'share_model_files', 'seed_models_dir', 'allow_own_control', 'privacy_relay_only', 'peer_images'];

// Wires this view's controls; app.ts calls it once, in page order.
export function mountSettingsForm() {
  // The engines found.
  wireTableSorts($('view-settings'), () => renderEngineChoices());
  $('settings-tabs').addEventListener('click', e => {
    const tab = (e.target as HTMLElement).closest<HTMLElement>('[data-section]');
    if (tab) showSettingsSection(tab.dataset.section);
  });
  wireVerticalTablistKeys($('settings-tabs'), tab => showSettingsSection(tab.dataset.section));
  // A phone picks the section from a list instead of the tabs (styles/views/settings.css).
  $('settings-section-select').addEventListener('change', e => showSettingsSection((e.target as HTMLSelectElement).value));
  onDesignChange(() => showSettingsSection(getState().settingsSection));
  showSettingsSection('general');

  $('settings-form').addEventListener('click', async e => {
    if ((e.target as HTMLElement).closest<HTMLElement>('#settings-open-pool-btn')) {
      switchView('pool');
      return;
    }
    const quickEng = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-quick-engine]');
    if (quickEng) {
      const url = quickEng.dataset.quickEngine;
      if (!url) return;
      if (getState().node.settings.engines.includes(url)) {
        showSettingsStatus(`${url} is already added`, 'ok');
        return;
      }
      quickEng.disabled = true;
      try {
        await saveSettings({ engines: [...getState().node.settings.engines, url] });
        showSettingsStatus(`Added ${url}`, 'ok');
      } catch (err) {
        showSettingsStatus(err.message, 'err');
      } finally {
        quickEng.disabled = false;
      }
    }
  });
  $('settings-form').addEventListener('change', e => {
    const id = (e.target as HTMLElement).id;
    if (!id?.startsWith('s-')) return;
    const key = id.slice(2);
    if (INSTANT_SETTINGS.includes(key) || !Object.hasOwn(SETTING_FIELDS, key)) return;
    saveAllSettings();
  });
  $('settings-form').addEventListener('submit', e => {
    e.preventDefault();
    saveAllSettings();
  });
  $('hf-token-save').addEventListener('click', () => {
    const token = $<HTMLInputElement>('s-hf_token').value.trim();
    if (token) saveHfToken(token);
  });
  $('hf-token-remove').addEventListener('click', () => saveHfToken(''));
  $('s-hf_token').addEventListener('keydown', (e: KeyboardEvent) => {
    if (e.key !== 'Enter') return;
    e.preventDefault();
    const token = (e.target as HTMLInputElement).value.trim();
    if (token) saveHfToken(token);
  });
  for (const key of INSTANT_SETTINGS) {
    $(`s-${key}`).addEventListener('change', async ({ target }) => {
      try {
        await saveSettings({ [key]: (target as HTMLInputElement).checked });
        showSettingsStatus('Settings saved', 'ok');
      } catch (err) {
        (target as HTMLInputElement).checked = getState().node.settings[key];
        showSettingsStatus(err.message, 'err');
      }
    });
  }
}
