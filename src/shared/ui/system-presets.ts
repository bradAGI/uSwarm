// System-prompt presets: named system prompts the owner saved in the chat to apply to any
// conversation, kept in this browser under SYSTEM_PRESETS_KEY (src/page/store/storage.ts) as
// [{ name, text }], in the order they were first saved.
export const MAX_PRESETS = 30;
export const MAX_PRESET_NAME = 60;
// As long as a system prompt may be (the chat's system prompt field).
export const MAX_PRESET_TEXT = 8000;

export interface SystemPreset {
  name: string;
  text: string;
}

const validPreset = preset => typeof preset?.name === 'string' && typeof preset.text === 'string'
  && preset.name.trim().length > 0 && preset.name.length <= MAX_PRESET_NAME && preset.text.length <= MAX_PRESET_TEXT;

// The presets of what was stored: anything that is not one is dropped, as is a second preset of
// a name already seen, and the list is cut to MAX_PRESETS.
export function storedPresets(stored): SystemPreset[] {
  if (!Array.isArray(stored)) return [];
  const seen = new Set();
  return stored.filter(preset => {
    if (!validPreset(preset) || seen.has(preset.name.trim().toLowerCase())) return false;
    seen.add(preset.name.trim().toLowerCase());
    return true;
  }).slice(0, MAX_PRESETS).map(({ name, text }) => ({ name, text }));
}

// The presets with `text` saved under `name`, replacing a preset of that name in any case, or null
// when the name is empty or too long, the text too long, or the list full.
export function withPreset(presets: SystemPreset[], name: string, text: string): SystemPreset[] | null {
  const preset = { name: name.trim(), text };
  if (!validPreset(preset)) return null;
  const at = presets.findIndex(p => p.name.toLowerCase() === preset.name.toLowerCase());
  if (at !== -1) return presets.map((p, i) => (i === at ? preset : p));
  return presets.length < MAX_PRESETS ? [...presets, preset] : null;
}

export const withoutPreset = (presets: SystemPreset[], name: string) => presets.filter(p => p.name !== name);
