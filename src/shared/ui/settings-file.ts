// A settings file: the owner's settings written out as JSON to keep or move to another node, read
// back, and compared with the settings in force, so that the page can say what an import or a
// reset to the defaults would change before anything is saved. Pure; the node still checks every
// value when the change is sent (PUT /api/settings).

// What names the file's contents, and the version of its shape.
export const SETTINGS_FILE_FORMAT = 'uswarm-settings';
export const SETTINGS_FILE_VERSION = 1;

// Settings never written to a file, read from one or reset: engine keys and Hugging Face tokens are
// secrets among the settings (the control token and the identity key are files of their own, never
// settings), and the owner's paired machines are this machine's own trust, like its identity.
export const KEPT_SETTINGS = ['engine_keys', 'hf_token', 'own_machines'];
const isKept = (key: string) => KEPT_SETTINGS.includes(key);

const isObject = (value: unknown): value is Record<string, unknown> => value !== null && typeof value === 'object' && !Array.isArray(value);

// The settings as a file holds them: everything but what is kept out.
export function settingsFile(settings: Record<string, unknown>, exportedAt = Date.now()) {
  return {
    format: SETTINGS_FILE_FORMAT,
    version: SETTINGS_FILE_VERSION,
    exported_at: new Date(exportedAt).toISOString(),
    settings: Object.fromEntries(Object.entries(settings).filter(([key]) => !isKept(key))),
  };
}

// The settings a file's text would change, read against `current` (the settings in force): only
// settings this node has, never what is kept out, which are named in `ignored`. A bare object of
// settings is read too. Throws an Error that says what is wrong with a text that is not such a file.
export function readSettingsFile(text: string, current: Record<string, unknown>) {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new Error('The file is not JSON.');
  }
  if (!isObject(parsed)) throw new Error('The file does not hold settings.');
  if (parsed.format !== undefined && parsed.format !== SETTINGS_FILE_FORMAT) throw new Error(`The file is not a µSwarm settings file (its format is ${JSON.stringify(parsed.format)}).`);
  if (parsed.format === SETTINGS_FILE_FORMAT && parsed.version !== SETTINGS_FILE_VERSION) throw new Error(`The file is version ${JSON.stringify(parsed.version)} of the settings file; this node reads version ${SETTINGS_FILE_VERSION}.`);
  const settings = parsed.format === SETTINGS_FILE_FORMAT ? parsed.settings : parsed;
  if (!isObject(settings)) throw new Error('The file does not hold settings.');
  const ignored = Object.keys(settings).filter(key => isKept(key) || !Object.hasOwn(current, key));
  return { settings: Object.fromEntries(Object.entries(settings).filter(([key]) => !ignored.includes(key))), ignored };
}

// The defaults a reset puts back: every default this node has but what is kept out.
export const resetSettings = (defaults: Record<string, unknown>, current: Record<string, unknown>) =>
  Object.fromEntries(Object.entries(defaults).filter(([key]) => !isKept(key) && Object.hasOwn(current, key)));

// One value as JSON with its keys in order, so that two equal values always read the same.
const canonical = (value: unknown): string => JSON.stringify(value, (_key, inner) => (isObject(inner) ? Object.fromEntries(Object.entries(inner).sort(([a], [b]) => (a < b ? -1 : 1))) : inner)) ?? 'null';

// Each setting of `next` whose value differs from `current`'s, as { key, from, to }, by name.
export function settingsChanges(current: Record<string, unknown>, next: Record<string, unknown>) {
  return Object.keys(next).filter(key => canonical(current[key]) !== canonical(next[key])).sort()
    .map(key => ({ key, from: current[key], to: next[key] }));
}

// A value as a change names it, cut short when long.
export function changedValueText(value: unknown, most = 60) {
  const text = typeof value === 'string' ? JSON.stringify(value) : canonical(value);
  return text.length > most ? `${text.slice(0, most - 1)}…` : text;
}
