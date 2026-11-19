import { readFile } from 'node:fs/promises';

import { PERMISSIONS, UNKNOWN_TERMS, termsOf } from './license-terms.js';

const isObject = value => typeof value === 'object' && value !== null && !Array.isArray(value);
const isPermission = [value => PERMISSIONS.includes(value), `Must be one of ${PERMISSIONS.join(', ')}`];

// The fields an owner may state about a model of theirs.
const OVERRIDE_RULES = {
  license: [value => typeof value === 'string', 'Must be the license\'s name'],
  paid_serving: isPermission,
  sharing: isPermission,
  conditions: [value => Array.isArray(value) && value.every(item => typeof item === 'string'), 'Must be a list of strings'],
  source_url: [value => value === null || (typeof value === 'string' && URL.canParse(value)), 'Must be a URL or null'],
};

export class InvalidLicenseOverrides extends Error {}

// Where a license shown for a model can have come from: the model's own file, Ollama's
// account of the file it holds, the model's card in the local Hugging Face cache, that
// card as looked up on Hugging Face, or the owner's licenses.json.
const STATED_BY_OWNER = 'owner';
export const LICENSE_SOURCES = ['model-file', 'ollama', 'local-card', 'hugging-face', STATED_BY_OWNER];

// A model is offered to peers unless its license is known to forbid it; one that declares
// no license, or one nobody has read, is still shared. It is for sale only when its
// license is known to allow that.
export const mayShare = record => record.sharing !== 'forbidden';
export const maySell = record => record.paid_serving === 'allowed';

// What the license of one of this node's models allows, as { license, paid_serving,
// sharing, conditions, source_url, declared, provenance }. It follows from the license
// the model itself declares (`declared`, the { id, name, link } in its facts, or null),
// unless `overrides` (see loadLicenseOverrides) lists the model: the owner's statement
// then replaces the verdict whole, and what it leaves out is unknown. `provenance` says
// who that is taken from, as { source, url, checked_at }: one of LICENSE_SOURCES, or null
// when nobody states a license, and for one looked up, what was read and when.
//
// A license looked up on Hugging Face decides sharing and selling as a declared one
// does: it is the same card of the same repository at the same revision, read from its
// publisher instead of from the disk. Either way it is the word of whoever uploaded that
// repository, which for a re-upload is not the model's author, and may be wrong.
export function licenseOf({ name, facts }, overrides = {}) {
  const stated = Object.hasOwn(overrides, name) ? overrides[name] : null;
  const { text_url, ...terms } = termsOf(stated ? null : facts.license);
  const provenance = { source: stated ? STATED_BY_OWNER : facts.license_source, url: null, checked_at: null, ...(!stated && facts.license_lookup) };
  return { ...terms, source_url: text_url, ...stated, declared: facts.license, provenance };
}

// The owner's own statements about their models: a JSON object from model name, exactly
// as the engine reports it, to any of { license, paid_serving, sharing, conditions,
// source_url }. A missing file is no overrides; a file with anything else in it is
// rejected whole, so a typo cannot quietly put a model up for sale or take one down.
export async function loadLicenseOverrides(path) {
  let text;
  try {
    text = await readFile(path, 'utf8');
  } catch (e) {
    if (e.code !== 'ENOENT') throw e;
    return {};
  }
  let overrides;
  try {
    overrides = JSON.parse(text);
  } catch (e) {
    if (!(e instanceof SyntaxError)) throw e;
    throw new InvalidLicenseOverrides(`${path} is not JSON: ${e.message}`);
  }
  if (!isObject(overrides)) throw new InvalidLicenseOverrides(`${path} must hold an object keyed by model name`);
  for (const [model, override] of Object.entries(overrides)) {
    if (!isObject(override)) throw new InvalidLicenseOverrides(`${path}: "${model}" must be an object`);
    for (const [field, value] of Object.entries(override)) {
      if (!Object.hasOwn(OVERRIDE_RULES, field)) throw new InvalidLicenseOverrides(`${path}: "${model}" has an unknown field "${field}"`);
      if (!OVERRIDE_RULES[field][0](value)) throw new InvalidLicenseOverrides(`${path}: "${model}".${field}: ${OVERRIDE_RULES[field][1]}`);
    }
  }
  return overrides;
}
