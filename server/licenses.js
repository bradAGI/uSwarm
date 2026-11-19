import { readFile } from 'node:fs/promises';

import { LICENSES, MODELS } from './license-data.js';

export const PERMISSIONS = ['allowed', 'forbidden', 'unknown'];

// What is said of a model nobody has read a license for. Callers treat unknown as "not for sale".
export const UNKNOWN_LICENSE = Object.freeze({
  family: 'unknown',
  license: 'unknown',
  paid_serving: 'unknown',
  sharing: 'unknown',
  conditions: Object.freeze([]),
  source_url: null,
  verified_on: null,
});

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

// A model is offered to peers unless its license is known to forbid it; one nobody has read
// is still shared. It is for sale only when its license is known to allow that.
export const mayShare = record => record.sharing !== 'forbidden';
export const maySell = record => record.paid_serving === 'allowed';

// The model's own name: without the publisher or directory in front, without a .gguf ending.
const baseName = name => name.toLowerCase().split(/[\\/]/).at(-1).replace(/\.gguf$/, '');

function tableRecord(name) {
  const entry = MODELS.find(model => model.match.test(baseName(name)));
  if (!entry) return UNKNOWN_LICENSE;
  if (entry.license === null) return { ...UNKNOWN_LICENSE, family: entry.family };
  const { name: license, paid_serving, sharing, conditions } = LICENSES[entry.license];
  return { family: entry.family, license, paid_serving, sharing, conditions, source_url: entry.source_url, verified_on: entry.verified_on };
}

// What the license of a model allows, by the model's name as an engine reports it.
// `overrides` (see loadLicenseOverrides) has the last word for the names it lists:
// an override replaces the table's verdict whole, and what it leaves out is unknown.
export function licenseOf(name, overrides = {}) {
  const record = tableRecord(name);
  if (!Object.hasOwn(overrides, name)) return record;
  return { ...UNKNOWN_LICENSE, family: record.family, ...overrides[name] };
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
