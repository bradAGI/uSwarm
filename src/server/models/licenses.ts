// What a model's license allows (`licenseOf`): sharing, public sharing and paid serving, from
// the license the model declares, its base models' licenses and the owner's `licenses.json`.
import { readFile } from 'node:fs/promises';
import { isDeepStrictEqual } from 'node:util';

import { PERMISSIONS, UNKNOWN_TERMS, licenseKey, termsOf } from './license-terms.ts';
import { UswarmError } from '../core/uswarm-error.ts';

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

export class InvalidLicenseOverridesError extends UswarmError {
  static code = 'invalid_license_overrides' as const;
}

// Where a license shown for a model can have been looked for: the model's own file,
// Ollama's account of the file it holds, the model's card in the local Hugging Face
// cache, that card as looked up on Hugging Face, or the owner's licenses.json.
const STATED_BY_OWNER = 'owner';
export const LICENSE_SOURCES = ['model-file', 'ollama', 'local-card', 'hugging-face', STATED_BY_OWNER];

// What came of looking for a model's license (the `status` of a check, see licenseOf):
// a license was found; the source was read and states none; looking it up failed; the
// lookup is under way; or nothing was looked at, for one of NOT_LOOKED_UP_REASONS.
export const LOOKING_UP = 'looking-up';
export const CHECK_STATUSES = ['stated', 'none-stated', 'failed', LOOKING_UP, 'not-looked-up'];
// The owner turned lookups off; nothing this node can read says where the model came
// from; or the engine is on another machine, whose files this node cannot read.
export const NOT_LOOKED_UP_REASONS = ['lookup-off', 'not-hugging-face', 'remote-engine'];

const NO_CHECK = Object.freeze({ status: null, source: null, url: null, checked_at: null, failure: null, retry_at: null, reason: null });
const STATED_BY_OWNER_CHECK = Object.freeze({ ...NO_CHECK, status: 'stated', source: STATED_BY_OWNER });

// From least to most strict: a permission forbidden by either license is forbidden.
const STRICTNESS = ['allowed', 'unknown', 'forbidden'];
const PERMISSION_FIELDS = ['paid_serving', 'sharing'];

// A model may be offered to the owner's private groups unless its license is known to forbid
// it; one that declares no license, or one nobody has read, can still go to people the owner
// chose. It is for sale only when its license is known to allow that.
export const mayShare = record => record.sharing !== 'forbidden';
export const maySell = record => record.paid_serving === 'allowed';
// Whether the license is known to let the model be shared: what sharing a model unasked needs.
export const allowsSharing = record => record.sharing === 'allowed';
// Whether a model may reach strangers on the public network: only when its license is known to
// allow sharing, since there the owner cannot know who receives it. `overridden` is the owner's
// own decision to offer it there anyway (`public_override`), which takes on the license's
// silence and never a license that forbids sharing.
export const maySharePublicly = (record, overridden) => allowsSharing(record) || (overridden && mayShare(record));

const stricter = (a, b) => (STRICTNESS.indexOf(a) >= STRICTNESS.indexOf(b) ? a : b);

// What a declared license lets the owner do, in a form two licenses can be compared by:
// two that nobody has read are the same only when they are the same license.
function meaningOf(license) {
  const terms = termsOf(license);
  if (terms === UNKNOWN_TERMS) return ['unread', licenseKey(license)];
  return [...PERMISSION_FIELDS.map(field => terms[field]), [...terms.conditions].sort()];
}

// The license record of what the card of another repository, `model`, declares: its terms,
// with `model` and its own `provenance`.
function cardRecord({ model, license, check }) {
  const { text_url, ...terms } = termsOf(license);
  return { model, ...terms, source_url: text_url, declared: license, provenance: check };
}

// How the license a conversion declares compares with what the models it names as its
// base declare, as { verdict, bases }: 'conflicting' when any base declares a license
// that permits otherwise (in either permission or in its conditions), 'agrees' when every
// base declares one that permits the same, and 'unconfirmed' when no base differs but one
// states nothing or could not be read. Each of `bases` is the base's license record (cardRecord).
function baseCheckOf(declared, baseLicenses) {
  const bases = baseLicenses.map(cardRecord);
  const own = meaningOf(declared);
  const declaring = bases.filter(base => base.declared);
  const verdict = declaring.some(base => !isDeepStrictEqual(meaningOf(base.declared), own))
    ? 'conflicting'
    : declaring.length === bases.length ? 'agrees' : 'unconfirmed';
  return { verdict, bases };
}

// The terms that hold under every one of `records`: each permission at its strictest,
// and every condition any of them sets.
function strictestOf(records) {
  return {
    ...Object.fromEntries(PERMISSION_FIELDS.map(field => [field, records.map(record => record[field]).reduce(stricter)])),
    conditions: [...new Set(records.flatMap(record => record.conditions))],
  };
}

// What the license of one of this node's models allows, as { license, paid_serving,
// sharing, conditions, source_url, declared, provenance, base_check, stated_source }. It follows from the
// license the model itself declares (`declared`, the { id, name, link } in its facts, or
// null), unless `overrides` (see loadLicenseOverrides) lists the model: the owner's
// statement then replaces the verdict whole, and what it leaves out is unknown.
//
// `provenance` is what was checked for the license, as { status, source, url, checked_at,
// failure, retry_at, reason }: `status` one of CHECK_STATUSES; `source` one of
// LICENSE_SOURCES, the source read or asked; for Hugging Face, the `url` asked and when
// (`checked_at`); for a failed lookup, its `failure` and when it is tried again
// (`retry_at`); for none, the `reason`, one of NOT_LOOKED_UP_REASONS. Every field that
// does not apply is null. Only a license found decides anything: a source that states
// none, a failed lookup and one never made all leave the permissions unknown.
//
// A license looked up on Hugging Face decides sharing and selling as a declared one
// does: it is the same card of the same repository at the same revision, read from its
// publisher instead of from the disk. Either way it is the word of whoever uploaded that
// repository, which for a re-upload is not the model's author, and may be wrong. So when
// the card a license came from names the models it was made from, their own cards are
// read too (`base_check`, see baseCheckOf; null otherwise), and where they differ the
// stricter of each permission and every condition apply. A base never lends a license
// to a conversion that declares none: that would be a guess about someone else's rights.
//
// For a model whose source its owner stated (`source_stated` in its facts), what that
// repository's card declares is `stated_source` (a cardRecord; null otherwise), shown so the
// owner can state the model's terms in licenses.json knowingly. It decides nothing, not even as a
// base would: a base is named by the card of the weights themselves, while a stated source rests
// on the owner's word alone, about weights this node cannot read.
export function licenseOf({ name, facts }, overrides = {}) {
  const statedSource = facts.source_license ? cardRecord(facts.source_license) : null;
  if (Object.hasOwn(overrides, name)) {
    const { text_url, ...terms } = UNKNOWN_TERMS;
    return { ...terms, source_url: text_url, ...overrides[name], declared: facts.license, provenance: STATED_BY_OWNER_CHECK, base_check: null, stated_source: statedSource };
  }
  const { text_url, ...terms } = termsOf(facts.license);
  const baseCheck = facts.license && facts.base_licenses ? baseCheckOf(facts.license, facts.base_licenses) : null;
  // Fail closed to unknown while any base model's card is still being looked up, so conversions of
  // restricted base models cannot be shared publicly or sold before the base's terms arrive.
  const pendingBase = baseCheck?.bases.some(base => base.provenance?.status === LOOKING_UP) ?? false;
  const applied = baseCheck
    ? strictestOf([terms, ...baseCheck.bases.filter(base => base.declared), ...(pendingBase ? [UNKNOWN_TERMS] : [])])
    : {};
  return { ...terms, ...applied, source_url: text_url, declared: facts.license, provenance: facts.license_check, base_check: baseCheck, stated_source: statedSource };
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
    throw new InvalidLicenseOverridesError(`${path} is not JSON: ${e.message}`);
  }
  if (!isObject(overrides)) throw new InvalidLicenseOverridesError(`${path} must hold an object keyed by model name`);
  for (const [model, override] of Object.entries(overrides)) {
    if (!isObject(override)) throw new InvalidLicenseOverridesError(`${path}: "${model}" must be an object`);
    for (const [field, value] of Object.entries(override)) {
      if (!Object.hasOwn(OVERRIDE_RULES, field)) throw new InvalidLicenseOverridesError(`${path}: "${model}" has an unknown field "${field}"`);
      if (!OVERRIDE_RULES[field][0](value)) throw new InvalidLicenseOverridesError(`${path}: "${model}".${field}: ${OVERRIDE_RULES[field][1]}`);
    }
  }
  return overrides;
}
