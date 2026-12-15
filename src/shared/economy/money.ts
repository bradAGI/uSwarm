// Credit: non-monetary swarm ratio units kept as whole base units. What the node books, prices,
// signs, compares and sends is a whole number of base units of credit; only what a person reads
// or types is in credits, UNITS_PER_CREDIT base units each. Credit is not money, has no cash
// value, cannot be bought, transferred or cashed out, and is never written as money.
// Exact amounts are worked out on digits, never in floating point, so none is off by a rounding.
export const CREDIT_DECIMALS = 4;
export const UNITS_PER_CREDIT = 10 ** CREDIT_DECIMALS;
// Where space is tight, credits are shown to this many significant digits, with a unit per thousand.
const COMPACT_DIGITS = 3;
const COMPACT_UNITS = ['', 'k', 'M', 'B', 'T'];
const THOUSAND = 1000;

const grouped = digits => digits.replace(/\B(?=(\d{3})+$)/g, ',');

// Base units as a decimal number of whole credits, without trailing zeros.
export function fromBaseUnits(units, decimals) {
  const digits = String(units).padStart(decimals + 1, '0');
  const whole = digits.slice(0, digits.length - decimals);
  const fraction = digits.slice(digits.length - decimals).replace(/0+$/, '');
  return fraction ? `${whole}.${fraction}` : whole;
}

// The integer base units a decimal number comes to at `decimals` fractional places, or null when
// the text is not such a number or has more decimal places than `decimals`.
export function toBaseUnits(text, decimals) {
  const match = /^(\d+)(?:\.(\d+))?$/.exec(text.trim());
  if (!match || (match[2] ?? '').length > decimals) return null;
  const units = Number(match[1] + (match[2] ?? '').padEnd(decimals, '0'));
  return Number.isSafeInteger(units) ? units : null;
}

// Base units of credit as the credits a person reads: exactly, to as many decimals as it takes,
// with thousands separators ("2,000", "0.1971"), and a debt with its sign ("-0.2"). `units` is a
// number, a bigint or whole digits as text; a part of a base unit, as in the middle of two prices,
// is rounded to the nearest one.
export function formatCredits(units) {
  const exact = typeof units === 'number' ? BigInt(Math.round(units)) : BigInt(units);
  const [whole, fraction] = fromBaseUnits(exact < 0n ? -exact : exact, CREDIT_DECIMALS).split('.');
  return `${exact < 0n ? '-' : ''}${grouped(whole)}${fraction ? `.${fraction}` : ''}`;
}

// A number as a person types it, in units of which each 1 has `decimals` decimals: with separators
// between its thousands or with k, M, B or T, in either case. Null for anything else, or finer
// than that. A comma anywhere else may stand for a decimal point, and is refused rather than guessed at.
function typedAmount(text, decimals) {
  const match = /^(\d+|[1-9]\d{0,2}(?:[,\s_]\d{3})+)(?:\.(\d+))?\s*([kmbt]?)$/i.exec(text.trim());
  if (!match) return null;
  const [, whole, part = '', suffix] = match;
  const scale = decimals + 3 * COMPACT_UNITS.findIndex(unit => unit.toLowerCase() === suffix.toLowerCase());
  if (part.length > scale) return null;
  const units = Number(whole.replace(/\D/g, '') + part.padEnd(scale, '0'));
  return Number.isSafeInteger(units) ? units : null;
}

// The base units of the credits a person types, as formatCredits or compactCredits writes them
// ("2,000", "0.2", "1.5k"), or null when the text is no such number or is finer than a base unit.
export const typedCredits = text => typedAmount(text, CREDIT_DECIMALS);

// A count a person types ("200,000", "200k"), or null when the text is not a whole number.
export const typedCount = text => typedAmount(text, 0);

// Base units of credit as credits where space is tight: below a thousand credits as formatCredits
// writes them, and from there to three significant digits with k, M, B or T ("150k", "1.23M").
export function compactCredits(units) {
  const size = Math.abs(Math.round(Number(units))) / UNITS_PER_CREDIT;
  if (size < THOUSAND) return formatCredits(units);
  const scaledAt = unit => Number((size / THOUSAND ** unit).toPrecision(COMPACT_DIGITS));
  let unit = Math.min(COMPACT_UNITS.length - 1, Math.floor(Math.log10(size) / 3));
  // Rounding can carry into the next unit: 999,999 is "1M", not "1000k".
  if (scaledAt(unit) >= THOUSAND && unit < COMPACT_UNITS.length - 1) unit += 1;
  return `${units < 0 ? '-' : ''}${scaledAt(unit)}${COMPACT_UNITS[unit]}`;
}
