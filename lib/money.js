// Credit, and amounts of the payment token. Credit is what the node books, prices and compares:
// always a whole number of credits, and shown as credits, never as money. The payment token is
// real money, moved only by the owner's own wallet when payments are on: amounts of it are
// written as people write them ("0.05") and kept as whole base units, the token's smallest part.
// The token must have TOKEN_DECIMALS decimals, so that one base unit buys exactly one credit.
// Everything is done on digits, never in floating point, so no amount is off by a rounding.
export const TOKEN_DECIMALS = 6;
// The fraction digits an amount of the token is shown with at least, as amounts of money are.
const MIN_TOKEN_DECIMALS = 2;
// Where space is tight, credits are shown to this many significant digits, with a unit per thousand.
const COMPACT_DIGITS = 3;
const COMPACT_UNITS = ['', 'k', 'M', 'B', 'T'];
const THOUSAND = 1000;

const grouped = digits => digits.replace(/\B(?=(\d{3})+$)/g, ',');

// Base units as a decimal number of whole tokens, without trailing zeros.
export function fromBaseUnits(units, decimals) {
  const digits = String(units).padStart(decimals + 1, '0');
  const whole = digits.slice(0, digits.length - decimals);
  const fraction = digits.slice(digits.length - decimals).replace(/0+$/, '');
  return fraction ? `${whole}.${fraction}` : whole;
}

// The base units a decimal number of whole tokens comes to, or null when the text is not
// such a number or is finer than the token's smallest part.
export function toBaseUnits(text, decimals) {
  const match = /^(\d+)(?:\.(\d+))?$/.exec(text.trim());
  if (!match || (match[2] ?? '').length > decimals) return null;
  const units = Number(match[1] + (match[2] ?? '').padEnd(decimals, '0'));
  return Number.isSafeInteger(units) ? units : null;
}

// Credits as a person reads them: whole, with thousands separators ("150,000"), and a debt with
// its sign ("-2,000"). `credits` is a number, a bigint or whole digits as text; a part of a
// credit, as in the middle of two prices, is rounded to the nearest one.
export function formatCredits(credits) {
  const units = typeof credits === 'number' ? BigInt(Math.round(credits)) : BigInt(credits);
  return `${units < 0n ? '-' : ''}${grouped(String(units < 0n ? -units : units))}`;
}

// Credits as a person types them: whole, as formatCredits or compactCredits writes them ("20,000,000",
// "20M", "1.5k"), separators and case aside. Anything that is not a whole number of credits is null.
export function typedCredits(text) {
  const match = /^(\d+)(?:\.(\d+))?([kmbt]?)$/i.exec(text.replace(/[,\s_]/g, ''));
  if (!match) return null;
  const [, whole, part = '', suffix] = match;
  const scale = 3 * COMPACT_UNITS.findIndex(unit => unit.toLowerCase() === suffix.toLowerCase());
  if (part.length > scale) return null;
  const credits = Number(whole + part.padEnd(scale, '0'));
  return Number.isSafeInteger(credits) ? credits : null;
}

// Credits where space is tight: below a thousand as formatCredits writes them, and from there
// to three significant digits with k, M, B or T ("150k", "1.23M").
export function compactCredits(credits) {
  const units = Math.round(Number(credits));
  const size = Math.abs(units);
  if (size < THOUSAND) return formatCredits(units);
  const scaledAt = unit => Number((size / THOUSAND ** unit).toPrecision(COMPACT_DIGITS));
  let unit = Math.min(COMPACT_UNITS.length - 1, Math.floor(Math.log10(size) / 3));
  // Rounding can carry into the next unit: 999,999 is "1M", not "1000k".
  if (scaledAt(unit) >= THOUSAND && unit < COMPACT_UNITS.length - 1) unit += 1;
  return `${units < 0 ? '-' : ''}${scaledAt(unit)}${COMPACT_UNITS[unit]}`;
}

// Base units of the payment token as an amount of it, exactly, with thousands separators and at
// least two decimals ("1,234.50", "0.000844"). `units` is a number, a bigint or whole digits as text.
export function formatTokenAmount(units) {
  const [whole, fraction = ''] = fromBaseUnits(BigInt(units), TOKEN_DECIMALS).split('.');
  return `${grouped(whole)}.${fraction.padEnd(MIN_TOKEN_DECIMALS, '0')}`;
}

// The exact sum of decimal numbers written as text ("0.05"), as text without trailing zeros.
export function sumDecimals(values) {
  const decimals = Math.max(0, ...values.map(value => (value.split('.')[1] ?? '').length));
  const total = values.reduce((sum, value) => {
    const [whole, fraction = ''] = value.split('.');
    return sum + BigInt(whole + fraction.padEnd(decimals, '0'));
  }, 0n);
  return fromBaseUnits(total, decimals);
}
