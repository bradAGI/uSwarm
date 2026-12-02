// Credit, and amounts of the payment token. Both are kept as whole base units, the token's
// smallest part: what the node books, prices, signs, compares and sends is a whole number of base
// units of credit, and a payment buys one for each base unit of the token. Only what a person
// reads or types is in credits, UNITS_PER_CREDIT base units each, and is never written as money.
// The payment token is real money, moved only by the owner's own wallet when payments are on:
// amounts of it are written as people write them ("0.05").
// Exact amounts are worked out on digits, never in floating point, so none is off by a rounding.
export const TOKEN_DECIMALS = 6;
// The decimals a credit is written to at most, so that its last is one base unit.
export const CREDIT_DECIMALS = TOKEN_DECIMALS - 2;
export const UNITS_PER_CREDIT = 10 ** CREDIT_DECIMALS;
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
