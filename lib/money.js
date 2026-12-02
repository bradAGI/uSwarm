// Amounts of money as people write them ("0.05") and as the node keeps them: whole base
// units, the token's smallest part. USDC has six decimals, so 0.05 USDC is 50000 base units.
// Everything is done on digits, never in floating point, so no amount is off by a rounding.
//
// A credit is one microdollar, a millionth of a US dollar: the smallest part of USDC. Every
// amount the node books, prices and compares is a whole number of them, and a payment in
// USDC buys exactly its amount in credit.
export const USD_DECIMALS = 6;
export const MICRODOLLARS_PER_DOLLAR = 10 ** USD_DECIMALS;
// Below a dollar an amount is shown to this many significant digits, so that a price of a
// few hundredths of a cent per thousand tokens still reads as something.
const SIGNIFICANT_DIGITS = 3;
const CENT_DECIMALS = 2;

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

// Microdollars, zero or more, as exact decimal dollars without trailing zeros ("0.000844").
export const dollars = microdollars => fromBaseUnits(microdollars, USD_DECIMALS);

// Microdollars as a person reads them: "$1,234.57" from a dollar up, rounded to the cent;
// "$0.000844" below it, to three significant digits and at least two decimals. Rounding is
// half up and never reaches a zero digit for an amount that is not zero, so nothing owed or
// charged ever reads as "$0.00". A negative amount reads as "-$0.50". `microdollars` is a
// number, a bigint or whole digits as text (a balance read from the chain); a part of a
// microdollar, as in the middle of two prices, is rounded to the nearest one first.
export function formatDollars(microdollars) {
  const units = typeof microdollars === 'number' ? BigInt(Math.round(microdollars)) : BigInt(microdollars);
  const size = units < 0n ? -units : units;
  const decimals = size === 0n || size >= BigInt(MICRODOLLARS_PER_DOLLAR)
    ? CENT_DECIMALS
    : Math.min(USD_DECIMALS, Math.max(CENT_DECIMALS, USD_DECIMALS - String(size).length + SIGNIFICANT_DIGITS));
  const step = 10n ** BigInt(USD_DECIMALS - decimals);
  const digits = String((size + step / 2n) / step).padStart(decimals + 1, '0');
  const whole = digits.slice(0, -decimals).replace(/\B(?=(\d{3})+$)/g, ',');
  const fraction = digits.slice(-decimals).replace(/0+$/, '').padEnd(CENT_DECIMALS, '0');
  return `${units < 0n ? '-' : ''}$${whole}.${fraction}`;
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
