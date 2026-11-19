// Amounts of a token as people write them ("0.05") and as the node keeps them: whole base
// units, the token's smallest part. USDC has six decimals, so 0.05 USDC is 50000 base units.
// Everything is done on digits, never in floating point, so no amount is off by a rounding.
const CREDITS_PER_PRICE = 1000;
const TOKENS_PER_QUOTE = 1_000_000;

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

// The exact sum of decimal numbers written as text ("0.05"), as text without trailing zeros.
export function sumDecimals(values) {
  const decimals = Math.max(0, ...values.map(value => (value.split('.')[1] ?? '').length));
  const total = values.reduce((sum, value) => {
    const [whole, fraction = ''] = value.split('.');
    return sum + BigInt(whole + fraction.padEnd(decimals, '0'));
  }, 0n);
  return fromBaseUnits(total, decimals);
}

// What a million tokens cost in whole payment tokens, at `pricePer1000` base units per 1,000
// credits, from a model that charges `creditsPerToken`. For a dollar stablecoin that is dollars.
export const perMillionTokens = (pricePer1000, decimals, creditsPerToken = 1) =>
  fromBaseUnits(pricePer1000 * creditsPerToken * (TOKENS_PER_QUOTE / CREDITS_PER_PRICE), decimals);
