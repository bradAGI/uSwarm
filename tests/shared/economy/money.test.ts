import { test } from 'node:test';
import assert from 'node:assert/strict';

import { CREDIT_DECIMALS, TOKEN_DECIMALS, UNITS_PER_CREDIT, compactCredits, formatCredits, formatTokenAmount, fromBaseUnits, sumDecimals, toBaseUnits, typedCount, typedCredits } from '../../../src/shared/economy/money.ts';
import { median } from '../../../src/shared/economy/pricing.ts';
import { generator } from '../../support/receipt-fixtures.ts';

test('amounts of a token are written and read back exactly', () => {
  assert.deepEqual([fromBaseUnits(50_000, 6), fromBaseUnits(1_000_000, 6), fromBaseUnits(0, 6), fromBaseUnits(1, 6), fromBaseUnits(12, 0)], ['0.05', '1', '0', '0.000001', '12']);
  assert.deepEqual([toBaseUnits('0.05', 6), toBaseUnits(' 1 ', 6), toBaseUnits('0.000001', 6), toBaseUnits('12', 0)], [50_000, 1_000_000, 1, 12]);
  // Not a number, negative, finer than the token's smallest part, or past what a number holds exactly.
  for (const text of ['', 'abc', '-1', '1e3', '.5', '0.0000001', '1,5', '9'.repeat(17)]) assert.equal(toBaseUnits(text, 6), null, text);
  for (let i = 0; i < 1000; i++) {
    const [units, decimals] = [Math.floor(Math.random() * 1e12), Math.floor(Math.random() * 10)];
    assert.equal(toBaseUnits(fromBaseUnits(units, decimals), decimals), units);
  }
  // An amount is shown exactly, as money is written.
  assert.deepEqual([formatTokenAmount(844), formatTokenAmount(2_000_000), formatTokenAmount(0), formatTokenAmount(1n), formatTokenAmount('1234567890')],
    ['0.000844', '2.00', '0.00', '0.000001', '1,234.56789']);
  for (let i = 0; i < 1000; i++) {
    const units = Math.floor(Math.random() * 1e15);
    assert.equal(toBaseUnits(formatTokenAmount(units).replaceAll(',', ''), TOKEN_DECIMALS), units);
  }
});

// The base units a text written by formatCredits stands for.
function creditsIn(text) {
  const match = /^(-?)(\d{1,3}(?:,\d{3})*)(?:\.(\d{0,3}[1-9]))?$/.exec(text);
  assert.ok(match, `${text} is written as credits, to four decimals at most`);
  const units = BigInt(match[2].replaceAll(',', '') + (match[3] ?? '').padEnd(CREDIT_DECIMALS, '0'));
  return match[1] ? -units : units;
}

// The base units a text written by compactCredits stands for, as near as it says.
function compactIn(text) {
  const match = /^(-?)(\d+(?:\.\d+)?)([kMBT]?)$/.exec(text);
  assert.ok(match, `${text} is written as compact credits`);
  const size = Math.round(Number(match[2]) * 1000 ** ['', 'k', 'M', 'B', 'T'].indexOf(match[3]) * UNITS_PER_CREDIT);
  return match[1] ? -size : size;
}

// Amounts of every size that is kept, in base units.
const amountsFrom = seed => {
  const random = generator(seed);
  return Array.from({ length: 5000 }, () => Math.floor(10 ** (random() * 15)));
};

test('credits are shown exactly, 10,000 base units to a credit, with thousands separators and a debt with its sign', () => {
  const shown = [[0, '0'], [1, '0.0001'], [1971, '0.1971'], [2000, '0.2'], [10_000, '1'], [470_000, '47'], [20_000_000, '2,000'], [12_345_678, '1,234.5678'], [-2000, '-0.2'], [-20_000_000, '-2,000']];
  for (const [units, text] of shown) assert.equal(formatCredits(units), text, String(units));
  assert.deepEqual([formatCredits(844n), formatCredits('20000000')], ['0.0844', '2,000']);
  // The typical price is a median, which can fall between two base units.
  assert.equal(formatCredits(median([2, 3])), '0.0003');
  for (const amount of amountsFrom(31)) {
    const units = BigInt(amount);
    assert.equal(creditsIn(formatCredits(units)), units);
    assert.equal(creditsIn(formatCredits(-units)), -units);
  }
});

test('where space is tight, credits are shown to three significant digits with k, M, B or T, and more is never shown as less', () => {
  const shown = [[0, '0'], [1, '0.0001'], [9_840_000, '984'], [10_000_000, '1k'], [15_000_000, '1.5k'], [1_500_000_000, '150k'], [9_999_990_000, '1M'], [12_345_670_000, '1.23M'], [-15_000_000, '-1.5k']];
  for (const [units, text] of shown) assert.equal(compactCredits(units), text, String(units));
  let previous = -1;
  for (const units of amountsFrom(37).sort((a, b) => a - b)) {
    const back = compactIn(compactCredits(units));
    // Off by at most half the third significant digit.
    assert.ok(Math.abs(back - units) <= units * 0.005, `${units} shown as ${compactCredits(units)}`);
    assert.equal(compactIn(compactCredits(-units)), -back, 'a debt is shown as the same amount with its sign');
    assert.ok(back >= previous, `${units} shown below a smaller amount`);
    previous = back;
  }
});

test('credits are typed as they are shown, with separators or with k, M, B or T, and read as base units; anything finer than a base unit is refused', () => {
  const typed: [string, number][] = [['47', 470_000], ['0.2', 2000], ['2,000', 20_000_000], ['2000', 20_000_000], [' 20 000 ', 200_000_000], ['20_000', 200_000_000], ['2k', 20_000_000], ['2K', 20_000_000],
    ['1.5k', 15_000_000], ['0.47M', 4_700_000_000], ['2.5 B', 25_000_000_000_000], ['0.0001', 1], ['0.0000001k', 1], ['1,234.5678', 12_345_678], ['0', 0]];
  for (const [text, units] of typed) assert.equal(typedCredits(text), units, text);
  for (const text of ['', 'k', '.5', '0.00001', '0.00000001k', '-5', '2,000k5', '1e6', '20 M credits', '9007199254740993', '0x10']) assert.equal(typedCredits(text), null, text);
  // A comma that does not part thousands is not read past: "0,2" is a decimal elsewhere, ten times less than 2.
  for (const text of ['0,2', '0,200', '1,5', '12,34', '1,2345']) assert.equal(typedCredits(text), null, text);
  for (const units of amountsFrom(41)) {
    assert.equal(typedCredits(formatCredits(units)), units, 'what is shown reads back as itself');
    const compact = compactCredits(units);
    assert.equal(typedCredits(compact), compactIn(compact), `${compact} reads back as it says`);
  }
});

test('a count is typed with the same separators and k, M, B or T, as a whole number of what it counts', () => {
  const typed: [string, number][] = [['2000', 2000], ['200k', 200_000], ['1.5k', 1500], ['1,000', 1000]];
  for (const [text, count] of typed) assert.equal(typedCount(text), count, text);
  for (const text of ['', '1.5', '1.2345k', '0,2', '-5']) assert.equal(typedCount(text), null, text);
});

test('decimal amounts add up exactly, however they are grouped', () => {
  const random = generator(9);
  for (let run = 0; run < 300; run++) {
    const units = Array.from({ length: Math.floor(random() * 12) }, () => Math.floor(random() * 1e9));
    const decimals = units.map(() => Math.floor(random() * 7));
    const values = units.map((unit, i) => fromBaseUnits(unit, decimals[i]));
    const exact = units.reduce((sum, unit, i) => sum + BigInt(unit) * 10n ** BigInt(6 - decimals[i]), 0n);
    assert.equal(sumDecimals(values), fromBaseUnits(exact, 6));
    const cut = Math.floor(random() * (values.length + 1));
    assert.equal(sumDecimals([sumDecimals(values.slice(0, cut)), sumDecimals(values.slice(cut))]), sumDecimals(values));
  }
  assert.equal(sumDecimals([]), '0');
});
