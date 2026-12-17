// The QR encoder against known vectors: the Reed–Solomon codewords, format and version bits the
// standard and its worked examples give, and whole symbols made by Project Nayuki's reference
// encoder (qrcodegen 1.8 for Python: `QrCode.encode_segments([QrSegment.make_bytes(text.encode())],
// QrCode.Ecc.MEDIUM, 1, 40, mask, False)`), compared module for module by hash.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';

import { dataCodewords, formatBits, MAX_VERSION, qrMatrix, qrSvg, reedSolomon, versionBits } from '../../../src/shared/ui/qr-code.ts';

const rows = (matrix: boolean[][]) => matrix.map(row => row.map(dark => (dark ? '1' : '0')).join(''));
const digest = (matrix: boolean[][]) => createHash('sha256').update(rows(matrix).join('\n')).digest('hex');

test('Reed–Solomon codewords match the standard\'s worked example (1-M "HELLO WORLD")', () => {
  const data = [32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236, 17, 236, 17];
  assert.deepEqual(reedSolomon(data, 10), [196, 35, 39, 119, 235, 215, 231, 226, 93, 23]);
});

test('format bits for level M and every mask, and version bits, are the standard\'s', () => {
  const formats = ['101010000010010', '101000100100101', '101111001111100', '101101101001011', '100010111111001', '100000011001110', '100111110010111', '100101010100000'];
  formats.forEach((bits, mask) => assert.equal(formatBits(mask).toString(2).padStart(15, '0'), bits, `mask ${mask}`));
  assert.equal(versionBits(7).toString(2).padStart(18, '0'), '000111110010010100');
  assert.equal(versionBits(40).toString(2).padStart(18, '0'), '101000110001101001');
});

test('data capacity at level M is the standard\'s, from version 1 to 40', () => {
  assert.deepEqual([1, 2, 3, 4, 5, 6, 7, 10, 40].map(dataCodewords), [16, 28, 44, 64, 86, 108, 124, 216, 2334]);
});

// [text, mask forced or null, version, mask chosen, SHA-256 of the rows ('1' dark, '0' light, joined by newlines), first row, ninth row]
const REFERENCE: [string, number | null, number, number, string, string, string][] = [
  ['uswarm', null, 1, 2, '0209d5075143fb43a165e26a27d17bb08bc5fd20f867ceb2f6456d01783dd06e', '111111100101001111111', '101111100100101111100'],
  ['0123456789abcdef0123456789abcdef', null, 3, 2, 'f9dd95b0518aded76f4edce6564129e6116f17b8d502ad28a32ff149e196d953', '11111110001101110001001111111', '10111110010010001110101111100'],
  ['µSwarm – ünïcode ✓', null, 2, 2, '3c98638a05e7113e3d4cfc033de3410383a9c56b3e2ef69e2a4f23dc70792e73', '1111111000100000101111111', '1011111001111111001111100'],
  ['A'.repeat(150), null, 8, 3, '6083ea84067d0179067efda2697e224d5afcc52a1a9bae701a59cdb5cfac7dd8', '1111111011001101010000011100011100011000101111111', '1011011100110100111100111111110001110000101001011'],
  [`uswarm-invite:${'x'.repeat(400)}`, null, 16, 0, '07e6c55a1e82de8c191674b0f9c6b38a4ed0ab0dc1cbc1ba308adecb5c4226ef', '111111100111111001001101001111101110111011101110110010101010101110110000001111111', '101010100111100110110100111110011011101110111011111110101010101010101011100010010'],
  ['B'.repeat(1000), null, 26, 1, '475ab8c9d621b86483618760fc111db1d9b3059b3162e56ff444dbd241b98c65', '1111111011001110001000000011100011111010000100111101110111011101110111000101110111011101110110111101110111011111001111111', '1010001100110110000010000110111111111010110001110111011111111111011101110111011101111111111101110111011101110110100100101'],
  ['uswarm', 3, 1, 3, '62073adf7dbf42db954f03886e282cdd2576b3471d57b894756eac9df69acf39', '111111101101001111111', '101101110010001001011'],
  ['A'.repeat(150), 6, 8, 6, '70dccfbdbe4df34d06c5b976dfb141d37652bab13e993d95de46db898bf4430c', '1111111011111011100110101010101010101100101111111', '1001111111111101110101111110111000111001110010111'],
];

test('whole symbols match another encoder\'s, module for module, with the mask it chose or the one forced', () => {
  for (const [text, mask, version, , sha, row0, row8] of REFERENCE) {
    const matrix = qrMatrix(text, mask === null ? {} : { mask });
    assert.equal(matrix.length, version * 4 + 17, `${text.slice(0, 20)}: version ${version}`);
    assert.equal(rows(matrix)[0], row0, `${text.slice(0, 20)}: first row`);
    assert.equal(rows(matrix)[8], row8, `${text.slice(0, 20)}: ninth row (format bits)`);
    assert.equal(digest(matrix), sha, `${text.slice(0, 20)}: every module`);
  }
});

test('text too long for any version gives no code, and the SVG is escaped and sized for a quiet zone', () => {
  assert.equal(qrMatrix('x'.repeat(2331))?.length, MAX_VERSION * 4 + 17);
  assert.equal(qrMatrix('x'.repeat(2332)), null);
  assert.equal(qrSvg('x'.repeat(2332), 'too long'), '');
  const svg = qrSvg('uswarm', 'Peer "ID" <yours>');
  assert.match(svg, /viewBox="0 0 29 29"/);
  assert.match(svg, /aria-label="Peer &quot;ID&quot; &lt;yours&gt;"/);
  assert.ok(!svg.includes('style='), 'no inline style');
});
