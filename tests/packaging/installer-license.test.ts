// The terms the desktop installers show (NSIS, the DMG and the macOS .pkg): the project's
// license word for word, then the terms of use, and credit never written as money.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { ROOT } from '../support/helpers.ts';

const TERMS = 'build/installer/license.txt';
const TERMS_MAC = 'build/installer/license-mac.txt';
const BOM = '﻿';
const pkg = JSON.parse(readFileSync(join(ROOT, 'package.json'), 'utf8'));
const terms = readFileSync(join(ROOT, TERMS), 'utf8');
const termsMac = readFileSync(join(ROOT, TERMS_MAC), 'utf8');

test('the installers\' terms start with the LICENSE file exactly', () => {
  // NSIS reads a UTF-8 text file as such only after a byte-order mark, and the license has a µ.
  assert.ok(terms.startsWith(BOM), 'the file starts with a UTF-8 byte-order mark');
  assert.ok(terms.slice(1).startsWith(readFileSync(join(ROOT, 'LICENSE'), 'utf8')), 'LICENSE, unchanged, comes first');
  assert.match(terms, /^TERMS OF USE$/m);
  // macOS dmgbuild encodes the DMG license with mac_roman, which rejects a UTF-8 BOM.
  assert.equal(termsMac, terms.slice(1), 'the macOS copy has the exact same text without a BOM');
});

test('the installers\' terms write credit as credits, never in dollars', () => {
  assert.ok(!terms.includes('$'));
  assert.doesNotMatch(terms, /dollar/i);
});

test('every installer that shows terms shows this file', () => {
  assert.equal(pkg.build.nsis.license, TERMS, 'nsis');
  for (const target of ['dmg', 'pkg']) assert.equal(pkg.build[target].license, TERMS_MAC, target);
});
