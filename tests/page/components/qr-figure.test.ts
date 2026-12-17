import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/qr-figure.ts: a QR code with its caption.
const { qrFigure } = await pageModule('components/qr-figure.ts');

test('a figure holds the code and its caption, escaped, with no inline style', () => {
  const html = qrFigure({ text: 'uswarm-invite:abc', label: 'Invite <code>', caption: 'Scan "this"', className: 'qr-figure--small' });
  assert.match(html, /^<figure class="qr-figure qr-figure--small"><svg class="qr-code"/);
  assert.match(html, /aria-label="Invite &lt;code&gt;"/);
  assert.match(html, /<figcaption class="qr-figure__caption">Scan &quot;this&quot;<\/figcaption><\/figure>$/);
  assert.doesNotMatch(html, /style=/);
});

test('nothing is drawn for no text, or text too long for any QR code', () => {
  assert.equal(qrFigure({ text: '', label: 'x' }), '');
  assert.equal(qrFigure({ text: 'x'.repeat(3000), label: 'x' }), '');
});
