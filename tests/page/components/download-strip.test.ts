import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/download-strip.ts: progress bars and a running download.
const { percent, progressBar, downloadStrip } = await pageModule('components/download-strip.ts');

test('a share is kept between 0 and 100, to one decimal', () => {
  assert.equal(percent(-5), 0);
  assert.equal(percent(150), 100);
  assert.equal(percent(33.333), 33.3);
  assert.equal(percent(Number.NaN), 0);
});

test('a bar is a progressbar whose width comes from data-fill, never a style attribute', () => {
  const html = progressBar({ value: 42, name: 'Shared' });
  assert.match(html, /role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="42" aria-label="Shared"/);
  assert.match(html, /<i data-fill="42"><\/i>/);
  assert.doesNotMatch(html, /style=/);
});

test('a download strip is a full bar while verifying, its words and Cancel', () => {
  const html = downloadStrip({ modelId: 'm1', pct: 10, status: 'verifying', detail: '"><img src=x onerror=alert(1)>' });
  assert.match(html, /aria-valuenow="100"/);
  assert.match(html, /data-download-cancel="m1"/);
  assert.doesNotMatch(html, /<img/);
});
