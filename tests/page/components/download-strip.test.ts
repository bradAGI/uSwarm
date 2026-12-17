import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';
import { HOSTILE, assertEscaped } from '../../support/escaping.ts';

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
  const html = downloadStrip({ modelId: 'm1', pct: 10, status: 'verifying', detail: HOSTILE });
  assert.match(html, /aria-valuenow="100"/);
  assert.match(html, /data-download-cancel="m1"/);
  // In the bar's title and accessible name, and in the words beside it.
  assertEscaped(html, 3);
});

test('a fetching download offers Pause, a paused one Resume, and one being verified neither', () => {
  const fetching = downloadStrip({ modelId: 'm1', pct: 40, status: 'downloading', detail: '40%' });
  assert.match(fetching, /data-download-pause="m1"/);
  assert.doesNotMatch(fetching, /data-download-resume/);
  const paused = downloadStrip({ modelId: 'm1', pct: 40, status: 'paused', detail: 'Paused at 40%' });
  assert.match(paused, /data-download-resume="m1"/);
  assert.match(paused, /data-tone="warn"/);
  assert.match(paused, /data-download-cancel="m1"/);
  const verifying = downloadStrip({ modelId: 'm1', pct: 100, status: 'verifying', detail: 'Verifying' });
  assert.doesNotMatch(verifying, /data-download-(pause|resume)/);
});
