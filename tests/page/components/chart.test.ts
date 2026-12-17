import { test } from 'node:test';
import assert from 'node:assert/strict';

import { pageModule } from '../../support/page-imports.ts';

// components/chart.ts: a bar chart drawn from figures the page has, with a text equivalent.
const { barChart, barHeight, CHART_PLOT } = await pageModule('components/chart.ts');

const series = [{ key: 'served', label: 'Shared' }, { key: 'used', label: 'Used' }];
const points = [
  { label: '2026-12-14', values: { served: 0, used: 30 } },
  { label: '2026-12-15', values: { served: 60, used: 0 } },
];

test('a bar is as tall as its share of the largest figure, and something is never invisible', () => {
  assert.equal(barHeight(60, 60), CHART_PLOT);
  assert.equal(barHeight(30, 60), CHART_PLOT / 2);
  assert.equal(barHeight(0, 60), 0);
  assert.equal(barHeight(1, 1e9), 1.5);
  assert.equal(barHeight(5, 0), 0);
});

test('the chart is a named image, a bar per figure with its title, and the figures in words', () => {
  const html = barChart({ label: 'Points <per> day', series, points, format: (v: number) => `${v} pts` });
  assert.match(html, /role="img" aria-label="Points &lt;per&gt; day; the largest figure is 60 pts"/);
  assert.equal(html.match(/<rect /g).length, 4);
  assert.match(html, /class="chart-bars__bar chart-bars__bar--served"/);
  assert.match(html, /<title>2026-12-15: 60 pts shared<\/title>/);
  assert.match(html, /<ul class="visually-hidden"><li>2026-12-14: 0 pts shared, 30 pts used<\/li>/);
  assert.doesNotMatch(html, /<per>/);
});

test('an empty run of days still draws a chart with nothing in it', () => {
  const html = barChart({ label: 'Nothing', series, points: [], format: String });
  assert.doesNotMatch(html, /<rect /);
  assert.match(html, /viewBox="0 0 10 100"/);
});

test('a line over the bars shares their scale, may fall below zero, and is named in the legend and the words', () => {
  const html = barChart({ label: 'Points', series, points, format: String, line: { key: 'balance', label: 'Balance', values: [-30, 30] } });
  // The plot spans -30 to 60, so zero is two thirds of the way down.
  assert.match(html, /<line class="chart-bars__base" x1="0" x2="20" y1="66\.66+\d*" y2="66\.66+\d*"\/>/);
  assert.match(html, /<polyline class="chart-bars__line chart-bars__line--balance" points="5,(100|99\.9+\d*) 15,33\.33+\d*"\/>/);
  assert.match(html, /class="chart-bars__key chart-bars__key--balance">Balance</);
  assert.match(html, /<li>2026-12-14: 0 shared, 30 used, -30 balance<\/li>/);
  // A bar of 60 reaches the top: the plot's whole height less the part under zero.
  assert.match(html, /<rect class="chart-bars__bar chart-bars__bar--served" x="11.5" y="0" width="3.5" height="66.6/);
});
