// Chart: a bar chart of a few series over a run of days, drawn as SVG from figures the page
// already has. Colours come from tokens through classes (`chart-bars__bar--<series>`), each bar
// names its day and figure (<title>), and the whole chart is an image named by `label`, with the
// figures written out in a visually hidden list beside it: the table under it stays the source
// (https://www.w3.org/WAI/WCAG22/Understanding/non-text-content). Only Studio shows it
// (styles/design/); Classic hides it. Looks: styles/components/chart.css.
import { esc } from '../shared/ui/escape-html.ts';
import { attrs } from './dom.ts';

export interface ChartSeries {
  // A token-safe key, used in class names (`served`, `used`).
  key: string;
  label: string;
}

export interface ChartPoint {
  // The day or bucket, as it is read ("2026-12-15").
  label: string;
  values: Record<string, number>;
}

export interface BarChartOptions {
  // The chart's accessible name: what it shows.
  label: string;
  series: ChartSeries[];
  points: ChartPoint[];
  // A figure as it is read ("1,200 points").
  format: (value: number) => string;
}

// The SVG's own units: each bucket is 10 wide, the plot 100 tall.
export const CHART_UNIT = 10;
export const CHART_PLOT = 100;

// The tallest a bar reaches, in the plot's units, for a value against the largest one: never
// more than the plot, and a value above nothing at least a sliver, so that it can be seen.
export function barHeight(value: number, largest: number) {
  if (!(value > 0) || !(largest > 0)) return 0;
  return Math.max(1.5, Math.min(CHART_PLOT, (value / largest) * CHART_PLOT));
}

export function barChart({ label, series, points, format }: BarChartOptions) {
  const largest = Math.max(0, ...points.flatMap(point => series.map(one => point.values[one.key] ?? 0)));
  const width = Math.max(1, points.length) * CHART_UNIT;
  // The bars of a bucket share its width, with a gap on each side.
  const barWidth = (CHART_UNIT - 3) / Math.max(1, series.length);
  const bars = points.map((point, i) => series.map((one, j) => {
    const value = point.values[one.key] ?? 0;
    const height = barHeight(value, largest);
    return `<rect${attrs({ class: `chart-bars__bar chart-bars__bar--${one.key}`, x: i * CHART_UNIT + 1.5 + j * barWidth, y: CHART_PLOT - height, width: barWidth, height, rx: 1 })}><title>${esc(`${point.label}: ${format(value)} ${one.label.toLowerCase()}`)}</title></rect>`;
  }).join('')).join('');
  const legend = series.map(one => `<span${attrs({ class: `chart-bars__key chart-bars__key--${one.key}` })}>${esc(one.label)}</span>`).join('');
  const figures = points.map(point => `<li>${esc(point.label)}: ${series.map(one => `${esc(format(point.values[one.key] ?? 0))} ${esc(one.label.toLowerCase())}`).join(', ')}</li>`).join('');
  const span = points.length ? `${points[0].label} to ${points.at(-1).label}` : '';
  return `<figure class="chart-bars">
    <figcaption class="chart-bars__legend">${legend}<span class="chart-bars__span">${esc(span)}</span></figcaption>
    <svg${attrs({ class: 'chart-bars__plot', viewBox: `0 0 ${width} ${CHART_PLOT}`, preserveAspectRatio: 'none', role: 'img', 'aria-label': `${label}; the largest figure is ${format(largest)}` })}><line class="chart-bars__base" x1="0" x2="${width}" y1="${CHART_PLOT}" y2="${CHART_PLOT}"/>${bars}</svg>
    <ul class="visually-hidden">${figures}</ul>
  </figure>`;
}
