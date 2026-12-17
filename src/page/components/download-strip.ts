// Download strip and progress bar, after the meter/progressbar role
// (https://www.w3.org/TR/wai-aria-1.2/#progressbar, as the APG's patterns use it): a bar with
// `role="progressbar"` and its value, the words of how far it got, Pause or Resume, and a Cancel button. The bar's
// width is set through the CSSOM from `data-fill` (components/computed-styles.ts), never written as
// a style attribute. Looks: styles/components/bars.css.
import { esc } from '../shared/ui/escape-html.ts';
import { button } from './button.ts';
import { attrs, classes, dataAttrs } from './dom.ts';

// A share in percent, kept between 0 and 100 and to one decimal.
export const percent = (value: number) => Math.round(Math.max(0, Math.min(100, Number(value) || 0)) * 10) / 10;

export interface BarOptions {
  // How far, in percent.
  value: number;
  // Words drawn on the bar ("42%", "Verifying").
  label?: string;
  // What the bar is for, as its accessible name.
  name?: string;
  tone?: 'warn';
  title?: string;
  className?: string;
  data?: Record<string, unknown>;
}

export function progressBar({ value, label, name, tone, title, className, data = {} }: BarOptions) {
  const pct = percent(value);
  return `<span${attrs({ class: classes('bar', className), 'data-tone': tone, title, role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': pct, 'aria-label': name ?? label ?? null })}${dataAttrs(data)}><i${attrs({ 'data-fill': pct })}></i>${label ? `<span>${esc(label)}</span>` : ''}</span>`;
}

export interface DownloadStripOptions {
  // The download's model id, for the Cancel button.
  modelId: string;
  pct: number;
  status: string;
  // How far it got, in words ("1.2 GB of 4 GB · 12 MB/s").
  detail: string;
}

// Pause for a download that is fetching, Resume for a paused one, and nothing while it is verified.
export function pauseButton(modelId: string, status: string) {
  if (status === 'downloading') return button({ tip: 'Pause this download and keep what arrived', label: 'Pause', small: true, data: { downloadPause: modelId } });
  if (status === 'paused') return button({ tip: 'Go on from what already arrived', label: 'Resume', small: true, kind: 'primary', data: { downloadResume: modelId } });
  return '';
}

// A running or paused download: the bar (full while it is being verified), its words, Pause or Resume, and Cancel.
export const downloadStrip = ({ modelId, pct, status, detail }: DownloadStripOptions) =>
  `${progressBar({ value: status === 'verifying' ? 100 : pct, name: detail, title: detail, className: 'download-bar', tone: status === 'paused' ? 'warn' : undefined })}<span class="mono">${esc(detail)}</span>${pauseButton(modelId, status)}${button({ tip: 'Stop this download and delete what arrived', label: 'Cancel', small: true, data: { downloadCancel: modelId } })}`;
