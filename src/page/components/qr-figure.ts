// QR figure: text another device should read (an invite, a peer id, an address) drawn as a QR
// code (src/shared/ui/qr-code.ts), with a caption under it. Nothing for text too long for any QR
// code, so a view can always place one. Looks: styles/components/qr-figure.css.
import { esc } from '../shared/ui/escape-html.ts';
import { qrSvg } from '../shared/ui/qr-code.ts';
import { attrs, classes } from './dom.ts';

export interface QrFigureOptions {
  // What the code holds, and what it is named for assistive technology.
  text: string;
  label: string;
  // A line under the code, in plain text.
  caption?: string;
  // A size of the view's own beside `qr-figure` (`qr-figure--small`).
  className?: string;
}

export function qrFigure({ text, label, caption = '', className }: QrFigureOptions): string {
  const svg = text ? qrSvg(text, label) : '';
  if (!svg) return '';
  return `<figure${attrs({ class: classes('qr-figure', className) })}>${svg}${caption ? `<figcaption class="qr-figure__caption">${esc(caption)}</figcaption>` : ''}</figure>`;
}
