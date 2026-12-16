// Copy button, a Button (https://www.w3.org/WAI/ARIA/apg/patterns/button/) that copies a text to
// the clipboard and says "Copied" on itself for a moment. A button drawn by `copyButton` carries
// its text in `data-copy`; `wireCopyButtons` answers every such button under a view's root with
// one listener. Looks: styles/components/buttons.css.
import { button } from './button.ts';
import type { ButtonOptions } from './button.ts';
import { setHtml } from './dom.ts';
import { icon } from './icon.ts';

export const COPIED_NOTICE_MS = 1500;

// A button that copies `text`. `label` defaults to "Copy".
export const copyButton = (text: string, options: Partial<ButtonOptions> = {}) =>
  button({ label: 'Copy', tip: 'Copy it to the clipboard', small: options.kind !== 'inline', ...options, data: { ...options.data, copy: text } });

// A copy button drawn as its icon (the copy icon), named by `ariaLabel`, which shows its icon again
// after saying "Copied"; answered by `wireCopyButtons` like any other.
export const copyIconButton = (text: string, ariaLabel: string, options: Partial<ButtonOptions> = {}) =>
  button({ tip: 'Copy it to the clipboard', ...options, ariaLabel, html: icon('copy'), data: { ...options.data, copy: text, copyIcon: true } });

export async function writeClipboard(text: string) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall back to execCommand when Clipboard API permission is unavailable.
    }
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.className = 'copy-button__buffer';
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand('copy');
  } finally {
    ta.remove();
  }
  return ok;
}

export interface CopyOptions {
  // What the button says once the text is copied ("Copied" unless given).
  copiedLabel?: string;
  // Called once the button shows its own label again, for a button whose label is drawn elsewhere.
  onRestored?: () => void;
}

// Copies `text` and tells so on `button` for a moment, keeping its width.
export async function copyText(button: HTMLButtonElement | HTMLElement, text: string, { copiedLabel = 'Copied', onRestored }: CopyOptions = {}) {
  if (button.dataset.copying) return;
  const label = button.textContent;
  const width = button.offsetWidth;
  button.dataset.copying = '1';
  if (width) button.style.setProperty('min-width', `${width}px`);
  (button as HTMLButtonElement).disabled = true;
  try {
    const ok = await writeClipboard(text);
    if (!ok) throw new Error('Clipboard write failed');
    button.textContent = copiedLabel;
  } catch (e) {
    console.warn('[copy] could not copy:', e);
    button.textContent = 'Could not copy';
  }
  setTimeout(() => {
    delete button.dataset.copying;
    button.style.setProperty('min-width', '');
    button.textContent = label;
    (button as HTMLButtonElement).disabled = false;
    onRestored?.();
  }, COPIED_NOTICE_MS);
}

// One listener on `root` for every copy button drawn inside it, now or later.
export function wireCopyButtons(root: HTMLElement) {
  root.addEventListener('click', e => {
    const copy = (e.target as HTMLElement).closest<HTMLElement>('[data-copy]');
    if (!copy || !root.contains(copy)) return;
    const drawn = copy.dataset.copyIcon ? copy.innerHTML : null;
    copyText(copy, copy.dataset.copy, { onRestored: drawn === null ? undefined : () => setHtml(copy, drawn) });
  });
}
