// Copying text to the clipboard, with a moment of "Copied" on the button that did it.
import { getState } from '../store/store.ts';
import { renderStatusBar } from '../views/shell/status-bar.ts';

const COPIED_NOTICE_MS = 1500;

export async function writeClipboard(text) {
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
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  ta.style.pointerEvents = 'none';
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

export async function copyText(button, text) {
  if (button.dataset.copying) return;
  const label = button.textContent;
  const width = button.offsetWidth;
  button.dataset.copying = '1';
  if (width) button.style.minWidth = `${width}px`;
  button.disabled = true;
  const keepLabel = button.id === 'self-id';
  try {
    const ok = await writeClipboard(text);
    if (!ok) throw new Error('Clipboard write failed');
    button.textContent = keepLabel ? `${label.replace(/\s*⧉$/, '')} ✓` : 'Copied';
  } catch (e) {
    console.warn('[copy] could not copy:', e);
    button.textContent = 'Could not copy';
  }
  setTimeout(() => {
    delete button.dataset.copying;
    button.style.minWidth = '';
    button.textContent = label;
    button.disabled = false;
    // TODO(framework): the status bar draws this node's id on the button; a component of its own
    // would draw its label again instead of the status bar being redrawn from here.
    if (keepLabel && getState().node) renderStatusBar();
  }, COPIED_NOTICE_MS);
}
