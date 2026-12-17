// Chat: the images attached to the message being written, for a model that takes images.
// Each is kept as a data URL (the page's policy allows `img-src data:`, so a thumbnail shows it
// as it is), scaled down first where it would be larger than one stored image may be.
import { CHAT_IMAGE_TYPES, MAX_CHAT_IMAGES, MAX_STORED_IMAGE_CHARS, validImage } from '../../shared/ui/conversations.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { button } from '../../components/button.ts';
import { $, into } from '../../components/dom.ts';
import { icon } from '../../components/icon.ts';
import { showStatus } from '../../components/toast.ts';

// The images attached to the message being written, as data URLs.
export const attachments: string[] = [];

const readAsDataUrl = (blob: Blob) => new Promise<string>((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(String(reader.result));
  reader.onerror = () => reject(reader.error);
  reader.readAsDataURL(blob);
});

// The longest side a scaled-down image starts at, and the least it is taken to.
const LONGEST_SIDE = 1536;
const LEAST_SIDE = 256;

// A picture as a data URL that fits MAX_STORED_IMAGE_CHARS: as it is when it fits, else drawn
// smaller as WebP (which keeps transparency) until it does. Null for a file that is not an image
// the node takes or that cannot be read.
async function storableImage(file: File): Promise<string | null> {
  if (!CHAT_IMAGE_TYPES.includes(file.type)) return null;
  const original = await readAsDataUrl(file).catch(() => null);
  if (original && validImage(original)) return original;
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    return null;
  }
  const canvas = document.createElement('canvas');
  for (let side = LONGEST_SIDE; side >= LEAST_SIDE; side = Math.floor(side * 0.75)) {
    const scale = Math.min(1, side / Math.max(bitmap.width, bitmap.height));
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/webp', 0.85));
    const url = blob && await readAsDataUrl(blob).catch(() => null);
    if (url && url.length <= MAX_STORED_IMAGE_CHARS && validImage(url)) {
      bitmap.close();
      return url;
    }
  }
  bitmap.close();
  return null;
}

// Attaches the images among `files`, up to MAX_CHAT_IMAGES in all, and says what was left out.
export async function attachFiles(files: Iterable<File>) {
  let skipped = 0;
  let over = 0;
  for (const file of files) {
    if (attachments.length >= MAX_CHAT_IMAGES) {
      over++;
      continue;
    }
    const url = await storableImage(file);
    if (url) attachments.push(url);
    else skipped++;
  }
  const left = [
    skipped && `${skipped === 1 ? 'One file was' : `${skipped} files were`} not attached: only PNG, JPEG, GIF and WebP images that can be read.`,
    over && `A message carries at most ${MAX_CHAT_IMAGES} images.`,
  ].filter(Boolean).join(' ');
  showStatus($('chat-attach-status'), left, left ? 'err' : '', { clearAfter: left ? 8000 : 0 });
  renderAttachments(true);
}

export function clearAttachments() {
  attachments.length = 0;
  renderAttachments(true);
}

// Draws the attached images, each with a button that takes it off, while the model takes images.
export function renderAttachments(accepted: boolean) {
  const tray = $('chat-attachments');
  tray.hidden = !accepted || !attachments.length;
  into(tray).html = attachments.map((url, index) => `<figure class="composer__image">
      <img class="composer__thumb" src="${esc(url)}" alt="${esc(`Attached image ${index + 1}`)}">
      ${button({ tip: 'Take this image off the message', html: icon('close'), kind: 'bare', className: 'chat-icon composer__unattach', ariaLabel: `Remove image ${index + 1}`, data: { unattach: index } })}
    </figure>`).join('');
}

// Wires the attach button, the file picker, pasted images and the remove buttons; composer.ts calls it once.
export function mountAttachments(accepted: () => boolean) {
  $('chat-attach').addEventListener('click', () => ($('chat-attach-input') as HTMLInputElement).click());
  $('chat-attach-input').addEventListener('change', async (e: Event & { target: HTMLInputElement }) => {
    await attachFiles([...e.target.files]);
    e.target.value = '';
    $('chat-prompt').focus();
  });
  $('chat-prompt').addEventListener('paste', (e: ClipboardEvent) => {
    const files = [...(e.clipboardData?.files ?? [])].filter(file => file.type.startsWith('image/'));
    if (!files.length || !accepted()) return;
    e.preventDefault();
    attachFiles(files);
  });
  $('chat-attachments').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const control = e.target.closest<HTMLElement>('[data-unattach]');
    if (!control) return;
    attachments.splice(Number(control.dataset.unattach), 1);
    renderAttachments(true);
    $('chat-prompt').focus();
  });
}
