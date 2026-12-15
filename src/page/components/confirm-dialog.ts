// Confirmation, an Alert dialog: https://www.w3.org/WAI/ARIA/apg/patterns/alertdialog/
// Asks one question in the page's own dialog (components/dialog.ts) instead of the browser's
// confirm(), and resolves true only when the owner chose to go ahead. The keyboard starts on
// the safe answer. Looks: styles/components/dialogs.css.
import { esc } from '../shared/ui/escape-html.ts';
import { button } from './button.ts';
import { closeDialog, DIALOG_DESCRIPTION_ID, openDialog } from './dialog.ts';
import { disclosure } from './disclosure.ts';
import { attrs } from './dom.ts';

export interface ConfirmOptions {
  title: string;
  // Plain text; a blank line starts a new paragraph.
  message: string;
  confirmLabel?: string;
  cancelLabel?: string;
  // A choice that destroys something: its button is drawn as dangerous.
  danger?: boolean;
  // Longer text the owner may open before answering, one paragraph per entry.
  details?: { summary: string; paragraphs: string[] };
}

// The dialog's body: the message, any details, and the two answers.
export function confirmBody({ message, confirmLabel = 'OK', cancelLabel = 'Cancel', danger = false, details }: Omit<ConfirmOptions, 'title'>) {
  const paragraphs = message.split(/\n\s*\n/).map(text => `<p>${esc(text.trim())}</p>`).join('');
  const more = details ? disclosure({ summary: details.summary, body: `<div class="prose">${details.paragraphs.map(text => `<p>${esc(text)}</p>`).join('')}</div>` }) : '';
  return `<div${attrs({ class: 'prose', id: DIALOG_DESCRIPTION_ID })}>${paragraphs}</div>${more}
    <div class="modal-actions">${button({ label: cancelLabel, data: { confirm: 'no' } })}${button({ label: confirmLabel, kind: danger ? 'danger' : 'primary', data: { confirm: 'yes' } })}</div>`;
}

export function confirmDialog(options: ConfirmOptions): Promise<boolean> {
  return new Promise(resolve => {
    let answer = false;
    const modal = openDialog({
      title: options.title,
      titleTag: 'h3',
      body: confirmBody(options),
      role: 'alertdialog',
      described: true,
      onClose: () => resolve(answer),
    });
    modal.addEventListener('click', function answered(e) {
      const choice = (e.target as HTMLElement).closest<HTMLElement>('[data-confirm]')?.dataset.confirm;
      if (!choice) return;
      modal.removeEventListener('click', answered);
      answer = choice === 'yes';
      closeDialog();
    });
    modal.querySelector<HTMLElement>('[data-confirm="no"]')?.focus();
  });
}
