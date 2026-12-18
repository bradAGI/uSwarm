// The page's keyboard shortcuts: Ctrl/Cmd+1 to 9 switch to the sidebar's views, and `?` opens the
// list of every shortcut the page answers to (a dialog, components/dialog.ts), as does Settings ›
// General › Help and the desktop app's Help menu (`#shortcuts`, views/shell/hash-route.ts). The
// other shortcuts are wired where they act; this list names them all, so add a new one here too.
import { esc } from '../../shared/ui/escape-html.ts';
import { getState } from '../../store/store.ts';
import { button } from '../../components/button.ts';
import { isDialogOpen, openDialog } from '../../components/dialog.ts';
import { $ } from '../../components/dom.ts';
import { shortcutViews, switchView } from './sidebar.ts';

const MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
const MOD = MAC ? '⌘' : 'Ctrl';

// Every shortcut, by where it works: its keys (each a <kbd>), and what it does.
function shortcutGroups() {
  return [
    {
      title: 'Anywhere',
      rows: [
        [['?'], 'Show this list'],
        ...shortcutViews().map((item, i) => [[MOD, String(i + 1)], `Go to ${item.label}`]),
        [['Esc'], 'Close a menu, a dialog or the sidebar drawer'],
      ],
    },
    { title: 'Chat', rows: [[[MOD, 'N'], 'Start a new chat'], [['Enter'], 'Send the message'], [['Shift', 'Enter'], 'Start a new line']] },
    {
      title: 'Library, Peers and Get Models',
      rows: [
        [['/'], 'Search or filter the list'],
        [[MOD, 'J'], 'Show or hide the details pane (also in Friends & Devices and GPU Pool)'],
        [['↑'], 'Select the row above'],
        [['↓'], 'Select the row below'],
      ],
    },
    { title: 'Library', rows: [[['Enter'], 'Chat with the selected model'], [['Space'], 'Share the selected model, or stop'], [['→'], 'Open a listing\'s copies'], [['←'], 'Close them'], [['Shift', 'F10'], 'Open the row\'s menu']] },
    { title: 'Settings', rows: [[['Esc'], 'Clear the search box']] },
  ];
}

const keys = (combo: string[]) => combo.map(key => `<kbd>${esc(key)}</kbd>`).join('<span class="shortcuts__plus" aria-hidden="true">+</span>');

export function openShortcuts() {
  const groups = shortcutGroups().map(group => `<section class="shortcuts__group"><h3 class="shortcuts__title">${esc(group.title)}</h3><dl class="shortcuts__list">${group.rows.map(([combo, what]) => `<div class="shortcuts__row"><dt>${keys(combo as string[])}</dt><dd>${esc(what as string)}</dd></div>`).join('')}</dl></section>`).join('');
  const note = MAC ? '' : '<p class="hint">In a browser tab the browser may keep Ctrl+1 to 9 for its own tabs; the desktop app always gives them to the page.</p>';
  openDialog({
    title: 'Keyboard shortcuts',
    body: `<div class="shortcuts">${groups}</div>${note}<div class="modal-actions">${button({ tip: 'Close the list', label: 'Close', attributes: { 'data-close': '' } })}</div>`,
  });
}

const typing = (target: EventTarget | null) => target instanceof HTMLElement && Boolean(target.closest('input, textarea, select, [contenteditable]'));

// Wires the shortcuts; app.ts calls it once, in page order.
export function mountShortcuts() {
  $('settings-open-shortcuts').addEventListener('click', openShortcuts);
  document.addEventListener('keydown', e => {
    if (e.defaultPrevented || isDialogOpen()) return;
    if (e.key === '?' && !e.ctrlKey && !e.metaKey && !e.altKey && !typing(e.target)) {
      e.preventDefault();
      openShortcuts();
      return;
    }
    const digit = /^Digit([1-9])$/.exec(e.code)?.[1];
    if (digit && (MAC ? e.metaKey : e.ctrlKey) && !e.altKey && !e.shiftKey) {
      const item = shortcutViews()[Number(digit) - 1];
      if (!item) return;
      e.preventDefault();
      switchView(item.view, item.filter ?? getState().modelFilter);
    }
  });
}
