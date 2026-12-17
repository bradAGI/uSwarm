// Chat: the list of conversations.
import { conversationMarkdown, conversationTitle, markdownFileName, matchesSearch, newConversation, sortedConversations } from '../../shared/ui/conversations.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { chats, currentChat, exportHistory, preservePendingChats, resumeChats, saveChats, trimChats } from '../../store/conversations.ts';
import { getState, subscribe, update } from '../../store/store.ts';
import { button } from '../../components/button.ts';
import { $, into } from '../../components/dom.ts';
import { icon } from '../../components/icon.ts';
import { menuItem, openContextMenu, wireMenuKeys } from '../../components/context-menu.ts';
import { saveFile } from '../../lib/save-file.ts';
import { renderChat } from './messages.ts';
import { textInput } from '../../components/form-field.ts';

export const NO_MODEL_NOTICE = 'No model can answer yet. Add an engine, or wait for a peer that serves one.';
export const SAMPLE_PROMPTS = [
  'Explain quantum computing in simple terms',
  'Write a short poem about the ocean',
  'What are the pros and cons of remote work?',
  'Help me brainstorm a creative project idea',
];
// The reply being written in each busy conversation, by conversation id: aborting it stops the reply.
export const inFlight = new Map();

// --- The list of conversations ---
// The conversations the search box lets through, pinned ones first.
const shownConversations = () => {
  const query = ($('chat-search') as HTMLInputElement).value;
  return sortedConversations(chats.conversations).filter(conversation => matchesSearch(conversation, query));
};

export function renderConversations() {
  const shown = shownConversations();
  into($('conversations')).html = shown.map(conversation => {
    const name = conversationTitle(conversation);
    const current = conversation.id === chats.current;
    const edit = getState().rowEdit?.id === conversation.id ? getState().rowEdit.mode : 'none';
    const pinned = Boolean(conversation.pinned);
    const row = {
      none: `${button({ label: name, kind: 'bare', className: 'conversation-open', tip: 'Open this conversation', data: { act: 'open' }, attributes: { 'aria-current': String(current) } })}
        ${button({ tip: pinned ? 'Unpin this conversation from the top of the list' : 'Pin this conversation to the top of the list', html: icon('pin'), kind: 'bare', className: 'chat-icon conversation__pin', ariaLabel: `Pin ${name}`, pressed: pinned, data: { act: 'pin' } })}
        ${button({ tip: 'Rename this conversation', html: icon('edit'), kind: 'bare', className: 'chat-icon', ariaLabel: `Rename ${name}`, data: { act: 'rename' } })}
        ${button({ tip: 'Delete this conversation (asks first)', html: icon('trash'), kind: 'bare', className: 'chat-icon', ariaLabel: `Delete ${name}`, data: { act: 'confirm' } })}`,
      rename: textInput({ value: name, maxLength: 80, ariaLabel: 'Name of this conversation' }),
      delete: `<span>Delete?</span>
        ${button({ tip: 'Delete this conversation for good', label: 'Delete', className: 'chat-danger', ariaLabel: `Delete ${name} for good`, data: { act: 'delete' } })}
        ${button({ tip: 'Keep this conversation', label: 'Keep', ariaLabel: `Keep ${name}`, data: { act: 'keep' } })}`,
    }[edit];
    return `<li class="conversation" data-id="${esc(conversation.id)}"${current ? ' data-current' : ''}${pinned ? ' data-pinned' : ''}${inFlight.has(conversation.id) ? ' data-busy' : ''}>${row}</li>`;
  }).join('') || `<li class="conversation conversation--none">${esc('No conversation matches')}</li>`;
}

// Redraws the list with one row in `mode` (`rename`, `delete` or `none`) and moves the keyboard to `focus` in it.
function editRow(id, mode, focus) {
  update({ rowEdit: mode === 'none' ? null : { id, mode } });
  renderConversations();
  const target = $('conversations').querySelector<HTMLInputElement>(`[data-id="${CSS.escape(id)}"] ${focus}`);
  target.focus();
  if (mode === 'rename') target.select();
}

export function showConversationList(open) {
  $('chat-list').classList.toggle('open', open);
  $('chat-list-toggle').setAttribute('aria-expanded', String(open));
}

function openConversation(id) {
  chats.current = id;
  update({ rowEdit: null });
  update({ editingIndex: null });
  update({ pinnedToEnd: true });
  saveChats();
  showConversationList(false);
  renderChat();
}

const CONVERSATION_ACTIONS = {
  open: conversation => openConversation(conversation.id),
  rename: conversation => editRow(conversation.id, 'rename', 'input'),
  pin(conversation) {
    if (conversation.pinned) delete conversation.pinned;
    else conversation.pinned = true;
    saveChats();
    renderConversations();
    $('conversations').querySelector<HTMLElement>(`[data-id="${CSS.escape(conversation.id)}"] [data-act="pin"]`)?.focus();
  },
  confirm: conversation => editRow(conversation.id, 'delete', '[data-act="keep"]'),
  keep: conversation => editRow(conversation.id, 'none', '[data-act="confirm"]'),
  delete(conversation) {
    inFlight.get(conversation.id)?.abort();
    chats.conversations.splice(chats.conversations.indexOf(conversation), 1);
    if (!chats.conversations.length) chats.conversations.push(newConversation(conversation));
    openConversation(currentChat()?.id ?? chats.conversations[0].id);
    ($('conversations').querySelector<HTMLElement>('[aria-current="true"]') ?? $('chat-search')).focus();
  },
};

// An empty name goes back to the start of the first message.
function storeName(input) {
  chats.conversations.find(c => c.id === getState().rowEdit.id).title = input.value.trim();
  saveChats();
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountConversationList() {
  subscribe(({ chatSaveIssue }, patch) => {
    if (!('chatSaveIssue' in patch)) return;
    $('chat-save-issue').hidden = !chatSaveIssue;
    $('chat-trim').hidden = (chatSaveIssue !== 'limit' && chatSaveIssue !== 'changed') || inFlight.size > 0;
    if (chatSaveIssue) $('chat-save-reason').textContent = {
      limit: 'Changes unsaved. Chat history is full. Export chats from Conversations before trimming older chats and messages.',
      changed: 'History changed after the warning. Export the updated chats before trimming.',
      unreadable: 'Saved history could not be read. It was left untouched. Export this tab’s chats before leaving.',
      storage: 'Changes unsaved. Check browser storage and export chats from Conversations before leaving.',
      conflict: 'Changes unsaved. Another tab changed this history. Export chats from Conversations before reloading.',
    }[chatSaveIssue];
  });
  saveChats();
  // A hidden tab can still finish a save under the lock before the browser freezes it.
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && inFlight.size) saveChats();
  });
  addEventListener('pagehide', preservePendingChats);
  addEventListener('pageshow', event => { if (event.persisted) resumeChats(); });
  $('chat-trim').addEventListener('click', async () => {
    if (!inFlight.size && await trimChats()) renderChat();
  });
  const exportButton = $('chat-export');
  const exportMenu = $('chat-export-menu');
  const closeExportMenu = (restoreFocus: boolean) => {
    if (exportMenu.hidden) return;
    exportMenu.hidden = true;
    exportButton.setAttribute('aria-expanded', 'false');
    if (restoreFocus) exportButton.focus();
  };
  exportButton.addEventListener('click', () => {
    if (!exportMenu.hidden) return closeExportMenu(false);
    const open = currentChat();
    const items = [
      menuItem({ label: 'JSON', html: icon('download'), trailingHtml: '<span class="ctx-hint">every conversation</span>', data: { exportAs: 'json' }, tip: 'Save every conversation to a JSON file' }),
      menuItem({ label: 'Markdown', html: icon('download'), trailingHtml: '<span class="ctx-hint">this conversation</span>', data: { exportAs: 'markdown' }, disabled: !open?.messages.length, tip: open?.messages.length ? 'Save the open conversation to a Markdown file' : 'Open a conversation with messages to save it as Markdown' }),
    ];
    exportMenu.hidden = false;
    exportButton.setAttribute('aria-expanded', 'true');
    const box = exportButton.getBoundingClientRect();
    openContextMenu(exportMenu, items.join(''), box.left, box.bottom + 4);
    if (box.bottom + 4 + exportMenu.offsetHeight > innerHeight) openContextMenu(exportMenu, items.join(''), box.left, box.top - 4 - exportMenu.offsetHeight);
  });
  wireMenuKeys(exportMenu);
  exportMenu.addEventListener('keydown', e => {
    if (e.key === 'Escape' || e.key === 'Tab') { if (e.key === 'Escape') e.preventDefault(); closeExportMenu(e.key === 'Escape'); }
  });
  exportMenu.addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const kind = e.target.closest<HTMLElement>('[data-export-as]')?.dataset.exportAs;
    if (!kind) return;
    closeExportMenu(true);
    if (kind === 'json') saveFile('uswarm-chats.json', JSON.stringify(exportHistory()), 'application/json');
    else saveFile(markdownFileName(currentChat()), conversationMarkdown(currentChat()), 'text/markdown');
  });
  document.addEventListener('pointerdown', (e: PointerEvent & { target: HTMLElement }) => {
    if (!exportMenu.hidden && !exportMenu.contains(e.target) && !exportButton.contains(e.target)) closeExportMenu(false);
  });

  $('conversations').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const action = CONVERSATION_ACTIONS[e.target.closest<HTMLElement>('[data-act]')?.dataset.act];
    const id = e.target.closest<HTMLElement>('[data-id]')?.dataset.id;
    if (action) action(chats.conversations.find(c => c.id === id));
  });
  $('conversations').addEventListener('keydown', e => {
    if (!getState().rowEdit || (e.key !== 'Enter' && e.key !== 'Escape')) return;
    // Enter on a button of the delete question presses that button, as anywhere else.
    if (getState().rowEdit.mode === 'delete' && e.key === 'Enter') return;
    if (getState().rowEdit.mode === 'rename' && e.key === 'Enter') storeName(e.target);
    editRow(getState().rowEdit.id, 'none', '[data-act="open"]');
    e.preventDefault();
    // Escape here ends the edit and nothing more: the list stays open.
    e.stopPropagation();
  });
  // Leaving the field keeps the name, and leaves the keyboard wherever it went.
  $('conversations').addEventListener('focusout', (e: FocusEvent & { target: HTMLInputElement }) => {
    if (getState().rowEdit?.mode !== 'rename' || !e.target.matches('input')) return;
    storeName(e.target);
    update({ rowEdit: null });
    renderConversations();
  });
  // The search box: typing filters the list, Enter opens the first match, Escape clears it, and
  // the Down arrow moves to the list.
  $('chat-search').addEventListener('input', renderConversations);
  $('chat-search').addEventListener('keydown', (e: KeyboardEvent & { target: HTMLInputElement }) => {
    const first = shownConversations()[0];
    if (e.key === 'Enter' && first) {
      e.preventDefault();
      openConversation(first.id);
    } else if (e.key === 'Escape' && e.target.value) {
      e.preventDefault();
      e.stopPropagation();
      e.target.value = '';
      renderConversations();
    } else if (e.key === 'ArrowDown' && first) {
      e.preventDefault();
      $('conversations').querySelector<HTMLElement>('[data-act="open"]')?.focus();
    }
  });
  $('chat-new').addEventListener('click', () => {
    const open = currentChat();
    // A conversation nothing was said in yet is the new one already.
    if (open.messages.length) {
      chats.conversations.unshift(newConversation(open));
      openConversation(chats.conversations[0].id);
    }
    showConversationList(false);
    $('chat-prompt').focus();
  });
  // The list open over a narrow chat closes at a tap beside it, as the sections' drawer does.
  $('view-chat').addEventListener('click', e => {
    // The path is read as the click was made: a row that redrew itself (pin, rename) has left the page by now.
    if ($('chat-list').classList.contains('open') && !e.composedPath().some(el => el === $('chat-list') || el === $('chat-list-toggle'))) showConversationList(false);
  });
  $('chat-list-toggle').addEventListener('click', () => {
    if (matchMedia('(max-width: 1023px)').matches) showConversationList(!$('chat-list').classList.contains('open'));
    else {
      const collapsed = $('chat-list').classList.toggle('collapsed');
      $('chat-list-toggle').setAttribute('aria-expanded', String(!collapsed));
    }
  });
}
