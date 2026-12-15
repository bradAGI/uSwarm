// Chat: the list of conversations.
import { conversationTitle, newConversation } from '../../shared/ui/conversations.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { chats, currentChat, dropLegacyHistory, saveChats } from '../../store/conversations.ts';
import { getState, update } from '../../store/store.ts';
import { button } from '../../components/button.ts';
import { $, into } from '../../components/dom.ts';
import { icon } from '../../components/icon.ts';
import { tooltip } from '../../components/tooltip.ts';
import { renderChat } from './messages.ts';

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
export function renderConversations() {
  into($('conversations')).html = chats.conversations.map(conversation => {
    const name = conversationTitle(conversation);
    const title = esc(name);
    const current = conversation.id === chats.current;
    const edit = getState().rowEdit?.id === conversation.id ? getState().rowEdit.mode : 'none';
    const row = {
      none: `${button({ label: name, kind: 'bare', className: 'conversation-open', title: name, data: { act: 'open' }, attributes: { 'aria-current': String(current) } })}
        ${tooltip({ trigger: button({ html: icon('edit'), kind: 'bare', className: 'chat-icon', ariaLabel: `Rename ${name}`, data: { act: 'rename' }, attributes: { 'aria-describedby': `tip-rename-${conversation.id}` } }), text: 'Rename', id: `tip-rename-${conversation.id}` })}
        ${tooltip({ trigger: button({ html: icon('trash'), kind: 'bare', className: 'chat-icon', ariaLabel: `Delete ${name}`, data: { act: 'confirm' }, attributes: { 'aria-describedby': `tip-delete-${conversation.id}` } }), text: 'Delete', id: `tip-delete-${conversation.id}` })}`,
      rename: `<input value="${title}" maxlength="80" aria-label="Name of this conversation">`,
      delete: `<span>Delete?</span>
        ${button({ label: 'Delete', className: 'chat-danger', ariaLabel: `Delete ${name} for good`, data: { act: 'delete' } })}
        ${button({ label: 'Keep', ariaLabel: `Keep ${name}`, data: { act: 'keep' } })}`,
    }[edit];
    return `<li class="conversation" data-id="${esc(conversation.id)}"${current ? ' data-current' : ''}${inFlight.has(conversation.id) ? ' data-busy' : ''}>${row}</li>`;
  }).join('');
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
  update({ editingLastMessage: false });
  update({ pinnedToEnd: true });
  saveChats();
  showConversationList(false);
  renderChat();
}

const CONVERSATION_ACTIONS = {
  open: conversation => openConversation(conversation.id),
  rename: conversation => editRow(conversation.id, 'rename', 'input'),
  confirm: conversation => editRow(conversation.id, 'delete', '[data-act="keep"]'),
  keep: conversation => editRow(conversation.id, 'none', '[data-act="confirm"]'),
  delete(conversation) {
    inFlight.get(conversation.id)?.abort();
    chats.conversations.splice(chats.conversations.indexOf(conversation), 1);
    if (!chats.conversations.length) chats.conversations.push(newConversation(conversation));
    openConversation(currentChat()?.id ?? chats.conversations[0].id);
    $('conversations').querySelector<HTMLElement>('[aria-current="true"]').focus();
  },
};

// An empty name goes back to the start of the first message.
function storeName(input) {
  chats.conversations.find(c => c.id === getState().rowEdit.id).title = input.value.trim();
  saveChats();
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountConversationList() {
  saveChats();
  dropLegacyHistory();
  // A reply still arriving when the page closes is kept as far as it got.
  addEventListener('pagehide', saveChats);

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
  $('chat-list-toggle').addEventListener('click', () => {
    if (matchMedia('(max-width: 1023px)').matches) showConversationList(!$('chat-list').classList.contains('open'));
    else {
      const collapsed = $('chat-list').classList.toggle('collapsed');
      $('chat-list-toggle').setAttribute('aria-expanded', String(!collapsed));
    }
  });
}
