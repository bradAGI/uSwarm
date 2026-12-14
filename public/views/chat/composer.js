// Chat: asking for a reply and writing it as it streams in, and the composer and message actions.
import { requestMessages, requestRouting } from '../../lib/ui/conversations.ts';
import { esc } from '../../lib/ui/html.ts';
import { streamChat } from '../../store/actions/chat.js';
import { startPipeline, stopPipeline } from '../../store/actions/cluster.js';
import { addPoolModel } from '../../store/actions/pool-models.js';
import { saveSettings } from '../../store/actions/settings.js';
import { chats, currentChat, lastUserIndex, saveChats } from '../../store/conversations.js';
import { getState, update } from '../../store/store.js';
import { copyText } from '../components/clipboard.js';
import { $ } from '../components/dom.js';
import { openModal, openPasteMagnetDialog, openShareChooser, showEarnCredit } from '../dialogs.js';
import { showSettingsSection } from '../settings/settings-form.js';
import { switchView } from '../sidebar.js';
import { inFlight, NO_MODEL_NOTICE } from './conversation-list.js';
import { conversationChanged, drawReply, followNewText, renderComposer, renderSystemPrompt, renderThinkingSwitch } from './messages.js';
import { chatModel, sanitizeMaxTokens } from './model-picker.js';

// What the owner is told when every peer refused a request for lack of credit.
const creditNotice = (maxTokens, retry) => (retry
  ? `Not enough credit for a reply this long. A reply of up to ${maxTokens.toLocaleString()} tokens could cost more than the credit your peers extend to you; one of up to ${retry.toLocaleString()} fits.`
  : 'Not enough credit for this request. Even a short reply could cost more than the credit your peers extend to you.');

// TODO(framework): asking for a reply streams it (store/actions/chat.js), writes each piece into the
// conversation in place and redraws the messages as it goes, all in this one function. A framework
// would keep the reply being written in the store and let the message list draw it.
// Has the conversation's model answer its messages as they stand.
async function requestReply(conversation) {
  const model = chatModel(conversation);
  if (!model) {
    conversation.messages.push({ role: 'error', content: NO_MODEL_NOTICE });
    return conversationChanged(conversation);
  }
  // The name goes with the id: a model keeps its name when its file has been read and its id changes.
  Object.assign(conversation, { model_id: model.model_id, model_name: model.name });
  const maxTokens = sanitizeMaxTokens();
  const body = {
    model: model.model_id, messages: requestMessages(conversation), max_tokens: maxTokens,
    ...(conversation.thinking === false && { reasoning_effort: 'none' }),
    ...requestRouting(conversation, getState().node.route_sorts),
  };
  const reply = { role: 'assistant', content: '', reasoning: '', max_tokens: maxTokens, thinking: conversation.thinking !== false, pending: true };
  conversation.messages.push(reply);
  const stop = new AbortController();
  inFlight.set(conversation.id, stop);
  conversationChanged(conversation);
  try {
    const { finish_reason, model_name, ...answer } = await streamChat(body, stop.signal, ({ content, reasoning_content: reasoning, live_tokens, live_tps }) => {
      if (stop.signal.aborted) return;
      reply.content += content ?? '';
      reply.reasoning += reasoning ?? '';
      if (live_tokens) reply.live_tokens = live_tokens;
      if (live_tps != null) reply.live_tps = live_tps;
      if (conversation !== currentChat() || conversation.messages.at(-1) !== reply) return;
      const last = $('chat-messages').lastElementChild;
      if (!last || !last.querySelector('.chat-thinking')) return;
      drawReply(last, reply);
      followNewText();
    });
    delete reply.live_tokens;
    delete reply.live_tps;
    Object.assign(reply, { answered_by: answer, model_name, truncated: answer.truncated, finish_reason });
  } catch (e) {
    if (stop.signal.aborted) reply.stopped = true;
    else if (reply.content) {
      // The connection to the node broke off: what arrived stays, marked as unfinished.
      console.warn('[chat] reply cut short:', e);
      reply.truncated = true;
    } else if (e.retryMaxTokens !== undefined) {
      Object.assign(reply, { role: 'error', content: creditNotice(maxTokens, e.retryMaxTokens), short_of_credit: true, retry_max_tokens: e.retryMaxTokens });
    } else Object.assign(reply, { role: 'error', content: e.message });
  }
  delete reply.pending;
  inFlight.delete(conversation.id);
  conversationChanged(conversation);
  // Read out once, when it is whole: announcing each piece as it arrives would never let a screen reader finish.
  if (conversation === currentChat()) $('chat-announce').textContent = reply.stopped ? 'Reply stopped' : reply.content;
}

function sendChat() {
  const conversation = currentChat();
  const prompt = $('chat-prompt').value.trim();
  if (!prompt || inFlight.has(conversation.id)) return;
  if (getState().editingLastMessage) conversation.messages.length = lastUserIndex(conversation);
  update({ editingLastMessage: false });
  conversation.messages.push({ role: 'user', content: prompt });
  $('chat-prompt').value = '';
  update({ pinnedToEnd: true });
  requestReply(conversation);
}

function stopEditing() {
  update({ editingLastMessage: false });
  $('chat-prompt').value = '';
  renderComposer();
}

const MESSAGE_ACTIONS = {
  copy: (conversation, message, button) => copyText(button, message.content),
  regenerate(conversation) {
    conversation.messages.length = lastUserIndex(conversation) + 1;
    update({ pinnedToEnd: true });
    requestReply(conversation);
  },
  // The two ways out of a reply that was all thinking: room to finish, or no thinking at all.
  'retry-longer'(conversation, message) {
    $('chat-max-tokens').value = 2 * message.max_tokens;
    MESSAGE_ACTIONS.regenerate(conversation);
  },
  // A request refused for lack of credit, asked again for as long a reply as that credit holds.
  'retry-shorter'(conversation, message) {
    $('chat-max-tokens').value = message.retry_max_tokens;
    MESSAGE_ACTIONS.regenerate(conversation);
  },
  'earn-credit': () => showEarnCredit(),
  'retry-without-thinking'(conversation) {
    conversation.thinking = false;
    renderThinkingSwitch();
    MESSAGE_ACTIONS.regenerate(conversation);
  },
  edit(conversation, message) {
    update({ editingLastMessage: true });
    $('chat-prompt').value = message.content;
    renderComposer();
    $('chat-prompt').focus();
  },
};

// Wires this view's controls; app.js calls it once, in page order.
export function mountComposer() {
  $('composer').addEventListener('submit', e => {
    e.preventDefault();
    sendChat();
  });
  $('chat-prompt').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendChat();
    } else if (e.key === 'Escape' && getState().editingLastMessage) stopEditing();
  });
  $('chat-edit-cancel').addEventListener('click', stopEditing);
  $('chat-stop').addEventListener('click', () => {
    inFlight.get(chats.current)?.abort();
    $('chat-prompt').focus();
  });
  $('chat-clear').addEventListener('click', () => {
    const conversation = currentChat();
    inFlight.get(conversation.id)?.abort();
    conversation.messages = [];
    update({ editingLastMessage: false });
    conversationChanged(conversation);
  });
  $('chat-messages').addEventListener('click', e => {
    const conversation = currentChat();
    const sample = e.target.closest('.sample-prompt');
    const codeCopy = e.target.closest('.md-copy');
    const action = e.target.closest('[data-act]');
    const setup = e.target.closest('[data-setup]')?.dataset.setup;
    const quickStartBtn = e.target.closest('[data-quick-start]');
    const quickMagnetBtn = e.target.closest('[data-quick-magnet]');
    if (quickStartBtn) {
      const repo = quickStartBtn.dataset.quickStart;
      const swarm = quickStartBtn.dataset.quickSwarm || 'auto';
      quickStartBtn.disabled = true;
      quickStartBtn.textContent = 'Starting…';
      (async () => {
        try {
          addPoolModel(repo, swarm);
          update({ selectedPoolRepo: repo });
          if (getState().node?.pipeline?.status === 'waiting' || getState().node?.pipeline?.status === 'running') {
            await stopPipeline();
          }
          await saveSettings({ pipeline_model_dir: repo, pipeline_swarm: swarm });
          await startPipeline({ model_dir: repo, swarm });
        } catch (err) {
          quickStartBtn.disabled = false;
          quickStartBtn.textContent = '▶ Start & Chat';
          openModal(`<h2>Could not start model</h2><p class="hint">${esc(err.message)}</p><div class="modal-actions"><button type="button" class="btn btn-primary" data-close>OK</button></div>`);
        }
      })();
      return;
    }
    if (quickMagnetBtn) {
      openPasteMagnetDialog();
      return;
    }
    if (setup === 'setup-pool') {
      switchView('cluster');
    } else if (setup === 'setup-discover') {
      switchView('discover');
    } else if (setup === 'setup-engine') {
      switchView('settings');
      showSettingsSection('engines');
    }
    else if (setup === 'setup-share') openShareChooser();
    else if (sample) {
      $('chat-prompt').value = sample.textContent;
      sendChat();
    } else if (codeCopy) copyText(codeCopy, codeCopy.closest('.md-code').querySelector('code').textContent);
    else if (action) MESSAGE_ACTIONS[action.dataset.act](conversation, conversation.messages[action.closest('[data-index]').dataset.index], action);
  });
  $('chat-messages').addEventListener('scroll', e => {
    const { scrollHeight, scrollTop, clientHeight } = e.currentTarget;
    update({ pinnedToEnd: scrollHeight - scrollTop - clientHeight < 24 });
  });
  // The pane shrinks when the composer grows or the system prompt opens: the newest text stays in view.
  new ResizeObserver(followNewText).observe($('chat-messages'));
  $('chat-system-toggle').addEventListener('click', e => {
    const open = $('chat-system-row').hidden;
    $('chat-system-row').hidden = !open;
    e.currentTarget.setAttribute('aria-expanded', String(open));
    if (open) $('chat-system').focus();
  });
  $('chat-route').addEventListener('change', e => {
    currentChat().route = e.target.value || null;
    saveChats();
  });
  $('chat-thinking').addEventListener('change', e => {
    currentChat().thinking = e.target.checked;
    saveChats();
  });
  $('chat-system').addEventListener('input', e => {
    currentChat().system = e.target.value;
    saveChats();
    renderSystemPrompt();
  });
}
