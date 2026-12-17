// Chat: asking for a reply and writing it as it streams in, and the composer and message actions.
import { acceptedSampling, acceptsImages, branchAt, conversationMarkdown, markdownFileName, needsChatApproval, requestRouting, requestSampling, requestTurns, revokeChatApproval, switchBranch, withImageParts } from '../../shared/ui/conversations.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { redactMessages, restoreRedactedText } from '../../shared/ui/prompt-redaction.ts';
import type { RedactionFinding } from '../../shared/ui/prompt-redaction.ts';
import { streamChat } from '../../store/actions/chat.ts';
import { startPipeline, stopPipeline } from '../../store/actions/gpu-pool.ts';
import { confirmStartOrChatLive } from '../gpu-pool/pool-controls.ts';
import { addPoolModel } from '../../store/actions/gpu-pool-models.ts';
import { saveSettings } from '../../store/actions/settings.ts';
import { chats, currentChat, lastUserIndex, saveChats } from '../../store/conversations.ts';
import { attachments, clearAttachments, mountAttachments, renderAttachments } from './attachments.ts';
import { mountPresets } from './presets.ts';
import { getState, update } from '../../store/store.ts';
import { copyText } from '../../components/copy-button.ts';
import { button } from '../../components/button.ts';
import { confirmDialog } from '../../components/confirm-dialog.ts';
import { closeDialog, DIALOG_DESCRIPTION_ID, openDialog } from '../../components/dialog.ts';
import { $, attrs } from '../../components/dom.ts';
import { openShareChooser, showEarnCredit } from '../shell/dialogs.ts';
import { showSettingsSection } from '../settings/settings-form.ts';
import { switchView } from '../shell/sidebar.ts';
import { inFlight, NO_MODEL_NOTICE } from './conversation-list.ts';
import { conversationChanged, drawReply, followNewText, renderComposer, renderSystemPrompt, renderThinkingSwitch } from './messages.ts';
import { chatModel, offDeviceDestination, renderModelPicker, sanitizeMaxTokens } from './model-picker.ts';

// A reply as it is written into the conversation.
interface ReplyMessage {
  role: string;
  content: string;
  reasoning: string;
  max_tokens: number;
  thinking: boolean;
  pending?: boolean;
  live_tokens?: number;
  live_tps?: number;
  stopped?: boolean;
  truncated?: boolean;
}

// What the owner is told when every peer refused a request for lack of Swarm Points.
const creditNotice = (maxTokens, retry) => (retry
  ? `Not enough Swarm Points for a reply this long. A reply of up to ${maxTokens.toLocaleString()} tokens could take more points than your peers extend to you; one of up to ${retry.toLocaleString()} fits.`
  : 'Not enough Swarm Points for this request. Even a short reply could take more points than your peers extend to you.');

// Asks the owner what to do when secrets or personal data are found in messages bound off-device.
function confirmRedactionDialog(findings: RedactionFinding[], destination: string): Promise<'cancel' | 'redact' | 'raw'> {
  return new Promise(resolve => {
    let choice: 'cancel' | 'redact' | 'raw' = 'cancel';
    const items = findings.slice(0, 8).map(f =>
      `<li><strong>${esc(f.label)}</strong> <span class="mono">(${esc(f.preview)})</span></li>`,
    ).join('');
    const extra = findings.length > 8 ? `<p class="muted">…and ${esc(String(findings.length - 8))} more.</p>` : '';
    const hasSecret = findings.some(f => f.severity === 'secret');
    const body = `<div${attrs({ class: 'prose', id: DIALOG_DESCRIPTION_ID })}>
        <p>This conversation will be sent to ${esc(destination)} and contains ${hasSecret ? 'likely secrets or personal data' : 'personal data'}:</p>
        <ul>${items}</ul>${extra}
        <p><strong>Redact &amp; send</strong> replaces each item with a placeholder before sending and restores it locally in the reply.</p>
      </div>
      <div class="modal-actions">
        ${button({ tip: 'Return to the composer without sending', label: 'Cancel', data: { action: 'redact-choice', choice: 'cancel' } })}
        ${button({ tip: 'Send the original text without redaction', label: 'Send anyway', data: { action: 'redact-choice', choice: 'raw' } })}
        ${button({ tip: 'Replace sensitive items with placeholders before sending', label: 'Redact & send', kind: 'primary', data: { action: 'redact-choice', choice: 'redact' } })}
      </div>`;
    const modal = openDialog({
      title: 'Sensitive data detected before sending',
      titleTag: 'h3',
      body,
      role: 'alertdialog',
      described: true,
      onClose: () => resolve(choice),
      actions: {
        'redact-choice'(control) {
          choice = (control.dataset.choice as 'cancel' | 'redact' | 'raw') || 'cancel';
          closeDialog();
        },
      },
    });
    modal.querySelector<HTMLElement>('[data-choice="redact"]')?.focus();
  });
}

// TODO(framework): asking for a reply streams it (src/page/store/actions/chat.ts), writes each piece into the
// conversation in place and redraws the messages as it goes, all in this one function. A framework
// would keep the reply being written in the store and let the message list draw it.
// Has the conversation's model answer its messages as they stand.
// `prompt` and `images` are a new message (sent in place of the one being edited, if any); with
// neither, the conversation is answered again from its last message of the owner's.
async function requestReply(conversation, prompt = '', images: string[] = []) {
  const model = chatModel(conversation);
  const editing = editedIndex(conversation);
  const message = (prompt || images.length > 0) && { role: 'user', content: prompt, ...(images.length > 0 && acceptsImages(model) && { images: [...images] }) };
  const destination = model && offDeviceDestination(model);
  if (model && needsChatApproval(conversation, model.model_id, destination)) {
    const recipient = model.local ? destination : 'any peer serving this model';
    const approved = await confirmDialog({
      title: 'Send this conversation off this device?',
      message: `Use ${recipient} for this conversation with ${model.name}? This includes your prompt, earlier messages and system prompt.\n\nApproval covers future turns with this model on this route.`,
      confirmLabel: 'Send',
    });
    if (!approved) return;
    // Node state can change while the async confirmation dialog is open; never send to a changed target without fresh consent.
    const latestModel = chatModel(conversation);
    const latestDestination = latestModel && offDeviceDestination(latestModel);
    if (!latestModel || latestModel.model_id !== model.model_id || latestDestination !== destination || Boolean(latestModel.local) !== Boolean(model.local)) {
      return;
    }
  }

  // Scan outgoing messages locally for secrets / PII whenever sending off-device.
  let redactionMap: Map<string, string> | null = null;
  let redactedOutgoing: ReturnType<typeof requestTurns> | null = null;
  if (model && destination) {
    const previewMsgs = message
      ? [...(editing !== null ? conversation.messages.slice(0, editing) : conversation.messages), message]
      : conversation.messages.slice(0, lastUserIndex(conversation) + 1);
    // Only text is scanned; images go beside the redacted text (withImageParts) as they are.
    const scanned = redactMessages(requestTurns({ system: conversation.system, messages: previewMsgs }));
    if (scanned.findings.length > 0) {
      const decision = await confirmRedactionDialog(scanned.findings, destination);
      if (decision === 'cancel') return;
      const latestModel = chatModel(conversation);
      const latestDestination = latestModel && offDeviceDestination(latestModel);
      if (!latestModel || latestModel.model_id !== model.model_id || latestDestination !== destination || Boolean(latestModel.local) !== Boolean(model.local)) {
        return;
      }
      if (decision === 'redact') {
        redactedOutgoing = scanned.messages;
        redactionMap = scanned.map;
      }
    }
  }

  // Canceling must leave the draft and any reply being edited or regenerated intact.
  if (message) {
    // An edit keeps what it replaces as another version of the conversation from that message on.
    if (editing !== null) branchAt(conversation, editing, message);
    else conversation.messages.push(message);
    update({ editingIndex: null });
    ($('chat-prompt') as HTMLTextAreaElement).value = '';
    clearAttachments();
  } else conversation.messages.length = lastUserIndex(conversation) + 1;
  update({ pinnedToEnd: true });
  if (destination && model.model_id) {
    conversation.approved_destination = destination;
    conversation.approved_model = model.model_id;
  } else revokeChatApproval(conversation);
  if (!model) {
    conversation.messages.push({ role: 'error', content: NO_MODEL_NOTICE });
    return conversationChanged(conversation);
  }
  // The name goes with the id: a model keeps its name when its file has been read and its id changes.
  Object.assign(conversation, { model_id: model.model_id, model_name: model.name });
  const maxTokens = sanitizeMaxTokens();
  const body = {
    model: model.model_id, messages: withImageParts(redactedOutgoing ?? requestTurns(conversation), { images: acceptsImages(model) }), max_tokens: maxTokens,
    ...(conversation.thinking === false && { reasoning_effort: 'none' }),
    // Only the sampling the owner set for this conversation, and only what the model honors.
    ...requestSampling(conversation, acceptedSampling(model)),
    ...requestRouting(conversation, getState().node.route_sorts, model),
  };
  const reply: ReplyMessage = { role: 'assistant', content: '', reasoning: '', max_tokens: maxTokens, thinking: conversation.thinking !== false, pending: true };
  conversation.messages.push(reply);
  const stop = new AbortController();
  inFlight.set(conversation.id, stop);
  conversationChanged(conversation);
  let rawContent = '';
  let rawReasoning = '';
  try {
    const { finish_reason, model_name, ...answer } = await streamChat(body, stop.signal, ({ content, reasoning_content: reasoning, live_tokens, live_tps }) => {
      if (stop.signal.aborted) return;
      rawContent += content ?? '';
      rawReasoning += reasoning ?? '';
      reply.content = redactionMap ? restoreRedactedText(rawContent, redactionMap) : rawContent;
      reply.reasoning = redactionMap ? restoreRedactedText(rawReasoning, redactionMap) : rawReasoning;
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

// The user message being edited in `conversation`, or null: an index that no longer names one is let go.
function editedIndex(conversation) {
  const index = getState().editingIndex;
  return index !== null && conversation.messages[index]?.role === 'user' ? index : null;
}

function sendChat() {
  const conversation = currentChat();
  const prompt = ($('chat-prompt') as HTMLTextAreaElement).value.trim();
  const images = acceptsImages(chatModel(conversation)) ? attachments : [];
  if ((!prompt && !images.length) || inFlight.has(conversation.id)) return;
  requestReply(conversation, prompt, images);
}

function stopEditing() {
  update({ editingIndex: null });
  ($('chat-prompt') as HTMLTextAreaElement).value = '';
  clearAttachments();
  renderComposer();
}

// Saves the open conversation as a Markdown file.
function exportMarkdown() {
  const conversation = currentChat();
  const link = document.createElement('a');
  link.download = markdownFileName(conversation);
  link.href = URL.createObjectURL(new Blob([conversationMarkdown(conversation)], { type: 'text/markdown' }));
  link.click();
  URL.revokeObjectURL(link.href);
}

const MESSAGE_ACTIONS = {
  copy: (conversation, message, button) => copyText(button, message.content),
  regenerate(conversation) {
    requestReply(conversation);
  },
  // The two ways out of a reply that was all thinking: room to finish, or no thinking at all.
  'retry-longer'(conversation, message) {
    // The field takes the number as it is: the browser writes it as text.
    ($('chat-max-tokens') as HTMLInputElement).value = (2 * message.max_tokens) as unknown as string;
    MESSAGE_ACTIONS.regenerate(conversation);
  },
  // A request refused for lack of credit, asked again for as long a reply as that credit holds.
  'retry-shorter'(conversation, message) {
    ($('chat-max-tokens') as HTMLInputElement).value = message.retry_max_tokens;
    MESSAGE_ACTIONS.regenerate(conversation);
  },
  'earn-credit': () => showEarnCredit(),
  'retry-without-thinking'(conversation) {
    conversation.thinking = false;
    renderThinkingSwitch();
    MESSAGE_ACTIONS.regenerate(conversation);
  },
  // Any message of the owner's can be edited: sending starts a new branch from it (branchAt).
  edit(conversation, message) {
    update({ editingIndex: conversation.messages.indexOf(message) });
    ($('chat-prompt') as HTMLTextAreaElement).value = message.content;
    attachments.splice(0, Infinity, ...(message.images ?? []));
    renderAttachments(acceptsImages(chatModel(conversation)));
    renderComposer();
    $('chat-prompt').focus();
  },
  'branch-prev': (conversation, message) => showBranch(conversation, message, -1),
  'branch-next': (conversation, message) => showBranch(conversation, message, 1),
};

// Shows the version before or after the one shown at `message`'s fork.
function showBranch(conversation, message, step) {
  const index = conversation.messages.indexOf(message);
  switchBranch(conversation, index, message.fork.at + step);
  update({ editingIndex: null });
  conversationChanged(conversation);
  // The keyboard stays on the switcher, which was drawn again.
  const act = step < 0 ? 'branch-prev' : 'branch-next';
  const switcher = $('chat-messages').querySelector<HTMLElement>(`[data-index="${index}"] [data-act="${act}"]`);
  (switcher && !(switcher as HTMLButtonElement).disabled ? switcher : $('chat-messages').querySelector<HTMLElement>(`[data-index="${index}"] .chat-branch [data-act]:not([disabled])`))?.focus();
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountComposer() {
  $('composer').addEventListener('submit', e => {
    e.preventDefault();
    sendChat();
  });
  $('chat-prompt').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendChat();
    } else if (e.key === 'Escape' && getState().editingIndex !== null) stopEditing();
  });
  $('chat-edit-cancel').addEventListener('click', stopEditing);
  $('chat-export-md').addEventListener('click', exportMarkdown);
  mountAttachments(() => acceptsImages(chatModel()));
  mountPresets();
  $('chat-stop').addEventListener('click', () => {
    inFlight.get(chats.current)?.abort();
    $('chat-prompt').focus();
  });
  // Clearing deletes every message for good, so it asks first, in the page's own dialog.
  $('chat-clear').addEventListener('click', async () => {
    const conversation = currentChat();
    if (!conversation.messages.length) return;
    const sure = await confirmDialog({
      title: 'Clear this conversation?',
      message: 'Its messages are deleted from this browser. This cannot be undone.',
      confirmLabel: 'Clear chat',
      danger: true,
    });
    if (!sure) return;
    inFlight.get(conversation.id)?.abort();
    conversation.messages = [];
    revokeChatApproval(conversation);
    update({ editingIndex: null });
    conversationChanged(conversation);
  });
  $('chat-messages').addEventListener('click', (e: MouseEvent & { target: HTMLElement }) => {
    const conversation = currentChat();
    const sample = e.target.closest('.sample-prompt');
    const codeCopy = e.target.closest<HTMLElement>('.md-copy');
    const action = e.target.closest<HTMLElement>('[data-act]');
    const setup = e.target.closest<HTMLElement>('[data-setup]')?.dataset.setup;
    const quickStartBtn = e.target.closest<HTMLButtonElement>('[data-quick-start]');
    if (quickStartBtn) {
      const repo = quickStartBtn.dataset.quickStart;
      const swarm = quickStartBtn.dataset.quickSwarm || 'auto';
      quickStartBtn.disabled = true;
      quickStartBtn.textContent = 'Starting…';
      (async () => {
        try {
          if (!await confirmStartOrChatLive(repo)) {
            quickStartBtn.disabled = false;
            quickStartBtn.textContent = 'Start and chat';
            return;
          }
          addPoolModel(repo, swarm);
          update({ selectedPoolRepo: repo });
          if (getState().node?.pipeline?.status === 'waiting' || getState().node?.pipeline?.status === 'running' || getState().node?.pipeline?.status === 'starting') {
            await stopPipeline();
          }
          await saveSettings({ pipeline_model_dir: repo, pipeline_swarm: swarm });
          await startPipeline({ model_dir: repo, swarm });
        } catch (err) {
          quickStartBtn.disabled = false;
          quickStartBtn.textContent = 'Start and chat';
          openDialog({ title: 'Could not start model', body: `<p class="hint">${esc(err.message)}</p><div class="modal-actions">${button({ tip: 'Close this message', label: 'OK', kind: 'primary', data: { close: true } })}</div>`, dismissable: false });
        }
      })();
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
      ($('chat-prompt') as HTMLTextAreaElement).value = sample.textContent;
      sendChat();
    } else if (codeCopy) copyText(codeCopy, codeCopy.closest('.md-code').querySelector('code').textContent);
    else if (action && !(action as HTMLButtonElement).disabled) MESSAGE_ACTIONS[action.dataset.act](conversation, conversation.messages[action.closest<HTMLElement>('[data-index]').dataset.index], action);
  });
  $('chat-messages').addEventListener('scroll', (e: Event & { currentTarget: HTMLElement }) => {
    const { scrollHeight, scrollTop, clientHeight } = e.currentTarget;
    update({ pinnedToEnd: scrollHeight - scrollTop - clientHeight < 24 });
  });
  // The pane shrinks when the composer grows or the system prompt opens: the newest text stays in view.
  new ResizeObserver(followNewText).observe($('chat-messages'));
  $('chat-system-toggle').addEventListener('click', (e: MouseEvent & { currentTarget: HTMLElement }) => {
    const open = $('chat-system-row').hidden;
    $('chat-system-row').hidden = !open;
    e.currentTarget.setAttribute('aria-expanded', String(open));
    if (open) $('chat-system').focus();
  });
  $('chat-trust')?.addEventListener('change', (e: Event & { target: HTMLSelectElement }) => {
    const conversation = currentChat();
    const val = e.target.value;
    if (val && val !== 'public') conversation.trust_scope = val;
    else delete conversation.trust_scope;
    revokeChatApproval(conversation);
    saveChats();
    renderModelPicker();
  });
  $('chat-route').addEventListener('change', (e: Event & { target: HTMLSelectElement }) => {
    currentChat().route = e.target.value || null;
    saveChats();
  });
  $('chat-thinking').addEventListener('change', (e: Event & { target: HTMLInputElement }) => {
    currentChat().thinking = e.target.checked;
    saveChats();
  });
  $('chat-system').addEventListener('input', (e: Event & { target: HTMLTextAreaElement }) => {
    currentChat().system = e.target.value;
    saveChats();
    renderSystemPrompt();
  });
}
