// Chat: the messages of a conversation, the replies as they arrive, and the setup steps of an empty chat.
import { modelName } from '../../shared/models/model-name.ts';
import { esc } from '../../shared/ui/escape-html.ts';
import { branchOf } from '../../shared/ui/conversations.ts';
import { markdownBlocks } from '../../shared/ui/markdown.ts';
import { creditsText, fmtSize, peerName, plural, priceText } from '../../lib/format.ts';
import { chats, currentChat, lastUserIndex, saveChats } from '../../store/conversations.ts';
import { allModels, chatModels } from '../../store/selectors.ts';
import { SHARE_CHOSEN_KEY, storage } from '../../store/storage.ts';
import { getState } from '../../store/store.ts';
import { poolModelDisplayName } from '../gpu-pool/pool-models.ts';
import { icon } from '../../components/icon.ts';
import { $, drawnParts, into, part } from '../../components/dom.ts';
import { placeOf } from '../models/model-facts.ts';
import { fmtSeconds, fmtSpeed } from '../peers/peers-view.ts';
import { inFlight, renderConversations, SAMPLE_PROMPTS } from './conversation-list.ts';
import { offDeviceDestination, renderModelPicker } from './model-picker.ts';
import { button } from '../../components/button.ts';
import { stateChip } from '../../components/state-chip.ts';

// --- Messages ---
const chatNote = (tone, text, title = '') => stateChip(text, tone, { className: 'chat-note', title: title || undefined });

// Who answered a reply and how it went, from the reply's own figures: its speed and its wait
// for a first token where they were measured (replies kept from before they were are without
// them), and for a peer what it cost. The name of the model that answered (`model`, null for a
// reply kept from before it was), and a peer's price, are in its title.
function answerNote(answer, model) {
  const toks = Number(answer.completion_tokens ?? answer.usage?.completion_tokens ?? 0);
  const figures = [
    toks > 0 && `${toks.toLocaleString()} ${toks === 1 ? 'token' : 'tokens'}`,
    answer.tokens_per_second != null && fmtSpeed(answer.tokens_per_second),
    answer.first_token_ms != null && `first token ${fmtSeconds(answer.first_token_ms)}`,
  ];
  if (answer.mode === 'local') {
    // A reply can be drawn before the node's first state arrives, or be kept from before replies named their model.
    const own = getState().node && answer.model_id && allModels().find(candidate => candidate.local && candidate.model_id === answer.model_id);
    return chatNote('ok', [`Answered by ${own ? offDeviceDestination(own) ?? placeOf(own) : 'your engine'}`, ...figures].filter(Boolean).join(' · '), model);
  }
  const who = `Answered by ${peerName({ nickname: answer.nickname, peer_id: answer.peer })}`;
  // A reply kept from before credit took its present size has no `cost`, and its figure in the old unit is not shown.
  const cost = answer.cost != null && creditsText(answer.cost);
  const title = [model, `${cost ? `${cost} for prompt and reply, ` : ''}at ${priceText(answer.price)} per million tokens`].filter(Boolean).join(': ');
  return chatNote('peer', [who, ...figures, cost].filter(Boolean).join(' · '), title);
}

// The model that wrote a reply, as the page shows it, with the id it was served as (`served`,
// what the reply itself names). A model no longer listed is named by that id alone.
function answeredModel(answer, served) {
  const known = getState().node && answer.model_id && allModels().find(model => model.model_id === answer.model_id);
  if (!known) return served;
  const { full } = modelName(known);
  return full === served || !served ? full : `${full}, served as ${served}`;
}

// The notes under a reply: who answered it and how, and how it ended if it did not finish.
// Empty for any other message.
function replyNotes({ answered_by: answer, model_name: model, truncated, stopped }) {
  const answered = answer ? answerNote(answer, answeredModel(answer, model ?? '')) : '';
  return answered
    + (truncated ? chatNote('err', 'Cut short: the reply stopped before it was finished') : '')
    + (stopped ? chatNote('', 'Stopped') : '');
}

const MESSAGE_LABELS = { user: 'You', assistant: 'Reply', error: 'Notice' };

// What each action under a message does, for its tooltip.
const MESSAGE_ACTION_TIPS: Record<string, string> = {
  copy: 'Copy this reply to the clipboard',
  'retry-longer': 'Ask again, with room for a longer reply',
  'retry-without-thinking': 'Ask again, and have the model answer without thinking first',
  'retry-shorter': 'Ask again for a reply short enough for the Swarm Points you have',
  'earn-credit': 'See how sharing a model earns Swarm Points',
  regenerate: 'Ask the model for another reply',
  edit: 'Change your message and send it again, keeping this version as a branch',
};

// The "‹ 2/3 ›" switcher under a message that was edited: which version of the conversation from
// that message on is shown, and buttons to the one before and after it.
function branchSwitcher(message, idle) {
  const branch = branchOf(message);
  if (!branch) return '';
  const shown = `${branch.at + 1}/${branch.count}`;
  return `<span class="chat-branch" role="group" aria-label="${esc(`Version ${shown} of this message`)}">
      ${button({ tip: 'Show the version before this one', html: icon('chevronLeft'), kind: 'bare', className: 'chat-icon', ariaLabel: 'Previous version', disabled: !idle || branch.at === 0, data: { act: 'branch-prev' } })}
      <span class="chat-branch__count" aria-hidden="true">${esc(shown)}</span>
      ${button({ tip: 'Show the version after this one', html: icon('chevronRight'), kind: 'bare', className: 'chat-icon', ariaLabel: 'Next version', disabled: !idle || branch.at === branch.count - 1, data: { act: 'branch-next' } })}
    </span>`;
}

// The images a message of the owner's carries, as thumbnails (the page's policy allows `img-src data:`).
const messageImages = message => (message.images?.length
  ? `<div class="chat-images">${message.images.map((url, i) => `<img class="chat-images__thumb" src="${esc(url)}" alt="${esc(`Attached image ${i + 1}`)}">`).join('')}</div>`
  : '');

function messageHtml(conversation, message, index) {
  const idle = !inFlight.has(conversation.id);
  const lastUser = lastUserIndex(conversation);
  const closes = index === conversation.messages.length - 1 && message.role !== 'user' && lastUser !== -1;
  const actions = [
    message.role === 'assistant' && message.content && !message.pending && ['copy', 'Copy'],
    closes && idle && spentThinking(message) && ['retry-longer', `Retry with ${2 * message.max_tokens} tokens`],
    closes && idle && spentThinking(message) && ['retry-without-thinking', 'Retry without thinking'],
    closes && idle && message.retry_max_tokens && ['retry-shorter', `Retry with ${message.retry_max_tokens.toLocaleString()} tokens`],
    closes && idle && message.short_of_credit && ['earn-credit', 'How to earn Swarm Points'],
    closes && idle && !message.retry_max_tokens && ['regenerate', message.role === 'error' ? 'Try again' : 'Regenerate'],
    message.role === 'user' && idle && ['edit', 'Edit'],
  ].filter(Boolean).map(([act, label]) => button({ tip: MESSAGE_ACTION_TIPS[act] ?? label, label, kind: 'inline', data: { act } })).join('')
    + branchSwitcher(message, idle);
  const bubble = message.role === 'assistant'
    ? '<details class="chat-thinking" hidden><summary data-tip="Show or hide how the model reasoned">Thinking</summary><div class="chat-thinking-text"></div></details><div class="chat-bubble assistant md"></div>'
    : messageImages(message) + (message.content || message.role !== 'user' ? `<div class="chat-bubble ${message.role}">${esc(message.content)}</div>` : '');
  const liveNote = message.role === 'assistant' && message.pending && message.live_tokens > 0
    ? chatNote('peer', `${message.live_tokens.toLocaleString()} ${message.live_tokens === 1 ? 'token' : 'tokens'}${message.live_tps ? ` · ${fmtSpeed(message.live_tps)}` : ''}`)
    : '';
  const meta = liveNote + replyNotes(message) + actions;
  const metaHtml = message.role === 'assistant'
    ? `<div class="chat-meta"${meta ? '' : ' hidden'}>${meta}</div>`
    : (meta && `<div class="chat-meta">${meta}</div>`);
  return `<article class="chat-message ${message.role}" data-index="${index}" aria-label="${MESSAGE_LABELS[message.role]}">${bubble}${metaHtml}</article>`;
}

// What each reply's bubble shows now, block by block.
const drawnBlocks = new WeakMap();

// A reply that reached its token limit while the model was still thinking, with no answer to show.
// Replies that stopped early due to an upstream error (`truncated`) are not token-limit exhaustion.
const spentThinking = message => message.role === 'assistant' && !message.pending && !message.content && Boolean(message.reasoning) && message.finish_reason === 'length' && !message.truncated;

const emptyReply = message => (message.truncated
  ? 'The reply stopped early before an answer was generated.'
  : spentThinking(message)
    ? `The model used all ${message.max_tokens} tokens thinking and gave no answer. Raise Max tokens or turn thinking off.`
    : 'No text in this reply');

// Draws a reply: its reasoning in the collapsed Thinking section above it, which grows while
// open, and its Markdown, replacing only the blocks that changed: while a reply is arriving its
// finished paragraphs and code blocks stay put, selection and scroll included.
export function drawReply(article, message) {
  const thinking = article.querySelector('.chat-thinking');
  thinking.hidden = !message.reasoning;
  thinking.querySelector('.chat-thinking-text').textContent = message.reasoning ?? '';
  const bubble = article.querySelector('.chat-bubble');
  const blocks = message.content ? markdownBlocks(message.content) : [`<p class="muted">${message.pending ? (message.thinking === false ? 'Generating…' : 'Thinking…') : esc(emptyReply(message))}</p>`];
  const drawn = drawnBlocks.get(bubble) ?? [];
  blocks.forEach((html, index) => {
    if (drawn[index] === html) return;
    const holder = document.createElement('template');
    into(holder).html = html;
    if (bubble.children[index]) bubble.children[index].replaceWith(holder.content);
    else bubble.append(holder.content);
  });
  while (bubble.children.length > blocks.length) bubble.lastElementChild.remove();
  drawnBlocks.set(bubble, blocks);
  if (message.pending && message.live_tokens > 0) {
    const metaEl = article.querySelector('.chat-meta');
    if (metaEl) {
      metaEl.hidden = false;
      into(metaEl).html = chatNote('peer', `${message.live_tokens.toLocaleString()} ${message.live_tokens === 1 ? 'token' : 'tokens'}${message.live_tps ? ` · ${fmtSpeed(message.live_tps)}` : ''}`);
    }
  }
}

// The end of the conversation stays in view as text arrives; the quick start of an empty one is
// read from its top.
export function followNewText() {
  if (getState().pinnedToEnd && currentChat().messages.length) $('chat-messages').scrollTop = $('chat-messages').scrollHeight;
}

// The models of this device, one per name: sharing is chosen by name.
export const localModels = () => [...new Map<string, any>(getState().node.engines.flatMap(engine => engine.models).map(model => [model.name, model])).values()];

// The steps from a new node to one that serves peers and is served by them, from what the node
// says now: each `done`, the first that is not `now`, and the rest `todo`.
function setupSteps() {
  const engines = getState().node.engines.filter(engine => !engine.error);
  const managedInstalled = Boolean(getState().node.managed_engine?.installed);
  const models = localModels();
  const shared = models.filter(model => model.share_requested || model.shared);
  const steps = [
    {
      key: 'engine',
      title: engines.length ? 'Connect an engine' : managedInstalled ? 'Download a model' : 'Connect an engine',
      done: engines.length > 0,
      action: managedInstalled ? ['setup-discover', 'Get Models'] : ['setup-engine', 'Set up engine'],
      text: engines.length
        ? `${plural(engines.length, 'engine')} connected, with ${plural(models.length, 'model')}.`
        : managedInstalled
          ? 'llama-server is installed on this device, with no model running yet. Download a model to start chatting.'
          : 'None found on this device. Start llama-server, mlx_lm.server, vLLM, radiance, LM Studio, or any OpenAI-compatible engine.',
    },
    {
      key: 'share', title: 'Choose what to share', done: shared.length > 0 || storage.read(SHARE_CHOSEN_KEY, false), action: models.length ? ['setup-share', 'Choose'] : null,
      text: shared.length ? `${plural(shared.length, 'model')} shared. Serving peers is how you build your swarm ratio.` : 'Every model is private until you share it. Serving peers is how you build your swarm ratio.',
    },
    {
      key: 'peers', title: 'Meet peers', done: getState().node.peers.length > 0, action: null,
      text: getState().node.peers.length ? `Connected to ${plural(getState().node.peers.length, 'peer')}.` : 'Looking for peers. Your node finds them by itself.',
    },
  ];
  const next = steps.findIndex(step => !step.done);
  return steps.map((step, index) => ({ ...step, state: step.done ? 'done' : index === next ? 'now' : 'todo' }));
}

function setupPanel(steps) {
  const offered = getState().node.network_models.length;
  const intro = offered
    ? `You can already chat with the ${plural(offered, 'model')} peers share. Share a model of your own to build your swarm ratio.`
    : 'µSwarm answers with models on this device or on your peers\' machines, guided by your BitTorrent-style swarm ratio.';
  return `<div class="setup" id="setup">
      <div class="setup-head"><h2>Set up your node</h2><p class="hint">${intro}</p></div>
      ${steps.map((step, index) => `<div class="setup-step" data-step="${step.key}" data-state="${step.state}">
        <span class="step-mark" aria-hidden="true">${step.state === 'done' ? icon('check') : index + 1}</span>
        <div><strong>${step.title}</strong><span class="hint">${esc(step.text)}</span></div>
        ${step.action && !step.done ? button({ tip: 'Do this setup step now', label: step.action[1], kind: step.state === 'now' ? 'primary' : 'default', data: { setup: step.action[0] } }) : ''}
      </div>`).join('')}
    </div>`;
}

// An empty conversation: 1-click Quick-Start when no model is ready yet, live GPU Pool progress
// while starting/waiting, and sample prompts the instant a model can answer.
function emptyChat() {
  const models = chatModels();
  if (models.length) {
    const prompts = `<div class="sample-prompts">${SAMPLE_PROMPTS.map(p => button({ tip: 'Send this prompt to the model', label: p, kind: 'bare', className: 'sample-prompt' })).join('')}</div>`;
    return `<div class="chat-welcome">
      <h2>What would you like to ask?</h2>
      <p>Type a message below — or pick a prompt to get started.</p>
      ${prompts}
    </div>`;
  }
  const pipe = getState().node?.pipeline;
  const sysGb = Number(pipe?.system_memory_gb || 0);
  const fastRepo = sysGb >= 24 ? 'Qwen/Qwen3-8B' : 'Qwen/Qwen3-4B';
  const fastLabel = sysGb >= 24 ? 'Qwen3 8B' : 'Qwen3 4B';
  const fastHint = sysGb >= 24 ? 'Fits right on this device (~5 GB) · Fast & stays on this device.' : 'Lightweight & fast right on this device (~3 GB) · Stays on this device.';
  let liveBanner = '';
  if (pipe?.status === 'starting') {
    const st = pipe.starting;
    const sp = st?.progress;
    const detail = sp && sp.total_files > 0
      ? `Downloading ${sp.label || 'shards'} ${sp.done_files}/${sp.total_files}${sp.bytes_done > 0 ? ` · ${fmtSize(sp.bytes_done)}` : ''}${sp.bps > 0 ? ` (${fmtSize(sp.bps)}/s)` : ''} — chat unlocks automatically when ready.`
      : st?.phase === 'loading'
        ? 'Loading model layers onto GPUs — ready in seconds…'
        : 'Connecting GPUs and preparing model layers…';
    liveBanner = `<div class="quickstart-live">
      <div class="quickstart-live-main">
        <strong>Starting ${esc(poolModelDisplayName(st?.model || pipe.model || 'model'))}…</strong>
        <span>${esc(detail)}</span>
      </div>
      ${button({ tip: 'Open GPU Pool to see the models pooled across GPUs', label: 'View GPU Pool', small: true, data: { setup: 'setup-pool' } })}
    </div>`;
  } else if (pipe?.status === 'waiting' && pipe.waiting) {
    liveBanner = `<div class="quickstart-live">
      <div class="quickstart-live-main">
        <strong>Waiting for swarm GPUs for ${esc(poolModelDisplayName(pipe.waiting.model))}</strong>
        <span>Holding ${pipe.waiting.local_gb}/${pipe.waiting.needed_gb} GB locally. Starts automatically when a peer joins — or start a local model below right now.</span>
      </div>
      ${button({ tip: 'Open GPU Pool to see the models pooled across GPUs', label: 'View GPU Pool', small: true, data: { setup: 'setup-pool' } })}
    </div>`;
  }
  return `<div class="quickstart-wrap">
    <div class="quickstart-head">
      <h2>Start chatting in one click</h2>
      <p>Pick a model to run right now — local models stay on this device, and GPU Pool models split layers across peers.</p>
    </div>
    ${liveBanner}
    <div class="quickstart-grid">
      <div class="quickstart-card">
        <span class="quickstart-tag">Runs on this device</span>
        <strong>${esc(fastLabel)}</strong>
        <p>${esc(fastHint)}</p>
        ${button({ tip: 'Start this model and open a chat with it', label: 'Start and chat', html: icon('play'), small: true, kind: 'primary', data: { quickStart: fastRepo, quickSwarm: 'auto' } })}
      </div>
      <div class="quickstart-card">
        <span class="quickstart-tag">Shared GPU Pool · Split processing</span>
        <strong>Qwen4 35B MoE</strong>
        <p>Flagship coding &amp; reasoning model. Splits layers across your device and idle swarm GPUs (use only trusted helpers for sensitive chats).</p>
        ${button({ tip: 'Run this model across GPUs on the network and chat with it', label: 'Start on the network', html: icon('play'), small: true, data: { quickStart: 'Qwen/Qwen4-35B-A3B-FP8', quickSwarm: 'auto' } })}
      </div>
      <div class="quickstart-card">
        <span class="quickstart-tag">Hugging Face &amp; Peers</span>
        <strong>Browse open-weight models</strong>
        <p>Search verified open-weight models on Hugging Face and download over HTTPS or encrypted iroh P2P.</p>
        <div class="inline">
          ${button({ tip: 'Open Get Models to find a model', label: 'Browse', html: icon('search'), small: true, data: { setup: 'setup-discover' } })}
        </div>
      </div>
    </div>
  </div>`;
}

// The empty chat follows the node's state; a conversation with messages is drawn as they change.
export function renderSetup() {
  if (!currentChat().messages.length) renderChatMessages();
}

function renderChatMessages() {
  const conversation = currentChat();
  const container = $('chat-messages');
  if (!conversation.messages.length) {
    part('chat-messages').html = emptyChat();
    return;
  }
  drawnParts.delete('chat-messages');
  into(container).html = conversation.messages.map((message, index) => messageHtml(conversation, message, index)).join('');
  for (const article of container.querySelectorAll<HTMLElement>('.chat-message.assistant')) drawReply(article, conversation.messages[article.dataset.index]);
  followNewText();
}

// Send gives way to Stop only while the open conversation is being answered.
export function renderComposer() {
  const busy = inFlight.has(chats.current);
  $('chat-send').hidden = busy;
  $('chat-stop').hidden = !busy;
  $('chat-editing').hidden = getState().editingIndex === null;
}

// Whether the open conversation lets a thinking model think; conversations from before the switch do.
export function renderThinkingSwitch() {
  ($('chat-thinking') as HTMLInputElement).checked = currentChat().thinking !== false;
}

export function renderSystemPrompt() {
  const { system } = currentChat();
  if (($('chat-system') as HTMLTextAreaElement).value !== system) ($('chat-system') as HTMLTextAreaElement).value = system;
  $('chat-system-toggle').toggleAttribute('data-set', system.trim() !== '');
}

export function renderChat() {
  renderConversations();
  renderSystemPrompt();
  renderThinkingSwitch();
  renderChatMessages();
  renderComposer();
  if (getState().node) renderModelPicker();
}

// Stores a conversation that changed and redraws what shows it.
export function conversationChanged(conversation) {
  saveChats();
  // A row being renamed is left alone: redrawing the list would throw away what was typed.
  if (!getState().rowEdit) renderConversations();
  if (conversation !== currentChat()) return;
  renderChatMessages();
  renderComposer();
}
