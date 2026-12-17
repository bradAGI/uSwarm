// The chat's conversations as the page keeps them in localStorage:
// { current: <id>, conversations: [{ id, title, model_id, model_name, system, thinking, route, min_bits_per_weight, messages }] }, newest first.
// `approved_destination` with `approved_model` remembers the off-device route used for this
// conversation. Null revokes approval, even before the first turn. Both fields are
// absent on a fresh chat, which can start directly with a displayed peer.
// `thinking` is false when a thinking model is asked to answer without thinking, and absent otherwise.
// `model_id` names one exact model or a listing (`hf:<repo>`, src/shared/models/listings.ts). `route` is how
// peers are chosen, one of the node's `route_sorts`, and null or absent for its balanced order;
// `min_bits_per_weight` keeps a listing's less precise copies out, absent for none.
// A message is { role, content } with role `user`, `assistant` or `error` (a notice from the
// app, never sent to a model); a reply also carries `reasoning` (what a thinking model wrote
// before its answer), `max_tokens`, `finish_reason`, `answered_by` (the node's `uswarm` object),
// `model_name` (the name of the model that answered), `truncated` and `stopped`.
// A notice that every peer refused for lack of credit keeps the `max_tokens` asked for, with
// `short_of_credit` and `retry_max_tokens`, the longest reply the credit holds (null for none).
// A user message may carry `images`, data URLs of at most MAX_CHAT_IMAGES pictures, sent as
// OpenAI `image_url` parts (requestMessages), and `fork`, the other versions of the conversation
// from that message on (branchAt, switchBranch).
// `pinned` is true for a conversation the owner pinned to the top of the list, absent otherwise.
// `sampling` holds the sampling fields the owner set for the conversation (SAMPLING_FIELDS), absent for none.
export const MAX_CONVERSATIONS = 50;
export const MAX_MESSAGES = 200;
// localStorage holds about five million characters for the whole page.
export const MAX_STORED_LENGTH = 4_000_000;
const TITLE_LENGTH = 48;

// --- Sampling ---
// The sampling fields a chat may set, with the range the node accepts for each: the same as
// SAMPLING in src/shared/protocol/inference-request.ts (which the page does not load), held to it
// by tests/shared/ui/conversations.test.ts. `stop` is a list of texts.
export const SAMPLING_FIELDS = {
  temperature: { min: 0, max: 2, step: 0.1 },
  top_p: { min: 0, max: 1, step: 0.05 },
  frequency_penalty: { min: -2, max: 2, step: 0.1 },
  presence_penalty: { min: -2, max: 2, step: 0.1 },
  seed: { min: Number.MIN_SAFE_INTEGER, max: Number.MAX_SAFE_INTEGER, step: 1 },
  stop: null,
} as const;
export type SamplingField = keyof typeof SAMPLING_FIELDS;
export const MAX_STOP_SEQUENCES = 16;
export const MAX_STOP_LENGTH = 256;
const ALL_SAMPLING = Object.keys(SAMPLING_FIELDS) as SamplingField[];
// What the GPU Pool's own server reads of a request (src/server/pipeline/cluster/openai-bridge.ts
// and coop-access.ts): it samples by temperature, top_p and seed and drops the rest.
const POOL_SAMPLING: SamplingField[] = ['temperature', 'top_p', 'seed'];

// The sampling fields `target` (a chat target: a local or network model, or a listing) honors:
// those the node says its engine reads (`sampling`, src/server/engines/engine-kind.ts), for a
// network model those every provider's engine reads, and none where that is not known. A GPU Pool
// model (a local model whose engine is a `pipeline` or `pipeline-coop` cluster) never more than
// the pool reads. A listing may be answered by any of its copies, so it gets what all of them honor.
export function acceptedSampling(target): SamplingField[] {
  if (!target) return [];
  if (target.listing) {
    const copies = Array.isArray(target.copies) ? target.copies : [];
    return copies.length ? copies.reduce((left, copy) => left.filter(field => acceptedSampling(copy).includes(field)), ALL_SAMPLING) : [];
  }
  const honored = Array.isArray(target.sampling) ? ALL_SAMPLING.filter(field => target.sampling.includes(field)) : [];
  if (target.local && ['pipeline', 'pipeline-coop'].includes(target.cluster?.mode)) return honored.filter(field => POOL_SAMPLING.includes(field));
  return honored;
}

// Whether `target` reasons apart from its answer, so that a chat can ask it not to: a local model
// the node says does (`thinking`), a network model whose catalog entry says so, and a listing only
// if every copy does, since any may answer. Unknown is no.
export function acceptsThinking(target): boolean {
  if (!target) return false;
  if (target.listing) return Array.isArray(target.copies) && target.copies.length > 0 && target.copies.every(acceptsThinking);
  return Array.isArray(target.capabilities) ? target.capabilities.includes('thinking') : target.thinking === true;
}

const validSamplingValue = (field, value) => {
  if (field === 'stop') {
    return Array.isArray(value) && value.length > 0 && value.length <= MAX_STOP_SEQUENCES
      && value.every(text => typeof text === 'string' && text.length > 0 && text.length <= MAX_STOP_LENGTH);
  }
  const { min, max } = SAMPLING_FIELDS[field];
  return Number.isFinite(value) && value >= min && value <= max && (field !== 'seed' || Number.isSafeInteger(value));
};

// Whether a stored `sampling` holds only known fields, each within its range.
export const validSampling = sampling => sampling === undefined || (sampling !== null && typeof sampling === 'object' && !Array.isArray(sampling)
  && Object.entries(sampling).every(([field, value]) => Object.hasOwn(SAMPLING_FIELDS, field) && validSamplingValue(field, value)));

// Reads what the owner typed for one sampling field: a number for most (empty for unset), and
// for `stop` one sequence per line. Undefined when it is empty or out of range.
export function typedSampling(field: SamplingField, text: string) {
  if (field === 'stop') {
    const list = text.split('\n').filter(line => line.length > 0);
    return list.length && validSamplingValue('stop', list) ? list : undefined;
  }
  if (!text.trim()) return undefined;
  const value = Number(text);
  return validSamplingValue(field, value) ? value : undefined;
}

// The sampling fields to send for a conversation: only those the owner set and the target honors.
export const requestSampling = ({ sampling }: { sampling?: Record<string, unknown> }, accepted: readonly string[]) =>
  Object.fromEntries(Object.entries(sampling ?? {}).filter(([field, value]) => accepted.includes(field) && validSamplingValue(field, value)));

// --- Images ---
// As many images, and as large, as the node takes in one request (MAX_IMAGES and MAX_IMAGE_BYTES
// in src/shared/protocol/inference-request.ts, held to them by the tests).
export const MAX_CHAT_IMAGES = 8;
export const MAX_CHAT_IMAGE_BYTES = 2 * 1024 * 1024;
// One stored image as data URL text: a picture is scaled down to fit before it is kept, so that a
// few of them do not fill the browser's storage (MAX_STORED_LENGTH) on their own.
export const MAX_STORED_IMAGE_CHARS = 400_000;
export const CHAT_IMAGE_TYPES = ['image/png', 'image/jpeg', 'image/gif', 'image/webp'];
const IMAGE_DATA_URL = /^data:(image\/(?:png|jpeg|gif|webp));base64,[A-Za-z0-9+/]*={0,2}$/;

// The decoded size of a base64 data URL.
export const dataUrlBytes = (url: string) => {
  const data = url.slice(url.indexOf(',') + 1);
  return data.length / 4 * 3 - (data.endsWith('==') ? 2 : data.endsWith('=') ? 1 : 0);
};

export const validImage = url => typeof url === 'string' && url.length <= MAX_STORED_IMAGE_CHARS && IMAGE_DATA_URL.test(url) && dataUrlBytes(url) <= MAX_CHAT_IMAGE_BYTES;

// Whether `target` takes images: a local model that showed it can (`capabilities.images`), a
// network model whose catalog entry offers it, and a listing only if every copy does, since any may answer.
export function acceptsImages(target): boolean {
  if (!target) return false;
  if (target.listing) return Array.isArray(target.copies) && target.copies.length > 0 && target.copies.every(acceptsImages);
  return Array.isArray(target.capabilities) ? target.capabilities.includes('images') : target.capabilities?.images === true;
}

// --- Branches ---
// Editing a user message starts a new version of the conversation from that message on and keeps
// the old one. The message that was edited holds `fork: { at, tails }`: `tails` lists every
// version from that message on, the one shown (`at`) as null, since it is the rest of `messages`,
// and each other as its whole list of messages, whose own forks travel with it. The messages a
// model is sent are only the ones shown.
export const MAX_BRANCHES = 10;

const withoutFork = ({ fork, ...message }) => message;

// Replaces the user message at `index`, and everything after it, with `message`, keeping what was
// there as another version. The oldest version not shown is dropped past MAX_BRANCHES.
export function branchAt(conversation, index, message) {
  const old = conversation.messages[index];
  const fork = old.fork ? structuredClone(old.fork) : { at: 0, tails: [null] };
  fork.tails[fork.at] = [withoutFork(old), ...conversation.messages.slice(index + 1)];
  fork.tails.push(null);
  fork.at = fork.tails.length - 1;
  while (fork.tails.length > MAX_BRANCHES) {
    fork.tails.splice(0, 1);
    fork.at--;
  }
  conversation.messages.splice(index, Infinity, { ...message, fork });
}

// Shows version `to` of the fork at `index`.
export function switchBranch(conversation, index, to) {
  const { fork } = conversation.messages[index] ?? {};
  if (!fork || to === fork.at || !Array.isArray(fork.tails[to])) return;
  const next = fork.tails[to];
  fork.tails[fork.at] = [withoutFork(conversation.messages[index]), ...conversation.messages.slice(index + 1)];
  fork.tails[to] = null;
  fork.at = to;
  conversation.messages.splice(index, Infinity, { ...next[0], fork }, ...next.slice(1));
}

// Which version of a fork a message shows, and how many there are; null where there is no fork.
export const branchOf = message => (message?.fork ? { at: message.fork.at, count: message.fork.tails.length } : null);

// --- Searching, pinning and exporting ---
// Pinned conversations first, each part in its own order.
export const sortedConversations = conversations => [...conversations.filter(c => c.pinned), ...conversations.filter(c => !c.pinned)];

// Whether a conversation's title or the text of a message shown in it holds every word of `query`, in any case.
export function matchesSearch(conversation, query: string) {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return true;
  const text = [conversationTitle(conversation), ...conversation.messages.filter(m => m.role !== 'error').map(m => m.content)].join('\n').toLowerCase();
  return words.every(word => text.includes(word));
}

// A conversation as a Markdown document: its title, the model it last talked to, its system prompt
// and each turn under a heading. The app's notices and a reply's reasoning are left out, as they
// are from what a model is sent; images are named, not embedded.
export function conversationMarkdown(conversation) {
  const quote = text => text.split('\n').map(line => `> ${line}`.trimEnd()).join('\n');
  const parts = [`# ${conversationTitle(conversation)}`];
  if (conversation.model_name) parts.push(`Model: ${conversation.model_name}`);
  if (conversation.system?.trim()) parts.push(`**System prompt**\n\n${quote(conversation.system.trim())}`);
  for (const message of conversation.messages) {
    if (message.role === 'user') {
      const images = message.images?.length ? `\n\n*${message.images.length === 1 ? '1 image attached' : `${message.images.length} images attached`}*` : '';
      parts.push(`## You\n\n${message.content}${images}`);
    } else if (message.role === 'assistant' && message.content) {
      parts.push(`## ${message.model_name ? `Reply (${message.model_name})` : 'Reply'}\n\n${message.content}`);
    }
  }
  return `${parts.join('\n\n')}\n`;
}

// The file a conversation is saved to as Markdown: its title, in lowercase words joined by hyphens.
export const markdownFileName = conversation =>
  `${conversationTitle(conversation).normalize('NFKD').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60) || 'conversation'}.md`;

// A conversation with the model and the route of another one, or with none chosen yet.
export const newConversation = ({ model_id = '', model_name = '', route = null } = {}) => ({ id: crypto.randomUUID(), title: '', model_id, model_name, route, system: '', messages: [] });

// An empty draft may already contain private text when its local engine disappears.
// A previously granted approval belongs to one conversation, model and destination.
export function needsChatApproval(chat, modelId, destination) {
  if (!destination) return false;
  if (chat.model_id && chat.model_id !== modelId) return true;
  if (!chat.messages.length) return Boolean(chat.system.trim()) || chat.approved_destination !== undefined;
  return !modelId || chat.model_id !== modelId || chat.approved_model !== modelId || chat.approved_destination !== destination;
}

export function revokeChatApproval(chat) {
  chat.approved_destination = null;
  chat.approved_model = null;
}

// Pin the displayed route even if the engine disappears or no local copy meets the precision
// limit. Auto-routing could otherwise send the conversation to a peer without permission.
export const requestRouting = ({ route, min_bits_per_weight, trust_scope }: { route?: string | null; min_bits_per_weight?: number; trust_scope?: string | null }, sorts, { local }) => {
  const uswarm = {
    ...(min_bits_per_weight !== undefined && { min_bits_per_weight }),
    ...(trust_scope && trust_scope !== 'public' && { trust_scope }),
  };
  return {
    mode: local ? 'local' : 'p2p',
    ...(sorts.includes(route) && { provider: { sort: route } }),
    ...(Object.keys(uswarm).length && { uswarm }),
  };
};

// The model a conversation talks to, out of `models`, the { model_id, name } that can answer,
// likeliest first: the one it used last; else the first that goes by that one's name, because
// a model's id changes once, when its file has been read and it is known by its weights from
// then on; else the first that can answer.
export const conversationModel = ({ model_id, model_name }, models) =>
  models.find(model => model.model_id === model_id) ?? models.find(model => model_name && model.name === model_name) ?? models[0];

// The name the user gave, else the start of the first message.
export function conversationTitle({ title, messages }) {
  const opening = messages.find(m => m.role === 'user')?.content.trim().split('\n')[0] ?? '';
  return title || (opening.length > TITLE_LENGTH ? `${opening.slice(0, TITLE_LENGTH).trimEnd()}…` : opening) || 'New conversation';
}

// How deep forks may nest inside the versions of other forks in a stored conversation.
const MAX_FORK_DEPTH = 16;

const validFork = (fork, depth) => fork !== null && typeof fork === 'object' && Array.isArray(fork.tails)
  && fork.tails.length >= 2 && fork.tails.length <= MAX_BRANCHES && Number.isInteger(fork.at) && fork.tails[fork.at] === null
  && fork.tails.every((tail, i) => (i === fork.at ? tail === null : tail?.length > 0 && tail[0].role === 'user' && !tail[0].fork && validMessages(tail, false, depth + 1)));

function validMessages(messages, legacy = false, depth = 0) {
  return depth <= MAX_FORK_DEPTH && Array.isArray(messages) && messages.every(message => {
    if (typeof message?.content !== 'string') return false;
    if (!['user', 'assistant', 'error'].includes(message.role) && !(legacy && message.role === 'system')) return false;
    if (message.images !== undefined && !(message.role === 'user' && Array.isArray(message.images) && message.images.length <= MAX_CHAT_IMAGES && message.images.every(validImage))) return false;
    if (message.fork !== undefined && !(message.role === 'user' && validFork(message.fork, depth))) return false;
    const answer = message.answered_by;
    if (!answer) return true;
    if (answer.tokens_per_second != null && !Number.isFinite(answer.tokens_per_second)) return false;
    return answer.mode === 'local' || (typeof answer.peer === 'string' && answer.price != null);
  });
}

// Single-history profiles also used the system role for notices.
export const validLegacyHistory = history => validMessages(history, true);

// Stored data is untyped. Reject duplicate IDs before a merge can silently collapse chats.
export function validConversationStore(store) {
  const list = store?.conversations;
  return Array.isArray(list) && list.every(c => typeof c?.id === 'string' && c.id.length
    && typeof c.title === 'string' && typeof c.system === 'string' && validMessages(c.messages)
    && (c.pinned === undefined || typeof c.pinned === 'boolean') && validSampling(c.sampling))
    && new Set(list.map(c => c.id)).size === list.length;
}

// The store to start from: `saved` is what was stored last, or null on a first run, when the
// single history that older versions kept becomes the first conversation.
export function restoreConversations(saved, legacyHistory) {
  const store = validConversationStore(saved) ? saved : { current: '', conversations: [] };
  if (!saved && validLegacyHistory(legacyHistory) && legacyHistory.length) {
    // The old history marked the app's own notices with the role now used for the system prompt.
    store.conversations.push({ ...newConversation(), messages: legacyHistory.map(m => (m.role === 'system' ? { ...m, role: 'error' } : m)) });
  }
  if (!store.conversations.length) store.conversations.push(newConversation());
  if (!store.conversations.some(c => c.id === store.current)) store.current = store.conversations[0].id;
  for (const conversation of store.conversations) restoreReplies(conversation);
  return store;
}

// This tab cannot resume another tab's stream. Its partial reply is still useful locally.
function restoreReplies(conversation) {
  for (const message of conversation.messages) {
    if (!message.pending) continue;
    delete message.pending;
    message.truncated = true;
  }
}

// A closing tab cannot wait for the write lock. Keep only changed rows so a small
// edit does not require enough free space to duplicate the entire history.
export function chatChanges(base, local) {
  const originals = new Map(base.conversations.map(c => [c.id, JSON.stringify(c)]));
  const unchanged = new Set(local.conversations.filter(c => originals.get(c.id) === JSON.stringify(c)).map(c => c.id));
  const changes = store => ({ current: store.current, conversations: store.conversations.filter(c => !unchanged.has(c.id)) });
  return { before: changes(base), after: changes(local) };
}

// Apply only this tab's changes to the latest saved history. Conflicting edits, including
// one tab deleting a chat the other is editing, need the owner's attention.
export function mergeConversations(base, local, saved) {
  const before = new Map(base.conversations.map(c => [c.id, c]));
  const after = new Map(local.conversations.map(c => [c.id, c]));
  const merged = new Map(saved.conversations.map(c => [c.id, c]));
  for (const [id, original] of before) {
    const edited = after.get(id);
    const previous = JSON.stringify(original);
    if (JSON.stringify(edited) === previous) continue;
    const latest = merged.get(id);
    // A queued save can finish just after pagehide recorded the same change.
    if (JSON.stringify(latest) === JSON.stringify(edited)) continue;
    if (!latest) return null;
    // Compare restored replies as this tab saw them when it opened. Only edited chats
    // are replaced, so opening a second tab never interrupts another tab's stream.
    if (JSON.stringify(latest) !== previous) {
      const restored = structuredClone(latest);
      restoreReplies(restored);
      if (JSON.stringify(restored) !== previous) return null;
    }
    if (edited) merged.set(id, edited);
    else merged.delete(id);
  }
  const added = local.conversations.filter(c => !before.has(c.id) && !merged.has(c.id));
  for (const [id, edited] of after) {
    if (!before.has(id) && merged.has(id) && JSON.stringify(merged.get(id)) !== JSON.stringify(edited)) return null;
  }
  const conversations = [...added, ...merged.values()];
  const selected = local.current === base.current ? saved.current : local.current;
  if (!conversations.length) return null;
  return { current: conversations.some(c => c.id === selected) ? selected : conversations[0].id, conversations };
}

export function exceedsChatLimits({ conversations, current }) {
  return conversations.length > MAX_CONVERSATIONS || conversations.some(c => c.messages.length > MAX_MESSAGES)
    || JSON.stringify({ conversations, current }).length > MAX_STORED_LENGTH;
}

// Brings the store within its limits by dropping the oldest first: messages past
// MAX_MESSAGES in a conversation, conversations past MAX_CONVERSATIONS, then, until it fits
// in MAX_STORED_LENGTH, whole conversations and at last the open one's earliest messages.
// The open conversation itself is never dropped.
export function trimConversations(store) {
  for (const { messages } of store.conversations) messages.splice(0, Math.max(0, messages.length - MAX_MESSAGES));
  const oldestOther = () => store.conversations.findLastIndex(c => c.id !== store.current);
  while (store.conversations.length > MAX_CONVERSATIONS) store.conversations.splice(oldestOther(), 1);
  while (JSON.stringify(store).length > MAX_STORED_LENGTH) {
    const oldest = oldestOther();
    if (oldest !== -1) store.conversations.splice(oldest, 1);
    else if (!store.conversations[0].messages.shift()) break;
  }
}

// What a model is sent: the system prompt first when there is one, then the turns. The app's
// notices and replies with no answer (stopped, or all thinking) are left out, and a reply's
// reasoning is never sent back: a model is shown its earlier answers, not its working. Only the
// version of the conversation shown is sent, never the others a fork keeps. A user message's
// images stay beside its text here (`images`), so that its text can be scanned and redacted first.
export function requestTurns({ system, messages }): { role: string; content: string; images?: string[] }[] {
  const turns = messages.filter(m => (m.role === 'user' || m.role === 'assistant') && (m.content || m.images?.length)).slice(-MAX_MESSAGES)
    .map(({ role, content, images }) => (role === 'user' && images?.length ? { role, content, images } : { role, content }));
  return system.trim() ? [{ role: 'system', content: system.trim() }, ...turns] : turns;
}

// Turns as a request carries them: a message with images becomes OpenAI content parts, its text
// then each image as a data URL. With `images` false (a model that takes none) images are left out.
export const withImageParts = (turns: { role: string; content: string; images?: string[] }[], { images = true } = {}) => turns.map(({ role, content, images: attached }) => (images && attached?.length
  ? { role, content: [...(content ? [{ type: 'text', text: content }] : []), ...attached.map(url => ({ type: 'image_url', image_url: { url } }))] }
  : { role, content })).filter(turn => turn.content.length);

export const requestMessages = (conversation, options: { images?: boolean } = {}) => withImageParts(requestTurns(conversation), options);
