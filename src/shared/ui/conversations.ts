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
export const MAX_CONVERSATIONS = 50;
export const MAX_MESSAGES = 200;
// localStorage holds about five million characters for the whole page.
export const MAX_STORED_LENGTH = 4_000_000;
const TITLE_LENGTH = 48;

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

function validMessages(messages, legacy = false) {
  return Array.isArray(messages) && messages.every(message => {
    if (typeof message?.content !== 'string') return false;
    if (!['user', 'assistant', 'error'].includes(message.role) && !(legacy && message.role === 'system')) return false;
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
    && typeof c.title === 'string' && typeof c.system === 'string' && validMessages(c.messages))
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
// reasoning is never sent back: a model is shown its earlier answers, not its working.
export function requestMessages({ system, messages }) {
  const turns = messages.filter(m => (m.role === 'user' || m.role === 'assistant') && m.content).slice(-MAX_MESSAGES).map(({ role, content }) => ({ role, content }));
  return system.trim() ? [{ role: 'system', content: system.trim() }, ...turns] : turns;
}
