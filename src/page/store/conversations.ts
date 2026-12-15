// The chat's conversations, kept in the browser through `storage` (src/shared/ui/conversations.ts gives their shape and limits).
// TODO(framework): the chat views change `chats` in place and then call saveChats(); a framework
// store would take those changes as actions instead.
import { restoreConversations, trimConversations } from '../shared/ui/conversations.ts';
import { CONVERSATIONS_KEY, LEGACY_HISTORY_KEY, storage } from './storage.ts';

export const chats = restoreConversations(storage.read(CONVERSATIONS_KEY, null), storage.read(LEGACY_HISTORY_KEY, null));

export const currentChat = () => chats.conversations.find(c => c.id === chats.current);
export const lastUserIndex = conversation => conversation.messages.findLastIndex(m => m.role === 'user');

export function saveChats() {
  trimConversations(chats);
  storage.write(CONVERSATIONS_KEY, chats);
}

// The old single history goes only once the conversation made from it is safely stored.
export function dropLegacyHistory() {
  if (storage.read(CONVERSATIONS_KEY, null)) storage.remove(LEGACY_HISTORY_KEY);
}
