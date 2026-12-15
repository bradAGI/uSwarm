// The chat's conversations, kept in the browser through storage.
import { exceedsChatLimits, mergeConversations, restoreConversations } from '../shared/ui/conversations.ts';
import { CONVERSATIONS_KEY, LEGACY_HISTORY_KEY, storage } from './storage.ts';
import { update } from './store.ts';

const empty = { current: '', conversations: [] };
const saved = storage.read(CONVERSATIONS_KEY, null);
export const chats = restoreConversations(saved, storage.read(LEGACY_HISTORY_KEY, null));
let baseline = saved ? structuredClone(chats) : empty;

export const currentChat = () => chats.conversations.find(c => c.id === chats.current);
export const lastUserIndex = conversation => conversation.messages.findLastIndex(m => m.role === 'user');

function persistChats() {
  const latest = storage.read(CONVERSATIONS_KEY, empty, null);
  if (!latest) return update({ chatSaveIssue: 'storage' });
  const merged = mergeConversations(baseline, chats, latest);
  if (!merged) return update({ chatSaveIssue: 'conflict' });
  if (exceedsChatLimits(merged)) return update({ chatSaveIssue: exceedsChatLimits(chats) ? 'limit' : 'conflict' });
  if (!storage.write(CONVERSATIONS_KEY, merged)) return update({ chatSaveIssue: 'storage' });
  // Only acknowledge this tab's edits. Unseen changes in other tabs must never look like
  // local edits the next time this tab saves.
  if (baseline === empty) storage.remove(LEGACY_HISTORY_KEY);
  baseline = structuredClone(chats);
  update({ chatSaveIssue: null });
}

export function saveChats() {
  // The lock serializes read/merge/write across windows, including simultaneous updates.
  if (!navigator.locks) return persistChats();
  navigator.locks.request(CONVERSATIONS_KEY, persistChats).catch(error => {
    console.warn('[chat] could not save conversations:', error);
    update({ chatSaveIssue: 'storage' });
  });
}
