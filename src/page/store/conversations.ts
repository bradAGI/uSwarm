// The chat's conversations, kept in the browser through storage.
import { chatChanges, conversationTitle, exceedsChatLimits, mergeConversations, restoreConversations, revokeChatApproval, trimConversations, validConversationStore, validLegacyHistory } from '../shared/ui/conversations.ts';
import { CONVERSATIONS_KEY, EARLIER_CONVERSATIONS_KEY, EARLIER_RECOVERY_PREFIX, LEGACY_HISTORY_KEY, storage } from './storage.ts';
import { type PageState, update } from './store.ts';

const empty = { current: '', conversations: [] };
const recoveryPrefix = CONVERSATIONS_KEY + ':closing:';
const closingKey = recoveryPrefix + crypto.randomUUID();
const recoveryKeys = [...storage.keysStartingWith(recoveryPrefix), ...storage.keysStartingWith(EARLIER_RECOVERY_PREFIX)];
const recoveredKeys: string[] = [];
let suspended = false;
let saved = storage.read(CONVERSATIONS_KEY, null);
const hasEarlierConversations = storage.read(EARLIER_CONVERSATIONS_KEY, null) !== null;
let recovered: typeof empty | undefined;

// Replay closed tabs and any unresolved sidecar_conversations migration under the same lock
// as live writers. If the combined write fails, keep the original baseline (and earlier key)
// intact and open the merged edits for export or retry.
if (recoveryKeys.length || hasEarlierConversations) await withChatLock(() => {
  saved = storage.read(CONVERSATIONS_KEY, null);
  const earlier = storage.read(EARLIER_CONVERSATIONS_KEY, null);
  let history = validConversationStore(saved) ? saved : empty;
  let dirty = false;
  let migrateEarlier = false;
  if (validConversationStore(earlier) && earlier.conversations.length) {
    if (!validConversationStore(saved) || !saved.conversations.length) {
      history = earlier;
    } else {
      const seenIds = new Set(history.conversations.map(c => c.id));
      const extras = earlier.conversations
        .filter(c => !seenIds.has(c.id))
        .map(c => {
          const copy = { ...c, title: conversationTitle(c) };
          revokeChatApproval(copy);
          return copy;
        });
      if (extras.length) history = { current: history.current, conversations: [...history.conversations, ...extras] };
    }
    migrateEarlier = true;
    dirty = true;
  }
  for (const key of recoveryKeys) {
    const edits = storage.read(key, null);
    if (!validConversationStore(edits?.before) || !validConversationStore(edits?.after)) continue;
    const merged = mergeConversations(edits.before, edits.after, history);
    if (merged) history = merged;
    else {
      // Never replace newer edits or repeat a deletion after a conflict.
      const copies = edits.after.conversations.map(c => {
        const copy = { ...c, id: crypto.randomUUID(), title: 'Recovered ' + conversationTitle(c) };
        revokeChatApproval(copy);
        return copy;
      });
      history = { current: history.current, conversations: [...copies, ...history.conversations] };
    }
    recoveredKeys.push(key);
    dirty = true;
  }
  if (!dirty) return true;
  if (!validConversationStore(storage.read(CONVERSATIONS_KEY, empty, null)) ||
      exceedsChatLimits(history) || !storage.write(CONVERSATIONS_KEY, history)) {
    recovered = history;
    return unsaved('storage');
  }
  saved = history;
  if (migrateEarlier) storage.remove(EARLIER_CONVERSATIONS_KEY);
  clearRecovery();
  return true;
});

function clearRecovery() {
  for (const key of recoveredKeys.splice(0)) storage.remove(key);
}

const legacy = saved ? [] : storage.read(LEGACY_HISTORY_KEY, [], null);
const legacyReadable = validLegacyHistory(legacy);
const hasSavedChats = validConversationStore(saved) && saved.conversations.length;
export const chats = restoreConversations(recovered ?? saved, legacy);
let baseline = hasSavedChats ? structuredClone(saved) : empty;
let trimSnapshot: string | null = null;

export const currentChat = () => chats.conversations.find(c => c.id === chats.current);
export const lastUserIndex = conversation => conversation.messages.findLastIndex(m => m.role === 'user');

function mergedHistory() {
  const latest = storage.read(CONVERSATIONS_KEY, empty, null);
  if (!validConversationStore(latest) || !legacyReadable) return undefined;
  return mergeConversations(baseline, chats, latest);
}

// Conflicting edits cannot be merged, but this tab's unsaved work can still be backed up.
export const exportHistory = () => mergedHistory() ?? chats;

function unsaved(chatSaveIssue: PageState['chatSaveIssue']) {
  update({ chatSaveIssue });
  return false;
}

function persistChats(trim = false) {
  if (suspended) return false;
  const merged = mergedHistory();
  if (merged === undefined) return unsaved('unreadable');
  if (!merged) return unsaved('conflict');
  let candidate = merged;
  if (exceedsChatLimits(merged)) {
    // Consent covers the history shown when the warning appeared. Another tab may have
    // changed it while the owner was exporting a backup or waiting for the lock.
    const snapshot = JSON.stringify(merged);
    if (!trim || snapshot !== trimSnapshot) {
      trimSnapshot = snapshot;
      return unsaved(trim ? 'changed' : 'limit');
    }
    if (!merged.conversations.some(c => c.id === chats.current)) return unsaved('conflict');
    candidate = structuredClone(merged);
    candidate.current = chats.current;
    trimConversations(candidate);
    if (exceedsChatLimits(candidate)) return unsaved('storage');
  }
  if (!storage.write(CONVERSATIONS_KEY, candidate)) return unsaved('storage');
  clearRecovery();
  if (candidate !== merged) Object.assign(chats, restoreConversations(candidate, null));
  if (baseline === empty && legacy.length) storage.remove(LEGACY_HISTORY_KEY);
  // Only acknowledge this tab's edits. Unseen changes in other tabs must never look like
  // local edits the next time this tab saves.
  baseline = structuredClone(chats);
  trimSnapshot = null;
  update({ chatSaveIssue: null });
  return true;
}

async function withChatLock(callback: () => boolean) {
  // The lock serializes read/merge/write across windows, including simultaneous updates.
  if (!navigator.locks) return callback();
  try {
    return await navigator.locks.request(CONVERSATIONS_KEY, callback);
  } catch (error) {
    console.warn('[chat] could not save conversations:', error);
    return unsaved('storage');
  }
}

export const saveChats = () => withChatLock(() => persistChats());

// pagehide is synchronous. Freeze queued writes until a cached page resumes,
// so the same tab cannot commit newer work behind its recovery record.
export function preservePendingChats() {
  suspended = true;
  const edits = chatChanges(baseline, chats);
  if (!edits.before.conversations.length && !edits.after.conversations.length && edits.before.current === edits.after.current) return;
  if (!storage.write(closingKey, edits)) unsaved('storage');
}

export function resumeChats() {
  suspended = false;
  storage.remove(closingKey);
  saveChats();
}

export const trimChats = () => withChatLock(() => persistChats(true));
