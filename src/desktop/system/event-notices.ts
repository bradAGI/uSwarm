// Which desktop notifications to show for what the node does, without spamming: a peer connected
// for the first time this session, a download finished, serving peers stopped by the content check,
// and a group joined (this node, or a new member of one of its groups). Events of one kind that
// arrive close together are told as one notice, and each kind is told at most once per
// NOTICE_GAP_MS; what waits is told, summed up, when its turn comes. Pure (the clock is given), so
// it can be tested without Electron; desktop-notifications.ts shows what it returns.

// The least time between two notices of one kind.
export const NOTICE_GAP_MS = 60_000;

export type NoticeKind = 'peer' | 'download' | 'moderation' | 'group';

export interface Notice {
  kind: NoticeKind;
  title: string;
  body: string;
}

// What a notice of each kind says for the items waiting (each a short phrase, newest last).
const SAY: Record<NoticeKind, (items: string[]) => Omit<Notice, 'kind'>> = {
  peer: items => ({ title: items.length === 1 ? 'Peer connected' : `${items.length} peers connected`, body: listed(items) }),
  download: items => ({ title: items.length === 1 ? 'Download finished' : `${items.length} downloads finished`, body: listed(items) }),
  moderation: items => ({ title: 'Serving peers stopped', body: items.at(-1) }),
  group: items => ({ title: items.length === 1 ? 'Group joined' : `${items.length} group changes`, body: listed(items) }),
};

const MOST_NAMED = 3;
const listed = (items: string[]) => (items.length > MOST_NAMED ? `${items.slice(0, MOST_NAMED).join(', ')} and ${items.length - MOST_NAMED} more` : items.join(', '));

const peerName = ({ nickname, peer_id: peerId }: { nickname?: string; peer_id: string }) => (nickname ? `${nickname} (${peerId.slice(0, 8)})` : peerId.slice(0, 8));

export class EventNotices {
  #now: () => number;
  #gap: number;
  #waiting = new Map<NoticeKind, string[]>();
  #toldAt = new Map<NoticeKind, number>();
  #peersSeen = new Set<string>();
  #moderationError: string | null = null;
  #groups: Map<string, Set<string>> | null = null;

  constructor({ now = () => Date.now(), gapMs = NOTICE_GAP_MS }: { now?: () => number; gapMs?: number } = {}) {
    this.#now = now;
    this.#gap = gapMs;
  }

  // A peer connected; told only the first time this session. `peers` is the state's list, for its name.
  peerConnected(peerId: string, peers: { peer_id: string; nickname?: string }[] = []) {
    if (this.#peersSeen.has(peerId)) return;
    this.#peersSeen.add(peerId);
    this.#wait('peer', peerName(peers.find(peer => peer.peer_id === peerId) ?? { peer_id: peerId }));
  }

  // A download ended; one that failed or was cancelled says so.
  downloadFinished({ name, model_id: modelId, status, error }: { name?: string | null; model_id: string; status: string; error?: string | null }) {
    const what = name || modelId.slice(0, 12);
    if (status === 'completed') this.#wait('download', what);
    else if (status === 'failed' || status === 'error') this.#wait('download', `${what} failed${error ? `: ${error}` : ''}`);
  }

  // The state as it now is: the content check's stop, and the groups and their members. The first
  // state only sets what later ones are compared with.
  stateChanged({ moderation, groups = [] }: { moderation?: { error: string | null }; groups?: { group_id: string; name: string; members?: { peer_id: string; nickname?: string; is_self?: boolean }[] }[] }) {
    const error = moderation?.error ?? null;
    if (error && error !== this.#moderationError) this.#wait('moderation', `${error} Peers are not served until it is fixed.`);
    this.#moderationError = error;
    const now = new Map(groups.map(group => [group.group_id, new Set((group.members ?? []).map(member => member.peer_id))]));
    if (this.#groups) {
      for (const group of groups) {
        const before = this.#groups.get(group.group_id);
        if (!before) this.#wait('group', `You are in ${group.name}`);
        else for (const member of group.members ?? []) if (!member.is_self && !before.has(member.peer_id)) this.#wait('group', `${peerName(member)} joined ${group.name}`);
      }
    }
    this.#groups = now;
  }

  // The notices due now, one per kind whose last was told at least the gap ago, each summing up
  // everything of its kind that waited. What is not due yet keeps waiting.
  take(): Notice[] {
    const now = this.#now();
    const due: Notice[] = [];
    for (const [kind, items] of this.#waiting) {
      if (now - (this.#toldAt.get(kind) ?? -Infinity) < this.#gap) continue;
      due.push({ kind, ...SAY[kind](items) });
      this.#toldAt.set(kind, now);
      this.#waiting.delete(kind);
    }
    return due;
  }

  // How long until the next waiting notice is due, or null when none waits.
  nextDueIn(): number | null {
    const now = this.#now();
    const waits = [...this.#waiting.keys()].map(kind => Math.max(0, (this.#toldAt.get(kind) ?? -Infinity) + this.#gap - now));
    return waits.length ? Math.min(...waits) : null;
  }

  // Drops everything waiting, for notifications were turned off.
  clear() {
    this.#waiting.clear();
  }

  #wait(kind: NoticeKind, item: string) {
    this.#waiting.set(kind, [...(this.#waiting.get(kind) ?? []), item]);
  }
}
