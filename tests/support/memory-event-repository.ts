// Where the tests' Nostr relay (tests/support/relay.ts) keeps its events when better-sqlite3 has
// no build for this machine: a plain list in memory, kept by NIP-01's rules. A regular event is
// kept once per id; a replaceable one (kinds 0, 3 and 10000-19999) once per author and kind, and
// a parameterized replaceable one (30000-39999) once per author, kind and `d` tag, the newer
// replacing the older (the lower id on a tie), as `EventRepositorySqlite` does. An event whose
// NIP-40 `expiration` has passed is no longer handed out. Filters are matched by the relay's
// own `EventUtils.isMatchingFilter`, newest first, cut to the filter's limit.
import { EventRepository, EventUtils, FilterUtils } from '@nostr-relay/common';
import type { Event, EventRepositoryUpsertResult, Filter } from '@nostr-relay/common';

const DEFAULT_LIMIT = 100;
const MAX_LIMIT = 1000;

// The key two events share when the later replaces the earlier, or the event's own id.
const slotOf = (event: Event) => {
  const dTag = EventUtils.extractDTagValue(event);
  return dTag === null ? `id:${event.id}` : `${EventUtils.getAuthor(event)}:${event.kind}:${dTag}`;
};
const newer = (a: Event, b: Event) => a.created_at > b.created_at || (a.created_at === b.created_at && a.id < b.id);
const expired = (event: Event, now: number) => {
  const at = EventUtils.extractExpirationTimestamp(event);
  return at !== null && at < now;
};

export class MemoryEventRepository extends EventRepository {
  #events = new Map<string, Event>();

  isSearchSupported() {
    return false;
  }

  upsert(event: Event): EventRepositoryUpsertResult {
    const slot = slotOf(event);
    const held = this.#events.get(slot);
    if (held && (held.id === event.id || !newer(event, held))) return { isDuplicate: true };
    this.#events.set(slot, event);
    return { isDuplicate: false };
  }

  find(filter: Filter): Event[] {
    const normalized = FilterUtils.normalize(filter);
    const limit = Math.min(normalized.limit ?? DEFAULT_LIMIT, MAX_LIMIT);
    if (limit <= 0 || FilterUtils.isMatchNone(normalized)) return [];
    const now = Math.floor(Date.now() / 1000);
    return [...this.#events.values()]
      .filter(event => !expired(event, now) && EventUtils.isMatchingFilter(event, normalized))
      .sort((a, b) => b.created_at - a.created_at || a.id.localeCompare(b.id))
      .slice(0, limit);
  }

  async destroy() {
    this.#events.clear();
  }
}
