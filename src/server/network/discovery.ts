// Finding nodes through Nostr relays: the signed announcement of this node's address on each
// channel (public or a group's), published and read as NIP-78 events that expire.
import { SimplePool, useWebSocketImplementation } from 'nostr-tools/pool';
import { finalizeEvent, validateEvent, verifyEvent } from 'nostr-tools/pure';
import WebSocket from 'ws';

import { EXTENSION_NAME, FINGERPRINT_KINDS } from '../../shared/protocol/protocol.ts';
import { normalizeQuantization } from '../../shared/models/quantization.ts';
import { modelIdOf } from '../engines/engine-registry.ts';
import { log } from '../core/logger.ts';

// A relay connection that says so when it is closed before it was ever made. nostr-tools takes
// its handlers off a socket before it closes it, and `ws` reports the closing of a socket that
// is still connecting as an error event: with nobody listening, that event would end the
// process of a node that is only leaving.
class RelaySocket extends WebSocket {
  // ws is plain JavaScript without types: what this class uses of it.
  declare readyState: number;
  declare url: string;
  declare once: (event: string, listener: (error: Error) => void) => this;
  close(...args) {
    if (this.readyState === WebSocket.CONNECTING) {
      this.once('error', error => log.debug(`[discovery] left ${this.url} before it answered: ${error.message}`));
    }
    super.close(...args);
  }
}

// Node's own WebSocket sends nostr-tools into endless recursion when a relay refuses the connection.
useWebSocketImplementation(RelaySocket);

// Run by different people, so no one of them can keep nodes from meeting.
export const DEFAULT_NOSTR_RELAYS = [
  'wss://relay.damus.io',
  'wss://relay.primal.net',
  'wss://relay.snort.social',
  'wss://offchain.pub',
  'wss://relay.nostr.net',
  'wss://nostr.bitcoiner.social',
  'wss://relay.ditto.pub',
  'wss://relay.nostr.wirednet.jp',
];

// Application data as NIP-78 defines it: a relay keeps one event per key and `d` tag,
// so a node's newest announcement replaces its last one.
const ANNOUNCEMENT_KIND = 30078;
// A node that left without a word stops being announced once its last announcement expires.
const ANNOUNCEMENT_TTL_S = 300;
const MAX_CLOCK_SKEW_S = 60;
const MAX_CONTENT_BYTES = 2048;
const MAX_SEED_CONTENT_BYTES = 8192;
const MAX_SEED_MODELS = 24;
// Relays and the DHT forget what they are told, so telling them again on a timer is how both protocols work.
export const REFRESH_MS = 120_000;

// A channel is one place nodes announce themselves at: its `tag` (the `d` tag on Nostr, and
// what the DHT key is derived from) and how an address is sealed into an announcement and
// opened from one. The public network announces addresses as they are, under the wire
// protocol's name, so nodes that speak another wire version never meet. A private group has
// a channel of its own (src/server/network/groups.ts).
export const PUBLIC_CHANNEL = Object.freeze({ tag: EXTENSION_NAME, seal: async address => address, open: async content => content });
// Public replaceable NIP-78 tag where nodes optionally list the models they seed for P2P download.
const SEED_INDEX_TAG = `${EXTENSION_NAME}:seeds`;

const SEED_FORMATS = new Set(['gguf', 'rad', 'safetensors']);
const HEX_64 = /^[0-9a-f]{64}$/;
const REPO_LIKE = /^[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?(?:\/[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?)?$/i;

// Deterministic DHT topic tag for a model_id or normalized repo/name.
export function modelTopicKey(term) {
  if (typeof term !== 'string') return null;
  const cleaned = term.trim().toLowerCase();
  if (!cleaned || cleaned.length > 128 || /[\x00-\x1f\x7f]/.test(cleaned)) return null;
  return `${EXTENSION_NAME}:m:${cleaned}`;
}

// Signs an expiring NIP-78 event listing this node's publicly downloadable models and its iroh ticket.
// Resolves to null when the node has never seeded any public models; if it previously seeded models
// and now seeds none, publishes one empty replacement event so relays and peers drop stale listings.
export function seedAnnouncer(secretKey, address, modelsFn) {
  let lastCreatedAt = 0;
  let publishedAny = false;
  return async () => {
    const models = modelsFn().slice(0, MAX_SEED_MODELS);
    if (!models.length && !publishedAny) return null;
    publishedAny = models.length > 0;
    const content = JSON.stringify({ addr: address(), models });
    if (content.length > MAX_SEED_CONTENT_BYTES) return null;
    const now = nowSeconds();
    lastCreatedAt = Math.max(now, lastCreatedAt + 1);
    return finalizeEvent({
      kind: ANNOUNCEMENT_KIND,
      created_at: lastCreatedAt,
      tags: [['d', SEED_INDEX_TAG], ['expiration', String(now + ANNOUNCEMENT_TTL_S)]],
      content,
    }, secretKey);
  };
}

function cleanSeedModel(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const fp = raw.fingerprint && typeof raw.fingerprint === 'object'
    && FINGERPRINT_KINDS.includes(raw.fingerprint.kind)
    && typeof raw.fingerprint.value === 'string' && raw.fingerprint.value.length <= 256
    ? { kind: raw.fingerprint.kind, value: raw.fingerprint.value }
    : null;
  if (!fp) return null;
  const name = typeof raw.name === 'string' ? raw.name.slice(0, 256) : '';
  const modelId = typeof raw.model_id === 'string' && HEX_64.test(raw.model_id) ? raw.model_id : null;
  if (!modelId || modelId !== modelIdOf(fp, name)) return null;
  const optRepo = v => (typeof v === 'string' && v.length <= 256 && REPO_LIKE.test(v) ? v : null);
  return {
    model_id: modelId,
    name: name || modelId.slice(0, 12),
    fingerprint: fp,
    format: SEED_FORMATS.has(raw.format) ? raw.format : null,
    file_bytes: Number.isSafeInteger(raw.file_bytes) && raw.file_bytes > 0 ? raw.file_bytes : null,
    quantization: normalizeQuantization(raw.quantization),
    converted_from: optRepo(raw.converted_from),
    repository: optRepo(raw.repository),
    declared_name: typeof raw.declared_name === 'string' && raw.declared_name.length <= 256 ? raw.declared_name : null,
    license: typeof raw.license === 'string' && raw.license.length <= 64 ? raw.license : null,
  };
}

// Verifies and parses another node's public seed-index announcement, or returns null.
function parseSeedAnnouncement(event, self) {
  if (!validateEvent(event) || event.kind !== ANNOUNCEMENT_KIND || event.pubkey === self) return null;
  if (typeof event.content !== 'string' || event.content.length > MAX_SEED_CONTENT_BYTES) return null;
  const now = nowSeconds();
  const expiration = Number(tagOf(event, 'expiration'));
  const current = tagOf(event, 'd') === SEED_INDEX_TAG
    && event.created_at <= now + MAX_CLOCK_SKEW_S
    && expiration > now
    && expiration <= event.created_at + ANNOUNCEMENT_TTL_S + MAX_CLOCK_SKEW_S;
  if (!current || !verifyEvent(event)) return null;
  let parsed;
  try {
    parsed = JSON.parse(event.content);
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== 'object' || typeof parsed.addr !== 'string' || parsed.addr.length > MAX_CONTENT_BYTES || !Array.isArray(parsed.models)) {
    return null;
  }
  const models = [];
  const seen = new Set();
  for (const item of parsed.models.slice(0, MAX_SEED_MODELS)) {
    const clean = cleanSeedModel(item);
    if (!clean || seen.has(clean.model_id)) continue;
    seen.add(clean.model_id);
    models.push(clean);
  }
  return { pubkey: event.pubkey, addr: parsed.addr, models, expires_at: expiration * 1000 };
}

const nowSeconds = () => Math.floor(Date.now() / 1000);
const tagOf = (event, name) => event.tags.find(([key]) => key === name)?.[1];

// A node's announcement on a channel is a signed Nostr event that carries its sealed address
// and expires, whichever way it travels. Returns a function that resolves to the address as it
// is now, sealed and signed.
export function announcer(secretKey, channel, address) {
  let lastCreatedAt = 0;
  return async () => {
    const now = nowSeconds();
    // Relays keep the newer of two announcements by timestamps in whole seconds, so each must be later than the last.
    lastCreatedAt = Math.max(now, lastCreatedAt + 1);
    return finalizeEvent({
      kind: ANNOUNCEMENT_KIND,
      created_at: lastCreatedAt,
      tags: [['d', channel.tag], ['expiration', String(now + ANNOUNCEMENT_TTL_S)]],
      content: await channel.seal(address()),
    }, secretKey);
  };
}

// The address in another node's announcement on `channel`, or null when `event` is not a
// current, correctly signed one that opens. The signature shows only that one key wrote it;
// whoever answers at the address is authenticated once connected.
export async function announcedAddress(event, channel, self) {
  if (!validateEvent(event) || event.kind !== ANNOUNCEMENT_KIND || event.pubkey === self) return null;
  if (typeof event.content !== 'string' || event.content.length > MAX_CONTENT_BYTES) return null;
  // Not every relay drops an event when it expires, so the reader checks too; reject far-future timestamps.
  const now = nowSeconds();
  const expiration = Number(tagOf(event, 'expiration'));
  const validTags = typeof channel.tags === 'function' ? channel.tags() : [channel.tag];
  const current = validTags.includes(tagOf(event, 'd'))
    && event.created_at <= now + MAX_CLOCK_SKEW_S
    && expiration > now
    && expiration <= event.created_at + ANNOUNCEMENT_TTL_S + MAX_CLOCK_SKEW_S;
  return current && verifyEvent(event) ? channel.open(event.content) : null;
}

// Reports a server's trouble once when it starts and once when it ends, however often the server is tried.
// Returns `report(name, error)`; pass no error when the server did what was asked.
export function healthLog() {
  const failing = new Set();
  return (name: string, error?: any) => {
    if (!error) {
      if (failing.delete(name)) log.warn(`[discovery] ${name} is working again`);
    } else if (!failing.has(name)) {
      failing.add(name);
      log.warn(`[discovery] ${name} is failing: ${error?.message ?? error}`);
    }
  };
}

// Nodes find each other on Nostr relays used as a bulletin board: each posts its
// announcements there and reads everyone else's. Every relay is written to and read from
// independently, so the ones that work are not held up by the ones that do not.
//
// `places()` returns this node's place on each channel it is on, as { channel, self,
// announcement }: `self` is the key it signs that channel's announcements with, and
// `announcement()` signs one. `onAddress(text)` is called with every other node's address.
// Returns { announce(), refresh(), stop() }; call `announce()` when the address changes, and
// `refresh()` when the channels do.
// Cap how many distinct peers a relay flood can trigger dials for in one refresh window, per channel.
const MAX_ANNOUNCEMENTS_PER_WINDOW = 128;
const MAX_INVALID_PER_CHANNEL = 512;
const MAX_RELAY_BACKOFF_MS = 30 * 60_000;

const waitMs = (ms: number) => new Promise<void>(resolve => {
  const t = setTimeout(resolve, ms);
  t.unref?.();
});

export function joinBulletin({ relays, places, onAddress, seedAnnouncement = null, onSeedListing = null, refreshMs = REFRESH_MS }) {
  const pool = new SimplePool();
  const report = healthLog();
  const relayBackoff = new Map<string, { failures: number; nextTryAt: number }>();
  const subsByRelay = new Map<string, { sig: string; subs: Array<{ close: () => void }> }>();
  const seenByChannel = new Map(); // channel tag -> Set(pubkey) of opened announcements
  const triedByChannel = new Map(); // channel tag -> Set(pubkey) of attempted pubkeys
  const seenSeeds = new Set<string>();
  let invalidSeeds = 0;
  let stopped = false;
  let announcing = false;
  let announcePending = false;
  const maxBackoffMs = Math.max(refreshMs, Math.min(MAX_RELAY_BACKOFF_MS, refreshMs * 16));
  const publishStaggerMs = refreshMs >= 10_000 ? 1500 : 0;

  const publicPlace = () => places().find(place => place.channel.tag === PUBLIC_CHANNEL.tag) ?? null;

  function recordSuccess(url: string) {
    relayBackoff.delete(url);
    report(url);
  }

  function recordFailure(url: string, reason: any) {
    const prev = relayBackoff.get(url);
    const failures = (prev?.failures ?? 0) + 1;
    const delay = Math.min(maxBackoffMs, refreshMs * (2 ** Math.min(failures - 1, 4)));
    const jitter = refreshMs >= 10_000 ? Math.floor(Math.random() * 5_000) : 0;
    relayBackoff.set(url, { failures, nextTryAt: Date.now() + delay + jitter });
    report(url, reason);
  }

  function dueRelays(): string[] {
    const now = Date.now();
    const ready = relays.filter(url => (relayBackoff.get(url)?.nextTryAt ?? 0) <= now);
    return ready.length > 0 ? ready : [...relays];
  }

  function closeRelaySubs(url: string) {
    const entry = subsByRelay.get(url);
    if (!entry) return;
    subsByRelay.delete(url);
    for (const sub of entry.subs) sub.close();
  }

  function publishToDue(event) {
    const targets = dueRelays();
    pool.publish(targets, event).forEach((published, j) => {
      const url = targets[j];
      published.then(
        () => recordSuccess(url),
        reason => {
          closeRelaySubs(url);
          recordFailure(url, reason);
        },
      );
    });
  }

  async function announceOnce() {
    const active = places();
    let publishedCount = 0;
    for (let i = 0; i < active.length; i++) {
      if (stopped) return;
      if (publishedCount > 0 && publishStaggerMs > 0) {
        await waitMs(publishStaggerMs + Math.floor(Math.random() * 400));
        if (stopped) return;
      }
      const event = await active[i].announcement();
      if (stopped) return;
      publishToDue(event);
      publishedCount++;
    }
    if (stopped || !seedAnnouncement || !publicPlace()) return;
    const seedEvent = await seedAnnouncement();
    if (!seedEvent || stopped) return;
    if (publishedCount > 0 && publishStaggerMs > 0) {
      await waitMs(publishStaggerMs + Math.floor(Math.random() * 400));
      if (stopped) return;
    }
    publishToDue(seedEvent);
  }

  async function announce() {
    if (announcing) {
      announcePending = true;
      return;
    }
    announcing = true;
    try {
      do {
        announcePending = false;
        await announceOnce();
      } while (announcePending && !stopped);
    } finally {
      announcing = false;
    }
  }

  // Keeps healthy relay subscriptions open across refresh ticks and only subscribes (or re-subscribes)
  // on relays that are due and not currently connected, or when the active channel set changes.
  // Each channel subscribes separately so a public relay flood cannot eclipse private groups
  // and one REQ filter does not bundle all of a node's channels together.
  function listen() {
    seenByChannel.clear();
    triedByChannel.clear();
    seenSeeds.clear();
    invalidSeeds = 0;
    const listening = places();
    if (!listening.length) {
      for (const url of [...subsByRelay.keys()]) closeRelaySubs(url);
      return;
    }
    const pub = publicPlace();
    const channelSpecs = listening.map(place => {
      const channelKey = place.channel.keyId ?? place.channel.tag;
      const dTags = typeof place.channel.tags === 'function' ? place.channel.tags() : [place.channel.tag];
      seenByChannel.set(channelKey, new Set());
      triedByChannel.set(channelKey, new Set());
      return { place, channelKey, dTags };
    });
    const sig = JSON.stringify({
      channels: channelSpecs.map(c => [c.channelKey, c.dTags]),
      seeds: Boolean(pub && onSeedListing),
    });

    const connStatus = typeof pool.listConnectionStatus === 'function' ? pool.listConnectionStatus() : new Map<string, boolean>();
    const normalizedStatus = new Map<string, boolean>();
    for (const [k, v] of connStatus.entries()) normalizedStatus.set(k.replace(/\/+$/, ''), v);

    const targets = new Set(dueRelays());
    for (const url of relays) {
      const existing = subsByRelay.get(url);
      const isConnected = normalizedStatus.get(url.replace(/\/+$/, '')) === true;
      if (existing && existing.sig === sig && isConnected) {
        continue;
      }
      closeRelaySubs(url);
      if (!targets.has(url)) continue;

      const since = nowSeconds() - ANNOUNCEMENT_TTL_S;
      const relaySubs: Array<{ close: () => void }> = [];
      for (const { place, channelKey, dTags } of channelSpecs) {
        const filter = { kinds: [ANNOUNCEMENT_KIND], '#d': dTags, since };
        relaySubs.push(pool.subscribe([url], filter, {
          onevent: event => {
            const seen = seenByChannel.get(channelKey);
            const tried = triedByChannel.get(channelKey);
            if (!seen || !tried) return;
            const pubkey = event?.pubkey;
            if (!pubkey || pubkey === place.self || seen.has(pubkey) || seen.size >= MAX_ANNOUNCEMENTS_PER_WINDOW) return;
            if (tried.has(pubkey)) return;
            if (tried.size >= MAX_INVALID_PER_CHANNEL) {
              // Evict the oldest tried entry so a burst of junk events cannot permanently lock out valid peers.
              const oldest = tried.values().next().value;
              if (oldest !== undefined) tried.delete(oldest);
            }
            tried.add(pubkey);
            announcedAddress(event, place.channel, place.self)
              .then(address => {
                if (!address || stopped || seen.has(pubkey) || seen.size >= MAX_ANNOUNCEMENTS_PER_WINDOW) return;
                seen.add(pubkey);
                onAddress(address);
              })
              .catch(e => log.error('[discovery] reading an announcement failed:', e));
          },
        }));
      }
      if (pub && onSeedListing) {
        const filter = { kinds: [ANNOUNCEMENT_KIND], '#d': [SEED_INDEX_TAG], since };
        relaySubs.push(pool.subscribe([url], filter, {
          onevent: event => {
            const pubkey = event?.pubkey;
            if (!pubkey || pubkey === pub.self || seenSeeds.size >= MAX_ANNOUNCEMENTS_PER_WINDOW || invalidSeeds >= MAX_INVALID_PER_CHANNEL) return;
            const listing = parseSeedAnnouncement(event, pub.self);
            if (!listing) {
              invalidSeeds++;
              return;
            }
            seenSeeds.add(pubkey);
            if (!stopped) onSeedListing(listing);
          },
        }));
      }
      subsByRelay.set(url, { sig, subs: relaySubs });
    }
  }

  const announced = () => announce().catch(e => log.error('[discovery] announcing failed:', e));
  const refresh = () => {
    listen();
    announced();
  };
  listen();
  const timer = setInterval(refresh, refreshMs);

  return {
    announce: announced,
    refresh,
    stop() {
      stopped = true;
      clearInterval(timer);
      for (const url of [...subsByRelay.keys()]) closeRelaySubs(url);
      pool.destroy();
    },
  };
}
