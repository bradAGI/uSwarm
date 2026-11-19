import { SimplePool, useWebSocketImplementation } from 'nostr-tools/pool';
import { finalizeEvent, validateEvent, verifyEvent } from 'nostr-tools/pure';
import WebSocket from 'ws';

import { EXTENSION_NAME } from '../lib/protocol.js';

// A relay connection that says so when it is closed before it was ever made. nostr-tools takes
// its handlers off a socket before it closes it, and `ws` reports the closing of a socket that
// is still connecting as an error event: with nobody listening, that event would end the
// process of a node that is only leaving.
class RelaySocket extends WebSocket {
  close(...args) {
    if (this.readyState === WebSocket.CONNECTING) {
      this.once('error', error => console.warn(`[discovery] left ${this.url} before it answered: ${error.message}`));
    }
    super.close(...args);
  }
}

// Node's own WebSocket sends nostr-tools into endless recursion when a relay refuses the connection.
useWebSocketImplementation(RelaySocket);

// Run by different people, so no one of them can keep nodes from meeting.
export const DEFAULT_NOSTR_RELAYS = [
  'wss://nos.lol',
  'wss://relay.primal.net',
  'wss://relay.snort.social',
  'wss://nostr.mom',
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
// Relays and the DHT forget what they are told, so telling them again on a timer is how both protocols work.
export const REFRESH_MS = 120_000;

// A channel is one place nodes announce themselves at: its `tag` (the `d` tag on Nostr, and
// what the DHT key is derived from) and how an address is sealed into an announcement and
// opened from one. The public network announces addresses as they are, under the wire
// protocol's name, so nodes that speak another wire version never meet. A private group has
// a channel of its own (server/groups.js).
export const PUBLIC_CHANNEL = Object.freeze({ tag: EXTENSION_NAME, seal: async address => address, open: async content => content });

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
  // Not every relay drops an event when it expires, so the reader checks too.
  const current = tagOf(event, 'd') === channel.tag && Number(tagOf(event, 'expiration')) > nowSeconds();
  return current && verifyEvent(event) ? channel.open(event.content) : null;
}

// Reports a server's trouble once when it starts and once when it ends, however often the server is tried.
// Returns `report(name, error)`; pass no error when the server did what was asked.
export function healthLog() {
  const failing = new Set();
  return (name, error) => {
    if (!error) {
      if (failing.delete(name)) console.warn(`[discovery] ${name} is working again`);
    } else if (!failing.has(name)) {
      failing.add(name);
      console.warn(`[discovery] ${name} is failing: ${error?.message ?? error}`);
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
export function joinBulletin({ relays, places, onAddress, refreshMs = REFRESH_MS }) {
  const pool = new SimplePool();
  const report = healthLog();
  let subscription = null;

  async function announce() {
    for (const event of await Promise.all(places().map(place => place.announcement()))) {
      pool.publish(relays, event).forEach((published, i) =>
        published.then(() => report(relays[i]), reason => report(relays[i], reason)));
    }
  }

  // Subscribing afresh reaches relays that were down the last time, and has every relay
  // repeat the announcements it holds, so a node that could not be reached is tried again.
  function listen() {
    subscription?.close();
    subscription = null;
    const listening = places();
    // A filter without tags would ask a relay for every node's announcements.
    if (!listening.length) return;
    const filter = { kinds: [ANNOUNCEMENT_KIND], '#d': listening.map(place => place.channel.tag), since: nowSeconds() - ANNOUNCEMENT_TTL_S };
    subscription = pool.subscribe(relays, filter, {
      onevent: event => {
        const place = listening.find(({ channel }) => channel.tag === tagOf(event, 'd'));
        if (!place) return;
        announcedAddress(event, place.channel, place.self)
          .then(address => address && onAddress(address))
          .catch(e => console.error('[discovery] reading an announcement failed:', e));
      },
    });
  }

  const announced = () => announce().catch(e => console.error('[discovery] announcing failed:', e));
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
      clearInterval(timer);
      subscription?.close();
      pool.destroy();
    },
  };
}
