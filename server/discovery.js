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
// so a node's newest announcement replaces its last one. Nodes that speak another
// wire version announce under another tag and never meet.
const ANNOUNCEMENT_KIND = 30078;
const ANNOUNCEMENT_TAG = EXTENSION_NAME;
// A node that left without a word stops being announced once its last announcement expires.
const ANNOUNCEMENT_TTL_S = 300;
// Relays and the DHT forget what they are told, so telling them again on a timer is how both protocols work.
export const REFRESH_MS = 120_000;

const nowSeconds = () => Math.floor(Date.now() / 1000);

// A node's announcement is a signed Nostr event that carries its address and expires,
// whichever way it travels. Returns a function that signs the address as it is now.
export function announcer(secretKey, address) {
  let lastCreatedAt = 0;
  return () => {
    const now = nowSeconds();
    // Relays keep the newer of two announcements by timestamps in whole seconds, so each must be later than the last.
    lastCreatedAt = Math.max(now, lastCreatedAt + 1);
    return finalizeEvent({
      kind: ANNOUNCEMENT_KIND,
      created_at: lastCreatedAt,
      tags: [['d', ANNOUNCEMENT_TAG], ['expiration', String(now + ANNOUNCEMENT_TTL_S)]],
      content: address(),
    }, secretKey);
  };
}

// The address in another node's announcement, or null when `event` is not a current,
// correctly signed one. The signature shows only that one key wrote it; whoever answers
// at the address is authenticated once connected.
export function announcedAddress(event, self) {
  if (!validateEvent(event) || event.kind !== ANNOUNCEMENT_KIND || event.pubkey === self) return null;
  const tag = name => event.tags.find(([key]) => key === name)?.[1];
  // Not every relay drops an event when it expires, so the reader checks too.
  const current = tag('d') === ANNOUNCEMENT_TAG && Number(tag('expiration')) > nowSeconds();
  return current && verifyEvent(event) ? event.content : null;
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

// Nodes find each other on Nostr relays used as a public bulletin board: each posts
// its announcement there and reads everyone else's. Every relay is written to and
// read from independently, so the ones that work are not held up by the ones that do not.
//
// `announcement()` returns this node's signed announcement, `self` is the key it signs with,
// and `onAddress(text)` is called with every other node's address. Returns { announce(), stop() };
// call `announce()` when the address changes.
export function joinBulletin({ relays, self, announcement, onAddress, refreshMs = REFRESH_MS }) {
  const pool = new SimplePool();
  const report = healthLog();
  let subscription = null;

  function announce() {
    pool.publish(relays, announcement()).forEach((published, i) =>
      published.then(() => report(relays[i]), reason => report(relays[i], reason)));
  }

  // Subscribing afresh reaches relays that were down the last time, and has every relay
  // repeat the announcements it holds, so a node that could not be reached is tried again.
  function listen() {
    subscription?.close();
    subscription = pool.subscribe(relays, { kinds: [ANNOUNCEMENT_KIND], '#d': [ANNOUNCEMENT_TAG], since: nowSeconds() - ANNOUNCEMENT_TTL_S }, {
      onevent: event => {
        const address = announcedAddress(event, self);
        if (address) onAddress(address);
      },
    });
  }

  listen();
  const refresh = setInterval(() => {
    listen();
    announce();
  }, refreshMs);

  return {
    announce,
    stop() {
      clearInterval(refresh);
      subscription.close();
      pool.destroy();
    },
  };
}
