import { SimplePool, useWebSocketImplementation } from 'nostr-tools/pool';
import { finalizeEvent, getPublicKey } from 'nostr-tools/pure';
import WebSocket from 'ws';

import { EXTENSION_NAME } from '../lib/protocol.js';

// Node's own WebSocket sends nostr-tools into endless recursion when a relay refuses the connection.
useWebSocketImplementation(WebSocket);

export const DEFAULT_NOSTR_RELAYS = ['wss://nos.lol', 'wss://relay.primal.net', 'wss://relay.snort.social'];

// Application data as NIP-78 defines it: a relay keeps one event per key and `d` tag,
// so a node's newest announcement replaces its last one. Nodes that speak another
// wire version announce under another tag and never meet.
const ANNOUNCEMENT_KIND = 30078;
const ANNOUNCEMENT_TAG = EXTENSION_NAME;
// A node that left without a word drops off the relays once its last announcement expires.
const ANNOUNCEMENT_TTL_S = 300;
const REFRESH_MS = 120_000;

const nowSeconds = () => Math.floor(Date.now() / 1000);

// Not every relay drops an event when it expires, so the reader checks too.
function isCurrent(event) {
  const expiration = Number(event.tags.find(([name]) => name === 'expiration')?.[1]);
  return expiration > nowSeconds();
}

// Nodes find each other on Nostr relays used as a public bulletin board: each posts
// its address there and reads everyone else's. A posting proves nothing about its
// author; peers are authenticated once connected.
//
// `address()` returns this node's address as text at the moment of a posting, and
// `onAddress(text)` is called with every other node's. Returns { announce(), stop() };
// call `announce()` when the address changes.
export function joinBulletin({ relays, secretKey, address, onAddress, refreshMs = REFRESH_MS }) {
  const pool = new SimplePool();
  const self = getPublicKey(secretKey);
  let subscription = null;
  let lastCreatedAt = 0;

  function announce() {
    const now = nowSeconds();
    // Relays keep the newer of two announcements by timestamps in whole seconds, so each must be later than the last.
    lastCreatedAt = Math.max(now, lastCreatedAt + 1);
    const event = finalizeEvent({
      kind: ANNOUNCEMENT_KIND,
      created_at: lastCreatedAt,
      tags: [['d', ANNOUNCEMENT_TAG], ['expiration', String(now + ANNOUNCEMENT_TTL_S)]],
      content: address(),
    }, secretKey);
    pool.publish(relays, event).forEach((published, i) =>
      published.catch(reason => console.warn(`[discovery] ${relays[i]} did not take the announcement: ${reason?.message ?? reason}`)));
  }

  // Subscribing afresh reaches relays that were down the last time, and has every relay
  // repeat the announcements it holds, so a node that could not be reached is tried again.
  function listen() {
    subscription?.close();
    subscription = pool.subscribe(relays, { kinds: [ANNOUNCEMENT_KIND], '#d': [ANNOUNCEMENT_TAG], since: nowSeconds() - ANNOUNCEMENT_TTL_S }, {
      onevent: event => {
        if (event.pubkey !== self && isCurrent(event)) onAddress(event.content);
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
