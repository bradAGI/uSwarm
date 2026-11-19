import WebTorrent from 'webtorrent';

import { joinBeacon } from '../lib/beacon.js';
import { BEACON_CONTENT, BEACON_NAME, ICE_SERVERS } from '../lib/network.js';
import { PeerWire } from '../lib/peer-wire.js';
import { EXTENSION_NAME } from '../lib/protocol.js';

// How this node reaches other nodes. Everything above this file sees only links:
// a link has `remotePeerId` and `send(message)`, and every message on it is
// already authenticated as coming from that peer.
//
// Calls `onPeer(link)` when a connection is authenticated, `onMessage(link, message)`
// for each message, and `onPeerGone(link)` when it closes. Resolves to `{ leave() }`.
export async function joinSwarm({ identity, trackers, onPeer, onMessage, onPeerGone }) {
  const client = new WebTorrent({ dht: false, lsd: false, utp: false, tracker: { rtcConfig: { iceServers: ICE_SERVERS } } });
  client.on('error', e => console.error('[p2p]', e.message));

  class Link extends PeerWire {
    get identity() {
      return identity;
    }

    onReady() {
      onPeer(this);
    }

    receive(message) {
      return onMessage(this, message);
    }
  }

  const beacon = Buffer.from(BEACON_CONTENT);
  beacon.name = BEACON_NAME;
  await joinBeacon(client, {
    input: beacon,
    trackers,
    Wire: Link,
    // A wire that closed before authenticating was never announced as a peer.
    onWireClosed: wire => wire[EXTENSION_NAME]?.remotePeerId && onPeerGone(wire[EXTENSION_NAME]),
  });
  return { leave: () => new Promise(resolve => client.destroy(resolve)) };
}
