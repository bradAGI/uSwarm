import { createHash } from 'node:crypto';
import { once } from 'node:events';

import DHT from 'bittorrent-dht';
import krpc from 'k-rpc';

import { EXTENSION_NAME } from '../lib/protocol.js';
import { REFRESH_MS, announcedAddress, healthLog } from './discovery.js';

// Long-standing entry points to the BitTorrent Mainline DHT, each run by a different project.
// They only introduce a node to the DHT; what is stored there lives on the nodes it then finds.
export const DEFAULT_DHT_BOOTSTRAP = ['dht.transmissionbt.com:6881', 'dht.libtorrent.org:25401'];

// Every node announces under one key. Nodes that speak another wire version use another key and never meet.
const TOPIC = createHash('sha1').update(EXTENSION_NAME).digest();
// The question one node asks another on the DHT's own socket: "what is your announcement?"
const ANNOUNCEMENT_QUERY = 'sidecar_announcement';
const MAX_ANNOUNCEMENT_BYTES = 2048;
// Anyone can list addresses under the key, so only this many are asked between two refreshes.
const MAX_ANNOUNCERS_ASKED = 64;
// How long this node keeps what others announce to it; the DHT at large keeps it about as long.
const ANNOUNCED_PEER_MAX_AGE_MS = 30 * 60 * 1000;

const destroyed = dht => new Promise(resolve => dht.destroy(resolve));

function parseJson(text) {
  try {
    return JSON.parse(text);
  } catch (e) {
    if (e instanceof SyntaxError) return null;
    throw e;
  }
}

// Listens on `port` when it is free, so a node keeps its place from one run to the next, else on any port.
async function openDht(bootstrap, port) {
  const rpc = krpc({ bootstrap });
  const dht = new DHT({ krpc: rpc, maxAge: ANNOUNCED_PEER_MAX_AGE_MS });
  dht.listen(port);
  try {
    await once(dht, 'listening');
  } catch (e) {
    await destroyed(dht);
    if (e.code !== 'EADDRINUSE' || port === 0) throw e;
    return openDht(bootstrap, 0);
  }
  return { rpc, dht };
}

// Nodes find each other through the BitTorrent Mainline DHT, which nobody runs. The DHT
// only maps a key to IP addresses and ports, so a node announces the port of its DHT
// socket under the shared key, and whoever finds that port there asks it for the node's
// signed announcement, which carries the address to dial. A node behind a router that
// lets no stranger in is found by nobody this way, yet finds every node that can be
// reached; once connected to one, it learns of the rest from its peers.
//
// `bootstrap` lists `host:port` entry points to the DHT. `announcement()` returns this
// node's signed announcement, `self` is the key it signs with, and `onAddress(text)` is
// called with other nodes' addresses. Resolves to { announce(), stop() }; call
// `announce()` when the address changes.
export async function joinDht({ bootstrap, port, self, announcement, onAddress, refreshMs = REFRESH_MS }) {
  const { rpc, dht } = await openDht(bootstrap, port);
  console.warn(`[discovery] in the DHT on UDP port ${dht.address().port}`);
  const report = healthLog();
  const asked = new Set(); // `host:port` of the announcers asked since the last refresh
  let current = announcement();
  let stopped = false;

  rpc.on('query', (query, peer) => {
    if (query.q?.toString() === ANNOUNCEMENT_QUERY) rpc.response(peer, query, { announcement: Buffer.from(JSON.stringify(current)) });
  });

  function ask({ host, port }) {
    const announcer = `${host}:${port}`;
    if (asked.has(announcer) || asked.size >= MAX_ANNOUNCERS_ASKED) return;
    asked.add(announcer);
    rpc.query({ host, port }, { q: ANNOUNCEMENT_QUERY }, (error, reply) => {
      // No answer is the usual case, not a fault: most announcers sit behind a router, and anyone can announce anything.
      const text = error ? null : reply.r?.announcement;
      if (stopped || !Buffer.isBuffer(text) || text.length > MAX_ANNOUNCEMENT_BYTES) return;
      const address = announcedAddress(parseJson(text.toString()), self);
      if (address) onAddress(address);
    });
  }

  const onTopic = (peer, infoHash) => {
    if (TOPIC.equals(infoHash)) ask(peer);
  };
  dht.on('peer', onTopic);
  // A node that announces to this one directly is asked at once, without waiting for the next lookup.
  dht.on('announce', onTopic);
  dht.on('error', e => console.error('[discovery] DHT error:', e));

  // Reads who has announced, then announces this node to the DHT nodes the lookup found.
  function refresh() {
    asked.clear();
    current = announcement();
    const finished = error => stopped || report('the DHT', error);
    dht.lookup(TOPIC, error => {
      if (error || stopped) finished(error);
      // Without a port the DHT records the one it sees this socket send from, which is the one a stranger must use.
      else dht.announce(TOPIC, finished);
    });
  }

  if (dht.ready) refresh();
  else dht.once('ready', refresh);
  const timer = setInterval(refresh, refreshMs);

  return {
    announce() {
      current = announcement();
    },
    async stop() {
      stopped = true;
      clearInterval(timer);
      await destroyed(dht);
    },
  };
}
