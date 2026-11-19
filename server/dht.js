import { createHash } from 'node:crypto';
import { once } from 'node:events';

import DHT from 'bittorrent-dht';
import krpc from 'k-rpc';

import { REFRESH_MS, announcedAddress, healthLog } from './discovery.js';

// Long-standing entry points to the BitTorrent Mainline DHT, each run by a different project.
// They only introduce a node to the DHT; what is stored there lives on the nodes it then finds.
export const DEFAULT_DHT_BOOTSTRAP = ['dht.transmissionbt.com:6881', 'dht.libtorrent.org:25401'];

// The question one node asks another on the DHT's own socket: "what is your announcement on this channel?"
const ANNOUNCEMENT_QUERY = 'sidecar_announcement';
const MAX_ANNOUNCEMENT_BYTES = 2048;
// Anyone can list addresses under a key, so only this many are asked between two refreshes.
const MAX_ANNOUNCERS_ASKED = 64;
// How long this node keeps what others announce to it; the DHT at large keeps it about as long.
const ANNOUNCED_PEER_MAX_AGE_MS = 30 * 60 * 1000;

// The DHT key a channel's nodes announce under. Nodes on another channel, or that speak another wire version, never meet.
const topicOf = channel => createHash('sha1').update(channel.tag).digest();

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
// socket under each channel's key, and whoever finds that port there asks it for the
// node's signed announcement on that channel, which carries the address to dial. A node
// answers only for the channels it is on. A node behind a router that lets no stranger in
// is found by nobody this way, yet finds every node that can be reached; once connected to
// one, it learns of the rest from its peers.
//
// `bootstrap` lists `host:port` entry points to the DHT, and `places()` returns this node's
// place on each channel, as for `joinBulletin` (server/discovery.js). `onAddress(text)` is
// called with other nodes' addresses. Resolves to { announce(), refresh(), stop() }; call
// `announce()` when the address changes, and `refresh()` when the channels do.
export async function joinDht({ bootstrap, port, places, onAddress, refreshMs = REFRESH_MS }) {
  const { rpc, dht } = await openDht(bootstrap, port);
  console.warn(`[discovery] in the DHT on UDP port ${dht.address().port}`);
  const report = healthLog();
  const asked = new Set(); // `host:port topic` of the announcers asked since the last refresh
  let current = new Map(); // topic in hex -> { place, event }: this node's announcement on each channel
  let stopped = false;

  async function sign() {
    const signed = await Promise.all(places().map(async place => [topicOf(place.channel).toString('hex'), { place, event: await place.announcement() }]));
    current = new Map(signed);
  }

  rpc.on('query', (query, peer) => {
    if (query.q?.toString() !== ANNOUNCEMENT_QUERY) return;
    const topic = query.a?.topic;
    const mine = Buffer.isBuffer(topic) && current.get(topic.toString('hex'));
    // A channel this node is not on goes unanswered, so asking says nothing of which channels it is on.
    if (mine) rpc.response(peer, query, { announcement: Buffer.from(JSON.stringify(mine.event)) });
  });

  function ask({ host, port }, topic) {
    const key = `${host}:${port} ${topic}`;
    const { place } = current.get(topic) ?? {};
    if (!place || asked.has(key) || asked.size >= MAX_ANNOUNCERS_ASKED) return;
    asked.add(key);
    rpc.query({ host, port }, { q: ANNOUNCEMENT_QUERY, a: { topic: Buffer.from(topic, 'hex') } }, (error, reply) => {
      // No answer is the usual case, not a fault: most announcers sit behind a router, and anyone can announce anything.
      const text = error ? null : reply.r?.announcement;
      if (stopped || !Buffer.isBuffer(text) || text.length > MAX_ANNOUNCEMENT_BYTES) return;
      const event = parseJson(text.toString());
      if (event === null) return;
      announcedAddress(event, place.channel, place.self)
        .then(address => address && !stopped && onAddress(address))
        .catch(e => console.error('[discovery] reading an announcement failed:', e));
    });
  }

  const onTopic = (peer, infoHash) => ask(peer, infoHash.toString('hex'));
  dht.on('peer', onTopic);
  // A node that announces to this one directly is asked at once, without waiting for the next lookup.
  dht.on('announce', onTopic);
  dht.on('error', e => console.error('[discovery] DHT error:', e));

  // Reads who has announced on each channel, then announces this node to the DHT nodes each lookup found.
  async function refresh() {
    asked.clear();
    await sign();
    for (const topic of current.keys()) {
      const finished = error => stopped || report('the DHT', error);
      const key = Buffer.from(topic, 'hex');
      dht.lookup(key, error => {
        if (error || stopped) finished(error);
        // Without a port the DHT records the one it sees this socket send from, which is the one a stranger must use.
        else dht.announce(key, finished);
      });
    }
  }

  const refreshed = () => refresh().catch(e => console.error('[discovery] DHT refresh failed:', e));
  const signed = () => sign().catch(e => console.error('[discovery] signing an announcement failed:', e));
  if (dht.ready) refreshed();
  else dht.once('ready', refreshed);
  const timer = setInterval(refreshed, refreshMs);

  return {
    announce: signed,
    // A channel that was joined is looked up and announced on at once; one that was left stops being answered for.
    refresh: () => (dht.ready ? refreshed() : signed()),
    async stop() {
      stopped = true;
      clearInterval(timer);
      await destroyed(dht);
    },
  };
}
