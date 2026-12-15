// The BitTorrent Mainline DHT as a way for nodes to find each other: announcing this node's DHT
// port under each channel's key and asking whoever is found there for its signed announcement.
import { createHash } from 'node:crypto';
import { once } from 'node:events';

import DHT from 'bittorrent-dht';
import krpc from 'k-rpc';

import { PUBLIC_CHANNEL, REFRESH_MS, announcedAddress, healthLog } from './discovery.ts';
import { log } from '../core/logger.ts';

// Long-standing entry points to the BitTorrent Mainline DHT, each run by a different project.
// They only introduce a node to the DHT; what is stored there lives on the nodes it then finds.
export const DEFAULT_DHT_BOOTSTRAP = ['dht.transmissionbt.com:6881', 'dht.libtorrent.org:25401'];

// The question one node asks another on the DHT's own socket: "what is your announcement on this channel?"
const ANNOUNCEMENT_QUERY = 'sidecar_announcement';
const MAX_ANNOUNCEMENT_BYTES = 2048;
// Anyone can list addresses under a key, so only this many are asked between two refreshes.
const MAX_ANNOUNCERS_ASKED = 64;
// Rate limits on responding to inbound `sidecar_announcement` UDP queries to prevent reflection/amplification.
const QUERY_WINDOW_MS = 60_000;
const MAX_QUERIES_PER_IP = 8;
const MAX_QUERIES_GLOBAL = 128;
const MAX_TRACKED_QUERY_IPS = 512;
// How long this node keeps what others announce to it; the DHT at large keeps it about as long.
const ANNOUNCED_PEER_MAX_AGE_MS = 30 * 60 * 1000;
const MAX_ANNOUNCED_MODEL_TOPICS = 64;
const MAX_PENDING_LOOKUPS = 32;
const LOOKUP_TTL_MS = 60_000;

// The DHT key a channel's nodes announce under. Nodes on another channel, or that speak another wire version, never meet.
const topicOf = channel => createHash('sha1').update(channel.tag).digest();
const hashTag = tag => createHash('sha1').update(tag).digest('hex');

const destroyed = dht => new Promise(resolve => dht.destroy(resolve));

function parseJson(text) {
  try {
    return JSON.parse(text);
  } catch (e) {
    if (e instanceof SyntaxError) return null;
    throw e;
  }
}

// Listens on `port` when it is free, so a node keeps its place from one run to the next, else on any
// port: also when this user may not bind it, as with a port Windows keeps for itself (`netsh int ipv4
// show excludedportrange protocol=udp`) or one below 1024 elsewhere.
const PORT_NOT_OURS = ['EADDRINUSE', 'EACCES'];
async function openDht(bootstrap, port) {
  const rpc = krpc({ bootstrap });
  const dht = new DHT({ krpc: rpc, maxAge: ANNOUNCED_PEER_MAX_AGE_MS });
  dht.listen(port);
  try {
    await once(dht, 'listening');
  } catch (e) {
    await destroyed(dht);
    if (!PORT_NOT_OURS.includes(e.code) || port === 0) throw e;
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
// place on each channel, as for `joinBulletin` (src/server/network/discovery.ts). `onAddress(text)` is
// called with other nodes' addresses. Resolves to { announce(), refresh(), stop() }; call
// `announce()` when the address changes, and `refresh()` when the channels do.
function isPublicIpv4(host) {
  const parts = typeof host === 'string' && /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host);
  if (!parts) return false;
  const [a, b] = [Number(parts[1]), Number(parts[2])];
  if (parts.slice(1).some(part => Number(part) > 255)) return false;
  if (a === 0 || a === 10 || a === 127 || a >= 224) return false;
  if (a === 169 && b === 254) return false;
  if (a === 172 && b >= 16 && b <= 31) return false;
  if (a === 192 && b === 168) return false;
  if (a === 100 && b >= 64 && b <= 127) return false;
  return true;
}

const isLocalBootstrap = bootstrap => bootstrap.some(entry => {
  const host = String(entry).replace(/:\d+$/, '').replace(/^\[|\]$/g, '').toLowerCase();
  return host === 'localhost' || host === '::1' || host.startsWith('127.');
});

export async function joinDht({ bootstrap, port, places, onAddress, modelTopics = () => [], refreshMs = REFRESH_MS }) {
  const { rpc, dht } = await openDht(bootstrap, port);
  log.info(`[discovery] in the DHT on UDP port ${dht.address().port}`);
  const report = healthLog();
  const allowNonGlobal = isLocalBootstrap(bootstrap);
  // Per-channel budgets so a flood on the public topic cannot eclipse private groups.
  const askedLookup = new Map(); // topic -> Set(`host:port`)
  const askedDirect = new Map(); // topic -> Set(`host:port`)
  const queryHitsByIp = new Map(); // ip -> recent timestamps
  let queryHitsGlobal = [];
  let current = new Map(); // topic in hex -> { place, event }: this node's announcement on each channel
  let extraTopics = new Set(); // hex SHA-1 of publicly seeded model/repo topic tags
  const pendingLookups = new Map(); // hex SHA-1 -> { place, expiresAt } for on-demand model lookups
  const publicTopicHex = hashTag(PUBLIC_CHANNEL.tag);
  let stopped = false;

  function allowQueryResponse(ip) {
    const now = performance.now();
    queryHitsGlobal = queryHitsGlobal.filter(at => now - at < QUERY_WINDOW_MS);
    if (queryHitsGlobal.length >= MAX_QUERIES_GLOBAL) return false;
    const recent = (queryHitsByIp.get(ip) ?? []).filter(at => now - at < QUERY_WINDOW_MS);
    if (recent.length >= MAX_QUERIES_PER_IP) {
      queryHitsByIp.set(ip, recent);
      return false;
    }
    recent.push(now);
    queryHitsByIp.delete(ip);
    queryHitsByIp.set(ip, recent);
    if (queryHitsByIp.size > MAX_TRACKED_QUERY_IPS) queryHitsByIp.delete(queryHitsByIp.keys().next().value);
    queryHitsGlobal.push(now);
    return true;
  }

  async function sign() {
    const signed = await Promise.all(places().map(async place => [topicOf(place.channel).toString('hex'), { place, event: await place.announcement() }]));
    current = new Map(signed);
    if (current.has(publicTopicHex)) {
      const next = new Set();
      for (const tag of modelTopics()) {
        if (typeof tag === 'string' && tag) next.add(hashTag(tag));
        if (next.size >= MAX_ANNOUNCED_MODEL_TOPICS) break;
      }
      extraTopics = next;
    } else {
      extraTopics = new Set();
    }
  }

  rpc.on('query', (query, peer) => {
    if (query.q?.toString() !== ANNOUNCEMENT_QUERY) return;
    const topic = query.a?.topic;
    const hex = Buffer.isBuffer(topic) ? topic.toString('hex') : null;
    const mine = hex && (current.get(hex) ?? (extraTopics.has(hex) ? current.get(publicTopicHex) : null));
    // A channel or model topic this node does not serve goes unanswered.
    if (mine && allowQueryResponse(peer.address ?? '')) rpc.response(peer, query, { announcement: Buffer.from(JSON.stringify(mine.event)) });
  });

  function lookupPlaceFor(topic) {
    const direct = current.get(topic);
    if (direct) return direct.place;
    const pending = pendingLookups.get(topic);
    if (!pending) return null;
    if (Date.now() > pending.expiresAt) {
      pendingLookups.delete(topic);
      return null;
    }
    return pending.place;
  }

  function ask({ host, port }, topic, buckets) {
    if (!allowNonGlobal && !isPublicIpv4(host)) return;
    const place = lookupPlaceFor(topic);
    if (!place) return;
    const addr = `${host}:${port}`;
    if (askedLookup.get(topic)?.has(addr) || askedDirect.get(topic)?.has(addr)) return;
    let bucket = buckets.get(topic);
    if (!bucket) {
      bucket = new Set();
      buckets.set(topic, bucket);
    }
    if (bucket.size >= MAX_ANNOUNCERS_ASKED) return;
    bucket.add(addr);
    rpc.query({ host, port }, { q: ANNOUNCEMENT_QUERY, a: { topic: Buffer.from(topic, 'hex') } }, (error, reply) => {
      // No answer is the usual case, not a fault: most announcers sit behind a router, and anyone can announce anything.
      const text = error ? null : reply.r?.announcement;
      if (stopped || !Buffer.isBuffer(text) || text.length > MAX_ANNOUNCEMENT_BYTES) return;
      const event = parseJson(text.toString());
      if (event === null) return;
      announcedAddress(event, place.channel, place.self)
        .then(address => address && !stopped && onAddress(address))
        .catch(e => log.error('[discovery] reading an announcement failed:', e));
    });
  }

  dht.on('peer', (peer, infoHash) => ask(peer, infoHash.toString('hex'), askedLookup));
  // A node that announces to this one directly is asked at once, using a separate budget from lookups.
  dht.on('announce', (peer, infoHash) => ask(peer, infoHash.toString('hex'), askedDirect));
  dht.on('error', e => log.error('[discovery] DHT error:', e));

  // Reads who has announced on each channel, then announces this node to the DHT nodes each lookup found.
  async function refresh() {
    askedLookup.clear();
    askedDirect.clear();
    await sign();
    if (stopped) return;
    for (const topic of [...current.keys(), ...extraTopics]) {
      const finished = error => stopped || report('the DHT', error);
      const key = Buffer.from(topic, 'hex');
      dht.lookup(key, error => {
        if (error || stopped) finished(error);
        // Without a port the DHT records the one it sees this socket send from, which is the one a stranger must use.
        else dht.announce(key, finished);
      });
    }
  }

  // On-demand Mainline DHT lookup for a model topic tag (e.g. `sidecar_v9:m:<model_id>` or `sidecar_v9:m:<repo>`).
  function lookupTopic(tag) {
    if (stopped || typeof tag !== 'string' || !tag) return false;
    const pub = current.get(publicTopicHex)?.place ?? places().find(p => p.channel.tag === PUBLIC_CHANNEL.tag);
    if (!pub) return false;
    const hex = hashTag(tag);
    askedLookup.delete(hex);
    pendingLookups.delete(hex);
    pendingLookups.set(hex, { place: pub, expiresAt: Date.now() + LOOKUP_TTL_MS });
    if (pendingLookups.size > MAX_PENDING_LOOKUPS) pendingLookups.delete(pendingLookups.keys().next().value);
    const run = () => {
      if (!stopped) dht.lookup(Buffer.from(hex, 'hex'), error => stopped || report('the DHT', error));
    };
    if (dht.ready) run();
    else dht.once('ready', run);
    return true;
  }

  const refreshed = () => refresh().catch(e => log.error('[discovery] DHT refresh failed:', e));
  const signed = () => sign().catch(e => log.error('[discovery] signing an announcement failed:', e));
  if (dht.ready) refreshed();
  else dht.once('ready', refreshed);
  const timer = setInterval(refreshed, refreshMs);

  return {
    announce: signed,
    lookupTopic,
    // A channel that was joined is looked up and announced on at once; one that was left stops being answered for.
    refresh: () => (dht.ready ? refreshed() : signed()),
    async stop() {
      stopped = true;
      clearInterval(timer);
      await destroyed(dht);
    },
  };
}
