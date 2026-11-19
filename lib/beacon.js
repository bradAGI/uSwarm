// The beacon torrent carries no data worth trading: its connections exist only
// for extension messages. WebTorrent would let connections between two seeders
// lapse, so every wire is kept interested and unchoked.
const KEEPALIVE_INTERVAL_MS = 30000;

const keepOpen = wire => {
  wire.interested();
  wire.unchoke();
};

// WebTorrent gives a WebRTC connection this long to open before dropping it.
const CONNECT_TIMEOUT_MS = 25000;
const RETRY_SPREAD_MS = 30000;

// Two peers that announce at the same moment answer each other's offers, and then
// each discards the other's answer as a duplicate, so neither connects. When the
// tracker says others are here and nothing has connected, announcing again breaks
// the tie: after the failed attempt has timed out, and at a random moment so the
// two do not collide again.
function retryUntilConnected(torrent) {
  const tracker = torrent.discovery.tracker;
  let retry = null;
  tracker.on('update', ({ complete, incomplete }) => {
    if (retry || torrent.wires.length || complete + incomplete < 2) return;
    retry = setTimeout(() => {
      retry = null;
      if (!torrent.wires.length) tracker.update();
    }, CONNECT_TIMEOUT_MS + Math.random() * RETRY_SPREAD_MS);
  });
  torrent.once('close', () => clearTimeout(retry));
}

// Seeds the beacon and attaches `Wire` (a PeerWire subclass) to every connection.
// Resolves to the torrent once this peer is in the swarm.
export function joinBeacon(client, { input, trackers, Wire, onWire, onWireClosed }) {
  return new Promise(resolve => {
    client.seed(input, { announce: trackers, alwaysChokeSeeders: false }, torrent => {
      torrent._updateWireInterest = wire => wire.interested();
      torrent.on('wire', wire => {
        wire.use(Wire);
        keepOpen(wire);
        wire.on('choke', () => wire.unchoke());
        wire.on('close', () => onWireClosed?.(wire));
        onWire?.(wire);
      });
      const keepalive = setInterval(() => torrent.wires.filter(wire => !wire.destroyed).forEach(keepOpen), KEEPALIVE_INTERVAL_MS);
      torrent.once('close', () => clearInterval(keepalive));
      retryUntilConnected(torrent);
      resolve(torrent);
    });
  });
}
