// The beacon torrent carries no data worth trading: its connections exist only
// for extension messages. WebTorrent would let connections between two seeders
// lapse, so every wire is kept interested and unchoked.
const KEEPALIVE_INTERVAL_MS = 30000;

const keepOpen = wire => {
  wire.interested();
  wire.unchoke();
};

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
      setInterval(() => torrent.wires.filter(wire => !wire.destroyed).forEach(keepOpen), KEEPALIVE_INTERVAL_MS);
      resolve(torrent);
    });
  });
}
