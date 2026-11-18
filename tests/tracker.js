// A local WebSocket tracker so the P2P test does not depend on public trackers.
// Prints the port it listens on, then runs until killed.
import { Server } from 'bittorrent-tracker';

const server = new Server({ udp: false, http: false, ws: true, stats: false });
server.on('error', e => console.error('tracker error:', e.message));
server.listen(0, '127.0.0.1', () => console.log(server.ws.address().port));
