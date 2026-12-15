// A real program that stands where llama.cpp's rpc-server would, for machines whose llama.cpp
// was built without RPC: it takes the same -H and -p options, says nothing once it listens,
// as rpc-server does, and sends back every byte it receives, so a test can tell that a
// connection really reached it. It holds no model and computes nothing.
import { createServer } from 'node:net';
import { parseArgs } from 'node:util';

const { values } = parseArgs({ options: { host: { type: 'string', short: 'H' }, port: { type: 'string', short: 'p' } } });
const server = createServer(socket => {
  socket.on('error', e => console.error('rpc-server stand-in:', e.message));
  socket.pipe(socket);
});
server.listen(Number(values.port), values.host);
for (const signal of ['SIGINT', 'SIGTERM']) process.once(signal, () => process.exit(0));
