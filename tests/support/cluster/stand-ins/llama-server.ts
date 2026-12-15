// A real program in front of the real llama-server, for machines whose llama.cpp was built
// without RPC. It checks every server named by --rpc as llama-server would reach it: it sends
// bytes through each and needs the same bytes back, which only the rpc-server stand-in beside
// it at the far end of an authenticated tunnel returns. Then it runs the real llama-server,
// found further along PATH, with every other option, and passes signals on to it. The model
// is therefore not spread across the helpers: that needs a llama.cpp built with RPC.
import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import { accessSync, constants, realpathSync } from 'node:fs';
import { connect } from 'node:net';
import { delimiter, dirname, join } from 'node:path';

const PROBE_BYTES = 64;
const here = dirname(realpathSync(process.argv[1]));
const args = process.argv.slice(2);
const at = args.indexOf('--rpc');
const servers = at < 0 ? [] : args.splice(at, 2)[1].split(',');

async function echoes(address: string): Promise<boolean> {
  const [host, port] = address.split(':');
  const socket = connect(Number(port), host);
  const sent = randomBytes(PROBE_BYTES);
  const received = [];
  socket.on('data', chunk => {
    received.push(chunk);
    if (Buffer.concat(received).length >= sent.length) socket.end();
  });
  socket.write(sent);
  await Promise.race([once(socket, 'close'), once(socket, 'error').then(([e]) => { throw e; })]);
  return Buffer.concat(received).equals(sent);
}

function realLlamaServer(): string {
  for (const directory of process.env.PATH.split(delimiter).filter(Boolean)) {
    const candidate = join(directory, 'llama-server');
    try {
      accessSync(candidate, constants.X_OK);
      if (dirname(realpathSync(candidate)) !== here) return candidate;
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== 'ENOENT' && (e as NodeJS.ErrnoException).code !== 'EACCES') throw e;
    }
  }
  throw new Error('no llama-server further along PATH');
}

for (const server of servers) {
  if (!(await echoes(server))) {
    console.error(`error: RPC server ${server} did not answer`);
    process.exit(1);
  }
  console.error(`reached RPC server ${server}`);
}
const child = spawn(realLlamaServer(), args, { stdio: 'inherit' });
for (const signal of ['SIGINT', 'SIGTERM'] as const) process.on(signal, () => child.kill(signal));
const [code, signal] = await once(child, 'exit');
process.exit(code ?? (signal ? 1 : 0));
