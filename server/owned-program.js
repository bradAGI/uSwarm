// A program the node runs as its child and must not outlive it: stopped when the node is
// closed, and killed as the node's process exits if it was not closed.
import { spawn } from 'node:child_process';
import { connect } from 'node:net';
import { createInterface } from 'node:readline';
import { setTimeout as sleep } from 'node:timers/promises';

// How much of a program's last words is passed on when it fails.
const MAX_REASON_LENGTH = 300;

export class ProgramFailed extends Error {}

export class OwnedProgram {
  #child;
  #lines = [];
  #last = '';
  #exited;
  #killOnExit = () => this.#child.kill();

  // `path` is run with `args`; every line it writes, on either stream, is read, so that it never
  // blocks on a full pipe, and passed to the `onLine` callbacks.
  constructor(path, args, env) {
    this.#child = spawn(path, args, { env, stdio: ['ignore', 'pipe', 'pipe'] });
    process.once('exit', this.#killOnExit);
    for (const stream of [this.#child.stdout, this.#child.stderr]) {
      createInterface({ input: stream }).on('line', line => {
        if (line.trim()) this.#last = line;
        for (const listener of this.#lines) listener(line);
      });
    }
    this.#exited = new Promise(resolve => {
      const gone = () => {
        process.off('exit', this.#killOnExit);
        resolve();
      };
      this.#child.once('exit', gone);
      this.#child.once('error', e => {
        this.#last = `Could not run ${path}: ${e.message}`;
        // A program that never started has no exit to wait for.
        if (this.#child.pid === undefined) gone();
        else console.warn('[program]', path, e);
      });
    });
  }

  get pid() {
    return this.#child.pid;
  }

  // Resolves once the program has ended, for whatever reason.
  get exited() {
    return this.#exited;
  }

  // Why the program stopped, in its own last words.
  get reason() {
    return this.#last.slice(0, MAX_REASON_LENGTH);
  }

  onLine(listener) {
    this.#lines.push(listener);
  }

  // Resolves to the match of the first line that `pattern` matches; rejects with
  // ProgramFailed if the program ends first.
  waitFor(pattern) {
    return new Promise((resolve, reject) => {
      this.onLine(line => {
        const match = pattern.exec(line);
        if (match) resolve(match);
      });
      this.#exited.then(() => reject(new ProgramFailed(this.reason || 'The program stopped')));
    });
  }

  async stop() {
    if (this.#child.exitCode === null && this.#child.signalCode === null && this.#child.pid !== undefined) this.#child.kill();
    await this.#exited;
  }
}

// Whether something accepts a TCP connection on 127.0.0.1:`port` now. A refusal is the answer
// "not yet", so the error that carries it is the result.
const accepts = port => new Promise(resolve => {
  const socket = connect(port, '127.0.0.1');
  const answer = accepted => {
    socket.destroy();
    resolve(accepted);
  };
  socket.once('connect', () => answer(true));
  socket.once('error', () => answer(false));
});

// Resolves once `program` accepts TCP connections on 127.0.0.1:`port`. Some programs say
// nothing when they start listening, so a connection is tried until one succeeds; rejects
// with ProgramFailed if the program ends or `timeoutMs` passes first.
export async function accepting(program, port, { timeoutMs, intervalMs }) {
  const deadline = Date.now() + timeoutMs;
  let ended = false;
  program.exited.then(() => {
    ended = true;
  });
  while (!ended) {
    if (await accepts(port)) return;
    if (Date.now() >= deadline) throw new ProgramFailed(`Nothing accepted connections on port ${port} within ${timeoutMs / 1000} seconds`);
    await sleep(intervalMs);
  }
  throw new ProgramFailed(program.reason || 'The program stopped before it accepted connections');
}
