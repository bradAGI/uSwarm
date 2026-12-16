// A program the node runs as its child and must not outlive it: stopped when the node is
// closed, and killed as the node's process exits if it was not closed.
import { spawn } from 'node:child_process';
import { connect } from 'node:net';
import { createInterface } from 'node:readline';
import { setTimeout as sleep } from 'node:timers/promises';
import { deleteEnv } from '../config/env.ts';
import { UswarmError } from '../core/uswarm-error.ts';
import { log } from '../core/logger.ts';

// How much of a program's last words is passed on when it fails.
const MAX_REASON_LENGTH = 300;
const STOP_GRACE_MS = 5_000;
const DEFAULT_WAIT_TIMEOUT_MS = 120_000;
const PROBE_CONNECT_TIMEOUT_MS = 1_000;

// Never leak µSwarm's own secret env vars (the engines' keys, in either spelling) to child processes.
export function childEnv(env) {
  if (!env) return env;
  const clean = { ...env };
  deleteEnv('ENGINE_KEYS', clean);
  return clean;
}

export class ProgramFailedError extends UswarmError {
  static code = 'program_failed' as const;
}

export class OwnedProgram {
  #child;
  #lines = new Set<(line: string) => void>();
  #last = '';
  #exited;
  #killOnExit = () => this.#child.kill();

  // `path` is run with `args`; every line it writes, on either stream, is read, so that it never
  // blocks on a full pipe, and passed to the `onLine` callbacks.
  constructor(path, args, env) {
    this.#child = spawn(path, args, { env: childEnv(env), stdio: ['ignore', 'pipe', 'pipe'] });
    process.once('exit', this.#killOnExit);
    for (const stream of [this.#child.stdout, this.#child.stderr]) {
      createInterface({ input: stream }).on('line', line => {
        if (line.trim()) this.#last = line;
        for (const listener of [...this.#lines]) listener(line);
      });
    }
    this.#exited = new Promise<void>(resolve => {
      const gone = () => {
        process.off('exit', this.#killOnExit);
        this.#lines.clear();
        resolve();
      };
      this.#child.once('exit', gone);
      this.#child.once('error', e => {
        this.#last = `Could not run ${path}: ${e.message}`;
        // A program that never started has no exit to wait for.
        if (this.#child.pid === undefined) gone();
        else log.warn('[program]', path, e);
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
    this.#lines.add(listener);
    return () => this.#lines.delete(listener);
  }

  // Resolves to the match of the first line that `pattern` matches; rejects with
  // ProgramFailedError if the program ends or times out first.
  waitFor(pattern, { timeoutMs = DEFAULT_WAIT_TIMEOUT_MS } = {}) {
    return new Promise((resolve, reject) => {
      let settled = false;
      const finish = fn => value => {
        if (settled) return;
        settled = true;
        detach();
        clearTimeout(timer);
        fn(value);
      };
      const detach = this.onLine(line => {
        const match = pattern.exec(line);
        if (match) finish(resolve)(match);
      });
      const timer = setTimeout(() => finish(reject)(new ProgramFailedError(`The program did not become ready within ${timeoutMs / 1000} seconds`)), timeoutMs);
      timer.unref();
      this.#exited.then(() => finish(reject)(new ProgramFailedError(this.reason || 'The program stopped')));
    });
  }

  async stop() {
    if (this.#child.exitCode === null && this.#child.signalCode === null && this.#child.pid !== undefined) {
      this.#child.kill();
      const escalate = setTimeout(() => {
        if (this.#child.exitCode === null && this.#child.signalCode === null) this.#child.kill('SIGKILL');
      }, STOP_GRACE_MS);
      escalate.unref();
      try {
        await this.#exited;
      } finally {
        clearTimeout(escalate);
      }
      return;
    }
    await this.#exited;
  }
}

// Whether something accepts a TCP connection on 127.0.0.1:`port` now. A refusal is the answer
// "not yet", so the error that carries it is the result.
const accepts = port => new Promise(resolve => {
  const socket = connect(port, '127.0.0.1');
  let settled = false;
  const answer = accepted => {
    if (settled) return;
    settled = true;
    clearTimeout(timer);
    socket.destroy();
    resolve(accepted);
  };
  const timer = setTimeout(() => answer(false), PROBE_CONNECT_TIMEOUT_MS);
  timer.unref();
  socket.once('connect', () => answer(true));
  socket.once('error', () => answer(false));
});

// Resolves once `program` accepts TCP connections on 127.0.0.1:`port`. Some programs say
// nothing when they start listening, so a connection is tried until one succeeds; rejects
// with ProgramFailedError if the program ends, is canceled via `signal`, or `timeoutMs` passes first.
export async function accepting(program, port, { timeoutMs, intervalMs, signal }: { timeoutMs?: number; intervalMs?: number; signal?: AbortSignal } = {}) {
  const deadline = Date.now() + timeoutMs;
  let ended = false;
  program.exited.then(() => {
    ended = true;
  });
  while (!ended) {
    if (signal?.aborted) throw new ProgramFailedError('Waiting for the program was canceled');
    if (await accepts(port)) return;
    if (signal?.aborted) throw new ProgramFailedError('Waiting for the program was canceled');
    if (Date.now() >= deadline) throw new ProgramFailedError(`Nothing accepted connections on port ${port} within ${timeoutMs / 1000} seconds`);
    await sleep(intervalMs, undefined, { signal }).catch(() => {});
  }
  throw new ProgramFailedError(program.reason || 'The program stopped before it accepted connections');
}
