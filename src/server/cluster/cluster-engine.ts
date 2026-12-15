// The main machine's side of a cluster: asks the owner's helper machines to lend their
// memory, opens an authenticated tunnel to each, and runs llama-server with `--rpc` pointed at
// the tunnels' local ends, which spreads the model's layers across them. The result is an
// ordinary local engine on loopback, listed and fingerprinted like any other.
import { randomBytes } from 'node:crypto';
import { access, constants } from 'node:fs/promises';

import { ClusterError } from './cluster-error.ts';
import { LOOPBACK, findProgram } from './cluster-programs.ts';
import { openTunnel } from './cluster-tunnel.ts';
import { OwnedProgram, ProgramFailedError } from '../system/owned-program.ts';
import { log } from '../core/logger.ts';

const TOKEN_BYTES = 32;
// What llama-server logs once the model is loaded and it answers requests.
// Anchored to loopback + numeric port so GGUF metadata cannot hijack the engine URL.
const LLAMA_SERVER_READY = /listening on (http:\/\/127\.0\.0\.1:(\d{1,5}))(?:\s|$)/;
const STATUS = { stopped: 'stopped', starting: 'starting', running: 'running', failed: 'failed' };

export class ClusterEngine {
  #settings;
  #where;
  #ask;
  #onChange;
  #status = STATUS.stopped;
  #error = null;
  #run = null; // { program, tunnels, helpers: [{ peer_id, address, memory, token }], url, model, canceled }
  #stopRequested = false;
  #queue = Promise.resolve();

  // `ask(peerId, body)` sends a cluster request to a helper and resolves to its reply;
  // `onChange` is called whenever what the engine is doing changes.
  constructor({ settings, where, ask, onChange }) {
    this.#settings = settings;
    this.#where = where;
    this.#ask = ask;
    this.#onChange = onChange;
  }

  // The engine's base URL while it runs, else null.
  get url() {
    return this.#status === STATUS.running ? this.#run.url : null;
  }

  state() {
    const run = this.#run;
    return {
      status: this.#status,
      error: this.#error,
      url: this.url,
      model: run?.model ?? null,
      // The tunnels' tokens stay in the node.
      helpers: (run?.helpers ?? []).map(({ peer_id, address, memory }) => ({ peer_id, address, memory })),
      pid: run?.program?.pid ?? null,
    };
  }

  start() {
    return this.#serially(() => this.#start());
  }

  stop(opts: { timeoutMs?: number } = {}) {
    this.#stopRequested = true;
    // A start still waiting on a helper or on llama-server gives up now instead of holding the stop back.
    if (this.#status === STATUS.starting && this.#run) {
      this.#run.canceled = true;
      this.#run.abort?.abort();
      this.#run.program?.stop();
    }
    return this.#serially(() => this.#stopNow(null, opts));
  }

  // Stops the engine if trust in the network was revoked or any active helper was forgotten/removed.
  settingsChanged() {
    const { cluster_network_trusted: trusted, own_machines: own, cluster_helpers: helpers } = this.#settings.all();
    const run = this.#run;
    if (!run) return Promise.resolve();
    const disallowed = !trusted || run.helpers.some(({ peer_id }) => !own.includes(peer_id) || !helpers.includes(peer_id));
    if (!disallowed) return Promise.resolve();
    return this.stop();
  }

  // A helper that left takes its share of the model with it, so the engine cannot go on.
  helperGone(peerId) {
    return this.#serially(async () => {
      if (this.#run?.helpers.some(helper => helper.peer_id === peerId)) await this.#stopNow(`Helper ${peerId.slice(0, 8)} disconnected`);
    });
  }

  // One start or stop at a time, so there is never a second llama-server. Whoever asked for a
  // task hears of its failure; the next task runs all the same.
  #serially(task) {
    const run = this.#queue.then(task);
    this.#queue = run.then(() => {}, () => {});
    return run;
  }

  async #start() {
    this.#stopRequested = false;
    if (this.#run) throw new ClusterError(409, 'The cluster engine is already running');
    const { cluster_helpers: helpers, cluster_model: model, cluster_network_trusted: trusted } = this.#settings.all();
    if (!trusted) throw new ClusterError(409, 'Confirm that the network between your machines is one you trust first');
    if (!helpers.length) throw new ClusterError(409, 'Choose at least one of your machines to help');
    if (!model) throw new ClusterError(409, 'Choose the GGUF file of the model to run');
    await this.#readable(model);
    if (this.#stopRequested) throw new ClusterError(409, 'The cluster was stopped before it was ready');
    const path = await findProgram(['llama-server'], this.#where);
    if (this.#stopRequested) throw new ClusterError(409, 'The cluster was stopped before it was ready');
    if (!path) throw new ClusterError(409, 'llama-server is not installed on this machine');

    const run = { program: null, tunnels: [], helpers: [], url: null, model, canceled: false, abort: new AbortController() };
    this.#run = run;
    this.#change(STATUS.starting, null);
    const unlessCanceled = () => {
      if (run.canceled) throw new ClusterError(409, 'The cluster was stopped before it was ready');
    };
    try {
      await this.#borrow(helpers, run.abort.signal);
      unlessCanceled();
      const opened = await Promise.allSettled(run.helpers.map(helper => openTunnel(helper)));
      for (const item of opened) if (item.status === 'fulfilled') run.tunnels.push(item.value);
      const failedTunnel = opened.find(item => item.status === 'rejected');
      if (failedTunnel) throw failedTunnel.reason;
      unlessCanceled();
      const servers = run.tunnels.map(tunnel => `${LOOPBACK}:${tunnel.port}`).join(',');
      const program = new OwnedProgram(path, ['-m', model, '--rpc', servers, '--host', LOOPBACK, '--port', '0'], this.#where.env);
      run.program = program;
      this.#onChange();
      const [, base, portText] = (await program.waitFor(LLAMA_SERVER_READY)) as RegExpExecArray;
      const boundPort = Number(portText);
      if (!Number.isInteger(boundPort) || boundPort < 1 || boundPort > 65535) {
        throw new ProgramFailedError(`llama-server reported an invalid port: ${portText}`);
      }
      run.url = `${base}/v1`;
      program.exited.then(() => this.#serially(async () => {
        if (this.#run?.program === program) await this.#stopNow(`llama-server stopped: ${program.reason}`);
      })).catch(e => log.error('[cluster] could not stop the engine:', e));
      this.#change(STATUS.running, null);
    } catch (e) {
      if (run.canceled) {
        await this.#stopNow(null);
        throw new ClusterError(409, 'The cluster was stopped before it was ready');
      }
      const reason = e instanceof ProgramFailedError ? `llama-server did not start: ${e.message}` : e.message;
      await this.#stopNow(reason);
      if (e instanceof ProgramFailedError) throw new ClusterError(502, reason);
      throw e;
    }
  }

  async #readable(model) {
    try {
      await access(model, constants.R_OK);
    } catch (e) {
      if (['ENOENT', 'EACCES', 'ENOTDIR'].includes(e.code)) throw new ClusterError(409, `Cannot read ${model}: ${e.code}`);
      throw e;
    }
  }

  // Asks every helper to start lending, each under a token of its own. The helpers that
  // started are kept in the run even when another refused, so that all of them are released.
  async #borrow(helpers, signal) {
    const answers = await Promise.allSettled(helpers.map(async peerId => {
      const token = randomBytes(TOKEN_BYTES).toString('hex');
      const reply = await this.#ask(peerId, { action: 'start', token }, { signal });
      if (reply.error || !reply.address) throw new ClusterError(502, `Helper ${peerId.slice(0, 8)}: ${reply.error ?? 'it named no address'}`);
      this.#run.helpers.push({ peer_id: peerId, address: reply.address, memory: reply.memory, token });
    }));
    const refused = answers.find(answer => answer.status === 'rejected');
    if (refused) throw refused.reason;
  }

  async #stopNow(error, { timeoutMs }: { timeoutMs?: number } = {}) {
    this.#stopRequested = false;
    const run = this.#run;
    if (!run) return;
    await run.program?.stop();
    await Promise.all(run.tunnels.map(tunnel => tunnel.close()));
    await Promise.all(run.helpers.map(({ peer_id: peerId }) => this.#ask(peerId, { action: 'stop' }, timeoutMs ? { timeoutMs } : undefined).then(
      reply => reply.error && log.warn(`[cluster] helper ${peerId.slice(0, 8)} did not stop: ${reply.error}`),
      // A helper that cannot be asked stops by itself once this node is gone from its peers.
      e => log.warn(`[cluster] could not ask helper ${peerId.slice(0, 8)} to stop: ${e.message}`),
    )));
    this.#run = null;
    this.#change(error ? STATUS.failed : STATUS.stopped, error);
  }

  #change(status, error) {
    this.#status = status;
    this.#error = error;
    this.#onChange();
  }
}
