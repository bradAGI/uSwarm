// The main machine's side of a cluster: asks the owner's helper machines to lend their
// memory, opens an authenticated tunnel to each, and runs llama-server with `--rpc` pointed at
// the tunnels' local ends, which spreads the model's layers across them. The result is an
// ordinary local engine on loopback, listed and fingerprinted like any other.
import { randomBytes } from 'node:crypto';
import { access, constants } from 'node:fs/promises';

import { ClusterError, LOOPBACK, findProgram } from './cluster-programs.js';
import { openTunnel } from './cluster-tunnel.js';
import { OwnedProgram, ProgramFailed } from './owned-program.js';

const TOKEN_BYTES = 32;
// What llama-server logs once the model is loaded and it answers requests.
const LLAMA_SERVER_READY = /listening on (http:\/\/\S+)/;
const STATUS = { stopped: 'stopped', starting: 'starting', running: 'running', failed: 'failed' };

export class ClusterEngine {
  #settings;
  #where;
  #ask;
  #onChange;
  #status = STATUS.stopped;
  #error = null;
  #run = null; // { program, tunnels, helpers: [{ peer_id, address, memory, token }], url, model, canceled }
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

  stop() {
    // A start still waiting on a helper or on llama-server gives up now instead of holding the stop back.
    if (this.#status === STATUS.starting) {
      this.#run.canceled = true;
      this.#run.program?.stop();
    }
    return this.#serially(() => this.#stopNow(null));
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
    if (this.#run) throw new ClusterError(409, 'The cluster engine is already running');
    const { cluster_helpers: helpers, cluster_model: model, cluster_network_trusted: trusted } = this.#settings.all();
    if (!trusted) throw new ClusterError(409, 'Confirm that the network between your machines is one you trust first');
    if (!helpers.length) throw new ClusterError(409, 'Choose at least one of your machines to help');
    if (!model) throw new ClusterError(409, 'Choose the GGUF file of the model to run');
    await this.#readable(model);
    const path = await findProgram(['llama-server'], this.#where);
    if (!path) throw new ClusterError(409, 'llama-server is not installed on this machine');

    const run = { program: null, tunnels: [], helpers: [], url: null, model, canceled: false };
    this.#run = run;
    this.#change(STATUS.starting, null);
    const unlessCanceled = () => {
      if (run.canceled) throw new ClusterError(409, 'The cluster was stopped before it was ready');
    };
    try {
      await this.#borrow(helpers);
      unlessCanceled();
      run.tunnels = await Promise.all(run.helpers.map(helper => openTunnel(helper)));
      unlessCanceled();
      const servers = run.tunnels.map(tunnel => `${LOOPBACK}:${tunnel.port}`).join(',');
      const program = new OwnedProgram(path, ['-m', model, '--rpc', servers, '--host', LOOPBACK, '--port', '0'], this.#where.env);
      run.program = program;
      this.#onChange();
      const [, base] = await program.waitFor(LLAMA_SERVER_READY);
      run.url = `${base}/v1`;
      program.exited.then(() => this.#serially(async () => {
        if (this.#run?.program === program) await this.#stopNow(`llama-server stopped: ${program.reason}`);
      })).catch(e => console.error('[cluster] could not stop the engine:', e));
      this.#change(STATUS.running, null);
    } catch (e) {
      if (run.canceled) {
        await this.#stopNow(null);
        throw new ClusterError(409, 'The cluster was stopped before it was ready');
      }
      const reason = e instanceof ProgramFailed ? `llama-server did not start: ${e.message}` : e.message;
      await this.#stopNow(reason);
      if (e instanceof ProgramFailed) throw new ClusterError(502, reason);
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
  async #borrow(helpers) {
    const answers = await Promise.allSettled(helpers.map(async peerId => {
      const token = randomBytes(TOKEN_BYTES).toString('hex');
      const reply = await this.#ask(peerId, { action: 'start', token });
      if (reply.error || !reply.address) throw new ClusterError(502, `Helper ${peerId.slice(0, 8)}: ${reply.error ?? 'it named no address'}`);
      this.#run.helpers.push({ peer_id: peerId, address: reply.address, memory: reply.memory, token });
    }));
    const refused = answers.find(answer => answer.status === 'rejected');
    if (refused) throw refused.reason;
  }

  async #stopNow(error) {
    const run = this.#run;
    if (!run) return;
    await run.program?.stop();
    await Promise.all(run.tunnels.map(tunnel => tunnel.close()));
    await Promise.all(run.helpers.map(({ peer_id: peerId }) => this.#ask(peerId, { action: 'stop' }).then(
      reply => reply.error && console.warn(`[cluster] helper ${peerId.slice(0, 8)} did not stop: ${reply.error}`),
      // A helper that cannot be asked stops by itself once this node is gone from its peers.
      e => console.warn(`[cluster] could not ask helper ${peerId.slice(0, 8)} to stop: ${e.message}`),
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
