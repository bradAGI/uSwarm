// A helper's side of a cluster: lends this machine's memory to a model one of the owner's
// other machines runs, through llama.cpp's rpc-server. rpc-server has no authentication, so it
// listens on loopback only, runs only while a paired main node has asked for it, and is
// reached from the network solely through the tunnel in src/server/cluster/cluster-tunnel.ts.
import { once } from 'node:events';
import { createServer } from 'node:net';
import type { AddressInfo } from 'node:net';
import { freemem, totalmem } from 'node:os';

import { ClusterError } from './cluster-error.ts';
import { LOOPBACK, findProgram } from './cluster-programs.ts';
import { listenTunnel } from './cluster-tunnel.ts';
import { OwnedProgram, ProgramFailedError, accepting } from '../system/owned-program.ts';
import { log } from '../core/logger.ts';

// rpc-server comes only with llama.cpp built with GGML_RPC on; newer builds name it ggml-rpc-server.
const RPC_SERVERS = ['ggml-rpc-server', 'rpc-server'];
// rpc-server says nothing once it listens, so it is tried this often until it accepts.
const RPC_READY_TIMEOUT_MS = 30_000;
const RPC_PROBE_INTERVAL_MS = 100;
const MEBIBYTE = 1024 * 1024;

async function freeLoopbackPort() {
  const server = createServer().listen(0, LOOPBACK);
  await once(server, 'listening');
  const { port } = server.address() as AddressInfo;
  await new Promise(resolve => server.close(resolve));
  return port;
}

// What the helper reports of its memory: the machine's, which on a computer whose graphics
// share it is also what the GPU has.
const systemMemory = (): SystemMemory => ({ total_mib: Math.floor(totalmem() / MEBIBYTE), free_mib: Math.floor(freemem() / MEBIBYTE) });

// What a helper reports of its memory, in mebibytes.
export interface SystemMemory {
  total_mib: number;
  free_mib: number;
}

export interface ClusterLendingOptions {
  settings: any;
  where: { platform: string; env: NodeJS.ProcessEnv; homeDir: string };
  isConnected?: (peerId: string) => boolean;
  onChange: () => void;
}

export class ClusterLending {
  #settings;
  #where;
  #isConnected;
  #onChange;
  #current = null; // { main, host, program, tunnel, address }
  #starting = null; // { main, controller } while #start is in progress
  #queue = Promise.resolve();

  // `where` is { platform, env, homeDir }, for finding and running rpc-server; `onChange` is
  // called whenever this machine starts or stops lending.
  constructor({ settings, where, isConnected = () => true, onChange }: ClusterLendingOptions) {
    this.#settings = settings;
    this.#where = where;
    this.#isConnected = isConnected;
    this.#onChange = onChange;
  }

  state() {
    const current = this.#current;
    return current && { main: current.main, address: current.address, pid: current.program.pid };
  }

  // Starts rpc-server for the main node `main` and opens the tunnel to it under `token`.
  // Resolves to { address, memory }. Rejects concurrent start floods rather than queueing unboundedly.
  start(main, token) {
    if (this.#starting) {
      return Promise.reject(new ClusterError(409, 'This machine is already starting a helper session'));
    }
    const starting = { main, controller: new AbortController() };
    this.#starting = starting;
    return this.#serially(() => this.#start(main, token, starting)).finally(() => {
      if (this.#starting === starting) this.#starting = null;
    });
  }

  // Stops lending to `main`, or to whoever it is when `main` is not given.
  stop(main) {
    if (this.#starting && (main === undefined || this.#starting.main === main)) {
      this.#starting.controller.abort();
    }
    return this.#serially(async () => {
      if (main === undefined || this.#current?.main === main) await this.#stopNow();
    });
  }

  // Stops lending when the settings no longer allow it to whoever it is lending to.
  settingsChanged() {
    const { cluster_helper, own_machines } = this.#settings.all();
    if (this.#starting && (!cluster_helper || !own_machines.includes(this.#starting.main))) {
      this.#starting.controller.abort();
    }
    return this.#serially(async () => {
      const { cluster_helper: helper, own_machines: own, cluster_interface: iface } = this.#settings.all();
      const current = this.#current;
      if (current && (!helper || !own.includes(current.main) || current.host !== iface)) await this.#stopNow();
    });
  }

  // One start or stop at a time, so there is never a second rpc-server. Whoever asked for a
  // task hears of its failure; the next task runs all the same.
  #serially(task) {
    const run = this.#queue.then(task);
    this.#queue = run.then(() => {}, () => {});
    return run;
  }

  #assertAllowed(main, signal) {
    if (signal.aborted) throw new ClusterError(409, 'Helper session was canceled');
    const { cluster_helper, own_machines } = this.#settings.all();
    if (!cluster_helper) throw new ClusterError(409, 'This machine is not set to help your other machines');
    if (!own_machines.includes(main)) throw new ClusterError(403, 'This machine helps only machines its owner paired with it');
    if (!this.#isConnected(main)) throw new ClusterError(409, 'The requesting machine disconnected');
  }

  async #start(main, token, { controller }) {
    const { signal } = controller;
    this.#assertAllowed(main, signal);
    const { cluster_interface } = this.#settings.all();
    if (this.#current && this.#current.main !== main) throw new ClusterError(409, 'This machine is already helping another of your machines');
    await this.#stopNow();
    this.#assertAllowed(main, signal);
    const path = await findProgram(RPC_SERVERS, this.#where);
    if (!path) throw new ClusterError(409, 'rpc-server is not installed on this machine: it comes with llama.cpp built with GGML_RPC=ON');
    this.#assertAllowed(main, signal);
    const port = await freeLoopbackPort();
    const program = new OwnedProgram(path, ['-H', LOOPBACK, '-p', String(port)], this.#where.env);
    let tunnel;
    try {
      await accepting(program, port, { timeoutMs: RPC_READY_TIMEOUT_MS, intervalMs: RPC_PROBE_INTERVAL_MS, signal });
      this.#assertAllowed(main, signal);
      tunnel = await listenTunnel({ host: cluster_interface, token, targetPort: port });
      this.#assertAllowed(main, signal);
    } catch (e) {
      await tunnel?.close();
      await program.stop();
      if (e instanceof ClusterError) throw e;
      if (e instanceof ProgramFailedError) throw new ClusterError(502, `rpc-server did not start: ${e.message}`);
      // The interface's address is gone or was never this machine's.
      if (e.syscall === 'listen') throw new ClusterError(409, `Could not listen on ${cluster_interface}: ${e.message}`);
      throw e;
    }
    const current = { main, host: cluster_interface, program, tunnel, address: tunnel.address };
    this.#current = current;
    // An rpc-server that ends on its own leaves nothing to lend, and its tunnel nothing to reach.
    program.exited.then(() => this.#serially(async () => {
      if (this.#current === current) await this.#stopNow();
    })).catch(e => log.error('[cluster] could not stop lending:', e));
    this.#onChange();
    return { address: tunnel.address, memory: systemMemory() };
  }

  async #stopNow() {
    const current = this.#current;
    if (!current) return;
    this.#current = null;
    await current.tunnel.close();
    await current.program.stop();
    this.#onChange();
  }
}
