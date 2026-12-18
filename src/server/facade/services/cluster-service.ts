// The owner's control of models spread across machines: the llama.cpp RPC cluster and the
// pipeline cluster.
import { FeatureUnavailableError } from '../feature-unavailable-error.ts';

// The owner's control of models spread across machines: the llama.cpp RPC cluster of their own
// machines (src/server/cluster/) and the pipeline cluster, which a node may run without. Each step
// answers with the node's `state`; `refreshEngines` lists the engines again once one started or stopped.
export class ClusterService {
  #cluster;
  #pipeline;
  #state;
  #refreshEngines;

  constructor({ cluster, pipeline, state, refreshEngines }) {
    this.#cluster = cluster;
    this.#pipeline = pipeline;
    this.#state = state;
    this.#refreshEngines = refreshEngines;
  }

  // Shows a code for the owner to type on another of their machines, which pairs the two.
  openClusterPairing() {
    this.#cluster.openPairing();
    return this.#state();
  }

  // Pairs with the connected peer `peerId` by the code its page shows.
  async pairClusterMachine(peerId, code) {
    await this.#cluster.pair(peerId, code);
    return this.#state();
  }

  async startClusterEngine() {
    await this.#cluster.startEngine();
    return this.#state();
  }

  async stopClusterEngine() {
    await this.#cluster.stopEngine();
    return this.#state();
  }

  async startPipeline(opts = {}) {
    if (!this.#pipeline) throw new FeatureUnavailableError('Pipeline cluster is not enabled');
    await this.#pipeline.start(opts);
    await this.#refreshEngines();
    return this.#state();
  }

  async stopPipeline() {
    if (!this.#pipeline) throw new FeatureUnavailableError('Pipeline cluster is not enabled');
    await this.#pipeline.stop();
    await this.#refreshEngines();
    return this.#state();
  }

  async installPipelineEnv() {
    if (!this.#pipeline) throw new FeatureUnavailableError('Pipeline cluster is not enabled');
    await this.#pipeline.installEnv();
    return this.#state();
  }

  async uninstallPipelineEnv() {
    if (!this.#pipeline) throw new FeatureUnavailableError('Pipeline cluster is not enabled');
    await this.#pipeline.uninstallEnv();
    return this.#state();
  }

  // The GPU Pool's whole log, oldest first (`PipelineCluster.log`).
  pipelineLog() {
    if (!this.#pipeline) throw new FeatureUnavailableError('Pipeline cluster is not enabled');
    return this.#pipeline.log();
  }

  // Deletes the cached layer shards no running pool uses (`PipelineCluster.clearShardCache`).
  async clearShardCache(repo?: string | null) {
    if (!this.#pipeline) throw new FeatureUnavailableError('Pipeline cluster is not enabled');
    const cleared = await this.#pipeline.clearShardCache(repo ?? null);
    return { ...cleared, state: this.#state() };
  }
}
