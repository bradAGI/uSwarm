// The owner's control of the managed `llama-server` (src/server/engines/managed-engine.ts):
// installing, starting, stopping and removing it.
import { FeatureUnavailableError } from '../feature-unavailable-error.ts';
import type { ManagedStartOptions } from '../../engines/managed-engine.ts';

// The owner's control of the on-demand managed llama-server engine (src/server/engines/managed-engine.ts),
// which a node may run without. Each step answers with the node's `state`; `refreshEngines`
// lists the engines again once the engine started, stopped or went.
export class ManagedEngineService {
  #managedEngine;
  #state;
  #refreshEngines;

  constructor({ managedEngine, state, refreshEngines }) {
    this.#managedEngine = managedEngine;
    this.#state = state;
    this.#refreshEngines = refreshEngines;
  }

  async install() {
    if (!this.#managedEngine) throw new FeatureUnavailableError('Managed inference engine is not enabled');
    await this.#managedEngine.install();
    return this.#state();
  }

  async start(modelPath = null, options: ManagedStartOptions = {}) {
    if (!this.#managedEngine) throw new FeatureUnavailableError('Managed inference engine is not enabled');
    await this.#managedEngine.start(modelPath, options);
    await this.#refreshEngines();
    return this.#state();
  }

  async stop() {
    if (!this.#managedEngine) throw new FeatureUnavailableError('Managed inference engine is not enabled');
    await this.#managedEngine.stop();
    await this.#refreshEngines();
    return this.#state();
  }

  cancelInstall() {
    if (!this.#managedEngine) throw new FeatureUnavailableError('Managed inference engine is not enabled');
    this.#managedEngine.cancelInstall();
    return this.#state();
  }

  async uninstall() {
    if (!this.#managedEngine) throw new FeatureUnavailableError('Managed inference engine is not enabled');
    await this.#managedEngine.uninstall();
    await this.#refreshEngines();
    return this.#state();
  }
}
