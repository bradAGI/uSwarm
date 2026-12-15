// Getting a device with no model to a first one through Ollama (src/server/engines/starter.ts): its status,
// starting it, and pulling a starter model, which then joins the node's engines.
// `updateSettings` and `refreshEngines` are the node's own.
export class StarterService {
  #settings;
  #starter;
  #updateSettings;
  #refreshEngines;

  constructor({ settings, starter, updateSettings, refreshEngines }) {
    this.#settings = settings;
    this.#starter = starter;
    this.#updateSettings = updateSettings;
    this.#refreshEngines = refreshEngines;
  }

  status() {
    return this.#starter.status();
  }

  async start() {
    await this.#starter.start();
    return this.#starter.status();
  }

  // Downloads a starter model and, once it is there, serves it: its engine joins the
  // node's engines unless it is one of them already, and the model is offered to peers
  // if the owner asked for that with `share`. Resolves to 'ready' or 'canceled'.
  async pull(name, { share, onProgress, signal }) {
    const outcome = await this.#starter.pull(name, { onProgress, signal });
    if (outcome !== 'ready') return outcome;
    const { engines, shared_models: shared } = this.#settings.all();
    const engineUrl = this.#starter.engineUrl;
    const known = engines.includes(engineUrl);
    const patch = {
      ...(!known && { engines: [...engines, engineUrl] }),
      ...(share && !shared.includes(name) && { shared_models: [...shared, name] }),
    };
    if (Object.keys(patch).length) await this.#updateSettings(patch);
    // A new engine was asked what it serves when it was added; a known one has not been asked since the download.
    if (known) await this.#refreshEngines();
    return outcome;
  }

  cancel() {
    this.#starter.cancel();
  }
}
