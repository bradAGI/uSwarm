// The owner's API keys (src/server/http/api-keys.ts): who a key is, whether its request is let in, the
// models it may use, and making and revoking keys. Answering a key's request is `InferenceService.inferForKey`.
export class ApiKeyService {
  #apiKeys;
  #registry;
  #network;

  constructor({ apiKeys, registry, network }) {
    this.#apiKeys = apiKeys;
    this.#registry = registry;
    this.#network = network;
  }

  // The owner's key `secret` is, as `ApiKeys.authenticate` gives it. Throws ApiKeyError (401) for any other.
  authenticate(secret) {
    return this.#apiKeys.authenticate(secret);
  }

  // Lets one request through `key` in, within its limits, before anything of it is read. Throws ApiKeyError (429) when over one.
  admit(key) {
    this.#apiKeys.admit(key);
  }

  admitRate(key) {
    this.#apiKeys.admitRate(key);
  }

  // The models a key may use, built directly without recomputing the full UI state snapshot.
  modelsFor(key) {
    const allowed = model => !key.limits.models || key.limits.models.includes(model.name);
    const localIds = new Set(this.#registry.models().map(model => model.model_id));
    const engines = this.#registry.status().map(engine => ({ ...engine, models: engine.models.filter(allowed) }));
    const networkModels = this.#network.models().filter(model => !localIds.has(model.model_id) && allowed(model));
    return { engines, network_models: networkModels };
  }

  // Makes an API key. Resolves to { id, key }: the only time the key is ever shown.
  create(name, limits) {
    return this.#apiKeys.create({ name, limits });
  }

  revoke(id) {
    return this.#apiKeys.revoke(id);
  }
}
