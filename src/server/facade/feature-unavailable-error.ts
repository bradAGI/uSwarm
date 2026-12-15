// A request for something this node does not offer as things stand: a managed engine, a
// pipeline cluster or updates it was started without, or an update not yet downloaded. The
// HTTP server answers it with 409.
export class FeatureUnavailableError extends Error {
  readonly status = 409;
}
