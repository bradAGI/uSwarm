// A request for something this node does not offer as things stand: a managed engine, a
// pipeline cluster or updates it was started without, or an update not yet downloaded. The
// HTTP server answers it with 409.
import { UswarmError } from '../core/uswarm-error.ts';

export class FeatureUnavailableError extends UswarmError {
  static status = 409;
  static code = 'feature_unavailable' as const;
}
