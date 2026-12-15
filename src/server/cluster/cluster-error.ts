// A cluster request that cannot be carried out, with the HTTP status that says why. Both kinds
// of cluster (llama.cpp RPC and the pipeline) throw it, and the HTTP layer answers with its status.
import { UswarmError } from '../core/uswarm-error.ts';

export class ClusterError extends UswarmError {
  static code = 'cluster_refused' as const;

  constructor(status: number, message: string) {
    super(message, { status });
  }
}
