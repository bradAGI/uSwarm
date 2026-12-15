// A cluster request that cannot be carried out, with the HTTP status that says why. Both kinds
// of cluster (llama.cpp RPC and the pipeline) throw it, and the HTTP layer answers with its status.
export class ClusterError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}
