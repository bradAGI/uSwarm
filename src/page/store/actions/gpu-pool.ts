// The pipeline that runs one model across the owner's machines.
import * as client from '../../node-api/client.ts';
import { receiveNodeState } from './node.ts';

export async function startPipeline(body) {
  receiveNodeState(await client.startPipeline(body));
}

// Deletes the cached layer shards no pool uses, takes the state from the answer, and resolves to
// what was removed and the bytes freed.
export async function clearShardCache() {
  const { state, ...cleared } = await client.clearShardCache();
  receiveNodeState(state);
  return cleared;
}

export { pipelineLogUrl } from '../../node-api/client.ts';

export { stopPipeline } from '../../node-api/client.ts';

// Commands that answer with the node's state, for a view to hand to sendCommand (./node.ts).
export {
  installPipelineEnv,
  pairCluster,
  startCluster,
  startClusterPairing,
  startPipeline as startPipelineCommand,
  stopCluster,
  uninstallPipelineEnv,
} from '../../node-api/client.ts';
