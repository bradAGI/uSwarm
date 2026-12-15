// The pipeline that runs one model across the owner's machines.
import * as client from '../../node-api/client.ts';
import { receiveNodeState } from './node.ts';

export async function startPipeline(body) {
  receiveNodeState(await client.startPipeline(body));
}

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
