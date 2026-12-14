// The pipeline that runs one model across the owner's machines.
import * as client from '../../api/client.js';
import { receiveNodeState } from './node.js';

export async function startPipeline(body) {
  receiveNodeState(await client.startPipeline(body));
}

export { stopPipeline } from '../../api/client.js';
