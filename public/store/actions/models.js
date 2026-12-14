// Models: finding, downloading, deleting and sharing them, and the first one through Ollama.
import * as client from '../../api/client.js';
import { receiveNodeState } from './node.js';

export async function downloadSwarmModel(body) {
  receiveNodeState(await client.downloadModel(body));
}

export async function saveGroupModels(body) {
  receiveNodeState(await client.putGroupModels(body));
}

// These answer with what the caller needs, and leave the store as it is.
export {
  deleteModel,
  findModels,
  discoverModels,
  fetchHfFiles,
  pullHf,
  fetchLocalModels,
  btIndexDownload,
  btIndexSync,
  pirateFaceDownload,
  fetchStarter,
  startStarter,
  cancelStarter,
} from '../../api/client.js';
export { starterPullEvents } from '../../api/events.js';
