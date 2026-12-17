// Models: finding, downloading, deleting and sharing them, and the first one through Ollama.
import * as client from '../../node-api/client.ts';
import { receiveNodeState } from './node.ts';
import { getState, update } from '../store.ts';

// Sharing writes replace whole lists. Hold the controls through every response, including group saves.
export async function changeSharing(save: () => Promise<void>) {
  if (getState().sharingBusy) return;
  update({ sharingBusy: true });
  try {
    await save();
  } finally {
    update({ sharingBusy: false });
  }
}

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
  fetchModelCard,
  pullHf,
  revealModel,
  fetchLocalModels,
  fetchStarter,
  startStarter,
  cancelStarter,
} from '../../node-api/client.ts';
export { starterPullEvents } from '../../node-api/events.ts';

// Commands that answer with the node's state, for a view to hand to sendCommand (./node.ts).
export { cancelModelDownload, dismissModelDownload, downloadModel, pauseModelDownload, resumeModelDownload } from '../../node-api/client.ts';
