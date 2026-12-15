// The node's settings, engines, updates and links handed to it from outside.
import * as client from '../../node-api/client.ts';
import { receiveNodeState } from './node.ts';

export async function saveSettings(patch) {
  receiveNodeState(await client.putSettings(patch));
}

export async function checkForUpdates() {
  receiveNodeState(await client.checkUpdates());
}

// These answer with what the caller needs, and leave the store as it is.
export {
  putSettings as writeSettings,
  fetchEngines as detectEngines,
  installManagedEngine,
  pickPath,
  installUpdate,
  deleteExternalLink as clearExternalLink,
} from '../../node-api/client.ts';

// Commands that answer with the node's state (the managed engine's) or with what the caller needs
// (an API key), for a view to hand to sendCommand or sendRequest (./node.ts).
export {
  cancelManagedEngine,
  createApiKey,
  revokeApiKey,
  startManagedEngine,
  stopManagedEngine,
  uninstallManagedEngine,
} from '../../node-api/client.ts';
